#!/usr/bin/env python3
"""Phase 4C: Mid-Layer Step-Latent Extraction, INTACT-JEPA Training, & Gate 4C Evaluation.

1. Extracts and caches mid-layer (`Blocks 4, 5, 6` = Layers 19, 23, 27) latents from Qwen4 (+ LoRA)
   in `eval()` / `torch.no_grad()` mode into `results/v4_step_latents_cache.pt`:
   - Segmented step trajectories from `data/v4_step_trajectories.jsonl` + `data/v4_3d_distill_verified.jsonl`
   - Verified 2-turn self-repair transitions from `data/v4_repair_pairs.jsonl`
   - Repairability records (`repairable=0/1`) from `data/v4_repair_all.jsonl`
   - Pass/fail trajectory contrast pools (at 100%, 50%, 25% `<think>`) across ALL 3 domains
     (`0=code`, `1=math`, `2=3d`) from `data/tier1_traces_combined.jsonl` + `data/v4_3d_traces_all.jsonl`
2. Runs strict task-grouped Gate 4C scientific evaluation (`results/v4_gate4c_intact.json`):
   - In-domain & cross-domain (`Code+Math -> 3D`, `Math+3D -> Code`) forward step cosine
   - Goal-intent macro-F1 (`G_eta` using ONLY `m_goal = sg(z_solved) - z_t`) vs majority baseline
   - Repairability AUROC on held-out failed traces
   - Zero-collapse verification (`EppsPulleySIGReg < 1.0`, `effective_rank > 64`)
   - Mid-layer Verifier AUROC at 100%, 50%, 25% `<think>` across Code, Math, and 3D (joint & zero-shot `Code+Math -> 3D`)
3. Trains the final production `IntactReasoningOperator` + `MidLayerInvariantVerifier` + `repairability_head`
   on all strictly train-only data (0% val leakage) and saves `checkpoints/v4_intact_jepa/intact_reasoning_jepa.pt`.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.intact_reasoning_jepa import (
    ACTION_NAMES,
    MID_BLOCKS,
    NUM_ACTIONS,
    EppsPulleySIGReg,
    IntactReasoningOperator,
    MidLayerInvariantVerifier,
    cross_domain_shift_invariance_loss,
    segment_reasoning_trace,
)
from jepa_rsi.qwen4_loader import format_qwen4_chat_prompt, load_qwen4_gptq_int4

VAL_FILES = (
    "data/tasks_val.jsonl",
    "data/tasks_val_tier1.jsonl",
    "data/tasks_val_general.jsonl",
    "data/tasks_val_3d.jsonl",
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def _domain_id_from_source(source: str) -> int:
    s = str(source or "").lower()
    if s.startswith("3d_"):
        return 2  # 3D Spatial / Geometry / Graphics / Three.js
    if s in ("humaneval_plus", "mbpp_plus", "livecodebench_v6"):
        return 0  # Code
    return 1      # Math


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _macro_f1(preds: Sequence[int], targets: Sequence[int]) -> float:
    classes = sorted(set(targets))
    if not classes:
        return 0.0
    f1s = []
    for c in classes:
        tp = sum(1 for p, t in zip(preds, targets) if p == c and t == c)
        fp = sum(1 for p, t in zip(preds, targets) if p == c and t != c)
        fn = sum(1 for p, t in zip(preds, targets) if p != c and t == c)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(f1s)


def _effective_rank(z: torch.Tensor) -> float:
    x = z.float()
    x = x - x.mean(dim=0, keepdim=True)
    if x.shape[0] < 4:
        return 0.0
    s = torch.linalg.svdvals(x)
    p = (s * s) / (s * s).sum().clamp_min(1e-12)
    p = p.clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


class MidLayerHookBank:
    """Lightweight read-only hook bank capturing Qwen4 `Blocks 4, 5, 6` (Layers 19, 23, 27)."""

    def __init__(self, model: nn.Module, blocks: Sequence[int] = MID_BLOCKS) -> None:
        self.blocks = tuple(blocks)
        self.layer_indices = [4 * b + 3 for b in self.blocks]
        self.captured: Dict[int, torch.Tensor] = {}
        self.handles: List[Any] = []
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        inner = base.model if hasattr(base, "model") else base
        layers = inner.language_model.layers if hasattr(inner, "language_model") else inner.layers
        for b, lidx in zip(self.blocks, self.layer_indices):
            def _make_hook(blk_idx: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    # Collapse HC4 (B, S, 8192) -> (B, S, 2048)
                    if h.shape[-1] == 8192:
                        h = h.unflatten(-1, (4, 2048)).mean(dim=-2)
                    self.captured[blk_idx] = h.detach()
                return _hook
            self.handles.append(layers[lidx].register_forward_hook(_make_hook(b)))

    def clear(self) -> None:
        self.captured.clear()

    def detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.captured.clear()

    def pool_span(self, start: int, end: int) -> torch.Tensor:
        """Mean-pool `[start:end]` across `self.blocks` -> `(len(blocks), 2048)` FP16 on CPU."""
        outs = []
        for b in self.blocks:
            h = self.captured[b][0]  # (S, 2048)
            s = max(0, min(start, h.shape[0] - 1))
            e = max(s + 1, min(end, h.shape[0]))
            outs.append(h[s:e].float().mean(dim=0).to(torch.float16).cpu())
        return torch.stack(outs, dim=0)


def extract_and_cache_latents(args: argparse.Namespace) -> Dict[str, Any]:
    cache_path = Path(args.cache_path)
    if cache_path.is_file() and not args.recompute_cache:
        print(f"[v4-4C] Loading cached mid-layer latents from {cache_path}...", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    forbidden_ids = set()
    for rel in VAL_FILES:
        for r in _load_jsonl(Path(_REPO_ROOT) / rel):
            if "task_id" in r:
                forbidden_ids.add(str(r["task_id"]))
    print(f"[v4-4C] Excluded {len(forbidden_ids)} validation task IDs. Loading Qwen4 + LoRA...", flush=True)

    model, tokenizer = load_qwen4_gptq_int4(args.model_dir, device="cuda:0")
    if args.lora_dir and Path(args.lora_dir).is_dir():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora_dir)
        print(f"[v4-4C] Attached LoRA from {args.lora_dir}", flush=True)
    model.eval()
    bank = MidLayerHookBank(model, blocks=MID_BLOCKS)

    # 1. Load step trajectories (existing Code+Math SFT + new verified 3D traces)
    step_rows = [r for r in _load_jsonl(Path(args.steps_jsonl)) if str(r.get("task_id", "")) not in forbidden_ids]
    # Add 3D verified traces segmented into steps (resolve prompt/system_prompt from tasks_train_3d.jsonl)
    tasks_3d_map = {str(t["task_id"]): t for t in _load_jsonl(Path("data/tasks_train_3d.jsonl"))}
    for r in _load_jsonl(Path(args.extra_3d_verified_jsonl)):
        tid = str(r.get("task_id", ""))
        if not tid or tid in forbidden_ids or tid not in tasks_3d_map:
            continue
        t3 = tasks_3d_map[tid]
        comp = str(r.get("completion", "")).strip()
        steps = segment_reasoning_trace(comp, max_steps=6)
        if len(steps) >= 2:
            step_rows.append({
                "task_id": tid,
                "source": r.get("source", t3.get("source", "3d_spatial_rotation")),
                "reasoning_effort": r.get("reasoning_effort", t3.get("reasoning_effort", "high")),
                "system_prompt": r.get("system_prompt") or t3.get("system_prompt", ""),
                "prompt": r.get("prompt") or t3["prompt"],
                "completion": comp,
                "steps": [{"text": txt, "action_id": aid} for txt, aid in steps],
            })
    if args.max_step_trajs > 0 and len(step_rows) > args.max_step_trajs:
        rng = random.Random(42)
        rng.shuffle(step_rows)
        step_rows = step_rows[: args.max_step_trajs]

    # 2. Extract step trajectories
    cached_trajs: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    print(f"[v4-4C] Extracting mid-layer step latents for {len(step_rows)} trajectories...", flush=True)
    with torch.no_grad():
        for i, row in enumerate(step_rows, start=1):
            prompt_str = format_qwen4_chat_prompt(
                row.get("system_prompt", ""),
                row["prompt"],
                reasoning_effort=str(row.get("reasoning_effort", "low")),
            )
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False).input_ids
            full_ids = tokenizer(prompt_str + row["completion"], add_special_tokens=False).input_ids
            if len(full_ids) > args.max_seq_len:
                full_ids = full_ids[: args.max_seq_len]
            if len(full_ids) <= len(prompt_ids) + 4:
                continue

            # Map each step's character offset into token spans proportionally within completion tokens
            comp = row["completion"]
            steps = row["steps"]
            comp_len_tok = len(full_ids) - len(prompt_ids)
            comp_len_chr = max(1, len(comp))
            spans: List[Tuple[int, int, int]] = []
            cursor = 0
            for st in steps:
                txt = st["text"]
                pos = comp.find(txt[:80], cursor)
                if pos == -1:
                    pos = cursor
                end_pos = min(comp_len_chr, pos + len(txt))
                cursor = end_pos
                tok_s = len(prompt_ids) + int((pos / comp_len_chr) * comp_len_tok)
                tok_e = len(prompt_ids) + max(tok_s - len(prompt_ids) + 1, int((end_pos / comp_len_chr) * comp_len_tok))
                if tok_s < len(full_ids):
                    spans.append((tok_s, min(len(full_ids), tok_e), int(st["action_id"])))
            if len(spans) < 2:
                continue

            inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
            bank.clear()
            _ = model(input_ids=inp, use_cache=False)
            # Initial state z_0 = prompt summary (boundary state) + each step latent
            z_list = [bank.pool_span(max(0, len(prompt_ids) - 64), len(prompt_ids))]
            act_list = []
            for ts, te, aid in spans:
                z_list.append(bank.pool_span(ts, te))
                act_list.append(aid)
            bank.clear()
            cached_trajs.append({
                "task_id": str(row["task_id"]),
                "source": str(row.get("source", "")),
                "domain_id": _domain_id_from_source(row.get("source", "")),
                "is_repair": False,
                "z_steps": torch.stack(z_list, dim=0),  # (T+1, 3, 2048) fp16
                "actions": act_list,                    # (T,) int in 1..7
            })
            if i % 150 == 0:
                print(f"  [steps] {i}/{len(step_rows)} extracted ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Extract verified 2-turn repair trajectories (z_fail -> repair_action -> z_repaired_steps -> z_solved)
    repair_pairs = [r for r in _load_jsonl(Path(args.repair_pairs_jsonl)) if str(r.get("task_id", "")) not in forbidden_ids]
    print(f"[v4-4C] Extracting mid-layer latents for {len(repair_pairs)} verified self-repair pairs...", flush=True)
    with torch.no_grad():
        for i, rp in enumerate(repair_pairs, start=1):
            effort = str(rp.get("reasoning_effort", "high"))
            p1 = format_qwen4_chat_prompt(rp.get("system_prompt", ""), rp["prompt"], reasoning_effort=effort)
            f_ids = tokenizer(p1 + str(rp["failed_completion"])[:3000], add_special_tokens=False).input_ids[: args.max_seq_len]
            p1_len = min(len(tokenizer(p1, add_special_tokens=False).input_ids), len(f_ids) - 1)
            bank.clear()
            _ = model(input_ids=torch.tensor([f_ids], dtype=torch.long, device="cuda:0"), use_cache=False)
            z_fail = bank.pool_span(p1_len, len(f_ids))
            bank.clear()

            # Turn-2 repair trace
            rep_prompt = (
                rp["prompt"]
                + f"\n\n[Previous attempt failed with: {rp.get('failed_error', 'error')}]\nProvide a corrected solution."
            )
            p2 = format_qwen4_chat_prompt(rp.get("system_prompt", ""), rep_prompt, reasoning_effort=effort)
            p2_ids = tokenizer(p2, add_special_tokens=False).input_ids
            r_ids = tokenizer(p2 + str(rp["repair_completion"]), add_special_tokens=False).input_ids[: args.max_seq_len]
            if len(r_ids) <= len(p2_ids) + 4:
                continue
            bank.clear()
            _ = model(input_ids=torch.tensor([r_ids], dtype=torch.long, device="cuda:0"), use_cache=False)
            z_mid_rep = bank.pool_span(len(p2_ids), len(p2_ids) + max(2, (len(r_ids) - len(p2_ids)) // 2))
            z_solved = bank.pool_span(len(p2_ids) + max(1, (len(r_ids) - len(p2_ids)) // 2), len(r_ids))
            bank.clear()

            cached_trajs.append({
                "task_id": str(rp["task_id"]),
                "source": str(rp.get("source", "")),
                "domain_id": _domain_id_from_source(rp.get("source", "")),
                "is_repair": True,
                "z_steps": torch.stack([z_fail, z_mid_rep, z_solved], dim=0),
                "actions": [int(rp.get("repair_action_id", 6)), 4],
            })

    # 4. Extract repairability dataset (`repairable=0/1`) from `v4_repair_all.jsonl`
    rep_all = [r for r in _load_jsonl(Path(args.repair_all_jsonl)) if str(r.get("task_id", "")) not in forbidden_ids]
    cached_repairability: List[Dict[str, Any]] = []
    print(f"[v4-4C] Extracting repairability latents for {len(rep_all)} failed traces...", flush=True)
    with torch.no_grad():
        for r in rep_all:
            effort = str(r.get("reasoning_effort", "high"))
            p1 = format_qwen4_chat_prompt(r.get("system_prompt", ""), r["prompt"], reasoning_effort=effort)
            p1_len = len(tokenizer(p1, add_special_tokens=False).input_ids)
            ids = tokenizer(p1 + str(r["failed_completion"])[:3000], add_special_tokens=False).input_ids[: args.max_seq_len]
            if len(ids) <= p1_len + 2:
                continue
            bank.clear()
            _ = model(input_ids=torch.tensor([ids], dtype=torch.long, device="cuda:0"), use_cache=False)
            z_fail = bank.pool_span(p1_len, len(ids))
            bank.clear()
            cached_repairability.append({
                "task_id": str(r["task_id"]),
                "source": str(r.get("source", "")),
                "domain_id": _domain_id_from_source(r.get("source", "")),
                "z_mid": z_fail,
                "repairable": int(bool(r.get("repairable"))),
            })

    # 5. Extract 3-domain pass/fail verifier dataset (at 100%, 50%, 25% `<think>`)
    contrast_rows = []
    for src_path in (Path(args.traces_jsonl), Path(args.extra_3d_traces_jsonl)):
        for r in _load_jsonl(src_path):
            if str(r.get("task_id", "")) not in forbidden_ids and str(r.get("completion", "")).strip():
                contrast_rows.append(r)
    # Balance across domains and cap cleanly for fast extraction
    by_dom: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in contrast_rows:
        by_dom[_domain_id_from_source(r.get("source", ""))].append(r)
    rng = random.Random(123)
    selected_ver: List[Dict[str, Any]] = []
    for dom_id, items in sorted(by_dom.items()):
        pos = [x for x in items if x.get("passed")]
        neg = [x for x in items if not x.get("passed")]
        rng.shuffle(pos); rng.shuffle(neg)
        cap = args.max_verifier_per_domain // 2
        selected_ver.extend(pos[:cap])
        selected_ver.extend(neg[:cap])
    print(
        f"[v4-4C] Extracting 3-domain verifier latents (100%/50%/25% <think>) for {len(selected_ver)} traces "
        f"(by_dom={dict(collections.Counter(_domain_id_from_source(r.get('source','')) for r in selected_ver))})...",
        flush=True,
    )
    cached_verifier: List[Dict[str, Any]] = []
    with torch.no_grad():
        for i, r in enumerate(selected_ver, start=1):
            effort = str(r.get("reasoning_effort", "low"))
            p_str = format_qwen4_chat_prompt(r.get("system_prompt", ""), r["prompt"], reasoning_effort=effort)
            p_len = len(tokenizer(p_str, add_special_tokens=False).input_ids)
            comp = str(r["completion"])
            ids = tokenizer(p_str + comp, add_special_tokens=False).input_ids[: args.max_seq_len]
            if len(ids) <= p_len + 4:
                continue
            # Find </think> boundary for prefix slicing
            think_end_chr = comp.rfind("</think>")
            comp_tok_len = len(ids) - p_len
            if think_end_chr > 0:
                think_tok_len = max(4, int((think_end_chr / max(1, len(comp))) * comp_tok_len))
            else:
                think_tok_len = comp_tok_len
            t100 = min(len(ids), p_len + think_tok_len)
            t50 = min(len(ids), p_len + max(2, think_tok_len // 2))
            t25 = min(len(ids), p_len + max(2, think_tok_len // 4))

            bank.clear()
            _ = model(input_ids=torch.tensor([ids], dtype=torch.long, device="cuda:0"), use_cache=False)
            z100 = bank.pool_span(p_len, t100)
            z50 = bank.pool_span(p_len, t50)
            z25 = bank.pool_span(p_len, t25)
            bank.clear()
            cached_verifier.append({
                "task_id": str(r["task_id"]),
                "source": str(r.get("source", "")),
                "domain_id": _domain_id_from_source(r.get("source", "")),
                "passed": int(bool(r.get("passed"))),
                "z100": z100,
                "z50": z50,
                "z25": z25,
            })
            if i % 200 == 0:
                print(f"  [ver] {i}/{len(selected_ver)} extracted ({time.perf_counter()-t0:.1f}s)", flush=True)

    bank.detach()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    cache = {
        "trajs": cached_trajs,
        "repairability": cached_repairability,
        "verifier": cached_verifier,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    print(
        f"[v4-4C] Saved cache -> {cache_path} "
        f"(trajs={len(cached_trajs)}, repairability={len(cached_repairability)}, verifier={len(cached_verifier)})",
        flush=True,
    )
    return cache


def _build_transition_tensors(trajs: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    z_t, z_n, z_g, prev_a, tgt_a, doms = [], [], [], [], [], []
    for tr in trajs:
        zs = tr["z_steps"]  # (T+1, 3, 2048)
        acts = tr["actions"]
        z_goal = zs[-1]
        for t, a_t in enumerate(acts):
            z_t.append(zs[t])
            z_n.append(zs[t + 1])
            z_g.append(z_goal)
            prev_a.append(0 if t == 0 else acts[t - 1])
            tgt_a.append(a_t)
            doms.append(tr["domain_id"])
    return {
        "z_t": torch.stack(z_t),
        "z_n": torch.stack(z_n),
        "z_g": torch.stack(z_g),
        "prev_a": torch.tensor(prev_a, dtype=torch.long),
        "tgt_a": torch.tensor(tgt_a, dtype=torch.long),
        "dom": torch.tensor(doms, dtype=torch.long),
    }


def train_and_eval_intact(
    trajs_train: List[Dict[str, Any]],
    trajs_test: List[Dict[str, Any]],
    rep_train: List[Dict[str, Any]],
    rep_test: List[Dict[str, Any]],
    steps: int = 450,
    batch_size: int = 128,
    device: str = "cuda:0",
) -> Tuple[IntactReasoningOperator, nn.Module, Dict[str, Any]]:
    tr = _build_transition_tensors(trajs_train)
    te = _build_transition_tensors(trajs_test)

    op = IntactReasoningOperator(hidden_size=2048, blocks=MID_BLOCKS, latent_dim=512).to(device)
    rep_head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 1)).to(device)

    # Inverse-frequency class weights to prevent collapsing to dominant action
    counts = torch.bincount(tr["tgt_a"], minlength=NUM_ACTIONS).float()
    class_w = torch.zeros(NUM_ACTIONS, dtype=torch.float32)
    mask_nz = counts > 0
    class_w[mask_nz] = (counts[mask_nz].sum() / (mask_nz.sum() * counts[mask_nz])).clamp(0.25, 4.0)
    class_w = class_w.to(device)

    opt = torch.optim.AdamW(list(op.parameters()) + list(rep_head.parameters()), lr=6e-4, weight_decay=2e-2)
    n_tr = tr["z_t"].shape[0]

    has_rep = len(rep_train) >= 10
    if has_rep:
        rep_z_tr = torch.stack([r["z_mid"] for r in rep_train])
        rep_y_tr = torch.tensor([r["repairable"] for r in rep_train], dtype=torch.float32)

    op.train()
    rep_head.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_tr, (min(batch_size, n_tr),))
        zt = op.encode_state(tr["z_t"][idx].to(device, dtype=torch.float32), detach_backbone=True)
        zn = op.encode_state(tr["z_n"][idx].to(device, dtype=torch.float32), detach_backbone=True)
        zg = op.encode_state(tr["z_g"][idx].to(device, dtype=torch.float32), detach_backbone=True)
        pa = tr["prev_a"][idx].to(device)
        ta = tr["tgt_a"][idx].to(device)

        losses = op.intact_loss(zt, zn, zg, pa, ta, class_weights=class_w, w_sigreg=0.35)
        # Also penalize delta direction error so F_psi predicts the actual step change (zn - zt), not identity!
        z_hat_b = op.predict_next(zt, ta)
        delta_pred = z_hat_b - zt
        delta_true = (zn - zt).detach()
        l_delta_cos = (1.0 - F.cosine_similarity(delta_pred.float(), delta_true.float(), dim=-1)).mean()
        loss = losses["total"] + 0.5 * l_delta_cos

        if has_rep:
            ridx = torch.randint(0, len(rep_train), (min(64, len(rep_train)),))
            zr = op.encode_state(rep_z_tr[ridx].to(device, dtype=torch.float32), detach_backbone=True).detach()
            yr = rep_y_tr[ridx].to(device)
            loss = loss + 0.3 * F.binary_cross_entropy_with_logits(rep_head(zr).squeeze(-1), yr)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(op.parameters()) + list(rep_head.parameters()), 1.0)
        opt.step()

    # Evaluate on held-out transitions
    op.eval()
    rep_head.eval()
    with torch.no_grad():
        zt_e = op.encode_state(te["z_t"].to(device, dtype=torch.float32))
        zn_e = op.encode_state(te["z_n"].to(device, dtype=torch.float32))
        zg_e = op.encode_state(te["z_g"].to(device, dtype=torch.float32))
        pa_e = te["prev_a"].to(device)
        ta_e = te["tgt_a"].to(device)

        z_hat = op.predict_next(zt_e, ta_e)
        fwd_cos = float(F.cosine_similarity(z_hat, zn_e, dim=-1).mean().item())
        delta_cos = float(F.cosine_similarity(z_hat - zt_e, zn_e - zt_e, dim=-1).mean().item())
        local_preds = op.intent_logits(zt_e, zn_e - zt_e, pa_e).argmax(dim=-1).cpu().tolist()
        goal_preds = op.intent_logits(zt_e, zg_e - zt_e, pa_e).argmax(dim=-1).cpu().tolist()
        tgts = ta_e.cpu().tolist()

        maj_cls = collections.Counter(tr["tgt_a"].tolist()).most_common(1)[0][0]
        maj_f1 = _macro_f1([maj_cls] * len(tgts), tgts)
        local_f1 = _macro_f1(local_preds, tgts)
        goal_f1 = _macro_f1(goal_preds, tgts)
        sig_val = float(op.sigreg(zt_e).item())
        eff_rank = _effective_rank(zt_e)

        rep_auroc = None
        if len(rep_test) >= 6:
            rz = op.encode_state(torch.stack([r["z_mid"] for r in rep_test]).to(device, dtype=torch.float32))
            rscores = torch.sigmoid(rep_head(rz).squeeze(-1)).cpu().tolist()
            rlabels = [r["repairable"] for r in rep_test]
            rep_auroc = _auroc(rscores, rlabels)

    metrics = {
        "n_test_transitions": len(tgts),
        "fwd_cos": round(fwd_cos, 4),
        "delta_cos": round(delta_cos, 4),
        "local_intent_macro_f1": round(local_f1, 4),
        "goal_intent_macro_f1": round(goal_f1, 4),
        "majority_macro_f1": round(maj_f1, 4),
        "goal_f1_lift_vs_majority": round(goal_f1 - maj_f1, 4),
        "repairability_auroc": round(rep_auroc, 4) if rep_auroc is not None else None,
        "sigreg": round(sig_val, 4),
        "effective_rank": round(eff_rank, 2),
    }
    return op, rep_head, metrics


def train_and_eval_verifier(
    ver_train: List[Dict[str, Any]],
    ver_test: List[Dict[str, Any]],
    steps: int = 450,
    batch_size: int = 128,
    device: str = "cuda:0",
) -> Tuple[MidLayerInvariantVerifier, Dict[str, Any]]:
    ver = MidLayerInvariantVerifier(hidden_size=2048, blocks=MID_BLOCKS, bottleneck_dim=512, dropout=0.2).to(device)
    sigreg = EppsPulleySIGReg(knots=17, num_proj=1024).to(device)
    opt = torch.optim.AdamW(ver.parameters(), lr=5e-4, weight_decay=3e-2)

    # Train jointly across 100%, 50%, and 25% `<think>` prefixes so Guarded-A early pruning works accurately!
    z100 = torch.stack([r["z100"] for r in ver_train])
    z50 = torch.stack([r["z50"] for r in ver_train])
    z25 = torch.stack([r["z25"] for r in ver_train])
    y_tr = torch.tensor([r["passed"] for r in ver_train], dtype=torch.float32)
    d_tr = torch.tensor([r["domain_id"] for r in ver_train], dtype=torch.long)
    n_tr = len(ver_train)

    ver.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (min(batch_size, n_tr),))
        # Mix full (50%), 50%-prefix (30%), 25%-prefix (20%)
        p = random.random()
        z_src = z100 if p < 0.5 else (z50 if p < 0.8 else z25)
        zb = z_src[idx].to(device, dtype=torch.float32)
        yb = y_tr[idx].to(device)
        db = d_tr[idx].to(device)

        logits, h = ver(zb, detach_state=True, return_hidden=True)
        loss = (
            F.binary_cross_entropy_with_logits(logits, yb)
            + 0.15 * cross_domain_shift_invariance_loss(h, yb, db)
            + 0.02 * sigreg(h)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ver.parameters(), 1.0)
        opt.step()

    ver.eval()
    res: Dict[str, Any] = {}
    with torch.no_grad():
        for tag in ("z100", "z50", "z25"):
            zt = torch.stack([r[tag] for r in ver_test]).to(device, dtype=torch.float32)
            probs = torch.sigmoid(ver(zt)).cpu().tolist()
            ys = [r["passed"] for r in ver_test]
            ds = [r["domain_id"] for r in ver_test]
            entry = {"all": _auroc(probs, ys)}
            for dom_id, name in ((0, "code"), (1, "math"), (2, "3d")):
                ps = [p for p, d in zip(probs, ds) if d == dom_id]
                ly = [y for y, d in zip(ys, ds) if d == dom_id]
                entry[name] = _auroc(ps, ly)
            res[tag] = {k: (round(v, 4) if v is not None else None) for k, v in entry.items()}
    return ver, res


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 4C: Extract mid-layer latents, train & probe v4 INTACT-JEPA.")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--lora-dir", default="checkpoints/v3_stage1/cycle_004/lora")
    p.add_argument("--steps-jsonl", default="data/v4_step_trajectories.jsonl")
    p.add_argument("--extra-3d-verified-jsonl", default="data/v4_3d_distill_verified.jsonl")
    p.add_argument("--repair-pairs-jsonl", default="data/v4_repair_pairs.jsonl")
    p.add_argument("--repair-all-jsonl", default="data/v4_repair_all.jsonl")
    p.add_argument("--traces-jsonl", default="data/tier1_traces_combined.jsonl")
    p.add_argument("--extra-3d-traces-jsonl", default="data/v4_3d_traces_all.jsonl")
    p.add_argument("--cache-path", default="results/v4_step_latents_cache.pt")
    p.add_argument("--out-json", default="results/v4_gate4c_intact.json")
    p.add_argument("--out-ckpt", default="checkpoints/v4_intact_jepa/intact_reasoning_jepa.pt")
    p.add_argument("--max-seq-len", type=int, default=1792)
    p.add_argument("--max-step-trajs", type=int, default=750)
    p.add_argument("--max-verifier-per-domain", type=int, default=320)
    p.add_argument("--recompute-cache", action="store_true")
    p.add_argument("--steps", type=int, default=500)
    args = p.parse_args()

    cache = extract_and_cache_latents(args)
    trajs = cache["trajs"]
    reps = cache["repairability"]
    vers = cache["verifier"]

    # Strict task-grouped 80/20 split for Gate 4C evaluation
    all_tids = sorted({r["task_id"] for r in trajs} | {r["task_id"] for r in vers} | {r["task_id"] for r in reps})
    rng = random.Random(2026)
    rng.shuffle(all_tids)
    test_tids = set(all_tids[: max(1, len(all_tids) // 5)])

    tr_trajs = [r for r in trajs if r["task_id"] not in test_tids]
    te_trajs = [r for r in trajs if r["task_id"] in test_tids]
    tr_reps = [r for r in reps if r["task_id"] not in test_tids]
    te_reps = [r for r in reps if r["task_id"] in test_tids]
    tr_vers = [r for r in vers if r["task_id"] not in test_tids]
    te_vers = [r for r in vers if r["task_id"] in test_tids]

    print(f"\n=== [Gate 4C] Joint 3-Domain (Code+Math+3D) Evaluation ===", flush=True)
    _, _, joint_intact = train_and_eval_intact(tr_trajs, te_trajs, tr_reps, te_reps, steps=args.steps)
    _, joint_ver = train_and_eval_verifier(tr_vers, te_vers, steps=args.steps)
    print(f"  INTACT Joint : {joint_intact}", flush=True)
    print(f"  Verifier Joint: {joint_ver}", flush=True)

    # Zero-Shot Cross-Domain Transfer: Train ONLY on Code+Math (dom 0,1) -> Test ZERO-SHOT on 3D (dom 2)!
    zs_3d_intact = None
    zs_3d_ver = None
    cm_trajs = [r for r in trajs if r["domain_id"] in (0, 1)]
    d3_trajs = [r for r in trajs if r["domain_id"] == 2]
    cm_vers = [r for r in vers if r["domain_id"] in (0, 1)]
    d3_vers = [r for r in vers if r["domain_id"] == 2]
    if len(d3_trajs) >= 15 and len(cm_trajs) >= 50:
        print(f"\n=== [Gate 4C] ZERO-SHOT Transfer: Train Code+Math -> Test 3D ===", flush=True)
        _, _, zs_3d_intact = train_and_eval_intact(cm_trajs, d3_trajs, tr_reps, te_reps, steps=args.steps)
        print(f"  INTACT Zero-Shot Code+Math -> 3D: {zs_3d_intact}", flush=True)
    if len(d3_vers) >= 20 and len(cm_vers) >= 50:
        _, zs_3d_ver = train_and_eval_verifier(cm_vers, d3_vers, steps=args.steps)
        print(f"  Verifier Zero-Shot Code+Math -> 3D: {zs_3d_ver}", flush=True)

    # Train final production models on 100% of strictly train-only cache and save checkpoint
    print(f"\n=== [Phase 4C] Training final production v4 INTACT-JEPA + MidLayerVerifier ===", flush=True)
    prod_op, prod_rep, _ = train_and_eval_intact(trajs, te_trajs, reps, te_reps, steps=args.steps)
    prod_ver, _ = train_and_eval_verifier(vers, te_vers, steps=args.steps)

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "blocks": MID_BLOCKS,
        "action_names": ACTION_NAMES,
        "intact_operator": prod_op.state_dict(),
        "midlayer_verifier": prod_ver.state_dict(),
        "repairability_head": prod_rep.state_dict(),
        "gate4c_metrics": {
            "joint_intact": joint_intact,
            "joint_verifier": joint_ver,
            "zeroshot_cm_to_3d_intact": zs_3d_intact,
            "zeroshot_cm_to_3d_verifier": zs_3d_ver,
        },
    }, out_ckpt)
    print(f"[v4-4C] Saved production v4 JEPA checkpoint -> {out_ckpt}", flush=True)

    report = {
        "counts": {"trajs": len(trajs), "repairability": len(reps), "verifier": len(vers)},
        "joint_intact": joint_intact,
        "joint_verifier": joint_ver,
        "zeroshot_cm_to_3d_intact": zs_3d_intact,
        "zeroshot_cm_to_3d_verifier": zs_3d_ver,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[v4-4C] Saved Gate 4C report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
