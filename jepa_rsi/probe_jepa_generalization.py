#!/usr/bin/env python3
"""Scientific Probe: Cross-Domain JEPA Generalization, Depth Curve, Early-Prefix & Subspace Alignment.

Directly tests whether Qwen4's detached Latent JEPA (`ContrastiveBlockTangentPredictor` +
`LatentTrajectoryVerifier`) learns domain-invariant problem-solving structure vs. domain-specific
heuristics ("benchmaxing"):

  1. 2x2 Cross-Domain Zero-Shot Transfer Matrix:
       - Train JEPA + Verifier on Code-only -> test in-domain (Code) & ZERO-SHOT (Math)
       - Train JEPA + Verifier on Math-only -> test in-domain (Math) & ZERO-SHOT (Code)
       - Train on Joint (Code + Math) -> test on Code, Math, and All
  2. Layer-Depth Separability Curve (b = 0..9 -> Qwen4 layers 3, 7, ..., 39):
       - Per-block linear-probe AUROC in-domain & zero-shot cross-domain
  3. Early-Prefix Trajectory Divergence (25%, 50%, 75%, 100% of `<think>`):
       - Measures when during reasoning passing vs. failing trajectories separate
  4. Cross-Domain Subspace Alignment:
       - Cosine similarity between Code-only and Math-only correctness directions w_code(b), w_math(b)
       - Mean-shift alignment cos(mu_pass^code - mu_fail^code, mu_pass^math - mu_fail^math)

All train/test splits are strictly grouped by `task_id` (zero task leakage).
Extracted latents are cached to `--cache-path` so re-analysis runs in <5s without reloading Qwen4.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.qwen4_block_jepa import (
    BLOCK_EXIT_LAYERS,
    ContrastiveBlockTangentPredictor,
    LatentTrajectoryVerifier,
    Qwen4BlockJepaController,
    tangent_hybrid_loss,
)
from jepa_rsi.qwen4_loader import load_qwen4_gptq_int4
from jepa_rsi.stage0_warmstart import _compute_auroc, format_trace_tokens


CODE_SOURCES = {"mbpp_plus", "humaneval_plus", "livecodebench_v6"}
MATH_SOURCES = {"aime24", "aime25", "math_l45"}
PREFIX_FRACS = (0.25, 0.50, 0.75, 1.00)


def _domain_of(rec: Dict[str, Any]) -> str:
    src = rec.get("source", "")
    if src in CODE_SOURCES:
        return "code"
    if src in MATH_SOURCES:
        return "math"
    dom = rec.get("domain", "")
    if "math" in dom:
        return "math"
    return "code"


def _select_balanced_traces(
    traces: List[Dict[str, Any]],
    max_per_domain: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Select up to `max_per_domain` traces per domain (code / math), preserving task groups & pass/fail balance."""
    rng = random.Random(seed)
    by_dom: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"code": collections.defaultdict(list), "math": collections.defaultdict(list)}
    for r in traces:
        dom = _domain_of(r)
        by_dom[dom][r["task_id"]].append(r)

    selected: List[Dict[str, Any]] = []
    for dom in ("code", "math"):
        # Prioritize mixed pass/fail tasks first, then balanced pass-only and fail-only tasks
        mixed, pos_only, neg_only = [], [], []
        for tid, items in by_dom[dom].items():
            ys = [float(x.get("reward", 1.0 if x.get("passed") else 0.0)) > 0.5 for x in items]
            if any(ys) and not all(ys):
                mixed.append(tid)
            elif all(ys):
                pos_only.append(tid)
            else:
                neg_only.append(tid)
        rng.shuffle(mixed)
        rng.shuffle(pos_only)
        rng.shuffle(neg_only)

        # Interleave pos_only and neg_only after mixed so class balance stays healthy
        ordered_tids = list(mixed)
        for i in range(max(len(pos_only), len(neg_only))):
            if i < len(neg_only):
                ordered_tids.append(neg_only[i])
            if i < len(pos_only):
                ordered_tids.append(pos_only[i])

        dom_rows: List[Dict[str, Any]] = []
        for tid in ordered_tids:
            items = by_dom[dom][tid]
            if len(dom_rows) + len(items) > max_per_domain and len(dom_rows) > 0:
                continue
            dom_rows.extend(items)
            if len(dom_rows) >= max_per_domain:
                break
        selected.extend(dom_rows)
    return selected


@torch.no_grad()
def extract_or_load_features(
    model_dir: str,
    cycle_dir: str,
    traces_path: str,
    cache_path: str,
    max_per_domain: int = 400,
    max_seq_len: int = 1536,
    seed: int = 42,
    force_extract: bool = False,
) -> Dict[str, Any]:
    """Extract compact CPU FP16 block-level & prefix-level latent features in one frozen pass."""
    if (not force_extract) and cache_path and os.path.isfile(cache_path):
        print(f"[probe] Loading cached latent features from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    all_traces = [json.loads(l) for l in open(traces_path, "r", encoding="utf-8") if l.strip()]
    traces = _select_balanced_traces(all_traces, max_per_domain=max_per_domain, seed=seed)
    c_dom = collections.Counter((_domain_of(r), int(float(r.get("reward", 1.0 if r.get("passed") else 0.0)) > 0.5)) for r in traces)
    print(f"[probe] Extracting features for {len(traces)} traces | (domain, pass)={dict(c_dom)}", flush=True)

    model, tokenizer = load_qwen4_gptq_int4(model_dir=model_dir, device="cuda:0", verbose=True)
    if cycle_dir:
        lora_dir = os.path.join(cycle_dir, "lora")
        if os.path.isdir(lora_dir):
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, lora_dir)
            print(f"[probe] Attached LoRA from {lora_dir}", flush=True)
    model.eval()
    hidden_size = model.config.hidden_size

    controller = Qwen4BlockJepaController(
        model=model,
        predictor=None,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=False,
    ).attach()

    n = len(traces)
    n_blocks = len(BLOCK_EXIT_LAYERS)
    e_locus_all = torch.empty((n, hidden_size), dtype=torch.float16)
    z_prefixes_all = torch.empty((n, len(PREFIX_FRACS), n_blocks, hidden_size), dtype=torch.float16)
    z_comp_all = torch.empty((n, n_blocks, hidden_size), dtype=torch.float16)
    meta_rows: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for i, rec in enumerate(traces):
        input_ids, comp_mask, think_mask = format_trace_tokens(tokenizer, rec, max_seq_len=max_seq_len)
        prompt_mask = ~comp_mask
        input_ids = input_ids.to("cuda:0")

        with controller.record():
            _ = model(input_ids=input_ids, use_cache=False)
            z_blocks = controller.get_block_latents(detach=True)  # list of 10 tensors (1, S, H)
        controller.clear()

        # Stack to (10, S, H) on GPU
        Z = torch.stack([zb[0].float() for zb in z_blocks], dim=0)
        pm = prompt_mask[0].to("cuda:0")
        cm = comp_mask[0].to("cuda:0")
        tm = think_mask[0].to("cuda:0")

        # Prompt locus from block 0
        e_locus = Z[0, pm].mean(dim=0) if pm.any() else Z[0, 0]
        e_locus_all[i] = e_locus.to(torch.float16).cpu()

        # Completion mean per block
        z_comp = Z[:, cm].mean(dim=1) if cm.any() else Z[:, -1]
        z_comp_all[i] = z_comp.to(torch.float16).cpu()

        # Prefix-fraction pooled states over `<think>` tokens
        t_indices = torch.where(tm)[0]
        if t_indices.numel() == 0:
            t_indices = torch.where(cm)[0]
        t_len = int(t_indices.numel())
        for fi, frac in enumerate(PREFIX_FRACS):
            k_end = max(1, int(math.ceil(t_len * frac)))
            sub_idx = t_indices[:k_end]
            z_prefixes_all[i, fi] = Z[:, sub_idx].mean(dim=1).to(torch.float16).cpu()

        y = 1.0 if float(rec.get("reward", 1.0 if rec.get("passed") else 0.0)) > 0.5 else 0.0
        meta_rows.append(
            {
                "task_id": rec["task_id"],
                "source": rec.get("source", "unknown"),
                "domain": _domain_of(rec),
                "y": y,
                "think_tokens": t_len,
                "comp_tokens": int(cm.sum().item()),
            }
        )
        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"[probe] Extracted {i+1}/{n} traces ({time.perf_counter()-t0:.1f}s)", flush=True)

    controller.detach()
    payload = {
        "hidden_size": hidden_size,
        "block_exit_layers": list(BLOCK_EXIT_LAYERS),
        "prefix_fracs": list(PREFIX_FRACS),
        "cycle_dir": cycle_dir or "base",
        "e_locus": e_locus_all,
        "z_prefixes": z_prefixes_all,
        "z_comp": z_comp_all,
        "meta": meta_rows,
    }
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(payload, cache_path)
        print(f"[probe] Saved cached features -> {cache_path}", flush=True)
    return payload


def split_indices_by_task(
    meta: List[Dict[str, Any]],
    test_frac: float = 0.25,
    seed: int = 42,
) -> Dict[str, Dict[str, List[int]]]:
    """Deterministic task-grouped train/test split for `code` and `math` (zero task leakage)."""
    rng = random.Random(seed)
    out: Dict[str, Dict[str, List[int]]] = {}
    for dom in ("code", "math"):
        by_tid: Dict[str, List[int]] = collections.defaultdict(list)
        for i, m in enumerate(meta):
            if m["domain"] == dom:
                by_tid[m["task_id"]].append(i)
        tids = sorted(by_tid.keys())
        rng.shuffle(tids)
        n_test = max(4, int(round(len(tids) * test_frac)))
        test_tids = set(tids[:n_test])
        train_idx = [i for t in tids if t not in test_tids for i in by_tid[t]]
        test_idx = [i for t in tids if t in test_tids for i in by_tid[t]]
        out[dom] = {"train": train_idx, "test": test_idx}
    return out


def train_and_eval_jepa_regime(
    e_locus: torch.Tensor,
    z_full: torch.Tensor,
    z_prefixes: torch.Tensor,
    y_all: torch.Tensor,
    train_idx: List[int],
    eval_splits: Dict[str, List[int]],
    hidden_size: int,
    steps: int = 400,
    batch_size: int = 32,
    lr: float = 5e-4,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[Dict[str, Any], ContrastiveBlockTangentPredictor, LatentTrajectoryVerifier]:
    """Train fresh ContrastiveBlockTangentPredictor + LatentTrajectoryVerifier on `train_idx` and eval on splits."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = torch.device(device)

    e_dev = e_locus.to(dev, dtype=torch.float32)
    z_dev = z_full.to(dev, dtype=torch.float32)  # (N, 10, H)
    zp_dev = z_prefixes.to(dev, dtype=torch.float32)  # (N, 4, 10, H)
    y_dev = y_all.to(dev, dtype=torch.float32)

    pos_idx = [i for i in train_idx if y_all[i].item() > 0.5]
    neg_idx = [i for i in train_idx if y_all[i].item() <= 0.5]
    assert pos_idx and neg_idx, "Training regime needs both passing and failing traces!"

    tangent = ContrastiveBlockTangentPredictor(
        hidden_size=hidden_size, bottleneck_dim=256, fiber_rank=16, num_blocks=z_full.shape[1]
    ).to(dev, dtype=torch.float32)
    verifier = LatentTrajectoryVerifier(hidden_size=hidden_size).to(dev, dtype=torch.float32)
    opt = torch.optim.AdamW(list(tangent.parameters()) + list(verifier.parameters()), lr=lr, weight_decay=2e-2)

    half_b = max(4, batch_size // 2)
    n_trans = z_full.shape[1] - 1

    for _ in range(steps):
        p_b = [rng.choice(pos_idx) for _ in range(half_b)]
        n_b = [rng.choice(neg_idx) for _ in range(half_b)]
        opt.zero_grad(set_to_none=True)

        tan_loss = torch.zeros((), device=dev)
        for idxs, pol in ((p_b, 1.0), (n_b, -1.0)):
            idx_t = torch.tensor(idxs, device=dev)
            eb = e_dev[idx_t]  # (B, H)
            zb = z_dev[idx_t]  # (B, 10, H)
            for b in range(n_trans):
                dz_true = zb[:, b + 1, :] - zb[:, b, :]
                m_hat = tangent(zb[:, b : b + 1, :], eb, b, polarity=pol, detach_state=True)[:, 0, :]
                th = tangent_hybrid_loss(m_hat, dz_true)
                tan_loss = tan_loss + th["total"] / (2.0 * n_trans)

        all_b = torch.tensor(p_b + n_b, device=dev)
        v_logit = verifier(z_dev[all_b, -1, :])
        v_bce = F.binary_cross_entropy_with_logits(v_logit, y_dev[all_b])
        (tan_loss + v_bce).backward()
        torch.nn.utils.clip_grad_norm_(list(tangent.parameters()) + list(verifier.parameters()), 1.0)
        opt.step()

    tangent.eval()
    verifier.eval()

    results: Dict[str, Any] = {}
    with torch.no_grad():
        for split_name, idxs in eval_splits.items():
            idx_t = torch.tensor(idxs, device=dev)
            ys = y_all[idxs].tolist()

            # Full-think (100%) verifier & tangent margin AUROC
            eb = e_dev[idx_t]
            zb = z_dev[idx_t]
            v_probs = torch.sigmoid(verifier(zb[:, -1, :])).cpu().tolist()

            # Vectorized contrastive tangent margin across all 9 transitions
            margins = torch.zeros(len(idxs), device=dev)
            for b in range(n_trans):
                dz_true = zb[:, b + 1, :] - zb[:, b, :]
                m_pos = tangent(zb[:, b : b + 1, :], eb, b, polarity=1.0, detach_state=True)[:, 0, :]
                m_neg = tangent(zb[:, b : b + 1, :], eb, b, polarity=-1.0, detach_state=True)[:, 0, :]
                cos_pos = F.cosine_similarity(m_pos, dz_true, dim=-1)
                cos_neg = F.cosine_similarity(m_neg, dz_true, dim=-1)
                margins = margins + (cos_pos - cos_neg) / n_trans
            m_list = margins.cpu().tolist()

            # Prefix-fraction AUROC curve (25%, 50%, 75%, 100%)
            prefix_ver_auroc = {}
            prefix_tan_auroc = {}
            for fi, frac in enumerate(PREFIX_FRACS):
                zpf = zp_dev[idx_t, fi]  # (B, 10, H)
                vp_f = torch.sigmoid(verifier(zpf[:, -1, :])).cpu().tolist()
                m_f = torch.zeros(len(idxs), device=dev)
                for b in range(n_trans):
                    dz_f = zpf[:, b + 1, :] - zpf[:, b, :]
                    mp_f = tangent(zpf[:, b : b + 1, :], eb, b, polarity=1.0, detach_state=True)[:, 0, :]
                    mn_f = tangent(zpf[:, b : b + 1, :], eb, b, polarity=-1.0, detach_state=True)[:, 0, :]
                    m_f = m_f + (F.cosine_similarity(mp_f, dz_f, dim=-1) - F.cosine_similarity(mn_f, dz_f, dim=-1)) / n_trans
                key = f"{int(frac*100)}%"
                prefix_ver_auroc[key] = round(_compute_auroc(ys, vp_f), 4)
                prefix_tan_auroc[key] = round(_compute_auroc(ys, m_f.cpu().tolist()), 4)

            results[split_name] = {
                "n": len(idxs),
                "n_pos": int(sum(ys)),
                "verifier_auroc": round(_compute_auroc(ys, v_probs), 4),
                "tangent_margin_auroc": round(_compute_auroc(ys, m_list), 4),
                "prefix_verifier_auroc": prefix_ver_auroc,
                "prefix_tangent_auroc": prefix_tan_auroc,
            }

    return results, tangent, verifier


def fit_linear_probe(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    l2_reg: float = 1.0,
    steps: int = 200,
    lr: float = 0.05,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, float]:
    """L2-regularized balanced logistic linear probe returning `(w_cpu, b_float)`."""
    dev = torch.device(device)
    X = F.layer_norm(X_train.to(dev, dtype=torch.float32), (X_train.shape[-1],))
    y = y_train.to(dev, dtype=torch.float32)

    n_pos = y.sum().clamp_min(1.0)
    n_neg = (1.0 - y).sum().clamp_min(1.0)
    pos_weight = n_neg / n_pos

    w = torch.zeros(X.shape[-1], device=dev, requires_grad=True)
    b = torch.zeros((), device=dev, requires_grad=True)
    opt = torch.optim.AdamW([w, b], lr=lr, weight_decay=0.0)
    for _ in range(steps):
        opt.zero_grad()
        logits = X @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + 0.5 * l2_reg * (w @ w) / X.shape[0]
        loss.backward()
        opt.step()
    return w.detach().cpu(), float(b.detach().cpu().item())


def eval_linear_probe(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: float) -> float:
    Xn = F.layer_norm(X.float(), (X.shape[-1],))
    scores = (Xn @ w.float() + b).tolist()
    return round(_compute_auroc(y.tolist(), scores), 4)


def run_depth_and_subspace_analysis(
    z_full: torch.Tensor,
    y_all: torch.Tensor,
    splits: Dict[str, Dict[str, List[int]]],
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Per-block linear probes (in-domain & zero-shot cross-domain) + subspace cosine alignment."""
    n_blocks = z_full.shape[1]
    depth_rows = []
    for b in range(n_blocks):
        Zb = z_full[:, b, :].float()
        c_tr, c_te = splits["code"]["train"], splits["code"]["test"]
        m_tr, m_te = splits["math"]["train"], splits["math"]["test"]

        w_c, b_c = fit_linear_probe(Zb[c_tr], y_all[c_tr], device=device)
        w_m, b_m = fit_linear_probe(Zb[m_tr], y_all[m_tr], device=device)

        # Mean-shift direction: mu_pass - mu_fail in normalized space
        Zn = F.layer_norm(Zb, (Zb.shape[-1],))
        c_pos = [i for i in c_tr if y_all[i] > 0.5]
        c_neg = [i for i in c_tr if y_all[i] <= 0.5]
        m_pos = [i for i in m_tr if y_all[i] > 0.5]
        m_neg = [i for i in m_tr if y_all[i] <= 0.5]
        diff_c = Zn[c_pos].mean(dim=0) - Zn[c_neg].mean(dim=0)
        diff_m = Zn[m_pos].mean(dim=0) - Zn[m_neg].mean(dim=0)

        probe_cos = float(F.cosine_similarity(w_c.unsqueeze(0), w_m.unsqueeze(0)).item())
        shift_cos = float(F.cosine_similarity(diff_c.unsqueeze(0), diff_m.unsqueeze(0)).item())

        depth_rows.append(
            {
                "block": b,
                "layer": BLOCK_EXIT_LAYERS[b],
                "code_to_code": eval_linear_probe(Zb[c_te], y_all[c_te], w_c, b_c),
                "code_to_math_zeroshot": eval_linear_probe(Zb[m_te], y_all[m_te], w_c, b_c),
                "math_to_math": eval_linear_probe(Zb[m_te], y_all[m_te], w_m, b_m),
                "math_to_code_zeroshot": eval_linear_probe(Zb[c_te], y_all[c_te], w_m, b_m),
                "probe_weight_cosine": round(probe_cos, 4),
                "mean_shift_cosine": round(shift_cos, 4),
            }
        )
    return {"by_block": depth_rows}


def main() -> None:
    p = argparse.ArgumentParser(description="Cross-domain JEPA generalization & subspace alignment probe.")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--cycle-dir", default="checkpoints/v3_sft", help="LoRA checkpoint dir (empty = base Qwen4)")
    p.add_argument("--traces", default="data/tier1_traces_combined.jsonl")
    p.add_argument("--cache-path", default="results/jepa_probe_features_cache.pt")
    p.add_argument("--out-json", default="results/jepa_generalization_probe.json")
    p.add_argument("--max-per-domain", type=int, default=400)
    p.add_argument("--max-seq-len", type=int, default=1536)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force-extract", action="store_true")
    args = p.parse_args()

    feat = extract_or_load_features(
        model_dir=args.model_dir,
        cycle_dir=args.cycle_dir,
        traces_path=args.traces,
        cache_path=args.cache_path,
        max_per_domain=args.max_per_domain,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        force_extract=args.force_extract,
    )

    e_locus = feat["e_locus"]
    z_prefixes = feat["z_prefixes"]  # (N, 4, 10, H)
    z_full = z_prefixes[:, -1]       # (N, 10, H) — 100% of <think>
    meta = feat["meta"]
    y_all = torch.tensor([m["y"] for m in meta], dtype=torch.float32)
    hidden_size = int(feat["hidden_size"])

    splits = split_indices_by_task(meta, test_frac=0.25, seed=args.seed)
    eval_splits = {
        "code_test": splits["code"]["test"],
        "math_test": splits["math"]["test"],
        "all_test": splits["code"]["test"] + splits["math"]["test"],
    }
    print(
        f"[probe] Task-grouped splits: code(train={len(splits['code']['train'])}, test={len(splits['code']['test'])}), "
        f"math(train={len(splits['math']['train'])}, test={len(splits['math']['test'])})",
        flush=True,
    )

    # Experiment 1 & 3: 2x2 Cross-Domain Transfer + Prefix Curves
    regimes = {
        "train_code_only": splits["code"]["train"],
        "train_math_only": splits["math"]["train"],
        "train_joint": splits["code"]["train"] + splits["math"]["train"],
    }
    transfer_matrix = {}
    trained_tangents = {}
    for reg_name, tr_idx in regimes.items():
        res, tan_mod, _ = train_and_eval_jepa_regime(
            e_locus=e_locus,
            z_full=z_full,
            z_prefixes=z_prefixes,
            y_all=y_all,
            train_idx=tr_idx,
            eval_splits=eval_splits,
            hidden_size=hidden_size,
            steps=args.steps,
            seed=args.seed,
        )
        transfer_matrix[reg_name] = res
        trained_tangents[reg_name] = tan_mod

    # Compare learned polarity fiber vectors between Code-only and Math-only ContrastiveBlockTangentPredictors
    with torch.no_grad():
        vc = trained_tangents["train_code_only"].fiber_dir.weight.detach().float().cpu()
        vm = trained_tangents["train_math_only"].fiber_dir.weight.detach().float().cpu()
        fiber_cos = float(F.cosine_similarity(vc.flatten().unsqueeze(0), vm.flatten().unsqueeze(0)).item())

    # Experiment 2 & 4: Depth curve + subspace alignment
    depth_subspace = run_depth_and_subspace_analysis(z_full=z_full, y_all=y_all, splits=splits)

    summary = {
        "cycle_dir": feat["cycle_dir"],
        "num_traces": len(meta),
        "split_sizes": {k: {sk: len(sv) for sk, sv in v.items()} for k, v in splits.items()},
        "transfer_matrix": transfer_matrix,
        "tangent_fiber_cosine_code_vs_math": round(fiber_cos, 4),
        "depth_and_subspace": depth_subspace,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== 2x2 CROSS-DOMAIN JEPA TRANSFER MATRIX (AUROC) ===")
    for reg, evs in transfer_matrix.items():
        c = evs["code_test"]
        m = evs["math_test"]
        print(
            f"  {reg:16s} | Code: ver={c['verifier_auroc']:.3f} tan={c['tangent_margin_auroc']:.3f} "
            f"| Math: ver={m['verifier_auroc']:.3f} tan={m['tangent_margin_auroc']:.3f}"
        )
    print("\n=== LAYER-DEPTH SEPARABILITY & CROSS-DOMAIN ALIGNMENT ===")
    for row in depth_subspace["by_block"]:
        print(
            f"  blk {row['block']} (L{row['layer']:2d}) | C->C={row['code_to_code']:.3f} C->M(0-shot)={row['code_to_math_zeroshot']:.3f} "
            f"| M->M={row['math_to_math']:.3f} M->C(0-shot)={row['math_to_code_zeroshot']:.3f} "
            f"| cos(w)={row['probe_weight_cosine']:+.3f} cos(shift)={row['mean_shift_cosine']:+.3f}"
        )
    print(f"\n[probe] Saved full results -> {args.out_json}")


if __name__ == "__main__":
    main()
