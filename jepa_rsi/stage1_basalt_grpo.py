#!/usr/bin/env python3
"""Basalt-Accelerated On-Policy Dual-Effort GRPO + Contrastive Latent JEPA (Single RTX 5090).

Eliminates the 13.5 tok/s PyTorch `model.generate()` bottleneck (~10x-15x faster rollouts!)
by alternating cleanly between Basalt NVFP4 (260 tok/s, 21 GiB VRAM) and PyTorch GRPO
(chunked FP32 logprobs, ~25.5 GiB VRAM) in isolated subprocesses so 100% of VRAM is freed
between phases!

Per GRPO cycle `c = 1..C`:
  1. [CPU, ~20s] Surgically merge current LoRA (`r=16/32/64` QSA) into a temporary scratch
     `.basalt` pack via `merge_to_basalt.py` (NEVER touches the original base pack!).
  2. [Basalt, ~2-3 min] Start local Basalt server on the freshly merged current policy,
     collect `tasks_per_cycle x k_rollouts` (e.g. `24 x 4 = 96` full on-policy rollouts!),
     verify deterministically via `verify_task()`, save `cycle_XXX_rollouts.jsonl`, and stop Basalt.
  3. [PyTorch subprocess, ~3-4 min] Load Qwen4 + current LoRA, run online detached
     Contrastive Tangent JEPA + Verifier updates (`sg(z_b)`, zero backbone grad) and
     gradient-accumulated clipped GRPO + KL (`kl_coef=0.08`) over all pass-variance groups,
     save `cycle_XXX/{lora, contrastive_jepa_verifier.pt}`, and exit cleanly.

Usage:
    python -u jepa_rsi/stage1_basalt_grpo.py \
      --tasks-train data/tasks_train_v4.jsonl \
      --init-lora checkpoints/v4_1_sft/lora \
      --init-jepa checkpoints/v4_1_sft/contrastive_jepa_verifier.pt \
      --out-dir checkpoints/v4_1_stage1 \
      --cycles 4 --tasks-per-cycle 24 --k-rollouts 4
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_BASE_PACK = "/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt"
DEFAULT_SCRATCH_PACK = "/home/chleba/Documents/basalt/model/Inkling-2-Mini/.grpo_rollout_scratch.basalt"
DEFAULT_BASALT_BIN = "/home/chleba/Documents/basalt/engine/bin/basalt"
DEFAULT_BASALT_SCRIPT = "/home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh"


def _reconstruct_completion(msg: Dict[str, Any]) -> str:
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if reasoning and "</think>" not in content:
        if content:
            return f"<think>\n{reasoning}\n</think>\n{content}"
        return f"<think>\n{reasoning}"
    return content


def _auto_detect_model(api_base: str) -> str:
    req = urllib.request.Request(api_base.rstrip("/") + "/models")
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["data"][0]["id"])


def _basalt_generate_one(
    api_base: str,
    model_name: str,
    task: Dict[str, Any],
    reasoning_effort: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout_s: float = 180.0,
) -> Tuple[str, Optional[str]]:
    url = api_base.rstrip("/") + "/chat/completions"
    messages: List[Dict[str, str]] = []
    if task.get("system_prompt"):
        messages.append({"role": "system", "content": task["system_prompt"]})
    messages.append({"role": "user", "content": task["prompt"]})
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if reasoning_effort and reasoning_effort != "off":
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0].get("message") or {}
        return _reconstruct_completion(msg), None
    except urllib.error.HTTPError as e:
        return "", f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:250]}"
    except Exception as e:
        return "", str(e)


def _task_budget(task: Dict[str, Any], args: argparse.Namespace) -> Tuple[str, int, int]:
    """Return `(reasoning_effort, max_tokens_gen, max_seq_len_train)` for a task."""
    src = str(task.get("source", ""))
    eff = str(task.get("reasoning_effort") or task.get("recommended_effort") or "low")
    if src in ("3d_threejs_verified", "glsl_shader", "cad_3d_code"):
        return "low", args.threejs_tokens, args.high_max_seq_len
    if src in ("3d_graphics_robotics_code",):
        # Use low effort + generous 1792-token budget so 3D Python functions NEVER truncate mid-code!
        return "low", max(args.threejs_tokens, 1792), args.high_max_seq_len
    if eff in ("high", "xhigh") or src in (
        "livecodebench_v6",
        "aime24",
        "aime25",
        "math_l45",
        "deepmath_hard",
        "numina_olympiad",
        "zebralogic_train",
        "3d_spatial_rotation",
    ):
        return "high", args.high_tokens, args.high_max_seq_len
    if src in ("rust_systems", "ifeval_train", "ifeval_rlvr", "longctx_anchor", "finqa_train", "legal_train", "medqa_train", "gsm8k_multi"):
        return "low", max(args.low_tokens, 1024), args.high_max_seq_len
    return "low", args.low_tokens, args.low_max_seq_len


def _run_basalt_cmd(action: str, args: argparse.Namespace, pack_path: str) -> None:
    env = os.environ.copy()
    env["Q4_ENGINE_BIN"] = args.basalt_bin
    env["Q4_PACK_FILE"] = pack_path
    env["Q4_HOST"] = "127.0.0.1"
    env["Q4_PORT"] = str(args.basalt_port)
    env["Q4_VISION"] = "off"
    env["Q4_PARALLEL"] = "1"
    subprocess.run([args.basalt_script, action], env=env, check=(action == "start"))


def _select_balanced_tasks(
    tasks: List[Dict[str, Any]],
    curriculum: Dict[str, Dict[str, Any]],
    tasks_per_cycle: int,
    retire_threshold: float,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    by_src: Dict[str, List[Dict[str, Any]]] = {}
    for t in tasks:
        st = curriculum.get(t["task_id"], {"attempts": 0, "passes": 0, "retired": False})
        if st.get("retired"):
            continue
        att = st["attempts"]
        rate = st["passes"] / att if att > 0 else -1.0
        if att >= 3 and rate > retire_threshold:
            st["retired"] = True
            curriculum[t["task_id"]] = st
            continue
        by_src.setdefault(t["source"], []).append(t)

    for src in by_src:
        rng.shuffle(by_src[src])

    # Priority round-robin ensuring healthy spread across Code, Math, and 3D!
    sources = sorted(by_src.keys())
    selected: List[Dict[str, Any]] = []
    idx_map = {s: 0 for s in sources}
    while len(selected) < tasks_per_cycle:
        progressed = False
        for s in sources:
            if len(selected) >= tasks_per_cycle:
                break
            if idx_map[s] < len(by_src[s]):
                selected.append(by_src[s][idx_map[s]])
                idx_map[s] += 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def collect_cycle_rollouts_with_basalt(
    cycle: int,
    curr_lora: str,
    selected_tasks: List[Dict[str, Any]],
    rollouts_path: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Merge `curr_lora` -> scratch `.basalt`, collect K rollouts/task via Basalt, verify, stop Basalt."""
    from jepa_rsi.matilda_graders import verify_matilda_task

    t0 = time.perf_counter()
    print(f"\n=== [basalt-grpo c{cycle}] Step 1/3: Surgical merge {curr_lora} -> scratch .basalt ===", flush=True)
    subprocess.run(
        [
            sys.executable,
            "jepa_rsi/merge_to_basalt.py",
            "--base-pack", args.base_pack,
            "--base-model", args.model_dir,
            "--lora", curr_lora,
            "--out-pack", args.scratch_pack,
            "--overwrite",
            "--skip-base-parity",
        ],
        check=True,
    )
    merge_s = time.perf_counter() - t0

    api_base = f"http://127.0.0.1:{args.basalt_port}/v1"
    records: List[Dict[str, Any]] = []
    n_pass_total = 0
    n_rollouts_total = 0
    n_var_groups = 0
    n_solved_tasks = 0

    print(f"=== [basalt-grpo c{cycle}] Step 2/3: Starting Basalt & collecting {len(selected_tasks)}x{args.k_rollouts} rollouts ===", flush=True)
    t_gen = time.perf_counter()
    try:
        _run_basalt_cmd("start", args, args.scratch_pack)
        model_name = _auto_detect_model(api_base)
        for ti, task in enumerate(selected_tasks, start=1):
            effort, max_tok, max_seq = _task_budget(task, args)
            completions: List[str] = []
            passes: List[int] = []
            errors: List[str] = []
            for _ in range(args.k_rollouts):
                comp, http_err = _basalt_generate_one(
                    api_base=api_base,
                    model_name=model_name,
                    task=task,
                    reasoning_effort=effort,
                    max_tokens=max_tok,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                if http_err or not comp:
                    completions.append(comp or "")
                    passes.append(0)
                    errors.append(http_err or "empty")
                    continue
                vr = verify_matilda_task(task, comp)
                completions.append(comp)
                passes.append(1 if vr.passed else 0)
                errors.append(vr.error)

            n_pass = sum(passes)
            has_var = 0 < n_pass < args.k_rollouts
            n_pass_total += n_pass
            n_rollouts_total += len(passes)
            if has_var:
                n_var_groups += 1
            if n_pass > 0:
                n_solved_tasks += 1

            records.append({
                "task": task,
                "effort": effort,
                "max_tokens": max_tok,
                "max_seq_len": max_seq,
                "completions": completions,
                "passes": passes,
                "errors": errors,
                "n_pass": n_pass,
                "has_var": has_var,
            })
            print(
                f"  [basalt c{cycle} {ti:2d}/{len(selected_tasks)}] {task['task_id']:30s} ({task['source']:24s}, {effort:4s}) "
                f"| pass={n_pass}/{args.k_rollouts} var={int(has_var)} | {time.perf_counter()-t_gen:.1f}s",
                flush=True,
            )
    finally:
        print(f"=== [basalt-grpo c{cycle}] Stopping Basalt to free all 32 GiB VRAM ===", flush=True)
        _run_basalt_cmd("stop", args, args.scratch_pack)

    rollouts_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rollouts_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    gen_s = time.perf_counter() - t_gen
    return {
        "merge_s": round(merge_s, 1),
        "gen_s": round(gen_s, 1),
        "tasks": len(selected_tasks),
        "var_groups": n_var_groups,
        "mean_pass_rate": round(n_pass_total / max(1, n_rollouts_total), 4),
        "pass_at_k": round(n_solved_tasks / max(1, len(selected_tasks)), 4),
    }


def run_pytorch_update_worker(args: argparse.Namespace) -> None:
    """Isolated PyTorch subprocess: runs online detached JEPA + chunked GRPO over Basalt rollouts."""
    import torch
    import torch.nn.functional as F
    from peft import PeftModel

    from jepa_rsi.qwen4_block_jepa import (
        BLOCK_EXIT_LAYERS,
        ContrastiveBlockTangentPredictor,
        LatentTrajectoryVerifier,
        Qwen4BlockJepaController,
        tangent_hybrid_loss,
    )
    from jepa_rsi.qwen4_loader import format_qwen4_chat_prompt, load_qwen4_gptq_int4
    from jepa_rsi.stage1_rsi_v2 import _token_logprobs, shaped_reward
    from jepa_rsi.verifier import split_thinking

    t0 = time.perf_counter()
    rollouts = [json.loads(l) for l in open(args.worker_rollouts, "r", encoding="utf-8") if l.strip()]
    print(f"=== [pytorch-grpo c{args.worker_cycle}] Step 3/3: Updating LoRA + JEPA over {len(rollouts)} Basalt task groups ===", flush=True)

    model, tokenizer = load_qwen4_gptq_int4(model_dir=args.model_dir, device="cuda:0", verbose=True)
    hidden_size = model.config.hidden_size
    model = PeftModel.from_pretrained(model, args.worker_init_lora, is_trainable=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    tangent_pred = ContrastiveBlockTangentPredictor(
        hidden_size=hidden_size, bottleneck_dim=512, fiber_rank=16, num_blocks=len(BLOCK_EXIT_LAYERS)
    ).to(device="cuda:0", dtype=torch.bfloat16)
    verifier = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device="cuda:0", dtype=torch.bfloat16)
    init_reranker_weights = None
    if args.worker_init_jepa and os.path.exists(args.worker_init_jepa):
        ckpt = torch.load(args.worker_init_jepa, map_location="cuda:0", weights_only=True)
        tangent_pred.load_state_dict(ckpt["tangent_predictor"])
        verifier.load_state_dict(ckpt["verifier"])
        init_reranker_weights = ckpt.get("reranker_weights")

    controller = Qwen4BlockJepaController(
        model=model,
        predictor=None,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=False,
    ).attach()

    lora_params = [p for p in model.parameters() if p.requires_grad]
    jepa_params = list(tangent_pred.parameters()) + list(verifier.parameters())
    opt_lora = torch.optim.AdamW(lora_params, lr=args.lr_lora, weight_decay=0.01)
    opt_jepa = torch.optim.AdamW(jepa_params, lr=args.lr_jepa, weight_decay=0.01)

    accum_count = 0
    lora_steps = 0
    var_groups = 0
    kl_vals, cos_vals, vbce_vals = [], [], []
    opt_lora.zero_grad(set_to_none=True)

    for idx, rec in enumerate(rollouts, start=1):
        task = rec["task"]
        effort = rec["effort"]
        t_max_seq = int(rec["max_seq_len"])
        prompt_text = format_qwen4_chat_prompt(task.get("system_prompt", ""), task["prompt"], reasoning_effort=effort)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        max_p = max(64, t_max_seq // 2)
        if len(prompt_ids) > max_p:
            prompt_ids = prompt_ids[-max_p:]
        p_len = len(prompt_ids)

        completions = rec["completions"]
        max_gen_tok = max(1, int(rec.get("max_tokens", t_max_seq)))
        bin_rewards = [float(p) for p in rec["passes"]]
        rewards = []
        encoded = []
        for comp, b_rew in zip(completions, bin_rewards):
            raw_c_ids = tokenizer.encode(comp, add_special_tokens=False)
            s_rew = shaped_reward(task, comp, bool(b_rew > 0.5), format_bonus=args.format_bonus)
            # Gentle length-efficiency bonus on PASSING rollouts ONLY (fights truncation without penalizing deep math!)
            if b_rew > 0.5 and args.length_bonus > 0.0:
                eff_frac = max(0.0, 1.0 - min(len(raw_c_ids) / float(max_gen_tok), 1.0))
                s_rew += args.length_bonus * eff_frac
            # Penalize runaway <think> truncation that never finishes an answer (fixes 3D-Code/LCB syntax_error!)
            if b_rew < 0.5 and len(raw_c_ids) >= int(0.95 * max_gen_tok) and "</think>" not in comp:
                s_rew -= 0.15
            rewards.append(s_rew)
            c_ids = raw_c_ids[: max(1, t_max_seq - p_len)]
            if not c_ids:
                c_ids = [tokenizer.eos_token_id]
            think_txt, _ = split_thinking(comp)
            t_len = len(tokenizer.encode(think_txt, add_special_tokens=False)) if think_txt else len(c_ids)
            t_len = max(1, min(len(c_ids), t_len))
            full_ids = torch.tensor([prompt_ids + c_ids], dtype=torch.long, device="cuda:0")
            encoded.append((full_ids, len(c_ids), t_len, b_rew, s_rew))

        # 1. Online detached Contrastive Tangent JEPA + Verifier update (ZERO backbone grad!)
        model.eval()
        tangent_pred.train()
        verifier.train()
        opt_jepa.zero_grad(set_to_none=True)
        k_n = len(encoded)
        j_cos, j_bce = 0.0, 0.0
        for full_ids, _, t_len, b_rew, _ in encoded:
            seq_len = full_ids.shape[1]
            comp_mask = torch.zeros((1, seq_len), dtype=torch.bool, device="cuda:0")
            comp_mask[0, p_len:] = True
            prompt_mask = ~comp_mask
            think_mask = torch.zeros((1, seq_len), dtype=torch.bool, device="cuda:0")
            think_mask[0, p_len : p_len + t_len] = True

            with torch.no_grad(), controller.record():
                _ = model(input_ids=full_ids, use_cache=False)
                z_blocks = controller.get_block_latents(detach=True)
            controller.clear()

            pm = prompt_mask.to(dtype=z_blocks[0].dtype).unsqueeze(-1)
            e_locus = (z_blocks[0] * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)
            pol = 1.0 if b_rew > 0.5 else -1.0

            tan_l = torch.zeros((), device="cuda:0", dtype=torch.float32)
            c_idx = comp_mask.reshape(-1)
            n_tr = len(z_blocks) - 1
            for b in range(n_tr):
                dz_true = z_blocks[b + 1] - z_blocks[b]
                m_hat = tangent_pred(z_blocks[b], e_locus, b, polarity=pol, detach_state=True)
                pm_v = m_hat.reshape(-1, hidden_size)[c_idx]
                dz_v = dz_true.reshape(-1, hidden_size)[c_idx]
                if pm_v.shape[0] >= 4:
                    th = tangent_hybrid_loss(pm_v, dz_v)
                    tan_l = tan_l + th["total"] / n_tr
                    j_cos += th["mean_cos"].item() / (n_tr * k_n)

            tm = think_mask.to(dtype=z_blocks[-1].dtype).unsqueeze(-1)
            pooled = (z_blocks[-1] * tm).sum(dim=1) / tm.sum(dim=1).clamp_min(1.0)
            v_logit = verifier(pooled.detach()).float()
            v_bce = F.binary_cross_entropy_with_logits(
                v_logit, torch.tensor([b_rew], device="cuda:0", dtype=torch.float32)
            )
            j_bce += v_bce.item() / k_n
            ((tan_l + v_bce) / k_n).backward()

        torch.nn.utils.clip_grad_norm_(jepa_params, 1.0)
        opt_jepa.step()
        opt_jepa.zero_grad(set_to_none=True)
        cos_vals.append(j_cos)
        vbce_vals.append(j_bce)

        # 2. Clipped GRPO + KL update ONLY on genuine pass/fail variance groups
        n_pass = int(rec["n_pass"])
        r_t = torch.tensor(rewards, dtype=torch.float32)
        r_std = float(r_t.std(unbiased=False).item())
        has_var = (0 < n_pass < k_n) and (r_std > 1e-6)
        if has_var:
            var_groups += 1
            r_mean = float(r_t.mean().item())
            advantages = [(r - r_mean) / (r_std + 1e-6) for r in rewards]

            model.eval()
            ref_logps, old_logps = [], []
            with torch.no_grad():
                with model.disable_adapter():
                    for full_ids, _, _, _, _ in encoded:
                        ref_logps.append(_token_logprobs(model, full_ids, p_len).detach())
                for full_ids, _, _, _, _ in encoded:
                    old_logps.append(_token_logprobs(model, full_ids, p_len).detach())

            model.train()
            denom = float(k_n * args.grpo_accum_tasks)
            task_kl = 0.0
            skipped_kl = 0
            for i, (full_ids, _, _, _, _) in enumerate(encoded):
                curr_logp = _token_logprobs(model, full_ids, p_len)
                log_ratio = (curr_logp - old_logps[i]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                adv = torch.tensor(advantages[i], device="cuda:0", dtype=torch.float32)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                pg_loss = -torch.min(surr1, surr2).mean()
                log_r = (ref_logps[i] - curr_logp).clamp(-10.0, 10.0)
                kl = (torch.exp(log_r) - log_r - 1.0).mean()
                kl_item = float(kl.item())
                # Guard against outlier KL spikes (e.g. off-distribution formatting) destabilizing LoRA
                if args.max_rollout_kl > 0.0 and kl_item > args.max_rollout_kl:
                    skipped_kl += 1
                    continue
                task_kl += kl_item / k_n
                ((pg_loss + args.kl_coef * kl) / denom).backward()

            if skipped_kl < k_n:
                kl_vals.append(task_kl)
                accum_count += 1
                if accum_count >= args.grpo_accum_tasks:
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt_lora.step()
                    opt_lora.zero_grad(set_to_none=True)
                    lora_steps += 1
                    accum_count = 0

    if accum_count > 0:
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt_lora.step()
        opt_lora.zero_grad(set_to_none=True)
        lora_steps += 1

    out_cyc = Path(args.worker_out_cycle)
    out_cyc.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_cyc / "lora"))
    jepa_payload: Dict[str, Any] = {
        "hidden_size": hidden_size,
        "bottleneck_dim": 512,
        "fiber_rank": 16,
        "block_exit_layers": list(BLOCK_EXIT_LAYERS),
        "tangent_predictor": tangent_pred.state_dict(),
        "verifier": verifier.state_dict(),
    }
    if init_reranker_weights is not None:
        jepa_payload["reranker_weights"] = init_reranker_weights
    torch.save(jepa_payload, str(out_cyc / "contrastive_jepa_verifier.pt"))
    controller.detach()

    summary = {
        "update_s": round(time.perf_counter() - t0, 1),
        "active_var_groups": var_groups,
        "lora_steps": lora_steps,
        "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 5),
        "mean_tangent_cos": round(sum(cos_vals) / max(1, len(cos_vals)), 4),
        "mean_vbce": round(sum(vbce_vals) / max(1, len(vbce_vals)), 4),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
    }
    (out_cyc / "update_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== [pytorch-grpo c{args.worker_cycle}] DONE: {summary} ===", flush=True)


def run_orchestrator(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    tasks = [json.loads(l) for l in open(args.tasks_train, "r", encoding="utf-8") if l.strip()]
    print(f"[basalt-grpo] Loaded {len(tasks)} training tasks from {args.tasks_train}", flush=True)

    curr_path = out_dir / "curriculum_state.json"
    curriculum: Dict[str, Dict[str, Any]] = json.loads(curr_path.read_text()) if curr_path.is_file() else {}
    metrics_path = out_dir / "basalt_grpo_metrics.jsonl"

    curr_lora = args.init_lora
    curr_jepa = args.init_jepa

    try:
        for cycle in range(1, args.cycles + 1):
            t_cyc = time.perf_counter()
            cyc_dir = out_dir / f"cycle_{cycle:03d}"
            rollouts_path = out_dir / f"cycle_{cycle:03d}_rollouts.jsonl"

            # Resumable cycle check: skip already-completed cycles cleanly
            if (cyc_dir / "lora" / "adapter_model.safetensors").is_file() and (cyc_dir / "update_summary.json").is_file():
                curr_lora = str(cyc_dir / "lora")
                curr_jepa = str(cyc_dir / "contrastive_jepa_verifier.pt")
                print(f"=== [basalt-grpo] Cycle {cycle}/{args.cycles} ALREADY COMPLETE — resuming from {curr_lora} ===", flush=True)
                continue

            selected = _select_balanced_tasks(tasks, curriculum, args.tasks_per_cycle, args.retire_threshold, rng)
            col_stats = collect_cycle_rollouts_with_basalt(cycle, curr_lora, selected, rollouts_path, args)

            # Update curriculum state from collected Basalt rollouts
            for line in open(rollouts_path, "r", encoding="utf-8"):
                rec = json.loads(line)
                tid = rec["task"]["task_id"]
                st = curriculum.get(tid, {"attempts": 0, "passes": 0, "retired": False})
                st["attempts"] += len(rec["passes"])
                st["passes"] += int(rec["n_pass"])
                curriculum[tid] = st
            curr_path.write_text(json.dumps(curriculum, indent=2), encoding="utf-8")

            # Launch isolated PyTorch GRPO update worker (guarantees 100% VRAM release!)
            worker_cmd = [
                sys.executable, "-u", __file__,
                "--worker-update",
                "--worker-cycle", str(cycle),
                "--worker-rollouts", str(rollouts_path),
                "--worker-init-lora", str(curr_lora),
                "--worker-init-jepa", str(curr_jepa),
                "--worker-out-cycle", str(cyc_dir),
                "--model-dir", args.model_dir,
                "--grpo-accum-tasks", str(args.grpo_accum_tasks),
                "--lr-lora", str(args.lr_lora),
                "--lr-jepa", str(args.lr_jepa),
                "--kl-coef", str(args.kl_coef),
                "--clip-eps", str(args.clip_eps),
                "--format-bonus", str(args.format_bonus),
                "--length-bonus", str(args.length_bonus),
                "--max-rollout-kl", str(args.max_rollout_kl),
            ]
            subprocess.run(worker_cmd, check=True)

            upd_stats = json.loads((cyc_dir / "update_summary.json").read_text())
            curr_lora = str(cyc_dir / "lora")
            curr_jepa = str(cyc_dir / "contrastive_jepa_verifier.pt")

            row = {
                "cycle": cycle,
                "total_elapsed_s": round(time.perf_counter() - t_cyc, 1),
                **col_stats,
                **upd_stats,
                "retired_tasks": sum(1 for v in curriculum.values() if v.get("retired")),
            }
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(row) + "\n")
            print(f"=== [basalt-grpo] Cycle {cycle}/{args.cycles} COMPLETE: {json.dumps(row)} ===\n", flush=True)
    finally:
        # Always remove temporary 34 GB scratch pack so disk stays clean!
        sp = Path(args.scratch_pack)
        if sp.is_file() and sp.resolve() != Path(args.base_pack).resolve():
            try:
                sp.unlink()
                print(f"[basalt-grpo] Cleaned up temporary scratch pack {sp}", flush=True)
            except OSError:
                pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Basalt-Accelerated On-Policy Dual-Effort GRPO.")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--base-pack", default=DEFAULT_BASE_PACK)
    p.add_argument("--scratch-pack", default=DEFAULT_SCRATCH_PACK)
    p.add_argument("--basalt-bin", default=DEFAULT_BASALT_BIN)
    p.add_argument("--basalt-script", default=DEFAULT_BASALT_SCRIPT)
    p.add_argument("--basalt-port", type=int, default=8080)
    p.add_argument("--tasks-train", default="data/tasks_train_v4.jsonl")
    p.add_argument("--init-lora", required=False, default="")
    p.add_argument("--init-jepa", required=False, default="")
    p.add_argument("--out-dir", default="checkpoints/v4_1_stage1")
    p.add_argument("--cycles", type=int, default=4)
    p.add_argument("--tasks-per-cycle", type=int, default=24)
    p.add_argument("--k-rollouts", type=int, default=4)
    p.add_argument("--grpo-accum-tasks", type=int, default=4)
    p.add_argument("--low-tokens", type=int, default=640)
    p.add_argument("--threejs-tokens", type=int, default=1536)
    p.add_argument("--high-tokens", type=int, default=2048)
    p.add_argument("--low-max-seq-len", type=int, default=1024)
    p.add_argument("--high-max-seq-len", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--lr-lora", type=float, default=1e-5)
    p.add_argument("--lr-jepa", type=float, default=1e-4)
    p.add_argument("--kl-coef", type=float, default=0.08)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--format-bonus", type=float, default=0.05)
    p.add_argument("--length-bonus", type=float, default=0.06)
    p.add_argument("--max-rollout-kl", type=float, default=2.0, help="Skip individual rollout backward if KL exceeds this safety ceiling")
    p.add_argument("--retire-threshold", type=float, default=0.80)
    p.add_argument("--seed", type=int, default=414)
    # Internal worker mode flags
    p.add_argument("--worker-update", action="store_true")
    p.add_argument("--worker-cycle", type=int, default=1)
    p.add_argument("--worker-rollouts", default="")
    p.add_argument("--worker-init-lora", default="")
    p.add_argument("--worker-init-jepa", default="")
    p.add_argument("--worker-out-cycle", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker_update:
        run_pytorch_update_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
