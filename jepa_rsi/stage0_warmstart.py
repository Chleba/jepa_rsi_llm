#!/usr/bin/env python3
"""Stage 0: Warm-start BlockLatentDeltaPredictor + LatentTrajectoryVerifier on verified traces.

Trains ONLY the lightweight latent modules (~45 MB BF16) while keeping all 40 backbone layers,
all 30 GDN layers, all 256 routed MoE experts, and the CPU FP8 PLE table completely frozen.

Key properties:
  - Runs the frozen Qwen4 backbone under `torch.no_grad()` to capture the 10 Sparse Attention
    block exits (`layers 3, 7, ..., 39`), then updates `BlockLatentDeltaPredictor` (on passing
    traces, `reward == 1.0`) and `LatentTrajectoryVerifier` (on passing + failing traces, BCE).
  - Pre-aligns the 4-slot `fusion` projection while keeping `predictor.gate == 0` throughout
    Stage 0, preserving exact base Qwen4-35B-A3B behavior entering Stage 1 RSI.
  - Verifier pools hidden states over the `<think>` prefix (when present), matching Stage 1's
    latent prefix pruning distribution.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jepa_rsi.qwen4_block_jepa import (
    BLOCK_EXIT_LAYERS,
    BlockLatentDeltaPredictor,
    LatentTrajectoryVerifier,
    Qwen4BlockJepaController,
    block_jepa_loss_detailed,
)
from jepa_rsi.qwen4_loader import format_qwen4_chat_prompt, load_qwen4_gptq_int4


def _compute_auroc(labels: List[float], scores: List[float]) -> float:
    """Pure-Python AUROC (no sklearn dependency)."""
    pos = [s for y, s in zip(labels, scores) if y > 0.5]
    neg = [s for y, s in zip(labels, scores) if y <= 0.5]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def format_trace_tokens(
    tokenizer,
    rec: Dict[str, Any],
    max_seq_len: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize `(system, user, completion)` and return `(input_ids, comp_mask, think_mask)`.

    `comp_mask`: 1 on assistant completion tokens (used for Block JEPA loss).
    `think_mask`: 1 on `<think>` prefix tokens (or completion tokens if no `<think>` tag),
                  used for `LatentTrajectoryVerifier` pooling so Stage 0 matches Stage 1 prefix pruning.
    """
    prompt_text = format_qwen4_chat_prompt(
        system_prompt=rec.get("system_prompt", "You are a helpful coding assistant."),
        user_prompt=rec["prompt"],
        reasoning_effort=rec.get("reasoning_effort", "low"),
    )

    completion = rec["completion"]
    think_text = rec.get("think_text") or ""

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    comp_ids = tokenizer.encode(completion, add_special_tokens=False)
    think_ids_len = len(tokenizer.encode(think_text, add_special_tokens=False)) if think_text else len(comp_ids)

    # Truncate preserving prompt + as much completion as fits within max_seq_len
    max_prompt = max(64, max_seq_len // 2)
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    avail_comp = max_seq_len - len(prompt_ids)
    comp_ids = comp_ids[:avail_comp]
    if not comp_ids:
        comp_ids = [tokenizer.eos_token_id]

    full_ids = prompt_ids + comp_ids
    seq_len = len(full_ids)
    p_len = len(prompt_ids)

    input_ids = torch.tensor([full_ids], dtype=torch.long)
    comp_mask = torch.zeros((1, seq_len), dtype=torch.bool)
    comp_mask[0, p_len:] = True

    think_end = min(seq_len, p_len + max(1, think_ids_len))
    think_mask = torch.zeros((1, seq_len), dtype=torch.bool)
    think_mask[0, p_len:think_end] = True
    return input_ids, comp_mask, think_mask


def load_traces(traces_path: str, tasks_fallback: str | None = None) -> List[Dict[str, Any]]:
    """Load verified traces JSONL, or synthesize canonical pass/fail warmstart traces if fallback requested."""
    if os.path.exists(traces_path):
        rows = []
        with open(traces_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if rows:
            return rows

    if tasks_fallback and os.path.exists(tasks_fallback):
        print(
            f"[stage0] {traces_path} not found; building bootstrap pass/fail traces from {tasks_fallback}",
            flush=True,
        )
        rows = []
        with open(tasks_fallback, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                t = json.loads(line)
                sol = t.get("canonical_solution")
                if not sol:
                    continue
                ep = t.get("entry_point", "solution")
                good_think = f"<think>\nLet me analyze `{ep}` and handle edge cases carefully.\n</think>\n"
                good_comp = f"{good_think}```python\n{sol.strip()}\n```"
                rows.append(
                    {
                        "task_id": t["task_id"],
                        "system_prompt": t["system_prompt"],
                        "prompt": t["prompt"],
                        "completion": good_comp,
                        "think_text": good_think,
                        "passed": True,
                        "reward": 1.0,
                    }
                )
                bad_think = f"<think>\nI will return a placeholder value for `{ep}`.\n</think>\n"
                bad_comp = f"{bad_think}```python\ndef {ep}(*args, **kwargs):\n    return None\n```"
                rows.append(
                    {
                        "task_id": t["task_id"],
                        "system_prompt": t["system_prompt"],
                        "prompt": t["prompt"],
                        "completion": bad_comp,
                        "think_text": bad_think,
                        "passed": False,
                        "reward": 0.0,
                    }
                )
        return rows

    raise FileNotFoundError(f"No traces found at {traces_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0 warm-start for Qwen4 Block JEPA + Latent Verifier.")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--traces", default="data/warmstart_traces.jsonl")
    p.add_argument("--tasks-fallback", default="data/tasks_train.jsonl")
    p.add_argument("--out-dir", default="checkpoints/stage0")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--bottleneck-dim", type=int, default=512)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    traces = load_traces(args.traces, args.tasks_fallback)
    pos_traces = [r for r in traces if float(r.get("reward", 0.0)) > 0.5]
    neg_traces = [r for r in traces if float(r.get("reward", 0.0)) <= 0.5]
    print(
        f"[stage0] Loaded {len(traces)} traces (pass={len(pos_traces)}, fail={len(neg_traces)})",
        flush=True,
    )
    if not pos_traces:
        raise RuntimeError("Stage 0 requires at least 1 passing trace for Block JEPA loss.")

    model, tokenizer = load_qwen4_gptq_int4(model_dir=args.model_dir, device="cuda:0", verbose=True)
    model.eval()
    hidden_size = model.config.hidden_size

    predictor = BlockLatentDeltaPredictor(
        hidden_size=hidden_size,
        bottleneck_dim=args.bottleneck_dim,
        num_blocks=len(BLOCK_EXIT_LAYERS),
    ).to(device="cuda:0", dtype=torch.bfloat16)
    verifier = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device="cuda:0", dtype=torch.bfloat16)

    # Keep gate frozen at exact 0 during Stage 0 so entering Stage 1 preserves bitwise base parity
    predictor.gate.requires_grad_(False)

    # Hook controller in capture-only mode (inject=False) while backbone runs under no_grad
    controller = Qwen4BlockJepaController(
        model=model,
        predictor=predictor,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=False,
    ).attach()

    train_params = [p for p in predictor.parameters() if p.requires_grad] + list(verifier.parameters())
    optimizer = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.steps, 1), eta_min=args.lr * 0.1)

    metrics_path = os.path.join(args.out_dir, "stage0_metrics.jsonl")
    log_f = open(metrics_path, "a", encoding="utf-8")

    # Rolling window stats
    win_jepa, win_cka, win_sigreg, win_bce = [], [], [], []
    win_labels, win_scores = [], []
    t_start = time.perf_counter()

    for step in range(1, args.steps + 1):
        # Balanced sampling between pass and fail when negatives exist so verifier sees 50/50
        if neg_traces and (step % 2 == 0):
            rec = random.choice(neg_traces)
        else:
            rec = random.choice(pos_traces)

        reward = float(rec.get("reward", 1.0 if rec.get("passed") else 0.0))
        input_ids, comp_mask, think_mask = format_trace_tokens(tokenizer, rec, max_seq_len=args.max_seq_len)
        input_ids = input_ids.to("cuda:0")
        comp_mask = comp_mask.to("cuda:0")
        think_mask = think_mask.to("cuda:0")

        # 1. Frozen backbone capture (no grad -> fast, ~21.5 GiB VRAM)
        with torch.no_grad(), controller.record():
            _ = model(input_ids=input_ids, use_cache=False)
            z_blocks = [controller.captured_z[b].detach() for b in range(len(BLOCK_EXIT_LAYERS))]
        controller.clear()

        # 2. Trainable Block JEPA + Verifier step on captured block latents
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device="cuda:0", dtype=torch.float32)

        # Verifier BCE loss on EVERY trace (passing and failing)
        m_t = think_mask.to(dtype=z_blocks[-1].dtype).unsqueeze(-1)
        pooled_z9 = (z_blocks[-1] * m_t).sum(dim=1) / m_t.sum(dim=1).clamp_min(1.0)
        v_logit = verifier(pooled_z9).float()
        v_target = torch.tensor([reward], device="cuda:0", dtype=torch.float32)
        v_loss = F.binary_cross_entropy_with_logits(v_logit, v_target)
        total_loss = total_loss + v_loss

        win_bce.append(v_loss.item())
        win_labels.append(reward)
        win_scores.append(torch.sigmoid(v_logit).item())

        # Block JEPA loss on PASSING trajectories (reward == 1)
        jepa_stats = None
        if reward > 0.5:
            pred_deltas = []
            target_deltas = []
            fusion_align = torch.zeros((), device="cuda:0", dtype=torch.float32)
            for b in range(len(BLOCK_EXIT_LAYERS) - 1):
                z_curr = z_blocks[b]
                t_delta = z_blocks[b + 1] - z_curr
                _, d_pred = predictor(z_curr, b)
                # Pre-align 4-slot fusion head toward target delta while keeping gate == 0
                slots = torch.cat([z_curr, d_pred.detach(), z_curr * d_pred.detach(), z_curr - d_pred.detach()], dim=-1)
                fused = predictor.norm(predictor.fusion(slots))
                f_flat = fused.reshape(-1, hidden_size)[comp_mask.reshape(-1)].float()
                t_flat = t_delta.reshape(-1, hidden_size)[comp_mask.reshape(-1)].float()
                if f_flat.shape[0] > 0:
                    fusion_align = fusion_align + (1.0 - F.cosine_similarity(f_flat, t_flat, dim=-1).mean()) / (
                        len(BLOCK_EXIT_LAYERS) - 1
                    )
                pred_deltas.append(d_pred)
                target_deltas.append(t_delta)

            z_out_pred = z_blocks[-2] + pred_deltas[-1]
            z_out_target = z_blocks[-1]
            jepa_stats = block_jepa_loss_detailed(
                pred_deltas=pred_deltas,
                target_deltas=target_deltas,
                z_out_pred=z_out_pred,
                z_out_target=z_out_target,
                mask=comp_mask,
            )
            total_loss = total_loss + jepa_stats["total"] + 0.1 * fusion_align
            win_jepa.append(jepa_stats["total"].item())
            win_cka.append(jepa_stats["cka"].item())
            win_sigreg.append(jepa_stats["sigreg"].item())

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.log_every == 0 or step == args.steps:
            dt = time.perf_counter() - t_start
            auroc = _compute_auroc(win_labels, win_scores)
            acc = sum(int((s >= 0.5) == (y > 0.5)) for y, s in zip(win_labels, win_scores)) / max(len(win_labels), 1)
            j_mean = sum(win_jepa) / max(len(win_jepa), 1)
            c_mean = sum(win_cka) / max(len(win_cka), 1)
            s_mean = sum(win_sigreg) / max(len(win_sigreg), 1)
            b_mean = sum(win_bce) / max(len(win_bce), 1)
            vram_gib = torch.cuda.max_memory_allocated() / (1024**3)
            rec_log = {
                "step": step,
                "elapsed_s": round(dt, 1),
                "jepa_loss": round(j_mean, 4),
                "cka_loss": round(c_mean, 4),
                "sigreg_loss": round(s_mean, 4),
                "verifier_bce": round(b_mean, 4),
                "verifier_acc": round(acc, 4),
                "verifier_auroc": None if math.isnan(auroc) else round(auroc, 4),
                "gate_l2": round(float(predictor.gate.detach().float().norm().item()), 6),
                "lr": round(scheduler.get_last_lr()[0], 7),
                "peak_vram_gib": round(vram_gib, 2),
            }
            log_f.write(json.dumps(rec_log) + "\n")
            log_f.flush()
            print(
                f"[stage0] step {step:4d}/{args.steps} | jepa={j_mean:.4f} (cka={c_mean:.4f}, "
                f"sigreg={s_mean:.4f}) | ver_bce={b_mean:.4f} acc={acc:.3f} auroc={auroc:.3f} | "
                f"gate_l2={rec_log['gate_l2']:.4f} | vram={vram_gib:.2f} GiB | {dt:.1f}s",
                flush=True,
            )
            win_jepa.clear()
            win_cka.clear()
            win_sigreg.clear()
            win_bce.clear()
            win_labels.clear()
            win_scores.clear()

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = os.path.join(args.out_dir, f"jepa_verifier_step_{step:05d}.pt")
            torch.save(
                {
                    "step": step,
                    "hidden_size": hidden_size,
                    "bottleneck_dim": args.bottleneck_dim,
                    "block_exit_layers": list(BLOCK_EXIT_LAYERS),
                    "predictor": predictor.state_dict(),
                    "verifier": verifier.state_dict(),
                },
                ckpt_path,
            )
            latest_path = os.path.join(args.out_dir, "jepa_verifier_latest.pt")
            torch.save(
                {
                    "step": step,
                    "hidden_size": hidden_size,
                    "bottleneck_dim": args.bottleneck_dim,
                    "block_exit_layers": list(BLOCK_EXIT_LAYERS),
                    "predictor": predictor.state_dict(),
                    "verifier": verifier.state_dict(),
                },
                latest_path,
            )
            print(f"[stage0] Saved checkpoint -> {ckpt_path}", flush=True)

    log_f.close()
    controller.detach()
    print("[stage0] Warm-start complete.", flush=True)


if __name__ == "__main__":
    main()
