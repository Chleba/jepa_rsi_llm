#!/usr/bin/env python3
"""Held-out evaluation harness for Qwen4-35B-A3B JEPA-RSI (v1 & v2) checkpoints.

Measures on `data/tasks_val.jsonl`:
  - `pass@1` and `pass@4` (unbiased Chen et al. estimator)
  - `latent_best_of_4@1`: selecting the top-1 of 4 candidates using ONLY the zero-execution
    latent reranker (block-9 verifier + `open_solved_jepa` 9-block contrastive tangent margin!)
  - `verifier_auroc`, `tangent_margin_auroc`, `mean_sigreg`, and `eff_rank_z9`
  - Supports `--zero-gate` (LoRA-only ablation) and `--no-lora` (gate-only ablation).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jepa_rsi.qwen4_block_jepa import (
    BLOCK_EXIT_LAYERS,
    BlockLatentDeltaPredictor,
    ContrastiveBlockTangentPredictor,
    LatentTrajectoryVerifier,
    Qwen4BlockJepaController,
    effective_rank,
    sigreg_loss,
)
from jepa_rsi.qwen4_loader import decode_qwen4_completion, format_qwen4_chat_prompt, load_qwen4_gptq_int4
from jepa_rsi.stage0_warmstart import _compute_auroc
from jepa_rsi.verifier import batch_verify, split_thinking


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _znorm(vals: List[float]) -> List[float]:
    if len(vals) < 2:
        return [0.0] * len(vals)
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
    return [(v - mu) / (sd + 1e-6) for v in vals]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate base, v1, or v2 Qwen4 JEPA-RSI checkpoint.")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--tasks-val", default="data/tasks_val.jsonl")
    p.add_argument("--cycle-dir", default="", help="Dir containing lora/ and jepa_verifier.pt or contrastive_jepa_verifier.pt")
    p.add_argument("--zero-gate", action="store_true", help="Ablation: zero v1 predictor.gate (LoRA-only)")
    p.add_argument("--no-lora", action="store_true", help="Ablation: skip loading LoRA")
    p.add_argument("--max-tasks", type=int, default=24)
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=640)
    p.add_argument("--high-max-new-tokens", type=int, default=2048, help="Token budget when effort is high/xhigh (in auto mode)")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--reasoning-effort", default="low", choices=["off", "low", "high", "xhigh", "auto"])
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    with open(args.tasks_val, "r", encoding="utf-8") as f:
        val_tasks = [json.loads(line) for line in f if line.strip()][: args.max_tasks]

    model, tokenizer = load_qwen4_gptq_int4(model_dir=args.model_dir, device="cuda:0", verbose=True)
    hidden_size = model.config.hidden_size

    v1_predictor: Optional[BlockLatentDeltaPredictor] = None
    v2_tangent: Optional[ContrastiveBlockTangentPredictor] = None
    reranker_weights: Optional[Dict[str, float]] = None
    verifier = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device="cuda:0", dtype=torch.bfloat16)

    if args.cycle_dir:
        from peft import PeftModel

        lora_dir = os.path.join(args.cycle_dir, "lora")
        if (not args.no_lora) and os.path.isdir(lora_dir):
            model = PeftModel.from_pretrained(model, lora_dir)
            print(f"[eval] Loaded LoRA from {lora_dir}", flush=True)
        elif args.no_lora:
            print("[eval] Ablation --no-lora: skipping LoRA adapters", flush=True)

        v2_path = os.path.join(args.cycle_dir, "contrastive_jepa_verifier.pt")
        v1_path = os.path.join(args.cycle_dir, "jepa_verifier.pt")
        if os.path.exists(v2_path):
            ckpt = torch.load(v2_path, map_location="cuda:0", weights_only=True)
            v2_tangent = ContrastiveBlockTangentPredictor(
                hidden_size=hidden_size,
                bottleneck_dim=ckpt.get("bottleneck_dim", 512),
                fiber_rank=ckpt.get("fiber_rank", 16),
                num_blocks=len(BLOCK_EXIT_LAYERS),
            ).to(device="cuda:0", dtype=torch.bfloat16)
            v2_tangent.load_state_dict(ckpt["tangent_predictor"])
            verifier.load_state_dict(ckpt["verifier"])
            v2_tangent.eval()
            if isinstance(ckpt.get("reranker_weights"), dict):
                reranker_weights = ckpt["reranker_weights"]
                print(f"[eval] Loaded calibrated reranker_weights={reranker_weights}", flush=True)
            print(f"[eval] Loaded v2 Contrastive Tangent JEPA + Verifier from {v2_path}", flush=True)
        elif os.path.exists(v1_path):
            ckpt = torch.load(v1_path, map_location="cuda:0", weights_only=True)
            v1_predictor = BlockLatentDeltaPredictor(
                hidden_size=hidden_size, bottleneck_dim=512, num_blocks=len(BLOCK_EXIT_LAYERS)
            ).to(device="cuda:0", dtype=torch.bfloat16)
            v1_predictor.load_state_dict(ckpt["predictor"])
            verifier.load_state_dict(ckpt["verifier"])
            if args.zero_gate:
                v1_predictor.gate.data.zero_()
                print("[eval] Ablation --zero-gate: zeroed v1 predictor.gate", flush=True)
            v1_predictor.eval()
            print(f"[eval] Loaded v1 JEPA + Verifier from {v1_path}", flush=True)

    model.eval()
    verifier.eval()
    controller = Qwen4BlockJepaController(
        model=model,
        predictor=v1_predictor,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=(v1_predictor is not None),
    ).attach()

    p1_list, p4_list, bo4_ver_list, bo4_dual_list = [], [], [], []
    sigreg_list, rank_list = [], []
    all_labels, all_vscores, all_margins = [], [], []
    records = []
    t0 = time.perf_counter()

    for idx, task in enumerate(val_tasks, start=1):
        task_effort = task.get("recommended_effort", "low") if args.reasoning_effort == "auto" else args.reasoning_effort
        task_max_toks = (
            args.high_max_new_tokens
            if (args.reasoning_effort == "auto" and task_effort in ("high", "xhigh"))
            else args.max_new_tokens
        )
        prompt_text = format_qwen4_chat_prompt(
            system_prompt=task["system_prompt"],
            user_prompt=task["prompt"],
            reasoning_effort=task_effort,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0").expand(args.n_samples, -1).contiguous()
        gen_kwargs = {
            "input_ids": inp,
            "attention_mask": torch.ones_like(inp),
            "max_new_tokens": task_max_toks,
            "do_sample": (args.temperature > 0),
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": True,
        }
        if args.temperature > 0:
            gen_kwargs["temperature"] = args.temperature
            gen_kwargs["top_p"] = 0.95
        gen = model.generate(**gen_kwargs)
        completions = [decode_qwen4_completion(tokenizer, row[len(prompt_ids) :].tolist()) for row in gen]
        v_res = batch_verify([task] * len(completions), completions)
        n_pass = sum(int(r.passed) for r in v_res)
        p1 = pass_at_k(len(completions), n_pass, 1)
        p4 = pass_at_k(len(completions), n_pass, min(4, len(completions)))
        p1_list.append(p1)
        p4_list.append(p4)

        task_vscores, task_vlogits, task_margins = [], [], []
        score_max_len = max(1024, len(prompt_ids) + task_max_toks)
        for ci, (comp, vr) in enumerate(zip(completions, v_res)):
            comp_ids = tokenizer.encode(comp, add_special_tokens=False)[: max(1, min(score_max_len, 2560) - len(prompt_ids))]
            if not comp_ids:
                comp_ids = [tokenizer.eos_token_id]
            think_txt, _ = split_thinking(comp)
            t_len = len(tokenizer.encode(think_txt, add_special_tokens=False)) if think_txt else len(comp_ids)
            t_len = max(1, min(len(comp_ids), t_len))

            full = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device="cuda:0")
            comp_mask = torch.zeros((1, full.shape[1]), dtype=torch.bool, device="cuda:0")
            comp_mask[0, len(prompt_ids) :] = True
            prompt_mask = ~comp_mask
            think_mask = torch.zeros((1, full.shape[1]), dtype=torch.bool, device="cuda:0")
            think_mask[0, len(prompt_ids) : len(prompt_ids) + t_len] = True

            with controller.record():
                _ = model(input_ids=full, use_cache=False)
                z_blocks = controller.get_block_latents(detach=True)
                pooled = controller.pooled_final_latent(mask=think_mask, detach=True)
                v_logit = float(verifier(pooled).float().item())
                v_score = 1.0 / (1.0 + math.exp(-max(min(v_logit, 30.0), -30.0)))
                if v2_tangent is not None:
                    margin, _ = v2_tangent.score_trajectory(z_blocks, prompt_mask, think_mask)
                else:
                    margin = 0.0
                if ci == 0:
                    c_flat = z_blocks[-1].reshape(-1, hidden_size)[comp_mask.reshape(-1)]
                    sigreg_list.append(sigreg_loss(c_flat).item())
                    rank_list.append(effective_rank(c_flat))
            controller.clear()

            task_vscores.append(v_score)
            task_vlogits.append(v_logit)
            task_margins.append(margin)
            all_labels.append(vr.reward)
            all_vscores.append(v_score)
            all_margins.append(margin)

        # Zero-execution Best-of-N reranking metrics
        best_v_idx = max(range(len(task_vscores)), key=lambda i: task_vscores[i])
        bo4_v = float(v_res[best_v_idx].passed)
        bo4_ver_list.append(bo4_v)

        if v2_tangent is not None:
            if reranker_weights is not None:
                w_v = float(reranker_weights.get("w_ver", 0.65))
                w_t = float(reranker_weights.get("w_tan", 0.35))
                v_feat = task_vlogits if reranker_weights.get("use_logit", True) else _znorm(task_vscores)
                dual = [w_v * a + w_t * b for a, b in zip(v_feat, _znorm(task_margins))]
            else:
                dual = [0.65 * a + 0.35 * b for a, b in zip(_znorm(task_vscores), _znorm(task_margins))]
            best_d_idx = max(range(len(dual)), key=lambda i: dual[i])
            bo4_d = float(v_res[best_d_idx].passed)
        else:
            bo4_d = bo4_v
        bo4_dual_list.append(bo4_d)

        records.append(
            {
                "task_id": task["task_id"],
                "source": task.get("source", "unknown"),
                "effort": task_effort,
                "passed": n_pass,
                "n": len(completions),
                "pass@1": p1,
                "pass@4": p4,
                "bo4_verifier": bo4_v,
                "bo4_dual": bo4_d,
            }
        )
        print(
            f"[eval {idx:2d}/{len(val_tasks)}] {task['task_id']:22s} | pass={n_pass}/{len(completions)} "
            f"| run pass@1={sum(p1_list)/len(p1_list):.3f} bo4={sum(bo4_dual_list)/len(bo4_dual_list):.3f} "
            f"pass@4={sum(p4_list)/len(p4_list):.3f}",
            flush=True,
        )

    v_auroc = _compute_auroc(all_labels, all_vscores)
    m_auroc = _compute_auroc(all_labels, all_margins) if v2_tangent is not None else float("nan")
    gate_l2 = float(v1_predictor.gate.detach().float().norm().item()) if v1_predictor is not None else 0.0

    by_src: Dict[str, List[dict]] = {}
    for rec in records:
        by_src.setdefault(rec["source"], []).append(rec)
    by_source_summary = {
        src: {
            "n": len(rs),
            "pass@1": round(sum(r["pass@1"] for r in rs) / len(rs), 4),
            "pass@4": round(sum(r["pass@4"] for r in rs) / len(rs), 4),
            "bo4_verifier": round(sum(r["bo4_verifier"] for r in rs) / len(rs), 4),
            "bo4_dual": round(sum(r["bo4_dual"] for r in rs) / len(rs), 4),
        }
        for src, rs in sorted(by_src.items())
    }

    summary = {
        "cycle_dir": args.cycle_dir or "base",
        "num_tasks": len(val_tasks),
        "n_samples": args.n_samples,
        "reasoning_effort": args.reasoning_effort,
        "reranker_weights": reranker_weights,
        "pass@1": round(sum(p1_list) / max(len(p1_list), 1), 4),
        "latent_bo4@1_verifier": round(sum(bo4_ver_list) / max(len(bo4_ver_list), 1), 4),
        "latent_bo4@1_dual": round(sum(bo4_dual_list) / max(len(bo4_dual_list), 1), 4),
        "pass@4": round(sum(p4_list) / max(len(p4_list), 1), 4),
        "by_source": by_source_summary,
        "verifier_auroc": None if math.isnan(v_auroc) else round(v_auroc, 4),
        "tangent_margin_auroc": None if math.isnan(m_auroc) else round(m_auroc, 4),
        "mean_sigreg": round(sum(sigreg_list) / max(len(sigreg_list), 1), 4),
        "mean_eff_rank_z9": round(sum(rank_list) / max(len(rank_list), 1), 2),
        "gate_l2": round(gate_l2, 6),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print("\n=== EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "records": records}, f, indent=2)


if __name__ == "__main__":
    main()
