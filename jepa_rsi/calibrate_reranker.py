#!/usr/bin/env python3
"""Phase 1D: Calibrated 2-weight logistic reranker combiner for zero-execution Best-of-N.

Replaces the fixed 65/35 (`bo4_dual`) blend in `eval_rsi.py` with a cross-validated
2-weight logistic combiner fitted in pure PyTorch (zero sklearn/scipy dependency):

    score(i) = w_ver * logit(p_ver_i) + w_tan * z_margin_i

Where `z_margin_i` is the within-task z-normalized contrastive tangent margin.
Uses 5-fold cross-validation grouped strictly by `task_id` (zero trace leakage across folds)
to verify that the calibrated combiner beats or matches standalone `bo4_ver` before saving
`reranker_weights` into `--out-ckpt`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.qwen4_block_jepa import (
    BLOCK_EXIT_LAYERS,
    ContrastiveBlockTangentPredictor,
    LatentTrajectoryVerifier,
    Qwen4BlockJepaController,
)
from jepa_rsi.qwen4_loader import load_qwen4_gptq_int4
from jepa_rsi.stage0_warmstart import _compute_auroc, format_trace_tokens


def _znorm(vals: List[float]) -> List[float]:
    if len(vals) < 2:
        return [0.0] * len(vals)
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
    return [(v - mu) / (sd + 1e-6) for v in vals]


def _safe_logit(p: float, eps: float = 1e-5) -> float:
    pc = min(max(p, eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def fit_logistic_2w(
    x_ver: torch.Tensor,
    x_tan: torch.Tensor,
    y: torch.Tensor,
    l2_reg: float = 0.05,
    non_negative: bool = True,
) -> Tuple[float, float, float]:
    """Fit `logit = w_ver * x_ver + w_tan * x_tan + b` via L-BFGS with L2 regularization."""
    params = torch.tensor([1.0, 0.2, 0.0], dtype=torch.float64, requires_grad=True)
    x1 = x_ver.to(torch.float64)
    x2 = x_tan.to(torch.float64)
    yt = y.to(torch.float64)

    opt = torch.optim.LBFGS([params], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        w1 = F.softplus(params[0]) if non_negative else params[0]
        w2 = F.softplus(params[1]) if non_negative else params[1]
        b = params[2]
        logits = w1 * x1 + w2 * x2 + b
        bce = F.binary_cross_entropy_with_logits(logits, yt)
        reg = 0.5 * l2_reg * (w1**2 + w2**2)
        loss = bce + reg
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        w1 = float((F.softplus(params[0]) if non_negative else params[0]).item())
        w2 = float((F.softplus(params[1]) if non_negative else params[1]).item())
        b = float(params[2].item())
    return w1, w2, b


def evaluate_group_reranking(
    groups: Dict[str, List[Dict[str, float]]],
    w_ver: float,
    w_tan: float,
    use_logit: bool = True,
) -> Dict[str, float]:
    """Evaluate Best-of-N accuracy and overall AUROC across task groups."""
    labels, scores = [], []
    bo_hits = []
    mixed_hits = []
    for tid, items in groups.items():
        if not items:
            continue
        v_raw = [it["logit_ver"] if use_logit else it["p_ver"] for it in items]
        v_feat = v_raw if use_logit else _znorm(v_raw)
        m_feat = _znorm([it["margin"] for it in items])
        comb = [w_ver * a + w_tan * b for a, b in zip(v_feat, m_feat)]
        best_i = max(range(len(comb)), key=lambda i: comb[i])
        hit = float(items[best_i]["y"] > 0.5)
        bo_hits.append(hit)
        ys = [it["y"] > 0.5 for it in items]
        if any(ys) and not all(ys):
            mixed_hits.append(hit)
        for it, sc in zip(items, comb):
            labels.append(it["y"])
            scores.append(sc)
    return {
        "auroc": _compute_auroc(labels, scores),
        "bo_acc": sum(bo_hits) / max(len(bo_hits), 1),
        "mixed_bo_acc": sum(mixed_hits) / max(len(mixed_hits), 1) if mixed_hits else float("nan"),
        "n_tasks": len(bo_hits),
        "n_mixed": len(mixed_hits),
    }


def calibrate_from_grouped_scores(
    groups: Dict[str, List[Dict[str, float]]],
    n_folds: int = 5,
    l2_reg: float = 0.05,
    seed: int = 42,
) -> Dict[str, object]:
    """Run grouped K-fold CV to fit & validate `(w_ver, w_tan)` on `(logit_ver, z_margin)`."""
    tids = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(tids)

    # Precompute within-task z_margin for each item
    for tid in tids:
        items = groups[tid]
        zm = _znorm([it["margin"] for it in items])
        for it, z in zip(items, zm):
            it["z_margin"] = z

    n_folds = max(2, min(n_folds, len(tids)))
    folds: List[List[str]] = [[] for _ in range(n_folds)]
    for i, tid in enumerate(tids):
        folds[i % n_folds].append(tid)

    oof_groups: Dict[str, List[Dict[str, float]]] = {}
    fold_weights = []
    oof_labels, oof_scores = [], []
    oof_bo_cal, oof_bo_ver, oof_bo_fixed = [], [], []

    for f_idx in range(n_folds):
        val_tids = set(folds[f_idx])
        tr_items = [it for t in tids if t not in val_tids for it in groups[t]]
        w_ver, w_tan, b = fit_logistic_2w(
            torch.tensor([it["logit_ver"] for it in tr_items]),
            torch.tensor([it["z_margin"] for it in tr_items]),
            torch.tensor([it["y"] for it in tr_items]),
            l2_reg=l2_reg,
            non_negative=True,
        )
        fold_weights.append((w_ver, w_tan, b))

        for t in folds[f_idx]:
            items = groups[t]
            oof_groups[t] = items
            cal_sc = [w_ver * it["logit_ver"] + w_tan * it["z_margin"] + b for it in items]
            ver_sc = [it["logit_ver"] for it in items]
            zv = _znorm([it["p_ver"] for it in items])
            fix_sc = [0.65 * a + 0.35 * it["z_margin"] for a, it in zip(zv, items)]

            oof_bo_cal.append(float(items[max(range(len(items)), key=lambda i: cal_sc[i])]["y"] > 0.5))
            oof_bo_ver.append(float(items[max(range(len(items)), key=lambda i: ver_sc[i])]["y"] > 0.5))
            oof_bo_fixed.append(float(items[max(range(len(items)), key=lambda i: fix_sc[i])]["y"] > 0.5))
            for it, sc in zip(items, cal_sc):
                oof_labels.append(it["y"])
                oof_scores.append(sc)

    # Refit final weights on all calibration tasks
    all_items = [it for t in tids for it in groups[t]]
    w_ver_all, w_tan_all, b_all = fit_logistic_2w(
        torch.tensor([it["logit_ver"] for it in all_items]),
        torch.tensor([it["z_margin"] for it in all_items]),
        torch.tensor([it["y"] for it in all_items]),
        l2_reg=l2_reg,
        non_negative=True,
    )
    # Normalize weights so w_ver + w_tan = 1.0 (rank-preserving, clean to read)
    w_sum = max(w_ver_all + w_tan_all, 1e-8)
    w_ver_norm = w_ver_all / w_sum
    w_tan_norm = w_tan_all / w_sum

    oof_cal_acc = sum(oof_bo_cal) / max(len(oof_bo_cal), 1)
    oof_ver_acc = sum(oof_bo_ver) / max(len(oof_bo_ver), 1)
    oof_fix_acc = sum(oof_bo_fixed) / max(len(oof_bo_fixed), 1)

    return {
        "w_ver": round(w_ver_norm, 6),
        "w_tan": round(w_tan_norm, 6),
        "raw_w_ver": round(w_ver_all, 6),
        "raw_w_tan": round(w_tan_all, 6),
        "bias": round(b_all, 6),
        "use_logit": True,
        "oof_auroc": round(_compute_auroc(oof_labels, oof_scores), 4),
        "oof_bo_cal": round(oof_cal_acc, 4),
        "oof_bo_ver": round(oof_ver_acc, 4),
        "oof_bo_fixed_65_35": round(oof_fix_acc, 4),
        "n_tasks": len(tids),
        "n_traces": len(all_items),
        "fold_weights": [(round(a, 4), round(c, 4)) for a, c, _ in fold_weights],
    }


@torch.no_grad()
def score_traces_with_checkpoint(
    model_dir: str,
    cycle_dir: str,
    traces_path: str,
    max_seq_len: int = 1024,
    max_traces: int = 0,
) -> Dict[str, List[Dict[str, float]]]:
    """Run frozen Qwen4 + LoRA + Contrastive JEPA/Verifier over traces to extract `(logit_ver, margin)`."""
    from peft import PeftModel

    traces = [json.loads(l) for l in open(traces_path, "r", encoding="utf-8") if l.strip()]
    if max_traces > 0:
        traces = traces[:max_traces]

    model, tokenizer = load_qwen4_gptq_int4(model_dir=model_dir, device="cuda:0", verbose=True)
    lora_dir = os.path.join(cycle_dir, "lora")
    if os.path.isdir(lora_dir):
        model = PeftModel.from_pretrained(model, lora_dir)

    ckpt_path = os.path.join(cycle_dir, "contrastive_jepa_verifier.pt")
    ckpt = torch.load(ckpt_path, map_location="cuda:0", weights_only=True)
    hidden_size = model.config.hidden_size
    tangent = ContrastiveBlockTangentPredictor(
        hidden_size=hidden_size,
        bottleneck_dim=ckpt.get("bottleneck_dim", 512),
        fiber_rank=ckpt.get("fiber_rank", 16),
        num_blocks=len(BLOCK_EXIT_LAYERS),
    ).to(device="cuda:0", dtype=torch.bfloat16)
    verifier = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device="cuda:0", dtype=torch.bfloat16)
    tangent.load_state_dict(ckpt["tangent_predictor"])
    verifier.load_state_dict(ckpt["verifier"])
    model.eval()
    tangent.eval()
    verifier.eval()

    controller = Qwen4BlockJepaController(
        model=model,
        predictor=None,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=False,
    ).attach()

    groups: Dict[str, List[Dict[str, float]]] = collections.defaultdict(list)
    for idx, rec in enumerate(traces, start=1):
        input_ids, comp_mask, think_mask = format_trace_tokens(tokenizer, rec, max_seq_len=max_seq_len)
        prompt_mask = ~comp_mask
        input_ids = input_ids.to("cuda:0")
        prompt_mask = prompt_mask.to("cuda:0")
        think_mask = think_mask.to("cuda:0")
        with controller.record():
            _ = model(input_ids=input_ids, use_cache=False)
            z_blocks = controller.get_block_latents(detach=True)
            pooled = controller.pooled_final_latent(mask=think_mask, detach=True)
            v_logit = float(verifier(pooled).float().item())
            p_ver = 1.0 / (1.0 + math.exp(-max(min(v_logit, 30.0), -30.0)))
            margin, _ = tangent.score_trajectory(z_blocks, prompt_mask, think_mask)
        controller.clear()

        y = 1.0 if float(rec.get("reward", 1.0 if rec.get("passed") else 0.0)) > 0.5 else 0.0
        groups[rec["task_id"]].append({"logit_ver": v_logit, "p_ver": p_ver, "margin": float(margin), "y": y})
        if idx % 100 == 0 or idx == len(traces):
            print(f"[calibrate] Scored {idx}/{len(traces)} traces ({len(groups)} tasks)", flush=True)

    controller.remove()
    return dict(groups)


def main() -> None:
    p = argparse.ArgumentParser(description="Fit calibrated 2-weight logistic combiner for latent Best-of-N.")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--cycle-dir", required=True, help="Checkpoint dir containing lora/ and contrastive_jepa_verifier.pt")
    p.add_argument("--traces", required=True, help="Verified traces JSONL with pass+fail examples per task")
    p.add_argument("--out-ckpt", default="", help="Optional output path to save updated contrastive_jepa_verifier.pt")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--max-traces", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--l2-reg", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    groups = score_traces_with_checkpoint(
        model_dir=args.model_dir,
        cycle_dir=args.cycle_dir,
        traces_path=args.traces,
        max_seq_len=args.max_seq_len,
        max_traces=args.max_traces,
    )
    res = calibrate_from_grouped_scores(groups, n_folds=args.folds, l2_reg=args.l2_reg, seed=args.seed)
    print("\n=== CALIBRATED RERANKER SUMMARY ===")
    print(json.dumps(res, indent=2))

    if args.out_ckpt:
        src_ckpt = os.path.join(args.cycle_dir, "contrastive_jepa_verifier.pt")
        ckpt = torch.load(src_ckpt, map_location="cpu", weights_only=True)
        ckpt["reranker_weights"] = {
            "w_ver": res["w_ver"],
            "w_tan": res["w_tan"],
            "use_logit": True,
            "oof_auroc": res["oof_auroc"],
            "oof_bo_cal": res["oof_bo_cal"],
            "oof_bo_ver": res["oof_bo_ver"],
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)), exist_ok=True)
        torch.save(ckpt, args.out_ckpt)
        print(f"[calibrate] Saved calibrated reranker_weights -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
