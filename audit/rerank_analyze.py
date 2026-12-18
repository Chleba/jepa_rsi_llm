#!/usr/bin/env python3
"""Step 4 analysis: reranker comparison on saved scores (EVAL_PLAN §6).

Baselines: random, shortest, longest, mean-logprob, majority-boxed-answer (math only),
untrained verifier (5 inits), trained verifier, tangent, combined (checkpoint weights + 65/35).
Metrics: within-task AUROC (all scored tasks are mixed by construction) and best-of-4 accuracy.
Bootstrap 95% CI over tasks for key contrasts.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jepa_rsi.verifier import extract_boxed  # noqa: E402


def znorm(vals):
    if len(vals) < 2:
        return [0.0] * len(vals)
    mu = statistics.mean(vals)
    sd = statistics.pstdev(vals)
    return [(v - mu) / (sd + 1e-6) for v in vals]


def auroc(labels, scores):
    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = 0.0
    for i, (s, l) in enumerate(pairs, 1):
        if l > 0:
            rank_sum += i
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rerank", required=True, help="rerank scores JSONL")
    p.add_argument("--runs-glob", required=True, help="run JSONLs for majority-answer baseline")
    p.add_argument("--ckpt", default="", help="contrastive_jepa_verifier.pt for reranker_weights")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    # load scores
    tasks: Dict[tuple, List[dict]] = defaultdict(list)
    for line in open(args.rerank, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            tasks[(r["suite"], r["task_id"])].append(r)

    # load completions for majority-answer + length baselines
    comp_by_key = {}
    for f in glob.glob(args.runs_glob):
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["seed"] != 0:
                continue
            comp_by_key[(os.path.basename(f).split("__")[0], r["task_id"], r["sample_idx"])] = r

    w_ver, w_tan = 0.65, 0.35
    if args.ckpt and os.path.exists(args.ckpt):
        import torch

        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        rw = ckpt.get("reranker_weights")
        if rw:
            w_ver, w_tan = float(rw.get("w_ver", 0.65)), float(rw.get("w_tan", 0.35))
    print(f"[rerank-analyze] combined weights: w_ver={w_ver} w_tan={w_tan}")

    def score_tasks(scorer):
        """-> {(suite,tid): (selected_sample_idx, hit, auroc_labels, auroc_scores)}"""
        out = {}
        for key, recs in tasks.items():
            scores = [scorer(key, r) for r in recs]
            labels = [r["y"] for r in recs]
            best = max(range(len(recs)), key=lambda i: scores[i])
            out[key] = {
                "hit": labels[best],
                "labels": labels,
                "scores": scores,
                "rand_hit": labels[random.Random(hash(key) & 0xFFFF).randrange(len(labels))],
            }
        return out

    def majority_answer(key, r):
        rec = comp_by_key.get((key[0], key[1], r["sample_idx"]))
        if rec is None:
            return 0.0
        boxed = extract_boxed(rec["completion"])
        return boxed[-1] if boxed else "\0__none"

    scorers = {
        "random": lambda k, r: -r["sample_idx"] + (hash((k, r["sample_idx"])) % 1000) / 1000.0,
        "shortest": lambda k, r: -(r.get("completion_tokens") or 0),
        "longest": lambda k, r: (r.get("completion_tokens") or 0),
        "mean_logprob": lambda k, r: (r.get("mean_logprob") if r.get("mean_logprob") is not None else -999.0),
        "majority_answer": lambda k, r: sum(
            1 for x in tasks[k] if majority_answer(k, x) == majority_answer(k, r)
        ),
        "untrained_v_mean": lambda k, r: statistics.mean(r["untrained_v_logit"]),
        "trained_verifier": lambda k, r: r["v_logit"],
        "tangent_margin": lambda k, r: r["tangent_margin"],
        "combined_65_35": lambda k, r: 0.65 * r["v_logit"] + 0.35 * znorm([x["tangent_margin"] for x in tasks[k]])[r["sample_idx"]],
        "combined_ckpt": lambda k, r: w_ver * r["v_logit"] + w_tan * znorm([x["tangent_margin"] for x in tasks[k]])[r["sample_idx"]],
    }

    results = {}
    for name, sc in scorers.items():
        res = score_tasks(sc)
        bo4 = statistics.mean(v["hit"] for v in res.values())
        rand_bo4 = statistics.mean(v["rand_hit"] for v in res.values())
        aurocs = [auroc(v["labels"], v["scores"]) for v in res.values()]
        aurocs = [a for a in aurocs if a == a]
        results[name] = {
            "n_tasks": len(res),
            "best_of_4": round(bo4, 4),
            "random_best_of_4": round(rand_bo4, 4),
            "within_task_auroc_mean": round(statistics.mean(aurocs), 4) if aurocs else None,
            "within_task_auroc_median": round(statistics.median(aurocs), 4) if aurocs else None,
        }

    # bootstrap CI over tasks for key contrasts
    def boot_contrast(name_a, name_b, n_boot=10000, seed=12345):
        res_a = score_tasks(scorers[name_a])
        res_b = score_tasks(scorers[name_b])
        keys = sorted(set(res_a) & set(res_b))
        deltas = [res_a[k]["hit"] - res_b[k]["hit"] for k in keys]
        rng = random.Random(seed)
        boots = []
        for _ in range(n_boot):
            s = [deltas[rng.randrange(len(deltas))] for _ in range(len(deltas))]
            boots.append(statistics.mean(s))
        boots.sort()
        return {
            "mean_delta": round(statistics.mean(deltas), 4),
            "ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[min(n_boot - 1, int(0.975 * n_boot))], 4)],
        }

    contrasts = {}
    best_trivial = max((k for k in ("random", "shortest", "longest", "mean_logprob", "majority_answer") if k in results),
                       key=lambda k: results[k]["best_of_4"])
    for a in ("combined_ckpt", "combined_65_35", "trained_verifier", "tangent_margin"):
        contrasts[f"{a}_vs_{best_trivial}"] = boot_contrast(a, best_trivial)
    contrasts["combined_ckpt_vs_trained_verifier"] = boot_contrast("combined_ckpt", "trained_verifier")

    out = {"weights": {"w_ver": w_ver, "w_tan": w_tan}, "best_trivial": best_trivial, "methods": results, "contrasts": contrasts}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
