#!/usr/bin/env python3
"""Step 0 audit: leakage scan between ALL training-side data and ALL eval sets.

Checks per (train_file, eval_file) pair:
  - task_id overlap
  - exact prompt match
  - normalized prompt match (lowercase, whitespace-collapsed)
  - near-duplicate: 8-gram shingle Jaccard >= 0.5 (catches parameterized template twins)
  - eval prompt appearing as a substring of any train-side prompt (repair-style embedding)

Outputs: results/audit/leakage_scan.json + a human-readable summary.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from typing import Dict, List, Set

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "results", "audit")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_FILES = [
    "data/tasks_train.jsonl",
    "data/tasks_train_tier1.jsonl",
    "data/tasks_train_v4.jsonl",
    "data/tasks_train_3d.jsonl",
    "data/verified_sft.jsonl",
    "data/verified_sft_tier1.jsonl",
    "data/verified_sft_v4.jsonl",
    "data/warmstart_traces.jsonl",
    "data/tier1_traces_all.jsonl",
    "data/tier1_traces_combined.jsonl",
    "data/tier1_distill_verified.jsonl",
    "data/v4_3d_traces_all.jsonl",
    "data/v4_3d_distill_verified.jsonl",
    "data/v4_traces_combined.jsonl",
    "data/v4_repair_all.jsonl",
    "data/v4_repair_pairs.jsonl",
    "data/v4_step_trajectories.jsonl",
]

EVAL_FILES = [
    "data/tasks_val.jsonl",
    "data/tasks_val_tier1.jsonl",
    "data/tasks_val_general.jsonl",
    "data/tasks_val_general_60.jsonl",
    "data/tasks_val_hard_42.jsonl",
    "data/tasks_val_3d.jsonl",
]


def load_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def shingles(s: str, n: int = 8) -> Set[str]:
    toks = re.findall(r"[a-z0-9]+", s.lower())
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def get_prompt(r: dict) -> str:
    return str(r.get("prompt", "") or "")


def main() -> None:
    eval_data = {f: load_jsonl(os.path.join(REPO, f)) for f in EVAL_FILES}
    train_data = {f: load_jsonl(os.path.join(REPO, f)) for f in TRAIN_FILES}

    eval_norm: Dict[str, List[str]] = {}
    eval_shingle: Dict[str, List[Set[str]]] = {}
    eval_ids: Dict[str, Set[str]] = {}
    for f, rows in eval_data.items():
        eval_norm[f] = [norm(get_prompt(r)) for r in rows]
        eval_shingle[f] = [shingles(get_prompt(r)) for r in rows]
        eval_ids[f] = {str(r.get("task_id", "")) for r in rows}

    results = []
    for tf, trows in train_data.items():
        if not trows:
            continue
        t_ids = [str(r.get("task_id", "")) for r in trows]
        t_prompts = [get_prompt(r) for r in trows]
        t_norm = [norm(p) for p in t_prompts]
        t_shingle = [shingles(p) for p in t_prompts]
        t_norm_set = set(t_norm)
        t_raw_set = set(t_prompts)
        t_id_set = set(t_ids)
        t_concat = "\n".join(t_norm)

        # Inverted index over TRAIN shingles for this train file
        t_inv: Dict[str, List[int]] = defaultdict(list)
        for j, sh in enumerate(t_shingle):
            for g in sh:
                t_inv[g].append(j)

        for ef, erows in eval_data.items():
            if not erows:
                continue
            id_overlap = sorted(eval_ids[ef] & t_id_set)
            exact = normd = substr = 0
            near_pairs = []
            for i, raw in enumerate([get_prompt(r) for r in erows]):
                en = eval_norm[ef][i]
                if raw and raw in t_raw_set:
                    exact += 1
                if en and en in t_norm_set:
                    normd += 1
                if en and len(en) > 40 and en in t_concat:
                    substr += 1
                sh = eval_shingle[ef][i]
                if not sh:
                    continue
                cand_count: Dict[int, int] = defaultdict(int)
                for g in sh:
                    for tj in t_inv.get(g, ()):
                        cand_count[tj] += 1
                best_j, best_jac = -1, 0.0
                for j, cnt in cand_count.items():
                    jac = cnt / (len(sh) + len(t_shingle[j]) - cnt)
                    if jac > best_jac:
                        best_jac, best_j = jac, j
                if best_jac >= 0.5 and best_j >= 0:
                    near_pairs.append(
                        {
                            "eval_task_id": erows[i].get("task_id", ""),
                            "train_task_id": t_ids[best_j],
                            "jaccard": round(best_jac, 3),
                        }
                    )
            if id_overlap or exact or normd or substr or near_pairs:
                results.append(
                    {
                        "train_file": tf,
                        "eval_file": ef,
                        "n_train": len(trows),
                        "n_eval": len(erows),
                        "task_id_overlap": len(id_overlap),
                        "exact_prompt_match": exact,
                        "normalized_prompt_match": normd,
                        "eval_prompt_substring_of_train": substr,
                        "near_dup_shingle_jaccard_ge_0.5": len(near_pairs),
                        "near_dup_examples": sorted(near_pairs, key=lambda x: -x["jaccard"])[:10],
                        "overlap_task_ids": id_overlap[:20],
                    }
                )

    with open(os.path.join(OUT_DIR, "leakage_scan.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"{'eval_file':32s} {'train_file':38s} {'id':>4s} {'exact':>5s} {'norm':>5s} {'substr':>6s} {'near':>5s}")
    for r in sorted(results, key=lambda x: (x["eval_file"], -x["near_dup_shingle_jaccard_ge_0.5"])):
        print(
            f"{r['eval_file']:32s} {r['train_file']:38s} {r['task_id_overlap']:4d} "
            f"{r['exact_prompt_match']:5d} {r['normalized_prompt_match']:5d} "
            f"{r['eval_prompt_substring_of_train']:6d} {r['near_dup_shingle_jaccard_ge_0.5']:5d}"
        )
    print(f"\nFull details -> results/audit/leakage_scan.json ({len(results)} overlapping pairs reported)")


if __name__ == "__main__":
    main()
