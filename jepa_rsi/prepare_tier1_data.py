#!/usr/bin/env python3
"""Phase 1B: Build Tier 1 expanded benchmark splits (zero leakage, dual-effort tagged).

Preserves `data/tasks_train.jsonl` (588) and `data/tasks_val.jsonl` (104) untouched, and writes:
  - `data/tasks_train_tier1.jsonl`:
      * All 588 existing train tasks (MBPP+ / HumanEval+ tagged `low`, LCB v6 / AIME 25 tagged `high`)
      * AIME 2024 (30 Olympiad math tasks from `HuggingFaceH4/aime_2024`, tagged `high`)
      * MATH-500 Levels 4-5 train split (~80%, stratified by subject & level, tagged `high`)
  - `data/tasks_val_tier1.jsonl`:
      * All 104 existing held-out val tasks (preserving exact apples-to-apples eval compatibility)
      * MATH-500 Levels 4-5 held-out val split (~20%, strictly disjoint from train!)

Built-in Gate 1B checks:
  - 0 overlapping task_ids between train and val
  - 0 normalized prompt collisions between train and val
  - 100% of `math_boxed` tasks self-verify with `verify_math_boxed(\\boxed{gt}, gt)`
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.verifier import verify_task


MATH_GENERAL_SYSTEM_PROMPT = (
    "You are an International Mathematical Olympiad gold medalist. Solve the problem "
    "carefully and rigorously, and put your final simplified answer inside \\boxed{...}."
)

AIME_SYSTEM_PROMPT = (
    "You are an International Mathematical Olympiad gold medalist. Solve the problem "
    "carefully and rigorously, and put your final integer answer inside \\boxed{N}."
)


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _tag_existing(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        item = dict(r)
        src = item.get("source", "")
        if "recommended_effort" not in item:
            item["recommended_effort"] = "high" if src in ("livecodebench_v6", "aime25", "aime24", "math_l45") else "low"
        out.append(item)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Build Tier 1 expanded train/val task splits.")
    p.add_argument("--base-train", type=Path, default=Path("data/tasks_train.jsonl"))
    p.add_argument("--base-val", type=Path, default=Path("data/tasks_val.jsonl"))
    p.add_argument("--out-train", type=Path, default=Path("data/tasks_train_tier1.jsonl"))
    p.add_argument("--out-val", type=Path, default=Path("data/tasks_val_tier1.jsonl"))
    p.add_argument("--math-val-frac", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from datasets import load_dataset

    rng = random.Random(args.seed)

    train_rows = _tag_existing(_load_jsonl(args.base_train))
    val_rows = _tag_existing(_load_jsonl(args.base_val))

    seen_ids = {r["task_id"] for r in train_rows} | {r["task_id"] for r in val_rows}
    val_prompts = {_norm_prompt(r["prompt"]) for r in val_rows}
    train_prompts = {_norm_prompt(r["prompt"]) for r in train_rows}

    # 1. AIME 2024 -> strictly train (30 problems)
    ds_aime24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
    n_aime24 = 0
    for idx, row in enumerate(ds_aime24):
        tid = f"aime24_{row.get('id', idx)}"
        prompt = str(row["problem"]).strip()
        gt = str(row["answer"]).strip()
        nprompt = _norm_prompt(prompt)
        if tid in seen_ids or nprompt in val_prompts or nprompt in train_prompts:
            continue
        task = {
            "task_id": tid,
            "source": "aime24",
            "domain": "math_boxed",
            "difficulty": "olympiad",
            "recommended_effort": "high",
            "system_prompt": AIME_SYSTEM_PROMPT,
            "prompt": prompt,
            "ground_truth": gt,
            "reference_solution": str(row.get("solution", "")).strip(),
        }
        assert verify_task(task, f"\\boxed{{{gt}}}").passed, f"Self-verify failed on {tid}: {gt}"
        train_rows.append(task)
        seen_ids.add(tid)
        train_prompts.add(nprompt)
        n_aime24 += 1

    # 2. MATH-500 Levels 4-5 -> stratified 80/20 train/val
    ds_math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_stratum: Dict[tuple, List[Dict[str, Any]]] = collections.defaultdict(list)
    n_math_skipped = 0
    for idx, row in enumerate(ds_math500):
        lvl = int(row["level"])
        if lvl not in (4, 5):
            continue
        uid = str(row.get("unique_id", idx)).replace("/", "_").replace(".json", "")
        tid = f"math500_{uid}"
        prompt = str(row["problem"]).strip()
        gt = str(row["answer"]).strip()
        subj = str(row.get("subject", "math")).strip()
        nprompt = _norm_prompt(prompt)
        if tid in seen_ids or nprompt in val_prompts or nprompt in train_prompts:
            n_math_skipped += 1
            continue
        task = {
            "task_id": tid,
            "source": "math_l45",
            "domain": "math_boxed",
            "difficulty": f"level_{lvl}",
            "subject": subj,
            "recommended_effort": "high",
            "system_prompt": MATH_GENERAL_SYSTEM_PROMPT,
            "prompt": prompt,
            "ground_truth": gt,
            "reference_solution": str(row.get("solution", "")).strip(),
        }
        if not verify_task(task, f"\\boxed{{{gt}}}").passed:
            n_math_skipped += 1
            continue
        by_stratum[(subj, lvl)].append(task)

    n_math_train = 0
    n_math_val = 0
    for stratum in sorted(by_stratum.keys()):
        items = list(by_stratum[stratum])
        rng.shuffle(items)
        n_v = max(1, int(round(len(items) * args.math_val_frac)))
        v_part = items[:n_v]
        t_part = items[n_v:]
        for t in v_part:
            val_rows.append(t)
            val_prompts.add(_norm_prompt(t["prompt"]))
            seen_ids.add(t["task_id"])
            n_math_val += 1
        for t in t_part:
            train_rows.append(t)
            train_prompts.add(_norm_prompt(t["prompt"]))
            seen_ids.add(t["task_id"])
            n_math_train += 1

    # Gate 1B: strict zero-leakage assertions
    train_id_set = {r["task_id"] for r in train_rows}
    val_id_set = {r["task_id"] for r in val_rows}
    assert len(train_id_set) == len(train_rows), "Duplicate task_id in train!"
    assert len(val_id_set) == len(val_rows), "Duplicate task_id in val!"
    assert not (train_id_set & val_id_set), f"ID leakage: {train_id_set & val_id_set}"

    train_p_set = {_norm_prompt(r["prompt"]) for r in train_rows}
    val_p_set = {_norm_prompt(r["prompt"]) for r in val_rows}
    overlap_p = train_p_set & val_p_set
    assert not overlap_p, f"Prompt leakage across train/val: {len(overlap_p)} prompts!"

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_train, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_val, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[tier1-data] GATE 1B PASS! Added aime24={n_aime24}, math_l45(train={n_math_train}, val={n_math_val}, skip={n_math_skipped})"
    )
    print(f"[tier1-data] Train ({len(train_rows)} -> {args.out_train}):", dict(collections.Counter(r["source"] for r in train_rows)))
    print(f"[tier1-data] Train by effort:", dict(collections.Counter(r["recommended_effort"] for r in train_rows)))
    print(f"[tier1-data] Val   ({len(val_rows)} -> {args.out_val}):", dict(collections.Counter(r["source"] for r in val_rows)))
    print(f"[tier1-data] Val by effort:  ", dict(collections.Counter(r["recommended_effort"] for r in val_rows)))


if __name__ == "__main__":
    main()
