#!/usr/bin/env python3
"""Build a strictly held-out, non-coding General Intelligence Evaluation Suite (`data/tasks_val_general.jsonl`).

NEVER used for training! Exists solely to test anti-benchmaxing, zero-regression, and genuine
cross-domain reasoning transfer across:
  - GPQA-Diamond (`fingertap/GPQA-Diamond`): graduate-level Physics/Chemistry/Biology reasoning
  - MMLU-Pro (`TIGER-Lab/MMLU-Pro`): 10-option hard reasoning stratified across all 14 disciplines
  - BBH (`lukaemon/bbh`): 6 pure logic/deduction/causality suites
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import string
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.verifier import verify_task


MCQ_SYSTEM_PROMPT = (
    "You are a rigorous analytical reasoner. Think carefully step by step, then put ONLY "
    "the single final answer choice letter inside \\boxed{X}."
)

BBH_BINARY_SYSTEM_PROMPT = (
    "You are a rigorous formal logician. Analyze the problem carefully step by step, then put "
    "ONLY your final answer inside \\boxed{...} matching the exact requested label."
)

BBH_SUBTASKS = [
    ("logical_deduction_five_objects", ["A", "B", "C", "D", "E"]),
    ("tracking_shuffled_objects_five_objects", ["A", "B", "C", "D", "E"]),
    ("temporal_sequences", ["A", "B", "C", "D"]),
    ("causal_judgement", ["Yes", "No"]),
    ("formal_fallacies", ["valid", "invalid"]),
    ("web_of_lies", ["Yes", "No"]),
]


def main() -> None:
    p = argparse.ArgumentParser(description="Build held-out General Intelligence eval suite (GPQA + MMLU-Pro + BBH).")
    p.add_argument("--out", type=Path, default=Path("data/tasks_val_general.jsonl"))
    p.add_argument("--gpqa-n", type=int, default=40, help="Number of GPQA-Diamond questions (max 198).")
    p.add_argument("--mmlu-per-cat", type=int, default=5, help="Questions per MMLU-Pro discipline (14 cats -> 70).")
    p.add_argument("--bbh-per-subtask", type=int, default=10, help="Questions per BBH logic subtask (6 tasks -> 60).")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from datasets import load_dataset

    rng = random.Random(args.seed)
    tasks: List[Dict[str, Any]] = []

    # 1. GPQA-Diamond (graduate-level STEM reasoning, high effort)
    ds_gpqa = list(load_dataset("fingertap/GPQA-Diamond", split="test"))
    idxs = list(range(len(ds_gpqa)))
    rng.shuffle(idxs)
    for i in idxs[: args.gpqa_n]:
        row = ds_gpqa[i]
        gt = str(row["answer"]).strip().upper()
        t = {
            "task_id": f"gpqa_diamond_{i:03d}",
            "source": "gpqa_diamond",
            "domain": "mcq_choice",
            "recommended_effort": "high",
            "system_prompt": MCQ_SYSTEM_PROMPT,
            "prompt": str(row["question"]).strip() + "\n\nPut your final choice letter (A, B, C, or D) inside \\boxed{X}.",
            "ground_truth": gt,
            "valid_choices": ["A", "B", "C", "D"],
        }
        assert verify_task(t, f"\\boxed{{{gt}}}").passed, f"GPQA self-verify failed: {t['task_id']}"
        tasks.append(t)

    # 2. MMLU-Pro (stratified across all 14 disciplines, 10-option MCQ)
    ds_mmlu = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in ds_mmlu:
        by_cat[str(row["category"])].append(row)
    letters = list(string.ascii_uppercase)
    for cat in sorted(by_cat.keys()):
        items = list(by_cat[cat])
        rng.shuffle(items)
        for row in items[: args.mmlu_per_cat]:
            opts = list(row["options"])
            valid = letters[: len(opts)]
            opt_lines = "\n".join(f"({letters[k]}) {opt}" for k, opt in enumerate(opts))
            gt = str(row["answer"]).strip().upper()
            prompt = (
                f"{str(row['question']).strip()}\n\nOptions:\n{opt_lines}\n\n"
                f"Put your final choice letter ({valid[0]}-{valid[-1]}) inside \\boxed{{X}}."
            )
            t = {
                "task_id": f"mmlu_pro_{cat}_{row['question_id']}",
                "source": "mmlu_pro",
                "category": cat,
                "domain": "mcq_choice",
                "recommended_effort": "low",
                "system_prompt": MCQ_SYSTEM_PROMPT,
                "prompt": prompt,
                "ground_truth": gt,
                "valid_choices": valid,
            }
            assert verify_task(t, f"\\boxed{{{gt}}}").passed, f"MMLU-Pro self-verify failed: {t['task_id']}"
            tasks.append(t)

    # 3. BBH Logic & Deduction (6 subtasks)
    for subtask, valid in BBH_SUBTASKS:
        ds_bbh = list(load_dataset("lukaemon/bbh", subtask, split="test"))
        b_idxs = list(range(len(ds_bbh)))
        rng.shuffle(b_idxs)
        is_mcq = all(len(c) == 1 for c in valid)
        sys_p = MCQ_SYSTEM_PROMPT if is_mcq else BBH_BINARY_SYSTEM_PROMPT
        hint = (
            f"Put ONLY the final choice letter ({'/'.join(valid)}) inside \\boxed{{X}}."
            if is_mcq
            else f"Put ONLY the final answer ({' or '.join(valid)}) inside \\boxed{{...}}."
        )
        for i in b_idxs[: args.bbh_per_subtask]:
            row = ds_bbh[i]
            raw_gt = str(row["target"]).strip().strip("()")
            t = {
                "task_id": f"bbh_{subtask}_{i:03d}",
                "source": "bbh_logic",
                "subtask": subtask,
                "domain": "mcq_choice",
                "recommended_effort": "low",
                "system_prompt": sys_p,
                "prompt": f"{str(row['input']).strip()}\n\n{hint}",
                "ground_truth": raw_gt,
                "valid_choices": valid,
            }
            assert verify_task(t, f"\\boxed{{{raw_gt}}}").passed, f"BBH self-verify failed: {t['task_id']}"
            tasks.append(t)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"[general-eval] Wrote {len(tasks)} strictly held-out general reasoning tasks -> {args.out}")
    print("[general-eval] By source:", dict(collections.Counter(t["source"] for t in tasks)))
    print("[general-eval] MMLU-Pro categories:", len(by_cat), sorted(by_cat.keys()))


if __name__ == "__main__":
    main()
