#!/usr/bin/env python3
"""Build the strictly zero-leakage v4 SFT + GRPO training corpora (Code + Math + 3D + Self-Repair)."""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Set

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


def main() -> None:
    forbidden: Set[str] = set()
    for rel in VAL_FILES:
        for r in _load_jsonl(Path(rel)):
            if "task_id" in r:
                forbidden.add(str(r["task_id"]))

    sft_rows: List[Dict[str, Any]] = []
    # 1. Existing verified Tier-1 Code + Math SFT
    for r in _load_jsonl(Path("data/verified_sft_tier1.jsonl")):
        if str(r.get("task_id", "")) not in forbidden:
            sft_rows.append(r)

    # 2. Verified 4-pillar 3D distillation SFT (resolve prompt/system_prompt from tasks_train_3d.jsonl)
    tasks_3d_map = {str(t["task_id"]): t for t in _load_jsonl(Path("data/tasks_train_3d.jsonl"))}
    for r in _load_jsonl(Path("data/v4_3d_distill_verified.jsonl")):
        tid = str(r.get("task_id", ""))
        if tid and tid not in forbidden and tid in tasks_3d_map:
            t3 = tasks_3d_map[tid]
            sft_rows.append({
                "task_id": tid,
                "source": r.get("source", t3.get("source", "3d_spatial_rotation")),
                "origin": "v4_3d_distill",
                "system_prompt": r.get("system_prompt") or t3.get("system_prompt", ""),
                "prompt": r.get("prompt") or t3["prompt"],
                "reasoning_effort": r.get("reasoning_effort", t3.get("reasoning_effort", "high")),
                "completion": r["completion"],
            })

    # 3. Verified multi-turn self-repair SFT (fail -> error -> pass)
    # Collapse into a single `"self_repair"` bucket & keep only concise repairs (<= 3600 chars)
    # so repair SFT stays ~10-12% of sampling weight and never causes <think> verbosity drift!
    for r in _load_jsonl(Path("data/v4_repair_pairs.jsonl")):
        tid = str(r.get("task_id", ""))
        if not tid or tid in forbidden:
            continue
        rep_comp = str(r.get("repair_completion", "")).strip()
        if not rep_comp or len(rep_comp) > 3600:
            continue
        failed_clip = str(r.get("failed_completion", ""))[-1400:]
        err = str(r.get("failed_error", "verification failed"))
        repair_prompt = (
            f"{r['prompt']}\n\n"
            f"---\n"
            f"Previous attempt (failed verification: `{err}`):\n"
            f"{failed_clip}\n"
            f"---\n"
            f"Diagnose the root cause concisely inside <think>, then output a corrected complete solution."
        )
        sft_rows.append({
            "task_id": f"{tid}::repair",
            "source": "self_repair",
            "origin": "v4_self_repair",
            "system_prompt": r.get("system_prompt", ""),
            "prompt": repair_prompt,
            "reasoning_effort": r.get("reasoning_effort", "low"),
            "completion": rep_comp,
        })

    rng = random.Random(2026)
    rng.shuffle(sft_rows)
    out_sft = Path("data/verified_sft_v4.jsonl")
    with open(out_sft, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. Combined GRPO task pool (`tasks_train_tier1.jsonl` + `tasks_train_3d.jsonl`, zero val leakage)
    grpo_tasks: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for rel in ("data/tasks_train_tier1.jsonl", "data/tasks_train_3d.jsonl"):
        for t in _load_jsonl(Path(rel)):
            tid = str(t["task_id"])
            if tid in forbidden or tid in seen_ids:
                continue
            seen_ids.add(tid)
            grpo_tasks.append(t)
    out_grpo = Path("data/tasks_train_v4.jsonl")
    with open(out_grpo, "w", encoding="utf-8") as f:
        for t in grpo_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(
        f"[v4-corpus] Built strictly zero-leakage v4 training corpora (excluded {len(forbidden)} val IDs):\n"
        f"  SFT : {len(sft_rows)} rows -> {out_sft} | by_origin={dict(collections.Counter(r.get('origin','') for r in sft_rows))}\n"
        f"  GRPO: {len(grpo_tasks)} tasks -> {out_grpo} | by_source={dict(collections.Counter(t.get('source','') for t in grpo_tasks))}"
    )


if __name__ == "__main__":
    main()
