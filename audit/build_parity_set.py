#!/usr/bin/env python3
"""Build the 30-task parity set (10 python_assert + 10 math_boxed + 10 mcq) from OLD
developer-seen val sets (parity is a technical gate, not a results set)."""
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
rng = random.Random(20261117)

val = [json.loads(l) for l in open(REPO / "data/tasks_val_tier1.jsonl") if l.strip()]
gen = [json.loads(l) for l in open(REPO / "data/tasks_val_general_60.jsonl") if l.strip()]

asserts = [t for t in val if t["domain"] == "python_assert"]
maths = [t for t in val if t["domain"] == "math_boxed"]
mcqs = [t for t in gen if t["domain"] == "mcq_choice"]

rng.shuffle(asserts)
rng.shuffle(maths)
rng.shuffle(mcqs)

picked = asserts[:10] + maths[:10] + mcqs[:10]
out = REPO / "data/audit/parity_tasks.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for t in picked:
        f.write(json.dumps(t, ensure_ascii=False) + "\n")
print(f"wrote {len(picked)} parity tasks -> {out}")
print("domains:", {d: sum(1 for t in picked if t['domain'] == d) for d in ('python_assert', 'math_boxed', 'mcq_choice')})
