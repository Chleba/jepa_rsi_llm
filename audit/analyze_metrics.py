#!/usr/bin/env python3
"""Step 3 metrics (EVAL_PLAN §5): pass@1/pass@4, truncation, paired bootstrap CI, McNemar, Holm.

Reads results/audit/runs/<cell>/<model>/<suite>__<effort>__tok<tok>__s<seeds>.jsonl.
Writes results/audit/metrics.json and prints markdown tables.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "results", "audit")

PRIMARY = ["fresh_lcb_v6", "fresh_aime26", "fresh_bigcodebench", "fresh_math_l123"]
NONCODING = ["fresh_gpqa_diamond", "fresh_mmlu_pro", "fresh_bbh"]
OLD = ["old_104", "old_hard42", "old_general60", "old_3d55"]


def load_runs() -> Dict[tuple, List[dict]]:
    """-> {(cell, model, suite, effort, tok, seeds): [records]}"""
    out = defaultdict(list)
    for f in glob.glob(os.path.join(REPO, "results/audit/runs/*/*/*.jsonl")):
        parts = f.split(os.sep)
        cell, model = parts[-3], parts[-2]
        base = os.path.basename(f)[: -6]
        toks = seeds = effort = "?"
        for tag in base.split("__"):
            if tag.startswith("tok"):
                toks = tag[3:]
            elif tag.startswith("s") and tag[1:].replace("-", "").isdigit():
                seeds = tag[1:]
            elif tag in ("low", "high", "auto", "off", "xhigh"):
                effort = tag
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[(cell, model, base.split("__")[0], r.get("effort", effort), toks, seeds)].append(r)
    return out


def pass_at_1(recs: List[dict]) -> float:
    n = len(recs)
    return sum(1 for r in recs if r["verifier_passed_patched"]) / max(n, 1)


def task_seed_pass1(rows: List[dict]) -> Dict[tuple, float]:
    """{(task_id, seed): unbiased pass@1 (= mean of 4 samples)}"""
    by = defaultdict(list)
    for r in rows:
        by[(r["task_id"], r["seed"])].append(1.0 if r["verifier_passed_patched"] else 0.0)
    return {k: sum(v) / len(v) for k, v in by.items()}


def paired_stats(rows_a: List[dict], rows_b: List[dict], n_boot: int = 10000, seed: int = 12345):
    """A vs B paired per (task, seed) pass@1; bootstrap CI over tasks; McNemar on any-pass@4 flips."""
    pa = task_seed_pass1(rows_a)
    pb = task_seed_pass1(rows_b)
    tasks = sorted({t for t, _ in pa} & {t for t, _ in pb})
    if not tasks:
        return None
    per_task_a, per_task_b = [], []
    for t in tasks:
        va = [pa[(t, s)] for (tt, s) in pa if tt == t]
        vb = [pb[(t, s)] for (tt, s) in pb if tt == t]
        per_task_a.append(sum(va) / len(va))
        per_task_b.append(sum(vb) / len(vb))
    deltas = [a - b for a, b in zip(per_task_a, per_task_b)]
    mean_delta = sum(deltas) / len(deltas)
    rng = random.Random(seed)
    boots = []
    n = len(deltas)
    for _ in range(n_boot):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[min(n_boot - 1, int(0.975 * n_boot))]

    # McNemar on pass@4 (any-pass) per (task, seed)
    any_a, any_b = defaultdict(int), defaultdict(int)
    for r in rows_a:
        any_a[(r["task_id"], r["seed"])] |= 1 if r["verifier_passed_patched"] else 0
    for r in rows_b:
        any_b[(r["task_id"], r["seed"])] |= 1 if r["verifier_passed_patched"] else 0
    units = sorted(set(any_a) & set(any_b))
    b01 = sum(1 for u in units if any_a[u] > any_b[u])  # A pass, B fail
    b10 = sum(1 for u in units if any_a[u] < any_b[u])  # A fail, B pass
    # exact two-sided binomial McNemar
    n_disc = b01 + b10
    if n_disc > 0:
        from math import comb

        k = min(b01, b10)
        p_two = sum(comb(n_disc, i) for i in range(0, k + 1)) / 2 ** (n_disc - 1) if n_disc < 1020 else 0.0
        p_two = min(1.0, p_two)
    else:
        p_two = 1.0
    return {
        "n_tasks": len(tasks),
        "n_units": len(units),
        "mean_delta_pass1": round(mean_delta, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "pass1_a": round(sum(per_task_a) / len(per_task_a), 4),
        "pass1_b": round(sum(per_task_b) / len(per_task_b), 4),
        "mcnemar_b01": b01,
        "mcnemar_b10": b10,
        "mcnemar_p": round(p_two, 5),
    }


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, prev = {}, 0.0
    for i, (k, pv) in enumerate(items):
        adj_pv = min(1.0, (m - i) * pv)
        prev = max(prev, adj_pv)
        adj[k] = round(prev, 5)
    return adj


def suite_summary(rows: List[dict]) -> dict:
    by_ts = defaultdict(list)
    for r in rows:
        by_ts[(r["task_id"], r["seed"])].append(r)
    p1 = [pass_at_1(v) for v in by_ts.values()]
    p4 = [1.0 if any(r["verifier_passed_patched"] for r in v) else 0.0 for v in by_ts.values()]
    trunc = [1.0 if r.get("finish_reason") == "length" else 0.0 for r in rows]
    toks = [r.get("completion_tokens") or 0 for r in rows]
    return {
        "n_tasks": len({t for t, _ in by_ts}),
        "n_rollouts": len(rows),
        "pass@1": round(sum(p1) / len(p1), 4),
        "pass@4": round(sum(p4) / len(p4), 4),
        "truncation_rate": round(sum(trunc) / len(trunc), 4),
        "mean_completion_tokens": round(sum(toks) / len(toks), 1),
    }


def main() -> None:
    runs = load_runs()
    models = sorted({m for (_, m, _, _, _, _) in runs})
    print("models found:", models)
    report = {"suites": {}, "paired": {}, "claims": {}}

    # per (cell, model, suite) summaries
    for (cell, model, suite, effort, tok, seeds), rows in sorted(runs.items()):
        key = f"{cell}|{model}|{suite}|{effort}|tok{tok}|s{seeds}"
        report["suites"][key] = suite_summary(rows)

    # paired comparisons vs base within same cell/effort/tok/seeds
    cells = sorted({c for (c, _, _, _, _, _) in runs})
    for cell in cells:
        for (c, model, suite, effort, tok, seeds) in sorted(runs):
            if c != cell or model == "base":
                continue
            base_key = (cell, "base", suite, effort, tok, seeds)
            if base_key not in runs:
                continue
            st = paired_stats(runs[(c, model, suite, effort, tok, seeds)], runs[base_key])
            if st:
                report["paired"][f"{cell}|{model}|{suite}|{effort}|tok{tok}|s{seeds}"] = st

    # claims
    def pooled(rows_list):
        return [r for rows in rows_list for r in rows]

    for cell in cells:
        for model in [m for m in models if m != "base"]:
            # primary pooled
            prim_a = pooled([runs[(cell, model, s, e, t, sd)] for (c, m, s, e, t, sd) in runs if c == cell and m == model and s in PRIMARY])
            prim_b = pooled([runs[(cell, "base", s, e, t, sd)] for (c, m, s, e, t, sd) in runs if c == cell and m == "base" and s in PRIMARY])
            if prim_a and prim_b and len(prim_a) == len(prim_b):
                st = paired_stats(prim_a, prim_b)
                if st:
                    report["claims"][f"adapter_helps|{cell}|{model}|primary"] = st
            # non-coding pooled
            nc_a = pooled([runs[(cell, model, s, e, t, sd)] for (c, m, s, e, t, sd) in runs if c == cell and m == model and s in NONCODING])
            nc_b = pooled([runs[(cell, "base", s, e, t, sd)] for (c, m, s, e, t, sd) in runs if c == cell and m == "base" and s in NONCODING])
            if nc_a and nc_b and len(nc_a) == len(nc_b):
                st = paired_stats(nc_a, nc_b)
                if st:
                    report["claims"][f"noncoding|{cell}|{model}"] = st

    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    # markdown tables
    lines = ["# Step 3 Metrics (audit)", ""]
    lines.append("## Per-suite summaries")
    lines.append("| cell | model | suite | effort | tok | seeds | n_tasks | pass@1 | pass@4 | trunc% | mean_tok |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, s in sorted(report["suites"].items()):
        cell, model, suite, effort, tok, seeds = key.split("|")
        lines.append(
            f"| {cell} | {model} | {suite} | {effort} | {tok} | {seeds} | {s['n_tasks']} | "
            f"{100*s['pass@1']:.2f}% | {100*s['pass@4']:.2f}% | {100*s['truncation_rate']:.1f}% | {s['mean_completion_tokens']:.0f} |"
        )
    lines.append("")
    lines.append("## Paired differences (adapter - base), bootstrap 95% CI over tasks")
    lines.append("| cell | model | suite | effort | tok | seeds | d_pass@1 | CI95 | pass@1 a | pass@1 b | McNemar b01/b10 | p |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, s in sorted(report["paired"].items()):
        cell, model, suite, effort, tok, seeds = key.split("|")
        lines.append(
            f"| {cell} | {model} | {suite} | {effort} | {tok} | {seeds} | {100*s['mean_delta_pass1']:+.2f} | "
            f"[{100*s['ci95'][0]:+.2f}, {100*s['ci95'][1]:+.2f}] | {100*s['pass1_a']:.2f}% | {100*s['pass1_b']:.2f}% | "
            f"{s['mcnemar_b01']}/{s['mcnemar_b10']} | {s['mcnemar_p']} |"
        )
    lines.append("")
    lines.append("## Claims (pooled)")
    lines.append("| claim | cell | model | d_pass@1 | CI95 | McNemar | p |")
    lines.append("|---|---|---|---|---|---|---|")
    for key, s in sorted(report["claims"].items()):
        claim, cell, model = key.split("|")[:3]
        lines.append(
            f"| {claim} | {cell} | {model} | {100*s['mean_delta_pass1']:+.2f} | "
            f"[{100*s['ci95'][0]:+.2f}, {100*s['ci95'][1]:+.2f}] | {s['mcnemar_b01']}/{s['mcnemar_b10']} | {s['mcnemar_p']} |"
        )
    with open(os.path.join(OUT, "METRICS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    print(f"\nFull: results/audit/METRICS.md ({len(report['suites'])} suite cells, {len(report['paired'])} paired, {len(report['claims'])} claims)")


if __name__ == "__main__":
    main()
