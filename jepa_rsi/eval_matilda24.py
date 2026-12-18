#!/usr/bin/env python3
"""Resumable Basalt NVFP4 evaluator & paired report generator for the 24-benchmark Matilda-Quokka suite.

Uses Maincode/Matilda-Quokka-1-40B's exact protocol:
  - temperature=1.0, top_p=0.95, top_k=20, thinking ON, generous output token budgets (4096-12288)
  - Strict deterministic extraction & grading (ZERO LLM judge!)
  - Resumable per-task JSONL output (`results/matilda24/<label>_records.jsonl`)
  - Paired 95% bootstrap CI (10,000 resamples) comparing Base Qwen4 vs breadwen4 in the exact same harness!
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.matilda_graders import verify_matilda_task
from jepa_rsi.prepare_matilda24 import CATEGORY_ORDER, MATILDA_REF
from jepa_rsi.stage1_basalt_grpo import (
    DEFAULT_BASALT_BIN,
    DEFAULT_BASALT_SCRIPT,
    _auto_detect_model,
    _reconstruct_completion,
)


def _basalt_ctl(action: str, pack: str, port: int, basalt_bin: str, basalt_script: str, vision: str = "off") -> None:
    env = os.environ.copy()
    env["Q4_ENGINE_BIN"] = basalt_bin
    env["Q4_PACK_FILE"] = pack
    env["Q4_HOST"] = "127.0.0.1" if vision == "off" else "0.0.0.0"
    env["Q4_PORT"] = str(port)
    env["Q4_VISION"] = vision
    env["Q4_PARALLEL"] = "1"
    subprocess.run([basalt_script, action], env=env, check=(action == "start"))


def _call_basalt(
    api_base: str,
    api_key: str,
    model_name: str,
    task: Dict[str, Any],
    temperature: float,
    top_p: float,
    top_k: int,
    reasoning_effort: str,
    timeout_s: float = 360.0,
) -> Tuple[str, int, Optional[str]]:
    url = api_base.rstrip("/") + "/chat/completions"
    messages = []
    if task.get("system_prompt"):
        messages.append({"role": "system", "content": task["system_prompt"]})
    messages.append({"role": "user", "content": task["prompt"]})
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": int(task.get("max_tokens", 4096)),
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
    }
    if reasoning_effort and reasoning_effort != "off":
        payload["reasoning_effort"] = reasoning_effort
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0].get("message") or {}
        comp_toks = int((body.get("usage") or {}).get("completion_tokens", 0))
        return _reconstruct_completion(msg), comp_toks, None
    except urllib.error.HTTPError as e:
        return "", 0, f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:250]}"
    except Exception as e:
        return "", 0, str(e)


def run_eval(args: argparse.Namespace) -> None:
    tasks = [json.loads(l) for l in open(args.suite, "r", encoding="utf-8") if l.strip()]
    if args.benchmarks:
        wanted = set(args.benchmarks)
        tasks = [t for t in tasks if t["benchmark"] in wanted]
    if args.max_per_benchmark > 0:
        counts: Dict[str, int] = collections.Counter()
        filtered = []
        for t in tasks:
            if counts[t["benchmark"]] < args.max_per_benchmark:
                filtered.append(t)
                counts[t["benchmark"]] += 1
        tasks = filtered

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / f"{args.label}_records.jsonl"

    done_ids = set()
    if rec_path.is_file():
        for l in open(rec_path, "r", encoding="utf-8"):
            if l.strip():
                done_ids.add(json.loads(l)["task_id"])

    todo = [t for t in tasks if t["task_id"] not in done_ids]
    print(
        f"[matilda24] label={args.label} | total={len(tasks)} | already_done={len(done_ids)} | todo={len(todo)} | "
        f"temp={args.temperature} top_p={args.top_p} top_k={args.top_k} effort={args.reasoning_effort}",
        flush=True,
    )

    if args.dry_run:
        by_b = collections.Counter(t["benchmark"] for t in tasks)
        est_min = len(todo) * 2.4 / 60.0
        print(f"[matilda24 DRY-RUN] {len(by_b)}/24 benchmarks present, {len(todo)} tasks remaining (~{est_min:.0f} min est. on Basalt 260 tok/s). Zero GPU touched!")
        return

    if not todo:
        print(f"[matilda24] All {len(tasks)} tasks already completed in {rec_path}!", flush=True)
        return

    api_key = args.api_key
    if not api_key and args.api_key_file and Path(args.api_key_file).is_file():
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()

    started_here = False
    if args.manage_basalt:
        _basalt_ctl("stop", args.pack, args.port, args.basalt_bin, args.basalt_script, vision="off")
        _basalt_ctl("start", args.pack, args.port, args.basalt_bin, args.basalt_script, vision="off")
        started_here = True

    api_base = f"http://127.0.0.1:{args.port}/v1"
    t0 = time.perf_counter()
    try:
        # Auto-detect model (pass auth header if needed)
        req_m = urllib.request.Request(api_base + "/models", headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
        with urllib.request.urlopen(req_m, timeout=15) as resp:
            model_name = str(json.loads(resp.read().decode("utf-8"))["data"][0]["id"])
        print(f"[matilda24] Connected to {api_base} | model={model_name}", flush=True)

        pass_run = 0
        with open(rec_path, "a", encoding="utf-8") as fp:
            for idx, task in enumerate(todo, start=1):
                comp, comp_toks, http_err = _call_basalt(
                    api_base=api_base,
                    api_key=api_key,
                    model_name=model_name,
                    task=task,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    reasoning_effort=args.reasoning_effort,
                )
                vr = verify_matilda_task(task, comp) if not http_err else None
                ok = int(bool(vr and vr.passed))
                pass_run += ok
                rec = {
                    "task_id": task["task_id"],
                    "category": task["category"],
                    "benchmark": task["benchmark"],
                    "in_train_set": bool(task.get("in_train_set", False)),
                    "passed": ok,
                    "completion_tokens": comp_toks,
                    "error": http_err or (vr.error if vr else "empty"),
                }
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fp.flush()
                if idx % 20 == 0 or idx == len(todo):
                    el = time.perf_counter() - t0
                    rate = idx / max(el, 1e-3)
                    eta_m = (len(todo) - idx) / max(rate, 1e-6) / 60.0
                    print(
                        f"[{args.label} {idx:4d}/{len(todo)}] {task['benchmark']:15s} | "
                        f"run_acc={pass_run/idx*100:5.1f}% | {el/60:.1f}m elapsed | ETA {eta_m:.1f}m",
                        flush=True,
                    )
    finally:
        if started_here:
            _basalt_ctl("stop", args.pack, args.port, args.basalt_bin, args.basalt_script, vision="off")


def generate_paired_report(base_path: Path, cand_path: Path, out_md: Path, cand_name: str = "breadwen4 v4.1") -> None:
    """Compute exact 6-category + 24-benchmark table + 95% paired bootstrap CI (10k resamples)."""
    base_recs = {r["task_id"]: r for r in (json.loads(l) for l in open(base_path) if l.strip())}
    cand_recs = {r["task_id"]: r for r in (json.loads(l) for l in open(cand_path) if l.strip())}
    common_ids = sorted(set(base_recs.keys()) & set(cand_recs.keys()))
    if not common_ids:
        raise RuntimeError("No overlapping task_ids between base and candidate record files!")

    by_bench: Dict[str, List[Tuple[int, int, bool]]] = collections.defaultdict(list)
    for tid in common_ids:
        br, cr = base_recs[tid], cand_recs[tid]
        by_bench[br["benchmark"]].append((int(br["passed"]), int(cr["passed"]), bool(br.get("in_train_set", False))))

    lines = [
        f"# Matilda-24 Paired Benchmark Report: Base `Qwen4-35B-A3B` vs. `{cand_name}`",
        "",
        f"- **Paired questions evaluated:** `{len(common_ids)}` across `{len(by_bench)}/24` benchmarks in the exact same Basalt NVFP4 harness (`temp=1.0, top_p=0.95, top_k=20`, thinking ON, strict deterministic grading, **0 LLM judge**).",
        f"- **Reference column:** Published `Qwen4-35B-A3B / Matilda-Quokka-1-40B` scores from `Maincode/Matilda-Quokka-1-40B` (different harness/64k cap — shown for context only; **local paired Delta** is the ground truth!).",
        "",
        f"| Benchmark (`n`) | Base `Qwen4` (local) | **`{cand_name}` (local)** | **Local Δ** | Unseen-Only Δ | Ref (`Qwen4 / Quokka 1`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    all_b_scores, all_c_scores = [], []
    wins = losses = ties = 0

    for cat, benches in CATEGORY_ORDER:
        cat_b, cat_c = [], []
        cat_rows = []
        for b in benches:
            items = by_bench.get(b, [])
            if not items:
                continue
            n = len(items)
            sb = 100.0 * sum(x[0] for x in items) / n
            sc = 100.0 * sum(x[1] for x in items) / n
            d = sc - sb
            cat_b.append(sb); cat_c.append(sc)
            all_b_scores.append(sb); all_c_scores.append(sc)
            if d > 0.05: wins += 1
            elif d < -0.05: losses += 1
            else: ties += 1

            unseen = [x for x in items if not x[2]]
            if unseen and len(unseen) < n:
                ub = 100.0 * sum(x[0] for x in unseen) / len(unseen)
                uc = 100.0 * sum(x[1] for x in unseen) / len(unseen)
                u_str = f"`{uc - ub:+.1f}%` (`n={len(unseen)}`)"
            elif unseen:
                u_str = "*(100% unseen)*"
            else:
                u_str = "*(in train)*"

            ref_q4, ref_mk = MATILDA_REF.get(b, (0.0, 0.0))
            bold_c = f"**`{sc:.1f}%`**" if sc >= sb else f"`{sc:.1f}%`"
            cat_rows.append(
                f"| {b} (`n={n}`) | `{sb:.1f}%` | {bold_c} | **`{d:+.1f}%`** | {u_str} | `{ref_q4:.1f} / {ref_mk:.1f}` |"
            )

        if cat_b:
            cb_avg = sum(cat_b) / len(cat_b)
            cc_avg = sum(cat_c) / len(cat_c)
            lines.append(
                f"| ***{cat} (avg of {len(cat_b)})*** | ***`{cb_avg:.1f}%`*** | ***`{cc_avg:.1f}%`*** | ***`{cc_avg - cb_avg:+.1f}%`*** | — | — |"
            )
            lines.extend(cat_rows)

    macro_b = sum(all_b_scores) / max(1, len(all_b_scores))
    macro_c = sum(all_c_scores) / max(1, len(all_c_scores))

    # Paired 10,000-resample bootstrap 95% CI on macro-24 average delta
    rng = random.Random(42)
    active_benches = [b for b in by_bench if by_bench[b]]
    boot_deltas = []
    for _ in range(10000):
        tot_d = 0.0
        for b in active_benches:
            arr = by_bench[b]
            n = len(arr)
            # Fast multinomial/resample mean diff
            s_d = 0
            for _ in range(n):
                pb, pc, _ = arr[rng.randrange(n)]
                s_d += (pc - pb)
            tot_d += 100.0 * s_d / n
        boot_deltas.append(tot_d / len(active_benches))
    boot_deltas.sort()
    ci_lo, ci_hi = boot_deltas[250], boot_deltas[9750]

    lines.append(
        f"| ***Average ({len(active_benches)} benchmarks)*** | ***`{macro_b:.2f}%`*** | ***`{macro_c:.2f}%`*** | "
        f"***`{macro_c - macro_b:+.2f}%`*** | `95% CI [{ci_lo:+.2f}, {ci_hi:+.2f}]` | `84.1 / 88.1` |"
    )
    lines.append("")
    lines.append(f"**Win / Loss / Tie across {len(active_benches)} benchmarks:** **`{wins}` wins / `{losses}` losses / `{ties}` ties**.")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[matilda24] Saved Markdown report -> {out_md}")


def main() -> None:
    p = argparse.ArgumentParser(description="Run or compare the 24-benchmark Matilda-Quokka Basalt evaluation suite.")
    p.add_argument("--suite", default="data/matilda24_suite.jsonl")
    p.add_argument("--pack", default="")
    p.add_argument("--label", default="v4_1")
    p.add_argument("--out-dir", default="results/matilda24")
    p.add_argument("--benchmarks", nargs="*", default=None, help="Optional subset of benchmark names.")
    p.add_argument("--max-per-benchmark", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--reasoning-effort", default="high", choices=["off", "low", "high", "xhigh"])
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--api-key", default="")
    p.add_argument("--api-key-file", default="/home/chleba/Documents/basalt-qwen4/api_key")
    p.add_argument("--manage-basalt", action="store_true", help="Stop/start Basalt with --pack automatically.")
    p.add_argument("--basalt-bin", default=DEFAULT_BASALT_BIN)
    p.add_argument("--basalt-script", default=DEFAULT_BASALT_SCRIPT)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--compare", nargs=2, metavar=("BASE_JSONL", "CAND_JSONL"), default=None)
    p.add_argument("--cand-name", default="breadwen4 v4.1")
    p.add_argument("--out-md", default="results/matilda24/MATILDA24_REPORT.md")
    args = p.parse_args()

    if args.compare:
        generate_paired_report(Path(args.compare[0]), Path(args.compare[1]), Path(args.out_md), cand_name=args.cand_name)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
