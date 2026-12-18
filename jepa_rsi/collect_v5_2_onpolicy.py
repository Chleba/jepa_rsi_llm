#!/usr/bin/env python3
"""100% On-Policy Distillation, Difficulty-Sweet-Spot Filtering & v5.2 Corpus Assembly.

Runs against a local Basalt NVFP4 server (~260 tok/s) to:
  1. Roll out up to K=3 on-policy completions per task in `data/v5_2_new_tasks.jsonl`.
  2. Verify every rollout deterministically (`jepa_rsi.verifier.verify_task`).
  3. Bank clean passing trajectories into `data/v5_2_distill_verified.jsonl` (100% on-policy SFT!).
  4. Bank pass+fail pairs into `data/v5_2_distill_traces.jsonl` (detached JEPA verifier!).
  5. Filter GRPO curriculum `data/tasks_train_v5_2_grpo.jsonl` to prioritize the 25–75%
     pass-rate sweet spot (1/3 or 2/3 passes, plus selected 0/3 hard targets), skipping
     trivial 3/3 tasks that yield zero GRPO advantage!
  6. Assemble `data/verified_sft_v5_2.jsonl` (strictly 100% on-policy, zero external-model
     completions, zero eval leakage!).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from jepa_rsi.stage1_basalt_grpo import _reconstruct_completion
from jepa_rsi.verifier import split_thinking, verify_task


def _call_basalt(
    api_base: str,
    model_name: str,
    task: Dict[str, Any],
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    reasoning_effort: str,
    timeout_s: float = 180.0,
) -> Tuple[str, Optional[str]]:
    url = api_base.rstrip("/") + "/chat/completions"
    msgs = []
    if task.get("system_prompt"):
        msgs.append({"role": "system", "content": task["system_prompt"]})
    msgs.append({"role": "user", "content": task["prompt"]})
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
    }
    if reasoning_effort and reasoning_effort != "off":
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0].get("message") or {}
        return _reconstruct_completion(msg), None
    except Exception as e:
        return "", str(e)


def _distill_budget(task: Dict[str, Any]) -> Tuple[str, int]:
    src = str(task.get("source", ""))
    if src in ("deepmath_hard", "numina_olympiad", "zebralogic_train"):
        return "high", 2560
    if src in ("3d_graphics_robotics_code", "cad_3d_code", "glsl_shader", "rust_systems"):
        return "low", 1792
    return "low", 1280


def run_distill_and_filter(args: argparse.Namespace) -> None:
    tasks = [json.loads(l) for l in open(args.tasks_in, "r", encoding="utf-8") if l.strip()]
    out_sft = Path(args.out_sft)
    out_traces = Path(args.out_traces)
    out_stats = Path(args.out_stats)
    out_sft.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_stats.is_file():
        for l in open(out_stats, "r", encoding="utf-8"):
            if l.strip():
                done_ids.add(json.loads(l)["task_id"])

    todo = [t for t in tasks if t["task_id"] not in done_ids]
    print(f"[v5.2-distill] total={len(tasks)} | done={len(done_ids)} | todo={len(todo)} | K={args.k_samples}", flush=True)
    if not todo:
        return

    with urllib.request.urlopen(args.api_base.rstrip("/") + "/models", timeout=15) as resp:
        model_name = str(json.loads(resp.read().decode("utf-8"))["data"][0]["id"])
    print(f"[v5.2-distill] Connected to {args.api_base} | model={model_name}", flush=True)

    t0 = time.perf_counter()
    sft_added = 0
    sweet_spot = 0

    with (
        open(out_sft, "a", encoding="utf-8") as fsft,
        open(out_traces, "a", encoding="utf-8") as ftr,
        open(out_stats, "a", encoding="utf-8") as fst,
    ):
        for idx, task in enumerate(todo, start=1):
            effort, max_tok = _distill_budget(task)
            passes: List[Tuple[str, int]] = []
            fails: List[str] = []

            for k in range(args.k_samples):
                temp = 0.45 if k == 0 else 0.85
                comp, err = _call_basalt(
                    api_base=args.api_base,
                    model_name=model_name,
                    task=task,
                    max_tokens=max_tok,
                    temperature=temp,
                    top_p=0.95,
                    top_k=20,
                    reasoning_effort=effort,
                )
                if err or not comp:
                    fails.append("")
                    continue
                vr = verify_task(task, comp, timeout_s=8.0)
                if vr.passed:
                    passes.append((comp, len(comp)))
                else:
                    fails.append(comp)
                ftr.write(json.dumps({
                    "task_id": task["task_id"],
                    "source": task["source"],
                    "domain": task["domain"],
                    "reasoning_effort": effort,
                    "system_prompt": task.get("system_prompt", ""),
                    "prompt": task["prompt"],
                    "completion": comp,
                    "passed": bool(vr.passed),
                    "error": vr.error,
                }, ensure_ascii=False) + "\n")

            n_pass = len(passes)
            # Pick shortest clean passing completion for SFT (fights verbosity / truncation!)
            if passes:
                passes.sort(key=lambda x: x[1])
                best_comp = passes[0][0]
                if len(best_comp) <= 6400:
                    fsft.write(json.dumps({
                        "task_id": task["task_id"],
                        "source": task["source"],
                        "domain": task["domain"],
                        "reasoning_effort": effort,
                        "system_prompt": task.get("system_prompt", ""),
                        "prompt": task["prompt"],
                        "completion": best_comp,
                    }, ensure_ascii=False) + "\n")
                    sft_added += 1

            if 0 < n_pass < args.k_samples:
                sweet_spot += 1

            fst.write(json.dumps({
                "task_id": task["task_id"],
                "source": task["source"],
                "n_pass": n_pass,
                "k": args.k_samples,
            }) + "\n")
            fsft.flush(); ftr.flush(); fst.flush()

            if idx % 25 == 0 or idx == len(todo):
                el = time.perf_counter() - t0
                eta = (len(todo) - idx) / max(idx / max(el, 1e-3), 1e-6) / 60.0
                print(
                    f"[v5.2-distill {idx:4d}/{len(todo)}] {task['source']:24s} | "
                    f"sft_ok={sft_added} | sweet_spot={sweet_spot} | {el/60:.1f}m elapsed | ETA {eta:.1f}m",
                    flush=True,
                )


def assemble_v52(args: argparse.Namespace) -> None:
    """Assemble 100% on-policy `verified_sft_v5_2.jsonl`, `tasks_train_v5_2_grpo.jsonl`, & `v5_2_traces_combined.jsonl`."""
    rng = random.Random(5252)

    # 1. Assemble 100% On-Policy SFT corpus: v5.1 base SFT (1,387) + new v5.2 on-policy SFT + visual3d SFT
    sft_rows: List[Dict[str, Any]] = []
    seen_sft: set = set()
    for p in [
        _REPO_ROOT / "data/verified_sft_v5_1.jsonl",
        Path(args.out_sft),
        _REPO_ROOT / "data/v5_2_visual3d_sft.jsonl",
    ]:
        if not p.is_file():
            continue
        for ln in open(p, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            key = (r.get("task_id"), r.get("source"))
            if key in seen_sft:
                continue
            # Keep repairs concise per hard-won AGENTS.md rule
            if r.get("source") == "self_repair" and len(r.get("completion", "")) > 3600:
                continue
            seen_sft.add(key)
            sft_rows.append(r)

    out_sft_all = _REPO_ROOT / "data/verified_sft_v5_2.jsonl"
    with open(out_sft_all, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sft_cnt = collections.Counter(r["source"] for r in sft_rows)
    print(f"[v5.2-assemble] SFT corpus -> {out_sft_all} ({len(sft_rows)} 100% on-policy rows)")
    print(f"  SFT breakdown: {dict(sorted(sft_cnt.items()))}")

    # 2. Assemble Difficulty-Filtered GRPO task pool!
    # Keep: (a) ALL sweet-spot tasks (0 < n_pass < K) from v5_2_new_tasks.jsonl
    #       (b) Hard 0/K tasks on priority gap-closing/3D/math sources (up to cap per source)
    #       (c) Core high-value coding/3D/math tasks from data/tasks_train_v5.jsonl
    stats_map: Dict[str, Dict[str, Any]] = {}
    if Path(args.out_stats).is_file():
        for ln in open(args.out_stats, "r", encoding="utf-8"):
            if ln.strip():
                st = json.loads(ln)
                stats_map[st["task_id"]] = st

    new_tasks = [json.loads(l) for l in open(args.tasks_in, "r", encoding="utf-8") if l.strip()]
    grpo_tasks: List[Dict[str, Any]] = []
    seen_grpo: set = set()
    zero_pass_cap = collections.Counter()

    # Priority: sweet-spot tasks FIRST!
    for t in new_tasks:
        tid = t["task_id"]
        st = stats_map.get(tid)
        if not st:
            continue
        np_, k_ = int(st["n_pass"]), int(st["k"])
        src = t["source"]
        if 0 < np_ < k_:
            grpo_tasks.append(t)
            seen_grpo.add(tid)
        elif np_ == 0 and zero_pass_cap[src] < 18 and src in (
            "deepmath_hard", "numina_olympiad", "finqa_train", "ifeval_rlvr",
            "zebralogic_train", "3d_graphics_robotics_code", "cad_3d_code", "glsl_shader", "rust_systems",
        ):
            grpo_tasks.append(t)
            seen_grpo.add(tid)
            zero_pass_cap[src] += 1

    # Add curated core tasks from tasks_train_v5.jsonl (3D, Three.js, GLSL, Rust, LiveCodeBench, MBPP+, Math)
    v5_tasks_path = _REPO_ROOT / "data/tasks_train_v5.jsonl"
    if v5_tasks_path.is_file():
        v5_by_src: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for ln in open(v5_tasks_path, "r", encoding="utf-8"):
            if ln.strip():
                t = json.loads(ln)
                if t["task_id"] not in seen_grpo:
                    v5_by_src[t["source"]].append(t)
        keep_quotas = {
            "3d_threejs_verified": 45,
            "3d_graphics_robotics_code": 30,
            "3d_spatial_rotation": 30,
            "glsl_shader": 35,
            "rust_systems": 35,
            "mbpp_plus": 40,
            "livecodebench_v6": 40,
            "math_l45": 35,
        }
        for src, q in keep_quotas.items():
            arr = v5_by_src.get(src, [])
            rng.shuffle(arr)
            for t in arr[:q]:
                grpo_tasks.append(t)
                seen_grpo.add(t["task_id"])

    out_grpo = _REPO_ROOT / "data/tasks_train_v5_2_grpo.jsonl"
    with open(out_grpo, "w", encoding="utf-8") as f:
        for t in grpo_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    grpo_cnt = collections.Counter(t["source"] for t in grpo_tasks)
    print(f"[v5.2-assemble] Difficulty-filtered GRPO pool -> {out_grpo} ({len(grpo_tasks)} tasks)")
    print(f"  GRPO breakdown: {dict(sorted(grpo_cnt.items()))}")

    # 3. Combine JEPA traces (v5 traces + new v5.2 traces)
    out_tr_all = _REPO_ROOT / "data/v5_2_traces_combined.jsonl"
    n_tr = 0
    with open(out_tr_all, "w", encoding="utf-8") as fout:
        for p in [_REPO_ROOT / "data/v5_traces_combined.jsonl", Path(args.out_traces)]:
            if not p.is_file():
                continue
            for ln in open(p, "r", encoding="utf-8"):
                if ln.strip():
                    fout.write(ln)
                    n_tr += 1
    print(f"[v5.2-assemble] Combined JEPA traces -> {out_tr_all} ({n_tr} traces)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--distill-and-filter", action="store_true")
    p.add_argument("--assemble-v52", action="store_true")
    p.add_argument("--api-base", default="http://127.0.0.1:8080/v1")
    p.add_argument("--tasks-in", default="data/v5_2_new_tasks.jsonl")
    p.add_argument("--out-sft", default="data/v5_2_distill_verified.jsonl")
    p.add_argument("--out-traces", default="data/v5_2_distill_traces.jsonl")
    p.add_argument("--out-stats", default="data/v5_2_distill_stats.jsonl")
    p.add_argument("--k-samples", type=int, default=3)
    args = p.parse_args()

    if args.distill_and_filter:
        run_distill_and_filter(args)
    if args.assemble_v52:
        assemble_v52(args)


if __name__ == "__main__":
    main()
