#!/usr/bin/env python3
"""Fast, apples-to-apples Basalt NVFP4 evaluator (260 tok/s) using the exact same `verify_task()`."""

from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.stage1_basalt_grpo import (
    DEFAULT_BASALT_BIN,
    DEFAULT_BASALT_SCRIPT,
    _auto_detect_model,
    _basalt_generate_one,
)
from jepa_rsi.matilda_graders import verify_matilda_task as verify_task


def _basalt_ctl(action: str, pack: str, args: argparse.Namespace) -> None:
    env = os.environ.copy()
    env["Q4_ENGINE_BIN"] = args.basalt_bin
    env["Q4_PACK_FILE"] = pack
    env["Q4_HOST"] = "127.0.0.1"
    env["Q4_PORT"] = str(args.port)
    env["Q4_VISION"] = "off"
    env["Q4_PARALLEL"] = "1"
    subprocess.run([args.basalt_script, action], env=env, check=(action == "start"))


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a standalone .basalt pack on any JSONL task suite.")
    p.add_argument("--pack", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--tasks-val", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--max-tasks", type=int, default=0)
    p.add_argument("--reasoning-effort", default="auto", choices=["off", "low", "high", "xhigh", "auto"])
    p.add_argument("--low-tokens", type=int, default=1536)
    p.add_argument("--high-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--basalt-bin", default=DEFAULT_BASALT_BIN)
    p.add_argument("--basalt-script", default=DEFAULT_BASALT_SCRIPT)
    args = p.parse_args()

    tasks = [json.loads(l) for l in open(args.tasks_val, "r", encoding="utf-8") if l.strip()]
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]

    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    by_src = collections.defaultdict(lambda: [0, 0])
    passed_tot = 0

    try:
        _basalt_ctl("start", args.pack, args)
        api_base = f"http://127.0.0.1:{args.port}/v1"
        model_name = _auto_detect_model(api_base)
        for i, task in enumerate(tasks, start=1):
            eff = str(task.get("reasoning_effort") or task.get("recommended_effort") or "low") if args.reasoning_effort == "auto" else args.reasoning_effort
            max_tok = args.high_tokens if eff in ("high", "xhigh") else args.low_tokens
            comp, http_err = _basalt_generate_one(
                api_base=api_base,
                model_name=model_name,
                task=task,
                reasoning_effort=eff,
                max_tokens=max_tok,
                temperature=args.temperature,
                top_p=1.0 if args.temperature == 0.0 else 0.95,
            )
            vr = verify_task(task, comp) if not http_err else None
            ok = int(bool(vr and vr.passed))
            err = http_err or (vr.error if vr else "empty")
            passed_tot += ok
            src = str(task.get("source", "unknown"))
            by_src[src][0] += ok
            by_src[src][1] += 1
            records.append({"task_id": task["task_id"], "source": src, "effort": eff, "passed": ok, "error": err[:200]})
            if i % 10 == 0 or i == len(tasks):
                print(
                    f"[eval-basalt {args.label or Path(args.pack).stem} {i:3d}/{len(tasks)}] "
                    f"acc={passed_tot/i*100:.2f}% ({passed_tot}/{i}) | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    finally:
        _basalt_ctl("stop", args.pack, args)

    summary = {
        "label": args.label or Path(args.pack).stem,
        "pack": args.pack,
        "num_tasks": len(tasks),
        "pass@1": round(passed_tot / max(1, len(tasks)), 4),
        "by_source": {k: {"n": v[1], "passed": v[0], "pass@1": round(v[0] / v[1], 4)} for k, v in sorted(by_src.items())},
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(f"[eval-basalt] DONE: {summary}", flush=True)


if __name__ == "__main__":
    main()
