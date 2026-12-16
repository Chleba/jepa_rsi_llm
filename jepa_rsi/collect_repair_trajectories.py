#!/usr/bin/env python3
"""Phase 4B: Multi-Turn Self-Repair & Reasoning-Step Trajectory Collector.

Builds the two training corpora required for v4 `IntactReasoningOperator`:
  1. `data/v4_step_trajectories.jsonl`:
     Deterministic paragraph/step segmentation of verified reasoning traces from
     `data/verified_sft_tier1.jsonl` labeled with the 8-action vocabulary (`0..7`).
  2. `data/v4_repair_pairs.jsonl` (verified `fail -> error -> pass` pairs) +
     `data/v4_repair_all.jsonl` (all attempted repairs, pass & fail, for Gate 4C
     repairability AUROC evaluation):
     Takes failed training traces from `data/tier1_traces_combined.jsonl`, feeds
     `(task, failed_attempt, deterministic_verifier_error)` to a local OpenAI-compatible
     Basalt server (e.g. `breadwen4-35b-a3b-NVFP4.basalt` at 260 tok/s — read-only!),
     samples up to `--n-repairs` Turn-2 corrections, and deterministically verifies
     every correction with `verify_task()`.

Strictly excludes ALL `task_id`s from:
  - `data/tasks_val.jsonl`
  - `data/tasks_val_tier1.jsonl`
  - `data/tasks_val_general.jsonl`

Resumable: re-running skips failed traces already attempted in `--out-repair-all`.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.intact_reasoning_jepa import (
    ACTION_NAMES,
    label_reasoning_step,
    segment_reasoning_trace,
)
from jepa_rsi.verifier import split_thinking, verify_task

VAL_FILES = (
    "data/tasks_val.jsonl",
    "data/tasks_val_tier1.jsonl",
    "data/tasks_val_general.jsonl",
    "data/tasks_val_3d.jsonl",
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_forbidden_val_ids(repo_root: Path) -> Set[str]:
    bad: Set[str] = set()
    for rel in VAL_FILES:
        for r in _load_jsonl(repo_root / rel):
            if "task_id" in r:
                bad.add(str(r["task_id"]))
    return bad


def _reconstruct_completion(msg: Dict[str, Any]) -> str:
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if reasoning and "</think>" not in content:
        if content:
            return f"<think>\n{reasoning}\n</think>\n{content}"
        return f"<think>\n{reasoning}"
    return content


def _auto_detect_model(api_base: str, api_key: str) -> str:
    url = api_base.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models reported by {url}")
    return str(models[0]["id"])


def _sanitize_verifier_error(err: str) -> str:
    """Strip hidden ground-truth answers (e.g. `,gt=248`) so repair requires genuine self-diagnosis!"""
    s = str(err or "verification_failed").strip()
    if s.startswith("mismatch:"):
        # e.g. `mismatch:pred=625,gt=248` -> `wrong_answer (previous answer 625 was incorrect)`
        pred = s.split(",gt=")[0].replace("mismatch:pred=", "").strip()
        return f"wrong_answer (previous final answer `{pred}` is incorrect; re-derive carefully from scratch)"
    # Also strip any incidental `gt=...` substring
    if "gt=" in s:
        s = s.split("gt=")[0].rstrip(",; ")
    return s


def _call_repair_turn(
    api_base: str,
    api_key: str,
    model_name: str,
    task: Dict[str, Any],
    failed_completion: str,
    verifier_error: str,
    reasoning_effort: str,
    max_tokens: int,
    temperature: float,
    timeout_s: float = 300.0,
) -> Tuple[str, Optional[str]]:
    """Request a Turn-2 self-repair completion from an OpenAI-compatible server."""
    url = api_base.rstrip("/") + "/chat/completions"
    messages: List[Dict[str, str]] = []
    if task.get("system_prompt"):
        messages.append({"role": "system", "content": task["system_prompt"]})
    messages.append({"role": "user", "content": task["prompt"]})
    # Keep failed attempt compact so Turn-2 has ample context budget
    failed_clipped = failed_completion[-6000:] if len(failed_completion) > 6000 else failed_completion
    messages.append({"role": "assistant", "content": failed_clipped})
    safe_err = _sanitize_verifier_error(verifier_error)
    repair_user = (
        f"Your previous attempt failed deterministic verification with error: {safe_err}.\n"
        "Diagnose the root cause concisely inside <think>, then output a corrected complete solution."
    )
    messages.append({"role": "user", "content": repair_user})

    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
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
        msg = (body["choices"][0].get("message") or {})
        return _reconstruct_completion(msg), None
    except urllib.error.HTTPError as e:
        return "", f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:300]}"
    except Exception as e:
        return "", str(e)


def build_step_trajectories(
    sft_path: Path,
    out_path: Path,
    forbidden_ids: Set[str],
    max_steps: int = 6,
) -> int:
    """Segment verified SFT traces into `(segment_text, action_id)` step trajectories."""
    rows = _load_jsonl(sft_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    action_hist = collections.Counter()
    written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            tid = str(r.get("task_id", ""))
            if not tid or tid in forbidden_ids:
                continue
            comp = str(r.get("completion", "")).strip()
            if not comp:
                continue
            steps = segment_reasoning_trace(comp, max_steps=max_steps)
            if len(steps) < 2:
                continue
            for _, a in steps:
                action_hist[ACTION_NAMES[a]] += 1
            rec = {
                "task_id": tid,
                "source": r.get("source", ""),
                "reasoning_effort": r.get("reasoning_effort", "low"),
                "system_prompt": r.get("system_prompt", ""),
                "prompt": r.get("prompt", ""),
                "completion": comp,
                "steps": [{"text": txt, "action_id": aid, "action_name": ACTION_NAMES[aid]} for txt, aid in steps],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    print(
        f"[v4-steps] Wrote {written} segmented step trajectories -> {out_path}\n"
        f"[v4-steps] Action distribution: {dict(action_hist)}",
        flush=True,
    )
    return written


def collect_repairs(args: argparse.Namespace, forbidden_ids: Set[str]) -> None:
    repo_root = Path(_REPO_ROOT)
    # Build lookup of full training task definitions (contains test_cases / ground_truth)
    task_map: Dict[str, Dict[str, Any]] = {}
    for rel in ("data/tasks_train.jsonl", "data/tasks_train_tier1.jsonl", "data/tasks_train_3d.jsonl"):
        for t in _load_jsonl(repo_root / rel):
            tid = str(t["task_id"])
            if tid not in forbidden_ids:
                task_map[tid] = t

    # Gather failed traces from train-only pool (at most 2 distinct failed attempts per task)
    raw_traces = _load_jsonl(Path(args.traces_jsonl))
    for extra in (args.extra_traces_jsonl or []):
        raw_traces.extend(_load_jsonl(Path(extra)))
    failed_candidates: List[Dict[str, Any]] = []
    per_task_fail: Dict[str, int] = collections.Counter()
    for tr in raw_traces:
        if tr.get("passed"):
            continue
        tid = str(tr.get("task_id", ""))
        if not tid or tid in forbidden_ids or tid not in task_map:
            continue
        comp = str(tr.get("completion", "")).strip()
        if not comp:
            continue
        if per_task_fail[tid] >= args.max_fails_per_task:
            continue
        per_task_fail[tid] += 1
        failed_candidates.append(tr)

    # 3-way balance across Code, Math, and 3D so all 3 domains get rich self-repair pairs!
    code_fails = [r for r in failed_candidates if str(r.get("source", "")) in ("humaneval_plus", "mbpp_plus", "livecodebench_v6")]
    d3_fails = [r for r in failed_candidates if str(r.get("source", "")).startswith("3d_")]
    math_fails = [r for r in failed_candidates if str(r.get("source", "")) not in ("humaneval_plus", "mbpp_plus", "livecodebench_v6") and not str(r.get("source", "")).startswith("3d_")]
    interleaved: List[Dict[str, Any]] = []
    for i in range(max(len(code_fails), len(math_fails), len(d3_fails))):
        if i < len(code_fails):
            interleaved.append(code_fails[i])
        if i < len(math_fails):
            interleaved.append(math_fails[i])
        if i < len(d3_fails):
            interleaved.append(d3_fails[i])
    if args.max_failed_traces > 0:
        interleaved = interleaved[: args.max_failed_traces]

    out_pairs = Path(args.out_repair_pairs)
    out_all = Path(args.out_repair_all)
    out_pairs.parent.mkdir(parents=True, exist_ok=True)

    done_keys: Set[str] = set()
    existing_pairs = 0
    for r in _load_jsonl(out_all):
        done_keys.add(f"{r['task_id']}::{r.get('fail_rollout_idx', 0)}")
    for _ in _load_jsonl(out_pairs):
        existing_pairs += 1

    api_key = args.api_key
    if not api_key and args.api_key_file and Path(args.api_key_file).is_file():
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    model_name = args.openai_model or _auto_detect_model(args.api_base, api_key)

    print(
        f"[v4-repair] Endpoint={args.api_base} | model={model_name} | "
        f"candidates={len(interleaved)} (code={len(code_fails)}, math={len(math_fails)}, 3d={len(d3_fails)}) | "
        f"already_done={len(done_keys)} | existing_pairs={existing_pairs} | target_pairs={args.target_pairs}",
        flush=True,
    )

    n_pairs = existing_pairs
    n_attempted = 0
    t0 = time.perf_counter()

    with open(out_pairs, "a", encoding="utf-8") as fp_pairs, open(out_all, "a", encoding="utf-8") as fp_all:
        for idx, tr in enumerate(interleaved, start=1):
            if args.target_pairs > 0 and n_pairs >= args.target_pairs:
                print(f"[v4-repair] Reached target_pairs={args.target_pairs}! Stopping cleanly.", flush=True)
                break
            tid = str(tr["task_id"])
            ridx = int(tr.get("rollout_idx", 0))
            key = f"{tid}::{ridx}"
            if key in done_keys:
                continue

            task = task_map[tid]
            err = _sanitize_verifier_error(str(tr.get("error") or "wrong_answer"))
            effort = str(tr.get("reasoning_effort") or task.get("reasoning_effort") or "high")
            max_tok = args.max_tokens_high if effort == "high" else args.max_tokens_low

            repaired_ok = False
            best_repair: Optional[Dict[str, Any]] = None
            last_repair_err = ""
            attempts_meta = []

            for k in range(args.n_repairs):
                temp = 0.25 if k == 0 else args.temperature
                comp2, http_err = _call_repair_turn(
                    api_base=args.api_base,
                    api_key=api_key,
                    model_name=model_name,
                    task=task,
                    failed_completion=str(tr["completion"]),
                    verifier_error=err,
                    reasoning_effort=effort,
                    max_tokens=max_tok,
                    temperature=temp,
                )
                if http_err:
                    last_repair_err = http_err
                    attempts_meta.append({"attempt": k, "passed": False, "error": http_err})
                    continue

                vr = verify_task(task, comp2)
                attempts_meta.append({"attempt": k, "passed": bool(vr.passed), "error": vr.error})
                if vr.passed:
                    repaired_ok = True
                    think2, ans2 = split_thinking(comp2)
                    repair_action = label_reasoning_step(think2 or comp2, is_final_answer=False, prev_error=err)
                    best_repair = {
                        "task_id": tid,
                        "source": task.get("source", tr.get("source", "")),
                        "domain": task.get("domain", tr.get("domain", "")),
                        "reasoning_effort": effort,
                        "fail_rollout_idx": ridx,
                        "system_prompt": task.get("system_prompt", ""),
                        "prompt": task["prompt"],
                        "failed_completion": str(tr["completion"]),
                        "failed_error": err,
                        "repair_action_id": repair_action,
                        "repair_action_name": ACTION_NAMES[repair_action],
                        "repair_completion": comp2,
                        "repair_think": think2,
                        "repair_answer": ans2,
                        "repair_attempt_idx": k,
                        "repair_steps": [
                            {"text": txt, "action_id": aid, "action_name": ACTION_NAMES[aid]}
                            for txt, aid in segment_reasoning_trace(comp2, max_steps=6)
                        ],
                    }
                    break
                last_repair_err = vr.error

            summary_rec = {
                "task_id": tid,
                "source": task.get("source", tr.get("source", "")),
                "domain": task.get("domain", tr.get("domain", "")),
                "reasoning_effort": effort,
                "fail_rollout_idx": ridx,
                "system_prompt": task.get("system_prompt", ""),
                "prompt": task["prompt"],
                "failed_completion": str(tr["completion"]),
                "failed_error": err,
                "repairable": bool(repaired_ok),
                "n_attempts": len(attempts_meta),
                "last_error": "" if repaired_ok else last_repair_err,
            }
            fp_all.write(json.dumps(summary_rec, ensure_ascii=False) + "\n")
            fp_all.flush()

            if repaired_ok and best_repair is not None:
                fp_pairs.write(json.dumps(best_repair, ensure_ascii=False) + "\n")
                fp_pairs.flush()
                n_pairs += 1

            n_attempted += 1
            if n_attempted % 5 == 0 or repaired_ok:
                elapsed = time.perf_counter() - t0
                print(
                    f"[v4-repair] [{idx}/{len(interleaved)}] {tid} ({task.get('source')}) "
                    f"err={err[:35]!r} -> {'REPAIRED' if repaired_ok else 'UNREPAIRED'} | "
                    f"total_pairs={n_pairs} | elapsed={elapsed:.0f}s",
                    flush=True,
                )

    print(f"[v4-repair] DONE: total verified repair pairs={n_pairs} (this run attempted={n_attempted})", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4B: Collect v4 step trajectories & verified self-repair pairs.")
    p.add_argument("--sft-jsonl", type=str, default="data/verified_sft_tier1.jsonl")
    p.add_argument("--traces-jsonl", type=str, default="data/tier1_traces_combined.jsonl")
    p.add_argument("--extra-traces-jsonl", type=str, nargs="*", default=[])
    p.add_argument("--out-steps", type=str, default="data/v4_step_trajectories.jsonl")
    p.add_argument("--out-repair-pairs", type=str, default="data/v4_repair_pairs.jsonl")
    p.add_argument("--out-repair-all", type=str, default="data/v4_repair_all.jsonl")
    p.add_argument("--steps-only", action="store_true", help="Only build segmented step trajectories (CPU, <1s).")
    p.add_argument("--api-base", type=str, default="http://127.0.0.1:8080/v1")
    p.add_argument("--api-key", type=str, default="")
    p.add_argument("--api-key-file", type=str, default="/home/chleba/Documents/basalt-qwen4/api_key")
    p.add_argument("--openai-model", type=str, default="")
    p.add_argument("--n-repairs", type=int, default=3)
    p.add_argument("--max-fails-per-task", type=int, default=2)
    p.add_argument("--max-failed-traces", type=int, default=320)
    p.add_argument("--target-pairs", type=int, default=180)
    p.add_argument("--max-tokens-low", type=int, default=1024)
    p.add_argument("--max-tokens-high", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.7)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    forbidden_ids = _load_forbidden_val_ids(Path(_REPO_ROOT))
    print(f"[v4-4B] Loaded {len(forbidden_ids)} strictly excluded validation task IDs.", flush=True)
    build_step_trajectories(Path(args.sft_jsonl), Path(args.out_steps), forbidden_ids)
    if not args.steps_only:
        collect_repairs(args, forbidden_ids)


if __name__ == "__main__":
    main()
