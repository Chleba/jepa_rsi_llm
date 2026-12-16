#!/usr/bin/env python3
"""Phase 1C: High-effort verified rejection sampling / teacher distillation for Tier 1.

Collects 100%-sandbox-verified `<think>...</think>` reasoning traces on hard algorithms
and Olympiad math (`livecodebench_v6`, `aime24`, `aime25`, `math_l45`) from
`data/tasks_train_tier1.jsonl` (strictly zero val leakage!).

Supports two inference backends (never modifies any base model weights):
  - `--backend openai`  (recommended: local Basalt Qwen4-35B-A3B-NVFP4 at 100+ tok/s,
                         or any OpenAI-compatible frontier teacher API)
  - `--backend pytorch` (local PyTorch Qwen4 with `fla` + `causal_conv1d`)

Outputs:
  - `--out-verified` (`data/tier1_distill_verified.jsonl`): ONLY verified passing traces
    (up to `--keep-per-task` shortest clean traces per task) -> feed directly into
    `jepa_rsi/build_verified_sft.py --extra-distill-jsonl`.
  - `--out-traces` (`data/tier1_traces_all.jsonl`): ALL verified pass + fail rollouts
    -> feed into Contrastive Tangent JEPA + Detached Verifier + Reranker calibration.

Fully resumable: re-running skips tasks that already have `--keep-per-task` passing traces.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.qwen4_loader import decode_qwen4_completion, format_qwen4_chat_prompt
from jepa_rsi.verifier import batch_verify, split_thinking, verify_task


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def _reconstruct_completion(msg: Dict[str, Any]) -> str:
    """Reconstruct `<think>...</think>\\nanswer` whether server splits `reasoning_content` or not."""
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if reasoning and "</think>" not in content:
        if content:
            return f"<think>\n{reasoning}\n</think>\n{content}"
        return f"<think>\n{reasoning}"
    return content


def _openai_generate_one(
    api_base: str,
    api_key: str,
    model_name: str,
    task: Dict[str, Any],
    reasoning_effort: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout_s: float = 300.0,
) -> Tuple[str, Optional[str]]:
    """Call OpenAI-compatible `/chat/completions` once; returns `(completion, error_or_None)`."""
    url = api_base.rstrip("/") + "/chat/completions"
    messages = []
    if task.get("system_prompt"):
        messages.append({"role": "system", "content": task["system_prompt"]})
    messages.append({"role": "user", "content": task["prompt"]})

    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if reasoning_effort and reasoning_effort != "off":
        payload["reasoning_effort"] = reasoning_effort

    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choice = body["choices"][0]
        msg = choice.get("message") or {}
        return _reconstruct_completion(msg), None
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        return "", f"HTTP {e.code}: {err_body}"
    except Exception as e:
        return "", str(e)


def _auto_detect_openai_model(api_base: str, api_key: str) -> str:
    url = api_base.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models reported by {url}")
    return str(models[0]["id"])


def run_openai_backend(
    args: argparse.Namespace,
    todo_tasks: List[Dict[str, Any]],
    existing_pass_counts: Dict[str, int],
    verified_fp,
    traces_fp,
) -> Tuple[int, int]:
    api_key = args.api_key
    if not api_key and args.api_key_file and Path(args.api_key_file).is_file():
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()

    model_name = args.openai_model or _auto_detect_openai_model(args.api_base, api_key)
    print(
        f"[distill-openai] Endpoint={args.api_base} | model={model_name} | "
        f"effort={args.reasoning_effort} | max_tokens={args.max_tokens} | "
        f"n_samples={args.n_samples} | workers={args.workers}",
        flush=True,
    )

    n_solved_tasks = 0
    n_admitted = 0
    t0 = time.perf_counter()

    for idx, task in enumerate(todo_tasks, start=1):
        tid = task["task_id"]
        already = existing_pass_counts.get(tid, 0)
        need = max(0, args.keep_per_task - already)
        if need == 0:
            continue

        kept_cands: List[Tuple[int, int, str, float]] = []
        seen_text = set()
        remaining_budget = args.n_samples
        batch_sz = max(1, min(args.workers, remaining_budget))
        n_tried = 0
        n_passed_total = 0

        while remaining_budget > 0 and len(kept_cands) < need:
            cur_k = min(batch_sz, remaining_budget)
            with concurrent.futures.ThreadPoolExecutor(max_workers=cur_k) as pool:
                futs = [
                    pool.submit(
                        _openai_generate_one,
                        args.api_base,
                        api_key,
                        model_name,
                        task,
                        args.reasoning_effort,
                        args.max_tokens,
                        args.temperature,
                        args.top_p,
                        args.request_timeout,
                    )
                    for _ in range(cur_k)
                ]
                results = [f.result() for f in futs]

            comps = []
            for comp, err in results:
                if err:
                    print(f"  [warn] {tid}: API error: {err}", flush=True)
                    continue
                if comp:
                    comps.append(comp)

            if comps:
                vrs = batch_verify([task] * len(comps), comps, max_workers=min(8, len(comps)))
                for comp, vr in zip(comps, vrs):
                    n_tried += 1
                    trace_row = {
                        "task_id": tid,
                        "source": task["source"],
                        "domain": task["domain"],
                        "system_prompt": task["system_prompt"],
                        "prompt": task["prompt"],
                        "reasoning_effort": args.reasoning_effort,
                        "teacher": model_name,
                        "completion": comp,
                        "passed": bool(vr.passed),
                        "reward": float(vr.reward),
                        "error": vr.error,
                        "elapsed_s": round(vr.elapsed_s, 3),
                    }
                    traces_fp.write(json.dumps(trace_row, ensure_ascii=False) + "\n")
                    if vr.passed:
                        n_passed_total += 1
                        key = comp.strip()
                        if key not in seen_text:
                            seen_text.add(key)
                            has_think = 0 if "</think>" in comp else 1
                            kept_cands.append((has_think, len(comp), comp, vr.elapsed_s))
                traces_fp.flush()

            remaining_budget -= cur_k
            # If we got `need` clean traces with closed </think>, stop early!
            clean_count = sum(1 for h, _, _, _ in kept_cands if h == 0)
            if clean_count >= need:
                break

        if kept_cands:
            kept_cands.sort(key=lambda x: (x[0], x[1]))
            chosen = kept_cands[:need]
            for _, _, comp, el in chosen:
                ver_row = {
                    "task_id": tid,
                    "source": task["source"],
                    "domain": task["domain"],
                    "reasoning_effort": args.reasoning_effort,
                    "teacher": model_name,
                    "completion": comp,
                    "passed": True,
                    "reward": 1.0,
                    "elapsed_s": round(el, 3),
                }
                verified_fp.write(json.dumps(ver_row, ensure_ascii=False) + "\n")
                n_admitted += 1
            verified_fp.flush()
            n_solved_tasks += 1

        dt_s = time.perf_counter() - t0
        print(
            f"[distill {idx:3d}/{len(todo_tasks)}] {tid:28s} ({task['source']:16s}) | "
            f"pass={n_passed_total}/{n_tried} | kept={min(len(kept_cands), need)} | "
            f"solved_so_far={n_solved_tasks}/{idx} | {dt_s:.1f}s",
            flush=True,
        )

    return n_solved_tasks, n_admitted


def run_pytorch_backend(
    args: argparse.Namespace,
    todo_tasks: List[Dict[str, Any]],
    existing_pass_counts: Dict[str, int],
    verified_fp,
    traces_fp,
) -> Tuple[int, int]:
    import torch
    from jepa_rsi.qwen4_loader import load_qwen4_gptq_int4

    model, tokenizer = load_qwen4_gptq_int4(model_dir=args.model_dir, device="cuda:0", verbose=True)
    if args.lora_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora_dir)
        print(f"[distill-pt] Attached LoRA from {args.lora_dir}", flush=True)
    model.eval()

    teacher_tag = f"pytorch-qwen4-{args.reasoning_effort}"
    n_solved_tasks = 0
    n_admitted = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        for idx, task in enumerate(todo_tasks, start=1):
            tid = task["task_id"]
            already = existing_pass_counts.get(tid, 0)
            need = max(0, args.keep_per_task - already)
            if need == 0:
                continue

            prompt_text = format_qwen4_chat_prompt(
                system_prompt=task["system_prompt"],
                user_prompt=task["prompt"],
                reasoning_effort=args.reasoning_effort,
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

            kept_cands: List[Tuple[int, int, str, float]] = []
            seen_text = set()
            remaining_budget = args.n_samples
            n_tried = 0
            n_passed_total = 0

            while remaining_budget > 0 and len(kept_cands) < need:
                bs = min(args.batch_size, remaining_budget)
                inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0").expand(bs, -1).contiguous()
                gen = model.generate(
                    input_ids=inp,
                    attention_mask=torch.ones_like(inp),
                    max_new_tokens=args.max_tokens,
                    do_sample=(args.temperature > 0),
                    temperature=max(args.temperature, 1e-5),
                    top_p=args.top_p,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
                comps = [decode_qwen4_completion(tokenizer, row[len(prompt_ids) :].tolist()) for row in gen]
                vrs = batch_verify([task] * len(comps), comps, max_workers=min(8, len(comps)))

                for comp, vr in zip(comps, vrs):
                    n_tried += 1
                    trace_row = {
                        "task_id": tid,
                        "source": task["source"],
                        "domain": task["domain"],
                        "system_prompt": task["system_prompt"],
                        "prompt": task["prompt"],
                        "reasoning_effort": args.reasoning_effort,
                        "teacher": teacher_tag,
                        "completion": comp,
                        "passed": bool(vr.passed),
                        "reward": float(vr.reward),
                        "error": vr.error,
                        "elapsed_s": round(vr.elapsed_s, 3),
                    }
                    traces_fp.write(json.dumps(trace_row, ensure_ascii=False) + "\n")
                    if vr.passed:
                        n_passed_total += 1
                        key = comp.strip()
                        if key not in seen_text:
                            seen_text.add(key)
                            has_think = 0 if "</think>" in comp else 1
                            kept_cands.append((has_think, len(comp), comp, vr.elapsed_s))
                traces_fp.flush()

                remaining_budget -= bs
                clean_count = sum(1 for h, _, _, _ in kept_cands if h == 0)
                if clean_count >= need:
                    break

            if kept_cands:
                kept_cands.sort(key=lambda x: (x[0], x[1]))
                for _, _, comp, el in kept_cands[:need]:
                    ver_row = {
                        "task_id": tid,
                        "source": task["source"],
                        "domain": task["domain"],
                        "reasoning_effort": args.reasoning_effort,
                        "teacher": teacher_tag,
                        "completion": comp,
                        "passed": True,
                        "reward": 1.0,
                        "elapsed_s": round(el, 3),
                    }
                    verified_fp.write(json.dumps(ver_row, ensure_ascii=False) + "\n")
                    n_admitted += 1
                verified_fp.flush()
                n_solved_tasks += 1

            dt_s = time.perf_counter() - t0
            print(
                f"[distill {idx:3d}/{len(todo_tasks)}] {tid:28s} ({task['source']:16s}) | "
                f"pass={n_passed_total}/{n_tried} | kept={min(len(kept_cands), need)} | "
                f"solved_so_far={n_solved_tasks}/{idx} | {dt_s:.1f}s",
                flush=True,
            )

    return n_solved_tasks, n_admitted


def main() -> None:
    p = argparse.ArgumentParser(description="Collect verified high-effort Tier 1 distillation traces.")
    p.add_argument("--tasks-train", type=Path, default=Path("data/tasks_train_tier1.jsonl"))
    p.add_argument("--tasks-val", type=Path, default=Path("data/tasks_val_tier1.jsonl"))
    p.add_argument(
        "--sources",
        nargs="+",
        default=["livecodebench_v6", "aime24", "aime25", "math_l45"],
        help="Train sources to collect high-effort traces for.",
    )
    p.add_argument("--max-tasks", type=int, default=0, help="Optional cap on tasks to process (0 = all).")
    p.add_argument("--out-verified", type=Path, default=Path("data/tier1_distill_verified.jsonl"))
    p.add_argument("--out-traces", type=Path, default=Path("data/tier1_traces_all.jsonl"))
    p.add_argument("--n-samples", type=int, default=8, help="Max rollouts per task (pass@K budget).")
    p.add_argument("--keep-per-task", type=int, default=2, help="Verified traces to keep per task.")
    p.add_argument("--reasoning-effort", default="high", choices=["off", "low", "high", "xhigh"])
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--backend", choices=["openai", "pytorch"], default="openai")
    # OpenAI backend options
    p.add_argument("--api-base", default="http://127.0.0.1:8080/v1")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p.add_argument("--api-key-file", default="/home/chleba/Documents/basalt-qwen4/api_key")
    p.add_argument("--openai-model", default="", help="Auto-detected from /v1/models if empty.")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--request-timeout", type=float, default=300.0)
    # PyTorch backend options
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--lora-dir", default="")
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()

    train_tasks = _load_jsonl(args.tasks_train)
    val_ids = {r["task_id"] for r in _load_jsonl(args.tasks_val)}
    target_sources = set(args.sources)

    # Strict zero-leakage filter
    filtered = [t for t in train_tasks if t["source"] in target_sources and t["task_id"] not in val_ids]

    # Resumable accounting
    existing_verified = _load_jsonl(args.out_verified)
    existing_pass_counts = collections.Counter(r["task_id"] for r in existing_verified if r.get("passed", True))
    todo_all = [t for t in filtered if existing_pass_counts[t["task_id"]] < args.keep_per_task]
    already_done = len(filtered) - len(todo_all)
    todo = todo_all[: args.max_tasks] if args.max_tasks > 0 else todo_all

    print(
        f"[distill] Target tasks={len(filtered)} | already_done={already_done} | "
        f"todo={len(todo)} | by_source={dict(collections.Counter(t['source'] for t in todo))}",
        flush=True,
    )
    if not todo:
        print("[distill] Nothing left to collect!")
        return

    args.out_verified.parent.mkdir(parents=True, exist_ok=True)
    args.out_traces.parent.mkdir(parents=True, exist_ok=True)

    with (
        open(args.out_verified, "a", encoding="utf-8") as verified_fp,
        open(args.out_traces, "a", encoding="utf-8") as traces_fp,
    ):
        if args.backend == "openai":
            n_solved, n_admitted = run_openai_backend(args, todo, existing_pass_counts, verified_fp, traces_fp)
        else:
            n_solved, n_admitted = run_pytorch_backend(args, todo, existing_pass_counts, verified_fp, traces_fp)

    print(
        f"[distill] DONE! Newly solved tasks={n_solved}/{len(todo)}, newly admitted verified traces={n_admitted}",
        flush=True,
    )


if __name__ == "__main__":
    main()
