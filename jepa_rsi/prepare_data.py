#!/usr/bin/env python3
"""Prepare verifiable coding/math task splits and Stage 0 verified reasoning traces.

Builds deterministic train/val task splits from real verifiable benchmarks:
  - EvalPlus MBPP+ v0.2.0 (378 tasks with base + plus unit tests)
  - EvalPlus HumanEval+ v0.1.10 (164 tasks with base + plus unit tests)
  - LiveCodeBench v6 (optional `--include-lcb`, stratified easy/medium/hard)
  - AIME 2025 (30 Olympiad math problems)

Optionally generates verified on-policy Qwen4-35B-A3B reasoning traces (`<think>...</think>`
+ code/answer) against an OpenAI-compatible server (e.g., local `glm53f-sm80 --drafter mtp
--mtp-k 2` running at 141 tok/s on RTX 5090) and verifies every trace with `verifier.py`.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import gzip
import json
import os
import pickle
import random
import sys
import time
import urllib.request
import zlib
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jepa_rsi.verifier import split_thinking, verify_task

MBPP_PLUS_URL = "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz"
HE_PLUS_URL = "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
LCB_V6_URL = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
AIME25_URL = "https://huggingface.co/datasets/math-ai/aime25/resolve/main/test.jsonl"

CODE_SYSTEM_PROMPT = (
    "You are an expert Python programmer. Think step by step about edge cases and "
    "algorithmic complexity, then output a complete, self-contained Python 3 solution "
    "inside a single ```python ... ``` block."
)

MATH_SYSTEM_PROMPT = (
    "You are an International Mathematical Olympiad gold medalist. Solve the problem "
    "carefully and rigorously, and put your final integer answer inside \\boxed{N}."
)


def _download(url: str, dst: str, timeout: int = 120) -> str:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    print(f"[data] Downloading {url} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4-jepa-rsi"})
    tmp = dst + ".part"
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dst)
    return dst


def _build_evalplus_test_code(row: Dict[str, Any], max_plus_inputs: int = 25) -> str:
    """Build a self-contained deterministic assertion harness for an EvalPlus row."""
    entry_point = row["entry_point"]
    canonical = row["canonical_solution"]
    prompt = row.get("prompt", "")
    atol = float(row.get("atol", 0.0) or 0.0)
    base_inputs = row.get("base_input", []) or []
    plus_inputs = (row.get("plus_input", []) or [])[:max_plus_inputs]
    all_inputs = base_inputs + plus_inputs

    # Fallback to row["test"] if base_input is missing
    if not all_inputs and row.get("test"):
        return f"{row['test']}\ncheck({entry_point})\n"

    # Build reference function in an isolated namespace and compare outputs
    ref_src = prompt + "\n" + canonical if f"def {entry_point}" not in canonical else canonical
    # For MBPP+, `row["prompt"]` is a natural language docstring, while `canonical_solution` has `def ...`
    if f"def {entry_point}" in canonical:
        ref_src = canonical
    harness = [
        "import copy, math",
        "_ref_ns = {}",
        f"exec({ref_src!r}, _ref_ns)",
        f"_ref_fn = _ref_ns[{entry_point!r}]",
        f"_cand_fn = globals()[{entry_point!r}]",
        f"_atol = {atol!r}",
        "def _eq(a, b):",
        "    if isinstance(a, float) and isinstance(b, float):",
        "        return math.isclose(a, b, rel_tol=1e-6, abs_tol=max(_atol, 1e-6))",
        "    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):",
        "        return all(_eq(x, y) for x, y in zip(a, b))",
        "    return a == b",
        f"_inputs = {all_inputs!r}",
        "for _idx, _args in enumerate(_inputs):",
        "    _exp = _ref_fn(*copy.deepcopy(_args))",
        "    _got = _cand_fn(*copy.deepcopy(_args))",
        "    assert _eq(_got, _exp), f'Mismatch on test {_idx}: args={_args!r}, exp={_exp!r}, got={_got!r}'",
    ]
    return "\n".join(harness)


def load_mbpp_plus(raw_dir: str) -> List[Dict[str, Any]]:
    path = _download(MBPP_PLUS_URL, os.path.join(raw_dir, "MbppPlus.jsonl.gz"))
    tasks = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ep = row["entry_point"]
            tasks.append(
                {
                    "task_id": f"mbpp/{row['task_id']}",
                    "source": "mbpp_plus",
                    "difficulty": "easy",
                    "domain": "python_assert",
                    "system_prompt": CODE_SYSTEM_PROMPT,
                    "prompt": (
                        f"Write a Python function named `{ep}` to solve the following task:\n\n"
                        f"{row['prompt'].strip()}\n\n"
                        f"Return the complete function inside a ```python ... ``` code block."
                    ),
                    "entry_point": ep,
                    "code_prefix": None,
                    "test_code": _build_evalplus_test_code(row),
                    "io_tests": None,
                    "ground_truth": None,
                    "canonical_solution": row["canonical_solution"],
                }
            )
    return tasks


def load_humaneval_plus(raw_dir: str) -> List[Dict[str, Any]]:
    path = _download(HE_PLUS_URL, os.path.join(raw_dir, "HumanEvalPlus.jsonl.gz"))
    tasks = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ep = row["entry_point"]
            tasks.append(
                {
                    "task_id": f"humaneval/{row['task_id']}",
                    "source": "humaneval_plus",
                    "difficulty": "medium",
                    "domain": "python_assert",
                    "system_prompt": CODE_SYSTEM_PROMPT,
                    "prompt": (
                        f"Complete the following Python function `{ep}` accurately, handling all edge cases:\n\n"
                        f"```python\n{row['prompt'].rstrip()}\n```\n\n"
                        f"Return the complete self-contained function (including imports and signature) "
                        f"inside a ```python ... ``` block."
                    ),
                    "entry_point": ep,
                    "code_prefix": row["prompt"],
                    "test_code": _build_evalplus_test_code(row),
                    "io_tests": None,
                    "ground_truth": None,
                    "canonical_solution": row["prompt"].rstrip() + "\n" + row["canonical_solution"],
                }
            )
    return tasks


def _decode_lcb_tests(raw_field: str) -> List[Dict[str, Any]]:
    if not raw_field:
        return []
    try:
        return json.loads(raw_field)
    except Exception:
        pass
    try:
        data = pickle.loads(zlib.decompress(base64.b64decode(raw_field.encode("utf-8"))))
        if isinstance(data, str):
            return json.loads(data)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def load_lcb_v6(raw_dir: str, per_diff: int = 40) -> List[Dict[str, Any]]:
    path = _download(LCB_V6_URL, os.path.join(raw_dir, "lcb_test6.jsonl"), timeout=240)
    buckets: Dict[str, List[Dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            diff = str(row.get("difficulty", "medium")).lower()
            if diff not in buckets or len(buckets[diff]) >= per_diff:
                continue
            tests = _decode_lcb_tests(row.get("public_test_cases", "")) + _decode_lcb_tests(
                row.get("private_test_cases", "")
            )
            if not tests:
                continue
            meta = row.get("metadata", {})
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            ep = meta.get("func_name") if isinstance(meta, dict) else None
            starter = row.get("starter_code", "") or ""
            prompt = row.get("question_content", "").strip()
            if starter.strip():
                prompt += f"\n\nStarter code:\n```python\n{starter.strip()}\n```"
            else:
                prompt += "\n\nRead input from standard input (stdin) and write the answer to stdout."
            buckets[diff].append(
                {
                    "task_id": f"lcb/{row.get('question_id', len(buckets[diff]))}",
                    "source": "livecodebench_v6",
                    "difficulty": diff,
                    "domain": "python_io",
                    "system_prompt": CODE_SYSTEM_PROMPT,
                    "prompt": prompt,
                    "entry_point": ep,
                    "code_prefix": None,
                    "test_code": None,
                    "io_tests": tests[:20],
                    "ground_truth": None,
                    "canonical_solution": None,
                }
            )
    return buckets["easy"] + buckets["medium"] + buckets["hard"]


def load_aime25(raw_dir: str) -> List[Dict[str, Any]]:
    path = _download(AIME25_URL, os.path.join(raw_dir, "aime25_test.jsonl"))
    tasks = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            q = row.get("problem") or row.get("question") or ""
            ans = str(row.get("answer", "")).strip()
            tasks.append(
                {
                    "task_id": f"aime25/{row.get('id', idx)}",
                    "source": "aime25",
                    "difficulty": "hard",
                    "domain": "math_boxed",
                    "system_prompt": MATH_SYSTEM_PROMPT,
                    "prompt": q.strip(),
                    "entry_point": None,
                    "code_prefix": None,
                    "test_code": None,
                    "io_tests": None,
                    "ground_truth": ans,
                    "canonical_solution": None,
                }
            )
    return tasks


def build_task_splits(
    out_dir: str,
    include_lcb: bool = False,
    lcb_per_diff: int = 40,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    all_tasks: List[Dict[str, Any]] = []
    all_tasks.extend(load_mbpp_plus(raw_dir))
    all_tasks.extend(load_humaneval_plus(raw_dir))
    all_tasks.extend(load_aime25(raw_dir))
    if include_lcb:
        all_tasks.extend(load_lcb_v6(raw_dir, per_diff=lcb_per_diff))

    # Stratified split by (source, difficulty)
    rng = random.Random(seed)
    by_stratum: Dict[tuple, List[Dict[str, Any]]] = {}
    for t in all_tasks:
        by_stratum.setdefault((t["source"], t["difficulty"]), []).append(t)

    train_tasks, val_tasks = [], []
    for key in sorted(by_stratum.keys()):
        items = list(by_stratum[key])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio)))
        val_tasks.extend(items[:n_val])
        train_tasks.extend(items[n_val:])

    rng.shuffle(train_tasks)
    rng.shuffle(val_tasks)

    train_path = os.path.join(out_dir, "tasks_train.jsonl")
    val_path = os.path.join(out_dir, "tasks_val.jsonl")
    for p, rows in [(train_path, train_tasks), (val_path, val_tasks)]:
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[data] Saved {len(train_tasks)} train tasks -> {train_path} | "
        f"{len(val_tasks)} val tasks -> {val_path}",
        flush=True,
    )
    return train_tasks, val_tasks


def _query_openai_chat(
    endpoint: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    timeout: int = 180,
) -> str:
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            reasoning = msg.get("reasoning_content") or ""
            content = msg.get("content") or ""
            if reasoning and "<think>" not in content:
                return f"<think>\n{reasoning.strip()}\n</think>\n{content.strip()}"
            return content
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed OpenAI chat request after 3 attempts: {last_err}")


def collect_verified_traces(
    tasks: List[Dict[str, Any]],
    out_path: str,
    endpoint: str,
    model_name: str = "qwen4-35b-a3b",
    rollouts_per_task: int = 4,
    max_tasks: int = 120,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    concurrency: int = 2,
) -> None:
    """Collect on-policy verified Qwen4 reasoning traces via local MTP server."""
    done_keys = set()
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_keys.add((rec["task_id"], rec["rollout_idx"]))

    jobs = []
    for task in tasks[:max_tasks]:
        for r_idx in range(rollouts_per_task):
            if (task["task_id"], r_idx) not in done_keys:
                jobs.append((task, r_idx))

    print(
        f"[traces] Collecting {len(jobs)} rollouts ({len(done_keys)} cached) from {endpoint} ({model_name})...",
        flush=True,
    )

    n_pass = 0
    n_total = 0
    t0 = time.perf_counter()

    def _run_one(job):
        task, r_idx = job
        comp = _query_openai_chat(
            endpoint=endpoint,
            model_name=model_name,
            system_prompt=task["system_prompt"],
            user_prompt=task["prompt"],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        vres = verify_task(task, comp)
        think, ans = split_thinking(comp)
        return {
            "task_id": task["task_id"],
            "source": task["source"],
            "difficulty": task["difficulty"],
            "domain": task["domain"],
            "rollout_idx": r_idx,
            "system_prompt": task["system_prompt"],
            "prompt": task["prompt"],
            "completion": comp,
            "think_text": think,
            "answer_text": ans,
            "passed": vres.passed,
            "reward": vres.reward,
            "error": vres.error,
        }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            for rec in pool.map(_run_one, jobs):
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                n_total += 1
                n_pass += int(rec["passed"])
                if n_total % 10 == 0 or n_total == len(jobs):
                    dt = time.perf_counter() - t0
                    print(
                        f"[traces] {n_total}/{len(jobs)} | pass={n_pass}/{n_total} "
                        f"({100*n_pass/max(n_total,1):.1f}%) | {dt:.1f}s",
                        flush=True,
                    )


def collect_verified_traces_pytorch(
    tasks: List[Dict[str, Any]],
    out_path: str,
    model_dir: str = "models/Qwen4-35B-A3B-GPTQ-Int4",
    rollouts_per_task: int = 4,
    max_tasks: int = 80,
    max_tokens: int = 640,
    temperature: float = 0.7,
    reasoning_effort: str = "low",
) -> None:
    """Collect exact on-policy verified Qwen4 reasoning traces using batched PyTorch decode."""
    import torch
    from jepa_rsi.qwen4_loader import decode_qwen4_completion, format_qwen4_chat_prompt, load_qwen4_gptq_int4
    from jepa_rsi.verifier import batch_verify

    done_tasks = {}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_tasks.setdefault(rec["task_id"], set()).add(rec["rollout_idx"])

    pending_tasks = [
        t for t in tasks[:max_tasks] if len(done_tasks.get(t["task_id"], set())) < rollouts_per_task
    ]
    print(
        f"[traces-pt] Collecting {len(pending_tasks)} tasks x {rollouts_per_task} rollouts "
        f"(reasoning_effort={reasoning_effort}, max_tokens={max_tokens})...",
        flush=True,
    )
    if not pending_tasks:
        return

    model, tokenizer = load_qwen4_gptq_int4(model_dir=model_dir, device="cuda:0", verbose=True)
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n_pass = 0
    n_total = 0
    t0 = time.perf_counter()

    with open(out_path, "a", encoding="utf-8") as out_f, torch.no_grad():
        for t_idx, task in enumerate(pending_tasks, start=1):
            have = done_tasks.get(task["task_id"], set())
            missing_idxs = [i for i in range(rollouts_per_task) if i not in have]
            bs = len(missing_idxs)

            prompt_text = format_qwen4_chat_prompt(
                system_prompt=task["system_prompt"],
                user_prompt=task["prompt"],
                reasoning_effort=reasoning_effort,
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0").expand(bs, -1).contiguous()
            gen = model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=max_tokens,
                do_sample=(temperature > 0),
                temperature=max(temperature, 1e-5),
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )

            comps = []
            for row in gen:
                c_ids = row[len(prompt_ids) :].tolist()
                comps.append(decode_qwen4_completion(tokenizer, c_ids))

            v_results = batch_verify([task] * bs, comps)
            task_pass = 0
            for r_idx, comp, vres in zip(missing_idxs, comps, v_results):
                think, ans = split_thinking(comp)
                rec = {
                    "task_id": task["task_id"],
                    "source": task["source"],
                    "difficulty": task["difficulty"],
                    "domain": task["domain"],
                    "rollout_idx": r_idx,
                    "system_prompt": task["system_prompt"],
                    "prompt": task["prompt"],
                    "reasoning_effort": reasoning_effort,
                    "completion": comp,
                    "think_text": think,
                    "answer_text": ans,
                    "passed": vres.passed,
                    "reward": vres.reward,
                    "error": vres.error,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                task_pass += int(vres.passed)
                n_pass += int(vres.passed)
                n_total += 1
            out_f.flush()

            dt = time.perf_counter() - t0
            print(
                f"[traces-pt] task {t_idx:3d}/{len(pending_tasks)} ({task['task_id']:22s}) "
                f"| task_pass={task_pass}/{bs} | total={n_pass}/{n_total} ({100*n_pass/max(n_total,1):.1f}%) "
                f"| {dt:.1f}s",
                flush=True,
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare verifiable Qwen4 JEPA-RSI tasks and traces.")
    p.add_argument("--out-dir", default="data")
    p.add_argument("--include-lcb", action="store_true", help="Also download LiveCodeBench v6 (~134 MB)")
    p.add_argument("--lcb-per-diff", type=int, default=40)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--collect-traces", action="store_true", help="Generate verified on-policy traces")
    p.add_argument("--backend", choices=["pytorch", "server"], default="pytorch")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--reasoning-effort", default="low", choices=["off", "low", "high", "xhigh"])
    p.add_argument("--endpoint", default="http://127.0.0.1:8000")
    p.add_argument("--model-name", default="qwen4-35b-a3b")
    p.add_argument("--rollouts-per-task", type=int, default=4)
    p.add_argument("--max-tasks", type=int, default=80)
    p.add_argument("--max-tokens", type=int, default=640)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--concurrency", type=int, default=2)
    args = p.parse_args()

    train_tasks, _ = build_task_splits(
        out_dir=args.out_dir,
        include_lcb=args.include_lcb,
        lcb_per_diff=args.lcb_per_diff,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    if args.collect_traces:
        out_path = os.path.join(args.out_dir, "warmstart_traces.jsonl")
        if args.backend == "pytorch":
            collect_verified_traces_pytorch(
                tasks=train_tasks,
                out_path=out_path,
                model_dir=args.model_dir,
                rollouts_per_task=args.rollouts_per_task,
                max_tasks=args.max_tasks,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
            )
        else:
            collect_verified_traces(
                tasks=train_tasks,
                out_path=out_path,
                endpoint=args.endpoint,
                model_name=args.model_name,
                rollouts_per_task=args.rollouts_per_task,
                max_tasks=args.max_tasks,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                concurrency=args.concurrency,
            )


if __name__ == "__main__":
    main()
