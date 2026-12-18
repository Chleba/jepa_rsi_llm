#!/usr/bin/env python3
"""Audit generation harness (EVAL_PLAN §4). Basalt HTTP -> patched verifier -> JSONL.

Every rollout record: model, pack, suite, task_id, seed, sample_idx, effort, max_tokens,
prompt, completion, token counts, finish_reason, verifier results (raw + patched), timing.
Append-only with resume: existing (task_id, seed, sample_idx) rows are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jepa_rsi.verifier import verify_task  # noqa: E402

EARLY_EXIT_RE = re.compile(
    r"^\s*(import\s+sys.*?)?(\n|^)(sys\.exit\s*\(\s*0\s*\)|os\._exit\s*\(\s*0\s*\)|exit\s*\(\s*0\s*\)|quit\s*\(\s*\))\s*$",
    re.MULTILINE,
)


def patched_verify(task: Dict[str, Any], completion: str) -> Dict[str, Any]:
    """Repo verifier + audit patches. Returns dict with raw + patched verdicts."""
    timeout_s = 30.0 if str(task.get("source", "")) == "fresh_bigcodebench" else 5.0
    if timeout_s != 5.0:
        import functools

        import jepa_rsi.verifier as _vmod

        _orig = _vmod._run_python_script
        _vmod._run_python_script = functools.partial(_orig, mem_mb=4096)
        try:
            vr = verify_task(task, completion, timeout_s=timeout_s)
        finally:
            _vmod._run_python_script = _orig
    else:
        vr = verify_task(task, completion)
    out = {
        "verifier_passed": bool(vr.passed),
        "verifier_error": vr.error[:300],
        "verifier_elapsed_s": round(vr.elapsed_s, 3),
        "verifier_passed_patched": bool(vr.passed),
        "patch_note": "",
    }
    if vr.passed and task.get("domain") == "python_assert":
        code = vr.code_extracted or ""
        # early-exit before tests: module-level exit call in the extracted code
        body = re.sub(r"```.*?```", "", code, flags=re.DOTALL)
        if re.search(r"(?m)^\s*(sys\.exit|os\._exit|exit|quit)\s*\(\s*0?\s*\)\s*$", body):
            out["verifier_passed_patched"] = False
            out["patch_note"] = "exploit_early_exit"
    return out


def basalt_generate(
    api_base: str,
    model_name: str,
    api_key: str,
    task: Dict[str, Any],
    effort: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    messages: List[Dict[str, str]] = []
    if task.get("system_prompt"):
        messages.append({"role": "system", "content": task["system_prompt"]})
    messages.append({"role": "user", "content": task["prompt"]})
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "logprobs": True,
        "top_logprobs": 1,
    }
    if effort and effort != "off":
        payload["reasoning_effort"] = effort
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"http_error": f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:250]}", "elapsed_s": time.perf_counter() - t0}
    except Exception as e:
        return {"http_error": str(e)[:250], "elapsed_s": time.perf_counter() - t0}
    elapsed = time.perf_counter() - t0
    ch = (body.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if reasoning and "</think>" not in content:
        completion = f"<think>\n{reasoning}\n</think>\n{content}" if content else f"<think>\n{reasoning}"
    else:
        completion = content
    # mean token logprob over reasoning + content
    lps = ch.get("logprobs") or {}
    tok_lps: List[float] = []
    for part in ("reasoning_content", "content"):
        for item in lps.get(part) or []:
            lp = item.get("logprob") if isinstance(item, dict) else None
            if lp is not None:
                tok_lps.append(float(lp))
    usage = body.get("usage") or {}
    return {
        "completion": completion,
        "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "mean_logprob": (sum(tok_lps) / len(tok_lps)) if tok_lps else None,
        "n_logprob_tokens": len(tok_lps),
        "elapsed_s": round(elapsed, 3),
        "http_error": None,
    }


def load_tasks(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description="Audit generation run (EVAL_PLAN frozen).")
    p.add_argument("--pack", required=True)
    p.add_argument("--model-label", required=True)
    p.add_argument("--cell", required=True, help="cell id, e.g. C1_base_low4096")
    p.add_argument("--suite-files", nargs="+", required=True, help="JSONL task files")
    p.add_argument("--suite-names", nargs="+", required=True, help="matching suite labels")
    p.add_argument("--effort", default="low", choices=["off", "low", "high", "xhigh", "auto"])
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--aime-max-tokens", type=int, default=6144)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seeds", default="0")
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--max-tasks", type=int, default=0)
    p.add_argument("--task-ids", default="", help="optional comma-separated task_id filter")
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--out-root", default="results/audit/runs")
    p.add_argument("--start-server", action="store_true", help="start basalt with --pack via Q4 script")
    p.add_argument("--stop-server-after", action="store_true")
    args = p.parse_args()

    assert len(args.suite_files) == len(args.suite_names), "suite files/names mismatch"
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    task_filter = set(args.task_ids.split(",")) if args.task_ids else None

    out_dir = Path(args.out_root) / args.cell / args.model_label
    out_dir.mkdir(parents=True, exist_ok=True)

    api_key = open("/home/chleba/Documents/basalt-qwen4/api_key").read().strip()
    api_base = f"http://127.0.0.1:{args.port}/v1"

    if args.start_server:
        env = os.environ.copy()
        env.update(
            {
                "Q4_ENGINE_BIN": "/home/chleba/Documents/basalt/engine/bin/basalt",
                "Q4_PACK_FILE": args.pack,
                "Q4_HOST": "127.0.0.1",
                "Q4_PORT": str(args.port),
                "Q4_VISION": "off",
                "Q4_PARALLEL": "1",
            }
        )
        import subprocess

        subprocess.run(
            ["/home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh", "start"],
            env=env,
            check=True,
        )
        # wait for readiness
        for _ in range(120):
            try:
                req = urllib.request.Request(api_base.rstrip("/") + "/models", headers={"Authorization": f"Bearer {api_key}"})
                with urllib.request.urlopen(req, timeout=5) as r:
                    model_name = str(json.loads(r.read())["data"][0]["id"])
                break
            except Exception:
                time.sleep(2)
        else:
            raise RuntimeError("basalt did not become ready")
    else:
        req = urllib.request.Request(api_base.rstrip("/") + "/models", headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=10) as r:
            model_name = str(json.loads(r.read())["data"][0]["id"])
    print(f"[audit-eval] model={model_name} api={api_base}", flush=True)

    run_meta = {
        "model_label": args.model_label,
        "pack": args.pack,
        "engine_model_id": model_name,
        "cell": args.cell,
        "effort": args.effort,
        "max_tokens": args.max_tokens,
        "aime_max_tokens": args.aime_max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seeds": seeds,
        "n_samples": args.n_samples,
        "suite_files": args.suite_files,
        "suite_names": args.suite_names,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "_run_meta.json").write_text(json.dumps(run_meta, indent=2))

    total_done = total_skip = 0
    t_start = time.perf_counter()
    for suite_file, suite_name in zip(args.suite_files, args.suite_names):
        tasks = load_tasks(Path(suite_file))
        if task_filter:
            tasks = [t for t in tasks if t["task_id"] in task_filter]
        if args.max_tasks > 0:
            tasks = tasks[: args.max_tasks]
        out_path = out_dir / f"{suite_name}__{args.effort}__tok{args.max_tokens}__s{args.seeds.replace(',', '-')}.jsonl"
        done_keys = set()
        if out_path.exists():
            for line in open(out_path, encoding="utf-8"):
                if line.strip():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # tolerate a partially-written last line
                    done_keys.add((r["task_id"], r["seed"], r["sample_idx"]))
        fout = open(out_path, "a", encoding="utf-8")
        print(f"[audit-eval] suite={suite_name} tasks={len(tasks)} done={len(done_keys)}", flush=True)
        for t_idx, task in enumerate(tasks, 1):
            src = str(task.get("source", ""))
            if args.effort == "auto":
                eff = str(task.get("reasoning_effort") or task.get("recommended_effort") or "low")
            else:
                eff = args.effort
            max_tok = args.max_tokens
            if src in ("fresh_aime26", "aime25", "aime24") or str(task.get("difficulty", "")) == "olympiad":
                max_tok = args.aime_max_tokens
            for seed in seeds:
                for smp in range(args.n_samples):
                    key = (task["task_id"], seed, smp)
                    if key in done_keys:
                        total_skip += 1
                        continue
                    gen_seed = 1000 * seed + smp
                    g = basalt_generate(
                        api_base=api_base,
                        model_name=model_name,
                        api_key=api_key,
                        task=task,
                        effort=eff,
                        max_tokens=max_tok,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        seed=gen_seed,
                    )
                    rec: Dict[str, Any] = {
                        "model": args.model_label,
                        "pack": args.pack,
                        "engine_model_id": model_name,
                        "cell": args.cell,
                        "suite": suite_name,
                        "task_id": task["task_id"],
                        "source": src,
                        "domain": task.get("domain"),
                        "seed": seed,
                        "gen_seed": gen_seed,
                        "sample_idx": smp,
                        "effort": eff,
                        "max_tokens": max_tok,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "prompt": task["prompt"],
                        "system_prompt": task.get("system_prompt", ""),
                        "completion": g.get("completion", ""),
                        "finish_reason": g.get("finish_reason"),
                        "prompt_tokens": g.get("prompt_tokens"),
                        "completion_tokens": g.get("completion_tokens"),
                        "mean_logprob": g.get("mean_logprob"),
                        "gen_elapsed_s": g.get("elapsed_s"),
                    }
                    if g.get("http_error"):
                        rec.update({"verifier_passed": False, "verifier_passed_patched": False, "verifier_error": g["http_error"], "patch_note": "http_error"})
                    else:
                        rec.update(patched_verify(task, g.get("completion", "")))
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    total_done += 1
            if t_idx % 5 == 0 or t_idx == len(tasks):
                dt = time.perf_counter() - t_start
                print(
                    f"[audit-eval {args.model_label}/{suite_name} {t_idx}/{len(tasks)}] "
                    f"done={total_done} skip={total_skip} | {dt:.0f}s",
                    flush=True,
                )
        fout.close()

    run_meta["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    run_meta["rollouts_done"] = total_done
    run_meta["rollouts_skipped_cached"] = total_skip
    (out_dir / "_run_meta.json").write_text(json.dumps(run_meta, indent=2))
    print(f"[audit-eval] DONE cell={args.cell} model={args.model_label} done={total_done} skip={total_skip}", flush=True)

    if args.stop_server_after:
        import subprocess

        env = os.environ.copy()
        env["Q4_PORT"] = str(args.port)
        subprocess.run(["/home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh", "stop"], env=env, check=False)


if __name__ == "__main__":
    main()
