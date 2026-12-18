#!/usr/bin/env python3
"""Collect Basalt-verified distillation traces on new v5 train tasks and assemble zero-leakage `v5` SFT & JEPA corpora."""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from jepa_rsi.matilda_graders import verify_matilda_task
from jepa_rsi.prepare_v5_data import _SLOP_RE, CREATIVE_SYS
from jepa_rsi.stage1_basalt_grpo import _auto_detect_model, _basalt_generate_one
from jepa_rsi.verifier import split_thinking


def _norm_prompt(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _load_val_leakage_sets() -> tuple[Set[str], Set[str]]:
    val_files = [
        "data/tasks_val.jsonl",
        "data/tasks_val_tier1.jsonl",
        "data/tasks_val_general.jsonl",
        "data/tasks_val_general_60.jsonl",
        "data/tasks_val_hard_42.jsonl",
        "data/tasks_val_3d.jsonl",
        "data/tasks_val_v5_extra.jsonl",
        "data/matilda24_suite.jsonl",
    ]
    ids: Set[str] = set()
    prompts: Set[str] = set()
    for vf in val_files:
        p = _REPO_ROOT / vf
        if not p.is_file():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("task_id"):
                    ids.add(str(r["task_id"]))
                if r.get("prompt"):
                    prompts.add(_norm_prompt(str(r["prompt"])))
    return ids, prompts


def collect_distill(args: argparse.Namespace) -> None:
    with open(args.tasks_in, "r", encoding="utf-8") as f:
        tasks = [json.loads(l) for l in f if l.strip()]

    api_base = args.api_base.rstrip("/")
    model_name = _auto_detect_model(api_base)
    print(f"[v5-distill] Connected to {model_name} at {api_base}; {len(tasks)} tasks x k={args.k_samples}", flush=True)

    verified_sft: List[Dict[str, Any]] = []
    all_traces: List[Dict[str, Any]] = []
    by_src = collections.defaultdict(lambda: [0, 0])
    t0 = time.perf_counter()

    for idx, task in enumerate(tasks, start=1):
        src = str(task.get("source", "unknown"))
        eff = str(task.get("reasoning_effort", "low"))
        max_tok = 1536 if src == "glsl_shader" else 1152
        best_pass = None
        passed_any = False

        for k in range(args.k_samples):
            temp = 0.2 if k == 0 else 0.7
            comp, http_err = _basalt_generate_one(
                api_base=api_base,
                model_name=model_name,
                task=task,
                reasoning_effort=eff,
                max_tokens=max_tok,
                temperature=temp,
                top_p=0.95,
            )
            if http_err or not comp:
                continue
            vr = verify_matilda_task(task, comp)
            think_txt, _ = split_thinking(comp)
            all_traces.append({
                "task_id": task["task_id"],
                "source": src,
                "domain": task["domain"],
                "reasoning_effort": eff,
                "system_prompt": task.get("system_prompt", ""),
                "prompt": task["prompt"],
                "completion": comp,
                "think_text": think_txt,
                "passed": bool(vr.passed),
                "reward": 1.0 if vr.passed else 0.0,
                "error": vr.error[:200],
            })
            if vr.passed:
                passed_any = True
                if best_pass is None or len(comp) < len(best_pass):
                    best_pass = comp

        by_src[src][1] += 1
        if passed_any and best_pass is not None:
            by_src[src][0] += 1
            verified_sft.append({
                "task_id": task["task_id"],
                "source": src,
                "domain": task["domain"],
                "reasoning_effort": eff,
                "system_prompt": task.get("system_prompt", ""),
                "prompt": task["prompt"],
                "completion": best_pass,
            })

        if idx % 20 == 0 or idx == len(tasks):
            print(
                f"  [v5-distill {idx:3d}/{len(tasks)}] verified_sft={len(verified_sft)} traces={len(all_traces)} "
                f"by_src={ {k: f'{v[0]}/{v[1]}' for k, v in sorted(by_src.items())} } | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    Path(args.out_sft).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_sft, "w", encoding="utf-8") as f:
        for r in verified_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_traces, "w", encoding="utf-8") as f:
        for r in all_traces:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[v5-distill] Saved {len(verified_sft)} SFT -> {args.out_sft}, {len(all_traces)} traces -> {args.out_traces}", flush=True)


def assemble_v5_corpora(args: argparse.Namespace) -> None:
    val_ids, val_prompts = _load_val_leakage_sets()
    inputs = [
        _REPO_ROOT / "data/verified_sft_v4.jsonl",
        _REPO_ROOT / "data/v5_distill_verified.jsonl",
        _REPO_ROOT / "data/v5_visual3d_sft.jsonl",
        _REPO_ROOT / "data/v5_visual3d_repairs.jsonl",
        _REPO_ROOT / "data/v5_hf_sft_slice.jsonl",
    ]
    merged: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()
    dropped_val = 0
    counts: Dict[str, int] = collections.Counter()

    for p in inputs:
        if not p.is_file():
            print(f"[v5-assemble] Skipping optional missing file: {p.name}", flush=True)
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                tid = str(r.get("task_id", ""))
                pr = str(r.get("prompt", ""))
                comp = str(r.get("completion", ""))
                if not pr or not comp:
                    continue
                if tid in val_ids or _norm_prompt(pr) in val_prompts:
                    dropped_val += 1
                    continue
                # Collapse any repair_* sources into single "self_repair" (hard-won v4 gotcha!)
                src = str(r.get("source", "unknown"))
                if src.startswith("repair_"):
                    src = "self_repair"
                    r["source"] = src
                if src == "self_repair" and len(comp) > 7500:
                    continue
                key = f"{src}::{tid}::{len(comp)}"
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                merged.append(r)
                counts[src] += 1

    out_sft = _REPO_ROOT / "data/verified_sft_v5.jsonl"
    with open(out_sft, "w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[v5-assemble] Wrote {out_sft.name}: {len(merged)} rows (dropped_val_leakage={dropped_val})", flush=True)
    print(f"[v5-assemble] Breakdown: {dict(sorted(counts.items()))}", flush=True)

    # Combine pass+fail traces for Contrastive Tangent JEPA + Verifier calibration (excluding val leakage)
    trace_inputs = [
        _REPO_ROOT / "data/v4_traces_combined.jsonl",
        _REPO_ROOT / "data/v5_distill_traces_all.jsonl",
    ]
    traces: List[Dict[str, Any]] = []
    for p in trace_inputs:
        if not p.is_file():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if str(r.get("task_id", "")) in val_ids or _norm_prompt(str(r.get("prompt", ""))) in val_prompts:
                    continue
                traces.append(r)
    out_tr = _REPO_ROOT / "data/v5_traces_combined.jsonl"
    with open(out_tr, "w", encoding="utf-8") as f:
        for r in traces:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_pass = sum(1 for t in traces if t.get("passed"))
    print(f"[v5-assemble] Wrote {out_tr.name}: {len(traces)} traces ({n_pass} pass / {len(traces)-n_pass} fail)", flush=True)


def collect_onpolicy_creative(args: argparse.Namespace) -> None:
    """Self-distill anti-slop creative writing strictly ON-POLICY from untouched Base Qwen4-35B-A3B."""
    src_path = _REPO_ROOT / "data/v5_hf_sft_slice.jsonl"
    prompts: List[Dict[str, Any]] = []
    with open(src_path, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("source") == "creative_writing":
                prompts.append(r)
    prompts = prompts[: args.max_creative_prompts]

    api_base = args.api_base.rstrip("/")
    model_name = _auto_detect_model(api_base)
    print(f"[v5.1-creative] Self-distilling {len(prompts)} prompts ON-POLICY from {model_name} (target={args.target_creative})", flush=True)

    kept: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, rec in enumerate(prompts, start=1):
        if len(kept) >= args.target_creative:
            break
        task_stub = {
            "system_prompt": CREATIVE_SYS,
            "prompt": rec["prompt"],
        }
        comp, http_err = _basalt_generate_one(
            api_base=api_base,
            model_name=model_name,
            task=task_stub,
            reasoning_effort="low",
            max_tokens=1200,
            temperature=0.8,
            top_p=0.95,
        )
        if http_err or not comp:
            continue
        think_txt, ans = split_thinking(comp)
        if think_txt and not ans:
            continue
        vis = ans if ans else comp
        if len(vis) < 300 or len(vis) > 5200:
            continue
        if _SLOP_RE.search(vis):
            continue
        kept.append({
            "task_id": f"cw_onpolicy_v51/{idx:04d}",
            "source": "creative_onpolicy",
            "domain": "creative_writing",
            "reasoning_effort": "low",
            "system_prompt": CREATIVE_SYS,
            "prompt": rec["prompt"],
            "completion": comp,
        })
        if idx % 20 == 0 or len(kept) >= args.target_creative or idx == len(prompts):
            print(f"  [v5.1-creative {idx:3d}/{len(prompts)}] kept={len(kept)}/{args.target_creative} | {time.perf_counter()-t0:.1f}s", flush=True)

    out_p = Path(args.out_creative)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[v5.1-creative] Saved {len(kept)} 100% on-policy anti-slop creative rows -> {out_p}", flush=True)


def assemble_v51_corpora(args: argparse.Namespace) -> None:
    """Assemble strictly 100% ON-POLICY, zero-leakage v5.1 SFT corpus (ZERO external-model HF completions!)."""
    val_ids, val_prompts = _load_val_leakage_sets()
    inputs = [
        _REPO_ROOT / "data/verified_sft_v4.jsonl",
        _REPO_ROOT / "data/v5_distill_verified.jsonl",
        _REPO_ROOT / "data/v5_visual3d_sft.jsonl",
        _REPO_ROOT / "data/v5_visual3d_repairs.jsonl",
        _REPO_ROOT / "data/v5_1_creative_onpolicy.jsonl",
    ]
    merged: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()
    dropped_val = 0
    counts: Dict[str, int] = collections.Counter()

    for p in inputs:
        if not p.is_file():
            print(f"[v5.1-assemble] Skipping optional missing file: {p.name}", flush=True)
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                tid = str(r.get("task_id", ""))
                pr = str(r.get("prompt", ""))
                comp = str(r.get("completion", ""))
                if not pr or not comp:
                    continue
                if tid in val_ids or _norm_prompt(pr) in val_prompts:
                    dropped_val += 1
                    continue
                src = str(r.get("source", "unknown"))
                if src.startswith("repair_"):
                    src = "self_repair"
                    r["source"] = src
                if src == "self_repair" and len(comp) > 4200:
                    continue
                key = f"{src}::{tid}::{len(comp)}"
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                merged.append(r)
                counts[src] += 1

    out_sft = _REPO_ROOT / "data/verified_sft_v5_1.jsonl"
    with open(out_sft, "w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[v5.1-assemble] Wrote {out_sft.name}: {len(merged)} 100% ON-POLICY rows (dropped_val={dropped_val})", flush=True)
    print(f"[v5.1-assemble] Breakdown: {dict(sorted(counts.items()))}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Collect v5 Basalt distillation traces & assemble zero-leakage corpora.")
    p.add_argument("--collect", action="store_true")
    p.add_argument("--assemble", action="store_true")
    p.add_argument("--collect-onpolicy-creative", action="store_true")
    p.add_argument("--assemble-v51", action="store_true")
    p.add_argument("--api-base", default="http://127.0.0.1:8080/v1")
    p.add_argument("--tasks-in", default="data/v5_new_train_tasks.jsonl")
    p.add_argument("--k-samples", type=int, default=2)
    p.add_argument("--out-sft", default="data/v5_distill_verified.jsonl")
    p.add_argument("--out-traces", default="data/v5_distill_traces_all.jsonl")
    p.add_argument("--max-creative-prompts", type=int, default=160)
    p.add_argument("--target-creative", type=int, default=100)
    p.add_argument("--out-creative", default="data/v5_1_creative_onpolicy.jsonl")
    args = p.parse_args()
    if args.collect:
        collect_distill(args)
    if args.collect_onpolicy_creative:
        collect_onpolicy_creative(args)
    if args.assemble:
        assemble_v5_corpora(args)
    if args.assemble_v51:
        assemble_v51_corpora(args)
    if not (args.collect or args.assemble or args.collect_onpolicy_creative or args.assemble_v51):
        p.print_help()


if __name__ == "__main__":
    main()
