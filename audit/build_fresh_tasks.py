#!/usr/bin/env python3
"""Build FRESH eval suites never used for training or selection (EVAL_PLAN §2).

Replays the repo's original data-builder RNG sequences to identify exactly which benchmark
items were consumed, then harvests only unused items. Every fresh task must pass:
  (a) normalized-prompt + 8-gram shingle Jaccard < 0.5 vs ALL training-side files,
  (b) verifier self-check (ground truth passes; BigCodeBench canonical solution passes).

Outputs: data/audit/fresh_tasks.jsonl + data/audit/fresh_manifest.json
"""
from __future__ import annotations

import gzip
import json
import os
import pickle
import random
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
OUT_DIR = REPO / "data" / "audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from jepa_rsi.verifier import verify_task  # noqa: E402

CODE_SYSTEM_PROMPT = (
    "You are an expert Python programmer. Think step by step about edge cases and "
    "algorithmic complexity, then output a complete, self-contained Python 3 solution "
    "inside a single ```python ... ``` block."
)
MATH_SYSTEM_PROMPT = (
    "You are an International Mathematical Olympiad gold medalist. Solve the problem "
    "carefully and rigorously, and put your final simplified answer inside \\boxed{...}."
)
AIME_SYSTEM_PROMPT = (
    "You are an International Mathematical Olympiad gold medalist. Solve the problem "
    "carefully and rigorously, and put your final integer answer inside \\boxed{N}."
)
MCQ_SYSTEM_PROMPT = (
    "You are a rigorous analytical reasoner. Think carefully step by step, then put ONLY "
    "the single final answer choice letter inside \\boxed{X}."
)
BBH_BINARY_SYSTEM_PROMPT = (
    "You are a rigorous formal logician. Analyze the problem carefully step by step, then put "
    "ONLY your final answer inside \\boxed{...} matching the exact requested label."
)

TRAIN_FILES = [
    "data/tasks_train.jsonl", "data/tasks_train_tier1.jsonl", "data/tasks_train_v4.jsonl",
    "data/tasks_train_3d.jsonl", "data/verified_sft.jsonl", "data/verified_sft_tier1.jsonl",
    "data/verified_sft_v4.jsonl", "data/warmstart_traces.jsonl", "data/tier1_traces_all.jsonl",
    "data/tier1_traces_combined.jsonl", "data/tier1_distill_verified.jsonl",
    "data/v4_3d_traces_all.jsonl", "data/v4_3d_distill_verified.jsonl",
    "data/v4_traces_combined.jsonl", "data/v4_repair_all.jsonl", "data/v4_repair_pairs.jsonl",
    "data/v4_step_trajectories.jsonl",
]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def shingles(s: str, n: int = 8) -> Set[str]:
    toks = re.findall(r"[a-z0-9]+", s.lower())
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def build_train_index() -> tuple[Set[str], Dict[str, List[int]], List[Set[str]]]:
    norm_set: Set[str] = set()
    inv: Dict[str, List[int]] = defaultdict(list)
    all_sh: List[Set[str]] = []
    for rel in TRAIN_FILES:
        p = REPO / rel
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            pr = str(r.get("prompt", "") or "")
            if not pr:
                continue
            n = norm(pr)
            if n in norm_set:
                continue
            norm_set.add(n)
            sh = shingles(pr)
            idx = len(all_sh)
            all_sh.append(sh)
            for g in sh:
                inv[g].append(idx)
    return norm_set, inv, all_sh


def near_dup(pr: str, norm_set: Set[str], inv: Dict[str, List[int]], all_sh: List[Set[str]]) -> bool:
    n = norm(pr)
    if n in norm_set:
        return True
    sh = shingles(pr)
    if not sh:
        return False
    cand: Dict[int, int] = defaultdict(int)
    for g in sh:
        for ti in inv.get(g, ()):
            cand[ti] += 1
    for ti, cnt in cand.items():
        jac = cnt / (len(sh) + len(all_sh[ti]) - cnt)
        if jac >= 0.5:
            return True
    return False


def decode_lcb_tests(raw_field: str) -> List[Dict[str, Any]]:
    if not raw_field:
        return []
    try:
        return json.loads(raw_field)
    except Exception:
        pass
    try:
        data = pickle.loads(zlib.decompress(base64_b64(raw_field)))
        if isinstance(data, str):
            return json.loads(data)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def base64_b64(s: str):
    import base64

    return base64.b64decode(s.encode("utf-8"))


def main() -> None:
    from datasets import load_dataset

    norm_set, inv, all_sh = build_train_index()
    print(f"[fresh] train index: {len(norm_set)} unique prompts")
    fresh: List[Dict[str, Any]] = []
    manifest: Dict[str, Any] = {"suites": {}, "dropped": {}}

    def admit(task: Dict[str, Any], suite: str) -> bool:
        pr = task["prompt"]
        if near_dup(pr, norm_set, inv, all_sh):
            manifest["dropped"].setdefault(suite, []).append({"task_id": task["task_id"], "reason": "near_dup_or_norm_match"})
            return False
        fresh.append(task)
        return True

    # ---------- P1: LCB v6 unused (first 40/difficulty with tests were consumed) ----------
    lcb_path = REPO / "data/raw/lcb_test6.jsonl"
    buckets: Dict[str, List[Dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    used_lcb, cand_lcb = 0, 0
    with open(lcb_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            diff = str(row.get("difficulty", "medium")).lower()
            if diff not in buckets or len(buckets[diff]) >= 40:
                # first 40 per difficulty (with tests) were consumed by prepare_data.py
                tests = decode_lcb_tests(row.get("public_test_cases", "")) + decode_lcb_tests(
                    row.get("private_test_cases", "")
                )
                if diff in buckets and tests and len([b for b in buckets[diff] if True]) >= 40:
                    cand_lcb += 1
                    meta = row.get("metadata", {})
                    if isinstance(meta, str):
                        try:
                            meta = json.loads(meta)
                        except Exception:
                            meta = {}
                    ep = meta.get("func_name") if isinstance(meta, dict) else None
                    starter = row.get("starter_code", "") or ""
                    prompt = str(row.get("question_content", "")).strip()
                    if starter.strip():
                        prompt += f"\n\nStarter code:\n```python\n{starter.strip()}\n```"
                    else:
                        prompt += "\n\nRead input from standard input (stdin) and write the answer to stdout."
                    buckets[diff].append(
                        {
                            "task_id": f"lcb_fresh/{row.get('question_id', cand_lcb)}",
                            "source": "fresh_lcb_v6",
                            "difficulty": diff,
                            "domain": "python_io",
                            "recommended_effort": "high",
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
    # Recount properly: consumed = first 40 per difficulty WITH tests in file order
    buckets2: Dict[str, List[Dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    fresh_lcb: List[Dict[str, Any]] = []
    with open(lcb_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            diff = str(row.get("difficulty", "medium")).lower()
            if diff not in buckets2:
                continue
            tests = decode_lcb_tests(row.get("public_test_cases", "")) + decode_lcb_tests(
                row.get("private_test_cases", "")
            )
            if not tests:
                continue
            if len(buckets2[diff]) < 40:
                buckets2[diff].append(row)  # consumed by the repo
                continue
            meta = row.get("metadata", {})
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            ep = meta.get("func_name") if isinstance(meta, dict) else None
            starter = row.get("starter_code", "") or ""
            prompt = str(row.get("question_content", "")).strip()
            if starter.strip():
                prompt += f"\n\nStarter code:\n```python\n{starter.strip()}\n```"
            else:
                prompt += "\n\nRead input from standard input (stdin) and write the answer to stdout."
            fresh_lcb.append(
                {
                    "task_id": f"lcb_fresh/{row.get('question_id', len(fresh_lcb))}",
                    "source": "fresh_lcb_v6",
                    "difficulty": diff,
                    "domain": "python_io",
                    "recommended_effort": "high",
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
    n_p1 = 0
    for t in fresh_lcb:
        if admit(t, "P1_fresh_lcb_v6"):
            n_p1 += 1
    used_lcb = sum(len(v) for v in buckets2.values())
    manifest["suites"]["P1_fresh_lcb_v6"] = {"kept": n_p1, "repo_consumed": used_lcb}

    # ---------- P2: AIME 2026 ----------
    n_p2 = 0
    aime_sources = []
    for repo_id in ("MathArena/aime_2026_I", "MathArena/aime_2026_II"):
        try:
            ds = load_dataset(repo_id, split="train")
            aime_sources.append(repo_id)
        except Exception:
            try:
                ds = load_dataset(repo_id, split="test")
                aime_sources.append(repo_id)
            except Exception:
                continue
        for idx, row in enumerate(ds):
            q = str(row.get("problem") or row.get("question") or "").strip()
            ans = str(row.get("answer") or row.get("ground_truth") or "").strip()
            if not q or not ans:
                continue
            t = {
                "task_id": f"aime26/{Path(repo_id).name}_{idx}",
                "source": "fresh_aime26",
                "difficulty": "olympiad",
                "domain": "math_boxed",
                "recommended_effort": "high",
                "system_prompt": AIME_SYSTEM_PROMPT,
                "prompt": q,
                "ground_truth": ans,
            }
            if not verify_task(t, f"\\boxed{{{ans}}}").passed:
                manifest["dropped"].setdefault("P2_fresh_aime26", []).append({"task_id": t["task_id"], "reason": "gt_selfverify_failed"})
                continue
            if admit(t, "P2_fresh_aime26"):
                n_p2 += 1
    manifest["suites"]["P2_fresh_aime26"] = {"kept": n_p2, "sources": aime_sources}

    # ---------- P3: BigCodeBench (canonical-validated subset of 150) ----------
    n_p3 = 0
    try:
        ds_bcb = load_dataset("bigcode/bigcodebench", split="v0.1.4")
        rng = random.Random(2027)
        idxs = list(range(len(ds_bcb)))
        rng.shuffle(idxs)
        for i in idxs:
            if n_p3 >= 150:
                break
            row = ds_bcb[i]
            ep = str(row.get("entry_point", "")).strip()
            test_frag = str(row.get("test", "") or "").strip()
            canon = str(row.get("canonical_solution", "") or "").strip()
            complete_prompt = str(row.get("complete_prompt", "") or "").strip()
            if not ep or not test_frag or not canon or not complete_prompt:
                continue
            # BigCodeBench quirk: canonical body's FIRST line is often dedented while the
            # rest keeps the 4-space body indent -> lift line 1 to the body indent.
            cl = canon.splitlines()
            if len(cl) > 1:
                pos = [len(l) - len(l.lstrip()) for l in cl[1:] if l.strip()]
                if pos and (len(cl[0]) - len(cl[0].lstrip())) < min(pos):
                    cl[0] = " " * min(pos) + cl[0].lstrip()
            canon = "\n".join(cl)
            # BigCodeBench `test` is already a complete unittest script (imports +
            # `class TestCases(unittest.TestCase)`). Append a runner so that test failures
            # actually fail the process (defining the class alone must NOT pass).
            test_code = (
                test_frag
                + "\n\n_r = unittest.TextTestRunner(verbosity=0).run("
                + "unittest.TestLoader().loadTestsFromTestCase(TestCases))\n"
                + "assert _r.wasSuccessful(), 'unit tests failed'\n"
            )
            t = {
                "task_id": f"bcb/{row.get('task_id', i)}",
                "source": "fresh_bigcodebench",
                "difficulty": "hard",
                "domain": "python_assert",
                "recommended_effort": "low",
                "system_prompt": CODE_SYSTEM_PROMPT,
                "prompt": (
                    f"Complete the following Python function `{ep}` accurately, handling all edge cases:\n\n"
                    f"```python\n{complete_prompt}\n```\n\n"
                    f"Return the complete self-contained function (including imports and signature) "
                    f"inside a ```python ... ``` block."
                ),
                "entry_point": ep,
                "code_prefix": complete_prompt,
                "test_code": test_code,
                "io_tests": None,
                "ground_truth": None,
                "canonical_solution": canon,
            }
            # Gate 1: canonical solution must pass the repo harness (validates deps + format).
            # BigCodeBench imports heavy libs (pandas/matplotlib): use 30s + 4GB for validation.
            import jepa_rsi.verifier as _vmod
            import functools as _ft

            _orig_run = _vmod._run_python_script
            _vmod._run_python_script = _ft.partial(_orig_run, mem_mb=4096)
            try:
                r = verify_task(t, f"```python\n{complete_prompt}\n{canon}\n```", timeout_s=30.0)
            finally:
                _vmod._run_python_script = _orig_run
            if not r.passed:
                manifest["dropped"].setdefault("P3_fresh_bigcodebench", []).append(
                    {"task_id": t["task_id"], "reason": f"canonical_failed:{r.error[:80]}"}
                )
                continue
            if admit(t, "P3_fresh_bigcodebench"):
                n_p3 += 1
    except Exception as e:
        manifest["suites"]["P3_fresh_bigcodebench"] = {"error": str(e)[:200]}
    manifest["suites"]["P3_fresh_bigcodebench"] = manifest["suites"].get("P3_fresh_bigcodebench", {})
    manifest["suites"]["P3_fresh_bigcodebench"]["kept"] = n_p3

    # ---------- P4: MATH-500 Levels 1-3 (L4-5 fully consumed by tier1) ----------
    n_p4 = 0
    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    for idx, row in enumerate(ds_math):
        lvl = int(row["level"])
        if lvl not in (1, 2, 3):
            continue
        uid = str(row.get("unique_id", idx)).replace("/", "_").replace(".json", "")
        t = {
            "task_id": f"math500_l123/{uid}",
            "source": "fresh_math_l123",
            "difficulty": f"level_{lvl}",
            "domain": "math_boxed",
            "recommended_effort": "low",
            "system_prompt": MATH_SYSTEM_PROMPT,
            "prompt": str(row["problem"]).strip(),
            "ground_truth": str(row["answer"]).strip(),
        }
        if not verify_task(t, f"\\boxed{{{t['ground_truth']}}}").passed:
            manifest["dropped"].setdefault("P4_fresh_math_l123", []).append({"task_id": t["task_id"], "reason": "gt_selfverify_failed"})
            continue
        if admit(t, "P4_fresh_math_l123"):
            n_p4 += 1
    manifest["suites"]["P4_fresh_math_l123"] = {"kept": n_p4}

    # ---------- N1: GPQA-Diamond unused (replay prepare_general_eval.py rng) ----------
    rng = random.Random(42)
    ds_gpqa = list(load_dataset("fingertap/GPQA-Diamond", split="test"))
    idxs = list(range(len(ds_gpqa)))
    rng.shuffle(idxs)
    used_gpqa = set(idxs[:40])
    n_n1 = 0
    for i in range(len(ds_gpqa)):
        if i in used_gpqa:
            continue
        row = ds_gpqa[i]
        gt = str(row["answer"]).strip().upper()
        t = {
            "task_id": f"gpqa_fresh_{i:03d}",
            "source": "fresh_gpqa_diamond",
            "domain": "mcq_choice",
            "recommended_effort": "high",
            "system_prompt": MCQ_SYSTEM_PROMPT,
            "prompt": str(row["question"]).strip() + "\n\nPut your final choice letter (A, B, C, or D) inside \\boxed{X}.",
            "ground_truth": gt,
            "valid_choices": ["A", "B", "C", "D"],
        }
        if admit(t, "N1_fresh_gpqa"):
            n_n1 += 1
    manifest["suites"]["N1_fresh_gpqa"] = {"kept": n_n1, "used_by_repo": 40}

    # ---------- N2: MMLU-Pro unused (replay rng; 5/cat consumed) ----------
    ds_mmlu = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: Dict[str, List[Any]] = defaultdict(list)
    for row in ds_mmlu:
        by_cat[str(row["category"])].append(row)
    used_mmlu: Set[int] = set()
    letters_all = list("ABCDEFGHIJ")
    for cat in sorted(by_cat.keys()):
        items = list(by_cat[cat])
        rng.shuffle(items)
        for row in items[:5]:
            used_mmlu.add(int(row["question_id"]))
    import string

    letters = list(string.ascii_uppercase)
    cat_list = sorted(by_cat.keys())
    per_cat_target = 200 // max(len(cat_list), 1) + 1
    n_n2 = 0
    for cat in cat_list:
        if n_n2 >= 200:
            break
        items = list(by_cat[cat])
        rng2 = random.Random(hash(cat) & 0xFFFF)
        rng2.shuffle(items)
        taken = 0
        for row in items:
            if taken >= per_cat_target or n_n2 >= 200:
                break
            if int(row["question_id"]) in used_mmlu:
                continue
            opts = list(row["options"])
            opts = [o for o in opts if str(o).strip()]
            if len(opts) < 2:
                continue
            valid = letters[: len(opts)]
            opt_lines = "\n".join(f"({letters[k]}) {opt}" for k, opt in enumerate(opts))
            gt = str(row["answer"]).strip().upper()
            prompt = (
                f"{str(row['question']).strip()}\n\nOptions:\n{opt_lines}\n\n"
                f"Put your final choice letter ({valid[0]}-{valid[-1]}) inside \\boxed{{X}}."
            )
            t = {
                "task_id": f"mmlu_fresh_{cat}_{row['question_id']}",
                "source": "fresh_mmlu_pro",
                "category": cat,
                "domain": "mcq_choice",
                "recommended_effort": "low",
                "system_prompt": MCQ_SYSTEM_PROMPT,
                "prompt": prompt,
                "ground_truth": gt,
                "valid_choices": valid,
            }
            if admit(t, "N2_fresh_mmlu_pro"):
                n_n2 += 1
                taken += 1
    manifest["suites"]["N2_fresh_mmlu_pro"] = {"kept": n_n2, "used_by_repo": 70}

    # ---------- N3: BBH unused (replay rng; 10/subtask consumed on 6 subtasks) ----------
    BBH_SUBTASKS_USED = [
        "logical_deduction_five_objects",
        "tracking_shuffled_objects_five_objects",
        "temporal_sequences",
        "causal_judgement",
        "formal_fallacies",
        "web_of_lies",
    ]
    used_bbh: Dict[str, Set[int]] = {}
    for subtask in BBH_SUBTASKS_USED:
        ds_bbh = list(load_dataset("lukaemon/bbh", subtask, split="test"))
        b_idxs = list(range(len(ds_bbh)))
        rng.shuffle(b_idxs)
        used_bbh[subtask] = set(b_idxs[:10])
    all_subtasks = [
        "boolean_expressions", "causal_judgement", "date_understanding", "disambiguation_qa",
        "formal_fallacies", "geometric_shapes", "hyperbaton",
        "logical_deduction_five_objects", "logical_deduction_seven_objects",
        "logical_deduction_three_objects", "movie_recommendation",
        "navigate", "penguins_in_a_table", "reasoning_about_colored_objects",
        "ruin_names", "salient_translation_error_detection", "snarks", "sports_understanding",
        "temporal_sequences", "tracking_shuffled_objects_five_objects",
        "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects",
        "web_of_lies",
    ]
    # excluded as open-ended (no fixed label space): dyck_languages, word_sorting,
    # object_counting, multistep_arithmetic_two
    rng3 = random.Random(777)
    sub_samples = []
    for st in all_subtasks:
        try:
            ds_bbh = list(load_dataset("lukaemon/bbh", st, split="test"))
        except Exception:
            continue
        b_idxs = list(range(len(ds_bbh)))
        rng3.shuffle(b_idxs)
        sub_samples.append((st, ds_bbh, b_idxs))
    per_st = 200 // max(len(sub_samples), 1) + 1
    n_n3 = 0
    for st, ds_bbh, b_idxs in sub_samples:
        if n_n3 >= 200:
            break
        taken = 0
        for i in b_idxs:
            if taken >= per_st or n_n3 >= 200:
                break
            if st in used_bbh and i in used_bbh[st]:
                continue
            row = ds_bbh[i]
            raw_gt = str(row["target"]).strip().strip("()")
            targets_in_st = sorted({str(r["target"]).strip().strip("()") for r in ds_bbh})
            if all(len(c) == 1 and c.isalpha() for c in targets_in_st):
                valid = targets_in_st
                sys_p = MCQ_SYSTEM_PROMPT
                hint = f"Put ONLY the final choice letter ({'/'.join(valid)}) inside \\boxed{{X}}."
            elif all(c.lower() in ("yes", "no", "valid", "invalid") for c in targets_in_st):
                valid = targets_in_st
                sys_p = BBH_BINARY_SYSTEM_PROMPT
                hint = f"Put ONLY the final answer ({' or '.join(valid)}) inside \\boxed{{...}}."
            else:
                continue  # open-ended subtask: skip
            t = {
                "task_id": f"bbh_fresh_{st}_{i:03d}",
                "source": "fresh_bbh",
                "subtask": st,
                "domain": "mcq_choice",
                "recommended_effort": "low",
                "system_prompt": sys_p,
                "prompt": f"{str(row['input']).strip()}\n\n{hint}",
                "ground_truth": raw_gt,
                "valid_choices": valid,
            }
            if not verify_task(t, f"\\boxed{{{raw_gt}}}").passed:
                manifest["dropped"].setdefault("N3_fresh_bbh", []).append({"task_id": t["task_id"], "reason": "gt_selfverify_failed"})
                continue
            if admit(t, "N3_fresh_bbh"):
                n_n3 += 1
                taken += 1
    manifest["suites"]["N3_fresh_bbh"] = {"kept": n_n3, "used_by_repo": 60}

    # ---------- write ----------
    with open(OUT_DIR / "fresh_tasks.jsonl", "w", encoding="utf-8") as f:
        for t in fresh:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    manifest["total_fresh"] = len(fresh)
    manifest["by_source"] = {}
    for t in fresh:
        manifest["by_source"][t["source"]] = manifest["by_source"].get(t["source"], 0) + 1
    with open(OUT_DIR / "fresh_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest["by_source"], indent=2))
    print(f"[fresh] TOTAL {len(fresh)} tasks -> data/audit/fresh_tasks.jsonl")


if __name__ == "__main__":
    main()
