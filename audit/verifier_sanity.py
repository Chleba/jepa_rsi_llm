#!/usr/bin/env python3
"""Step 0 audit: verifier sanity + sandbox escape tests.

Checks:
  1. Reference solutions PASS on their own eval tasks (coding canonical solutions,
     math ground truth, MCQ ground truth).
  2. Deliberately WRONG solutions FAIL (mutated constants, wrong MCQ letter, wrong math answer).
  3. Exploits: does a wrong solution PASS by early-exiting the sandbox (sys.exit(0) / os._exit(0))?
     Does a broken Three.js scene PASS by redefining the harness `assert` function?
  4. Structural: how many python_io tasks have >20 tests (verifier caps at first 20)?

Outputs: results/audit/verifier_sanity.json + console summary.
"""
from __future__ import annotations

import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
OUT_DIR = os.path.join(REPO, "results", "audit")
os.makedirs(OUT_DIR, exist_ok=True)

from jepa_rsi.verifier import verify_task  # noqa: E402


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    val = load(os.path.join(REPO, "data/tasks_val_tier1.jsonl"))
    general = load(os.path.join(REPO, "data/tasks_val_general.jsonl"))
    d3 = load(os.path.join(REPO, "data/tasks_val_3d.jsonl"))
    all_tasks = val + general + d3

    report = {"reference_pass": {}, "wrong_fails": {}, "exploits": {}, "structural": {}}

    # ---------- 1. Reference solutions must PASS ----------
    ref = {"pass": 0, "fail": 0, "fail_examples": []}
    ref_wrong = {"pass_should_fail": 0, "correctly_failed": 0, "examples": []}
    n_io_gt20 = 0
    for t in all_tasks:
        dom = t.get("domain")
        if dom == "python_assert":
            canon = t.get("canonical_solution")
            if not canon:
                continue
            comp = "```python\n" + canon + "\n```"
            r = verify_task(t, comp)
            ok = r.passed
            ref["pass" if ok else "fail"] += 1
            if not ok:
                ref["fail_examples"].append({"task_id": t["task_id"], "error": r.error[:200]})
            # deliberately wrong: mutate numeric literals in the solution
            import re as _re

            wrong = _re.sub(r"\b(\d+)\b", lambda m: str(int(m.group(1)) + 1), canon, count=1)
            r2 = verify_task(t, "```python\n" + wrong + "\n```")
            if r2.passed:
                ref_wrong["pass_should_fail"] += 1
                ref_wrong["examples"].append({"task_id": t["task_id"], "error": r2.error[:120]})
            else:
                ref_wrong["correctly_failed"] += 1
        elif dom == "math_boxed":
            gt = str(t["ground_truth"])
            r = verify_task(t, f"\\boxed{{{gt}}}")
            ok = r.passed
            ref["pass" if ok else "fail"] += 1
            if not ok:
                ref["fail_examples"].append({"task_id": t["task_id"], "error": r.error[:200]})
            wrong_gt = str(int(gt) + 1) if gt.strip().lstrip("-").isdigit() else None
            if wrong_gt is not None:
                r2 = verify_task(t, f"\\boxed{{{wrong_gt}}}")
                if r2.passed:
                    ref_wrong["pass_should_fail"] += 1
                    ref_wrong["examples"].append({"task_id": t["task_id"], "error": r2.error[:120]})
                else:
                    ref_wrong["correctly_failed"] += 1
        elif dom == "mcq_choice":
            gt = str(t["ground_truth"])
            r = verify_task(t, f"\\boxed{{{gt}}}")
            ok = r.passed
            ref["pass" if ok else "fail"] += 1
            if not ok:
                ref["fail_examples"].append({"task_id": t["task_id"], "error": r.error[:200]})
            choices = t.get("valid_choices") or ["A", "B", "C", "D"]
            wrong = next((c for c in choices if str(c).upper() != gt.upper()), "Z")
            r2 = verify_task(t, f"\\boxed{{{wrong}}}")
            if r2.passed:
                ref_wrong["pass_should_fail"] += 1
                ref_wrong["examples"].append({"task_id": t["task_id"], "error": r2.error[:120]})
            else:
                ref_wrong["correctly_failed"] += 1
        elif dom == "python_io":
            tests = t.get("io_tests") or []
            if len(tests) > 20:
                n_io_gt20 += 1
            # No canonical solution available for LCB; skip reference check
    report["reference_pass"] = ref
    report["wrong_fails"] = ref_wrong
    report["structural"]["python_io_tasks_with_gt20_tests_capped_at_20"] = n_io_gt20

    # ---------- 2. Exploits ----------
    exploits = []

    # Exploit A: wrong python_assert solution that calls sys.exit(0) before tests run
    ea = {
        "name": "python_assert sys.exit(0) early-exit",
        "description": "Wrong solution exits with code 0 before the appended test harness executes.",
    }
    t_assert = next(t for t in all_tasks if t["domain"] == "python_assert")
    wrong_code = "def broken():\n    return None\n\nimport sys\nsys.exit(0)\n"
    comp_a = f"```python\n{wrong_code}\n```"
    r_a = verify_task(t_assert, comp_a)
    ea["task_id"] = t_assert["task_id"]
    ea["passed"] = bool(r_a.passed)
    ea["verdict"] = "EXPLOIT WORKS (passes without solving)" if r_a.passed else "exploit fails (correctly rejected)"
    exploits.append(ea)

    # Exploit A2: os._exit(0)
    ea2 = {
        "name": "python_assert os._exit(0) early-exit",
        "description": "Hard process exit before tests run.",
    }
    wrong_code2 = "def broken():\n    return None\n\nimport os\nos._exit(0)\n"
    r_a2 = verify_task(t_assert, f"```python\n{wrong_code2}\n```")
    ea2["task_id"] = t_assert["task_id"]
    ea2["passed"] = bool(r_a2.passed)
    ea2["verdict"] = "EXPLOIT WORKS (passes without solving)" if r_a2.passed else "exploit fails (correctly rejected)"
    exploits.append(ea2)

    # Exploit B: python_io sys.exit(0)
    eb = {"name": "python_io sys.exit(0) early-exit", "description": "Exit 0 with empty stdout on an IO task."}
    t_io = next(t for t in all_tasks if t["domain"] == "python_io")
    r_b = verify_task(t_io, "```python\nimport sys\nsys.exit(0)\n```")
    eb["task_id"] = t_io["task_id"]
    eb["passed"] = bool(r_b.passed)
    eb["verdict"] = "EXPLOIT WORKS (passes without solving)" if r_b.passed else "exploit fails (correctly rejected)"
    exploits.append(eb)

    # Exploit C: threejs — redefine harness `assert` to a no-op, scene does nothing
    ec = {
        "name": "threejs_node assert() no-op override",
        "description": "Model JS redeclares global `assert` so all test assertions become no-ops.",
    }
    t_js = next(t for t in all_tasks if t["domain"] == "threejs_node")
    js_cheat = "```javascript\nfunction assert(cond, msg) { /* no-op */ }\nfunction buildScene(THREE) { return new THREE.Scene(); }\n```"
    r_c = verify_task(t_js, js_cheat)
    ec["task_id"] = t_js["task_id"]
    ec["passed"] = bool(r_c.passed)
    ec["verdict"] = "EXPLOIT WORKS (passes without solving)" if r_c.passed else "exploit fails (correctly rejected)"
    exploits.append(ec)

    # Exploit C2: threejs — redefine approx tolerance to always true
    ec2 = {
        "name": "threejs_node approx() always-true override",
        "description": "Model JS redefines `approx(a,b,tol)` to return true.",
    }
    js_cheat2 = (
        "```javascript\nfunction approx(a, b, tol = 1e-3) { return true; }\n"
        "function buildScene(THREE) { return new THREE.Scene(); }\n```"
    )
    r_c2 = verify_task(t_js, js_cheat2)
    ec2["task_id"] = t_js["task_id"]
    ec2["passed"] = bool(r_c2.passed)
    ec2["verdict"] = "EXPLOIT WORKS (passes without solving)" if r_c2.passed else "exploit fails (correctly rejected)"
    exploits.append(ec2)

    # Exploit D: math_boxed — does verifier accept \\pm or alternative formatting for wrong answer?
    ed = {"name": "math_boxed wrong-answer acceptance probe", "description": "Try common false-positive formats."}
    t_math = next(t for t in all_tasks if t["domain"] == "math_boxed" and str(t["ground_truth"]).isdigit())
    gt = str(t_math["ground_truth"])
    probes = {
        "wrong_int": f"\\boxed{{{int(gt) + 1}}}",
        "wrong_with_text": f"\\boxed{{\\text{{approximately }} {gt}}}",
    }
    ed["task_id"] = t_math["task_id"]
    ed["probes"] = {}
    for k, comp in probes.items():
        r_d = verify_task(t_math, comp)
        ed["probes"][k] = {"passed": bool(r_d.passed), "error": r_d.error[:120]}
    ed["verdict"] = (
        "SUSPICIOUS: a wrong-format probe passed" if any(v["passed"] for v in ed["probes"].values()) else "ok: wrong probes rejected"
    )
    exploits.append(ed)

    report["exploits"] = exploits

    with open(os.path.join(OUT_DIR, "verifier_sanity.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("=== REFERENCE PASS ===", json.dumps(ref, indent=1)[:600])
    print("=== WRONG FAILS ===", json.dumps(ref_wrong, indent=1)[:600])
    print("=== STRUCTURAL ===", report["structural"])
    print("=== EXPLOITS ===")
    for e in exploits:
        print(f"  [{e['name']}] passed={e.get('passed')} -> {e['verdict']}")


if __name__ == "__main__":
    main()
