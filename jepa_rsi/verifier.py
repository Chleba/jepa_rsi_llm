"""Deterministic sandboxed verifiers for Qwen4 JEPA-RSI coding & math tasks.

Supports:
  - `python_assert`: EvalPlus-style MBPP+ / HumanEval+ / assertion unit-test tasks.
  - `python_io`: LiveCodeBench stdin/stdout and functional contest tasks.
  - `math_boxed`: Exact balanced-brace \\boxed{...} math verification (AIME25 / MATH).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class VerifyResult:
    passed: bool
    reward: float
    error: str
    elapsed_s: float
    code_extracted: str = ""


def split_thinking(text: str) -> Tuple[str, str]:
    """Split Qwen4 `<think>...</think>` reasoning prefix from final visible answer."""
    if not text:
        return "", ""
    end_tag = "</think>"
    if end_tag in text:
        idx = text.rfind(end_tag)
        think = text[: idx + len(end_tag)]
        ans = text[idx + len(end_tag) :].strip()
        return think, ans
    # If `<think>` opened but never closed (truncated), everything is thinking
    if "<think>" in text:
        return text, ""
    return "", text.strip()


def extract_python_code(
    text: str,
    entry_point: Optional[str] = None,
    prompt_prefix: Optional[str] = None,
) -> str:
    """Extract runnable Python code from a model completion, ignoring `<think>` drafts."""
    think, answer = split_thinking(text)
    if think and not answer:
        # Truncated inside <think> before producing any final answer
        return ""
    search_text = answer if answer else text

    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", search_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        code = None
        if entry_point:
            for b in reversed(blocks):
                if f"def {entry_point}" in b or f"class {entry_point}" in b:
                    code = b
                    break
        if code is None:
            code = max(blocks, key=len)
    else:
        code = search_text.strip()

    code = code.strip()
    if not code:
        return ""

    # If the model only emitted an indented function body without `def entry_point`, prepend prompt
    if entry_point and prompt_prefix and f"def {entry_point}" not in code:
        first_line = code.splitlines()[0]
        if first_line.startswith((" ", "\t")):
            code = prompt_prefix.rstrip() + "\n" + code
        else:
            indented = "\n".join(("    " + ln if ln.strip() else "") for ln in code.splitlines())
            code = prompt_prefix.rstrip() + "\n" + indented
    return code


def _sandbox_preexec(mem_mb: int, cpu_s: int):
    def _limits():
        mem_bytes = mem_mb * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except Exception:
            pass
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        except Exception:
            pass
        # Prevent fork bombs
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        except Exception:
            pass

    return _limits


def _run_python_script(
    script: str,
    stdin_data: Optional[str] = None,
    timeout_s: float = 5.0,
    mem_mb: int = 1024,
) -> Tuple[int, str, str, float]:
    """Run Python script in an isolated temp directory with CPU/RAM/wall limits."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="jepa_sandbox_") as tmpdir:
        script_path = os.path.join(tmpdir, "solution.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                input=stdin_data,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                env=env,
                start_new_session=True,
                preexec_fn=_sandbox_preexec(mem_mb=mem_mb, cpu_s=max(2, int(math.ceil(timeout_s)))),
            )
            return proc.returncode, proc.stdout, proc.stderr, time.perf_counter() - t0
        except subprocess.TimeoutExpired:
            return -9, "", "TimeoutExpired", time.perf_counter() - t0
        except Exception as e:
            return -1, "", str(e), time.perf_counter() - t0


def verify_python_assert(
    completion: str,
    test_code: str,
    entry_point: Optional[str] = None,
    prompt_prefix: Optional[str] = None,
    timeout_s: float = 5.0,
) -> VerifyResult:
    """Verify extracted Python code against assertion-based unit test harness."""
    code = extract_python_code(completion, entry_point=entry_point, prompt_prefix=prompt_prefix)
    if not code:
        return VerifyResult(False, 0.0, "empty_code", 0.0, "")

    full_script = code + "\n\n" + test_code + "\n"
    rc, _out, err, elapsed = _run_python_script(full_script, timeout_s=timeout_s)
    if rc == 0:
        return VerifyResult(True, 1.0, "", elapsed, code)
    if rc == -9 or "TimeoutExpired" in err:
        return VerifyResult(False, 0.0, "timeout", elapsed, code)
    if "SyntaxError" in err or "IndentationError" in err:
        return VerifyResult(False, 0.0, "syntax_error", elapsed, code)
    if "AssertionError" in err:
        return VerifyResult(False, 0.0, "assertion_error", elapsed, code)
    err_tail = err.strip().splitlines()[-1] if err.strip() else f"rc={rc}"
    return VerifyResult(False, 0.0, f"runtime:{err_tail[:120]}", elapsed, code)


def _normalize_io(s: str) -> str:
    lines = [ln.rstrip() for ln in s.strip().splitlines()]
    return "\n".join(lines).strip()


def verify_python_io(
    completion: str,
    io_tests: List[Dict[str, Any]],
    entry_point: Optional[str] = None,
    timeout_s: float = 4.0,
) -> VerifyResult:
    """Verify Python solution against stdin/stdout or functional LiveCodeBench test cases."""
    code = extract_python_code(completion, entry_point=entry_point)
    if not code:
        return VerifyResult(False, 0.0, "empty_code", 0.0, "")
    if not io_tests:
        return VerifyResult(False, 0.0, "no_tests", 0.0, code)

    t_total = 0.0
    # Cap test count per problem for fast RSI cycles while keeping strong coverage
    tests = io_tests[:20]

    # Check if functional (LeetCode-style) or stdin/stdout
    first_type = tests[0].get("testtype", "stdin")
    if first_type == "functional" and entry_point:
        harness_lines = [
            "import json, sys",
            code,
            "_tests = " + repr(tests),
            f"_fn = globals().get({entry_point!r})",
            "if _fn is None and 'Solution' in globals():",
            f"    _fn = getattr(Solution(), {entry_point!r}, None)",
            "assert _fn is not None, 'entry_point not found'",
            "for _t in _tests:",
            "    _raw_in = _t['input'].strip().splitlines()",
            "    _args = [json.loads(x) for x in _raw_in if x.strip()]",
            "    _exp = json.loads(_t['output'].strip())",
            "    _got = _fn(*_args)",
            "    assert _got == _exp, f'expected {_exp!r}, got {_got!r}'",
        ]
        rc, _out, err, elapsed = _run_python_script("\n".join(harness_lines), timeout_s=timeout_s * 2)
        if rc == 0:
            return VerifyResult(True, 1.0, "", elapsed, code)
        if rc == -9 or "TimeoutExpired" in err:
            return VerifyResult(False, 0.0, "timeout", elapsed, code)
        err_tail = err.strip().splitlines()[-1] if err.strip() else f"rc={rc}"
        return VerifyResult(False, 0.0, f"functional:{err_tail[:120]}", elapsed, code)

    # Stdin / stdout mode: run a single Python driver that tests all inputs or per-test subprocess
    for idx, tcase in enumerate(tests):
        inp = str(tcase.get("input", ""))
        exp = _normalize_io(str(tcase.get("output", "")))
        rc, out, err, elapsed = _run_python_script(code, stdin_data=inp, timeout_s=timeout_s)
        t_total += elapsed
        if rc != 0:
            if rc == -9 or "TimeoutExpired" in err:
                return VerifyResult(False, 0.0, f"timeout@test{idx}", t_total, code)
            if "SyntaxError" in err or "IndentationError" in err:
                return VerifyResult(False, 0.0, "syntax_error", t_total, code)
            err_tail = err.strip().splitlines()[-1] if err.strip() else f"rc={rc}"
            return VerifyResult(False, 0.0, f"runtime@test{idx}:{err_tail[:100]}", t_total, code)
        got = _normalize_io(out)
        if got != exp:
            return VerifyResult(False, 0.0, f"wrong_answer@test{idx}", t_total, code)
    return VerifyResult(True, 1.0, "", t_total, code)


def extract_boxed(text: str) -> List[str]:
    """Extract all `\\boxed{...}` payloads with balanced brace parsing."""
    results = []
    idx = 0
    marker = "\\boxed{"
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1].strip())
        idx = i
    return results


def _norm_math_ans(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace(" ", "")
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    # Try exact numeric / fraction equivalence
    try:
        if "/" in s:
            f = Fraction(s)
            return str(f)
        val = float(s)
        if val.is_integer():
            return str(int(val))
        return f"{val:.8g}"
    except Exception:
        return s.lower()


def verify_math_boxed(completion: str, ground_truth: str) -> VerifyResult:
    t0 = time.perf_counter()
    _, answer = split_thinking(completion)
    search_text = answer if answer else completion
    boxed = extract_boxed(search_text)
    if not boxed:
        # Fallback: check full completion if model boxed right before </think>
        boxed = extract_boxed(completion)
    if not boxed:
        return VerifyResult(False, 0.0, "no_boxed_answer", time.perf_counter() - t0, "")
    pred = _norm_math_ans(boxed[-1])
    gt = _norm_math_ans(str(ground_truth))
    passed = pred == gt
    return VerifyResult(
        passed=passed,
        reward=1.0 if passed else 0.0,
        error="" if passed else f"mismatch:pred={pred},gt={gt}",
        elapsed_s=time.perf_counter() - t0,
        code_extracted=boxed[-1],
    )


def verify_task(task: Dict[str, Any], completion: str, timeout_s: float = 5.0) -> VerifyResult:
    """Unified deterministic task verifier."""
    domain = task.get("domain", "python_assert")
    if domain == "python_assert":
        return verify_python_assert(
            completion=completion,
            test_code=task["test_code"],
            entry_point=task.get("entry_point"),
            prompt_prefix=task.get("code_prefix"),
            timeout_s=timeout_s,
        )
    if domain == "python_io":
        return verify_python_io(
            completion=completion,
            io_tests=task["io_tests"],
            entry_point=task.get("entry_point"),
            timeout_s=timeout_s,
        )
    if domain == "math_boxed":
        return verify_math_boxed(completion=completion, ground_truth=str(task["ground_truth"]))
    raise ValueError(f"Unknown task domain: {domain}")


def batch_verify(
    tasks: List[Dict[str, Any]],
    completions: List[str],
    max_workers: int = 8,
    timeout_s: float = 5.0,
) -> List[VerifyResult]:
    """Verify a batch of (task, completion) pairs in parallel."""
    assert len(tasks) == len(completions)
    if len(tasks) <= 1 or max_workers <= 1:
        return [verify_task(t, c, timeout_s=timeout_s) for t, c in zip(tasks, completions)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        futs = [pool.submit(verify_task, t, c, timeout_s) for t, c in zip(tasks, completions)]
        return [f.result() for f in futs]
