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
    # Strip trailing period (e.g., "\boxed{42.}")
    if s.endswith(".") and s.count(".") == 1 and s[:-1].lstrip("+-").isdigit():
        s = s[:-1]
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


def _extract_brace_arg(s: str, pos: int) -> Tuple[Optional[str], int]:
    """Read one LaTeX argument starting at `pos`: either `{...}` (balanced) or a single char/token."""
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n:
        return None, pos
    if s[pos] == "{":
        depth = 1
        i = pos + 1
        while i < n and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            return None, pos
        return s[pos + 1 : i - 1], i
    # Shorthand single token like \frac12 or \sqrt2 or \frac\pi2
    if s[pos] == "\\":
        j = pos + 1
        while j < n and s[j].isalpha():
            j += 1
        return s[pos:j], j
    return s[pos], pos + 1


def _replace_latex_binary_cmd(s: str, cmd: str, template: str) -> str:
    """Replace all occurrences of `\\cmd{a}{b}` (with nested braces) using `template.format(a, b)`."""
    out = s
    marker = "\\" + cmd
    for _ in range(32):
        idx = out.find(marker)
        if idx == -1:
            break
        after = idx + len(marker)
        # Ensure we didn't match a prefix of a longer command name (e.g. \frac vs \fractions)
        if after < len(out) and out[after].isalpha():
            # Skip past this occurrence cleanly
            break
        a, pos = _extract_brace_arg(out, after)
        if a is None:
            break
        b, end = _extract_brace_arg(out, pos)
        if b is None:
            break
        out = out[:idx] + template.format(a, b) + out[end:]
    return out


def _replace_latex_sqrt(s: str) -> str:
    """Replace `\\sqrt[n]{a}` -> `((a)**(1/(n)))` and `\\sqrt{a}` -> `sqrt(a)`."""
    out = s
    marker = "\\sqrt"
    for _ in range(32):
        idx = out.find(marker)
        if idx == -1:
            break
        pos = idx + len(marker)
        while pos < len(out) and out[pos].isspace():
            pos += 1
        root_n = None
        if pos < len(out) and out[pos] == "[":
            close = out.find("]", pos + 1)
            if close == -1:
                break
            root_n = out[pos + 1 : close].strip()
            pos = close + 1
        arg, end = _extract_brace_arg(out, pos)
        if arg is None:
            break
        if root_n is not None:
            rep = f"(({arg})**(1/({root_n})))"
        else:
            rep = f"sqrt({arg})"
        out = out[:idx] + rep + out[end:]
    return out


def _latex_to_sympy_str(raw: str) -> str:
    """Convert common competition-math LaTeX expressions into SymPy-parseable syntax."""
    s = raw.strip()
    # Unwrap outer $...$ and \boxed{...}
    s = s.strip("$").strip()
    if s.startswith("\\boxed{") and s.endswith("}"):
        inner = extract_boxed(s)
        if inner:
            s = inner[-1]

    # Remove formatting / spacing macros
    for tok in (
        "\\displaystyle",
        "\\textstyle",
        "\\left",
        "\\right",
        "\\bigl",
        "\\bigr",
        "\\Bigl",
        "\\Bigr",
        "\\,",
        "\\;",
        "\\:",
        "\\!",
        "\\quad",
        "\\qquad",
        "\\ ",
    ):
        s = s.replace(tok, " ")

    # Unwrap text/font commands like \text{120}, \mathrm{cm}, \mathbf{x}
    for cmd in ("text", "mathrm", "mathbf", "textbf", "textit", "mbox", "operatorname"):
        marker = "\\" + cmd + "{"
        for _ in range(16):
            idx = s.find(marker)
            if idx == -1:
                break
            arg, end = _extract_brace_arg(s, idx + len(cmd) + 1)
            if arg is None:
                break
            s = s[:idx] + arg + s[end:]

    # Strip thousand separators between digits (e.g. 1,000 -> 1000) without breaking tuples
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)

    # Convert fractions, binomials, and roots (repeat to handle nesting)
    for _ in range(4):
        for fcmd in ("dfrac", "tfrac", "cfrac", "frac"):
            s = _replace_latex_binary_cmd(s, fcmd, "(({})/({}))")
        s = _replace_latex_binary_cmd(s, "binom", "binomial({}, {})")
        s = _replace_latex_binary_cmd(s, "dbinom", "binomial({}, {})")
        s = _replace_latex_sqrt(s)

    # Constants, operators, degrees, percents
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "*(pi/180)", s)
    s = re.sub(r"\^\s*\\circ\b", "*(pi/180)", s)
    s = s.replace("\\circ", "*(pi/180)")
    s = s.replace("\\%", "/100")
    s = re.sub(r"(?<=\d)%", "/100", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pm", "+")  # handled only if identical on both sides
    s = s.replace("\\infty", "oo")
    s = re.sub(r"\\pi\b", "pi", s)
    s = re.sub(r"\\ln\b", "log", s)
    for fn in ("arcsin", "arccos", "arctan", "sin", "cos", "tan", "cot", "sec", "csc", "log", "exp"):
        s = re.sub(rf"\\{fn}\b", fn, s)

    # Convert LaTeX exponent braces `^{...}` -> `**(...)` and bare `^` -> `**`
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    # Clean trailing period
    s = s.rstrip(". ")
    return s.strip()


def _split_top_level_commas(s: str) -> List[str]:
    """Split string by commas at brace/paren/bracket depth 0."""
    parts: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in s:
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return parts


def _parse_sympy_safe(expr_str: str):
    """Parse a preprocessed expression string into a SymPy object safely (returns None on failure)."""
    if not expr_str or len(expr_str) > 350:
        return None
    # Guard against huge integer exponents that could stall simplify()
    for m in re.finditer(r"\*\*\s*\(?\s*(\d+)", expr_str):
        if int(m.group(1)) > 2000:
            return None
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        transforms = standard_transformations + (
            implicit_multiplication_application,
            convert_xor,
        )
        local_dict = {
            "pi": sp.pi,
            "e": sp.E,
            "i": sp.I,
            "oo": sp.oo,
            "sqrt": sp.sqrt,
            "log": sp.log,
            "exp": sp.exp,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "cot": sp.cot,
            "sec": sp.sec,
            "csc": sp.csc,
            "arcsin": sp.asin,
            "arccos": sp.acos,
            "arctan": sp.atan,
            "binomial": sp.binomial,
        }
        return parse_expr(expr_str, local_dict=local_dict, transformations=transforms, evaluate=True)
    except Exception:
        return None


def _sympy_single_equal(pred_raw: str, gt_raw: str) -> bool:
    """Check algebraic or high-precision numeric equivalence of two single math expressions."""
    if _norm_math_ans(pred_raw) == _norm_math_ans(gt_raw):
        return True

    p_str = _latex_to_sympy_str(pred_raw)
    g_str = _latex_to_sympy_str(gt_raw)
    if not p_str or not g_str:
        return False
    if p_str.replace(" ", "") == g_str.replace(" ", ""):
        return True

    # Handle `x = <ans>` when ground truth is just `<ans>`
    if "=" in p_str and "=" not in g_str:
        lhs, rhs = p_str.split("=", 1)
        if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", lhs.strip()):
            p_str = rhs.strip()

    try:
        import sympy as sp
    except ImportError:
        return False

    ep = _parse_sympy_safe(p_str)
    eg = _parse_sympy_safe(g_str)
    if ep is None or eg is None:
        return False

    try:
        diff = ep - eg
        if diff == 0:
            return True
        # Fast numeric check for constant expressions first (avoids expensive simplify on mismatched answers)
        if not diff.free_symbols:
            vp = complex(ep.evalf(30))
            vg = complex(eg.evalf(30))
            scale = max(1.0, abs(vp), abs(vg))
            if abs(vp - vg) <= 1e-9 * scale:
                return True
            return False
        # Symbolic simplification for expressions with variables
        if sp.simplify(diff) == 0:
            return True
        if sp.expand(diff) == 0:
            return True
    except Exception:
        return False
    return False


def _math_symbolic_equal(pred_raw: str, gt_raw: str) -> bool:
    """Symbolic equivalence supporting tuples/intervals, sets, comma-lists, and degree stripping."""
    p = pred_raw.strip()
    g = gt_raw.strip()

    # 1. Exact fast path
    if _norm_math_ans(p) == _norm_math_ans(g):
        return True

    # 2. Strip \left / \right before inspecting outer delimiters
    p_clean = p.replace("\\left", "").replace("\\right", "").strip()
    g_clean = g.replace("\\left", "").replace("\\right", "").strip()

    # Unordered LaTeX set \{...\}
    if p_clean.startswith("\\{") and p_clean.endswith("\\}") and g_clean.startswith("\\{") and g_clean.endswith("\\}"):
        p_items = _split_top_level_commas(p_clean[2:-2])
        g_items = _split_top_level_commas(g_clean[2:-2])
        if len(p_items) == len(g_items):
            used = [False] * len(g_items)
            for pi in p_items:
                found = False
                for j, gi in enumerate(g_items):
                    if not used[j] and _sympy_single_equal(pi, gi):
                        used[j] = True
                        found = True
                        break
                if not found:
                    return False
            return True

    # Ordered tuple / interval with matching outer brackets `(a, b)`, `[a, b]`, `(a, b]`, `[a, b)`
    if (
        len(p_clean) >= 2
        and len(g_clean) >= 2
        and p_clean[0] in "(["
        and p_clean[-1] in ")]"
        and p_clean[0] == g_clean[0]
        and p_clean[-1] == g_clean[-1]
    ):
        p_items = _split_top_level_commas(p_clean[1:-1])
        g_items = _split_top_level_commas(g_clean[1:-1])
        if len(p_items) > 1 or len(g_items) > 1:
            if len(p_items) != len(g_items):
                return False
            return all(_sympy_single_equal(a, b) for a, b in zip(p_items, g_items))

    # Plain comma-separated list of solutions (e.g. `1, -2` vs `-2, 1`)
    p_commas = _split_top_level_commas(p_clean)
    g_commas = _split_top_level_commas(g_clean)
    if len(p_commas) > 1 and len(p_commas) == len(g_commas):
        used = [False] * len(g_commas)
        ok = True
        for pi in p_commas:
            found = False
            for j, gi in enumerate(g_commas):
                if not used[j] and _sympy_single_equal(pi, gi):
                    used[j] = True
                    found = True
                    break
            if not found:
                ok = False
                break
        if ok:
            return True

    # 3. Single expression symbolic check
    if _sympy_single_equal(p, g):
        return True

    # 4. Degree-symbol tolerance: MATH prompts asking "in degrees" often have gt="120" while pred="120^\circ"
    deg_re = re.compile(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ\b|\\circ\b")
    if bool(deg_re.search(p)) != bool(deg_re.search(g)):
        p_nd = deg_re.sub("", p).strip()
        g_nd = deg_re.sub("", g).strip()
        if _sympy_single_equal(p_nd, g_nd):
            return True

    return False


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
    raw_pred = boxed[-1]
    gt_raw = str(ground_truth)
    passed = _math_symbolic_equal(raw_pred, gt_raw)
    return VerifyResult(
        passed=passed,
        reward=1.0 if passed else 0.0,
        error="" if passed else f"mismatch:pred={_norm_math_ans(raw_pred)},gt={_norm_math_ans(gt_raw)}",
        elapsed_s=time.perf_counter() - t0,
        code_extracted=raw_pred,
    )


def verify_mcq_choice(
    completion: str,
    ground_truth: str,
    valid_choices: Optional[List[str]] = None,
) -> VerifyResult:
    """Deterministic verifier for general MCQ & exact-label reasoning tasks (GPQA, MMLU-Pro, BBH)."""
    t0 = time.perf_counter()
    think, answer = split_thinking(completion)
    if think and not answer:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0, "")
    text = answer if answer else completion

    def _clean_choice(s: str) -> str:
        c = s.strip().strip("$").strip()
        c = re.sub(r"^\\text\{(.*)\}$", r"\1", c)
        c = c.strip("()[]{}*. \t\n\r")
        return c.upper() if len(c) == 1 and c.isalpha() else c.lower()

    gt_norm = _clean_choice(str(ground_truth))
    allowed = {_clean_choice(c) for c in (valid_choices or [])}

    # 1. Prefer explicit \boxed{...} in final answer
    extracted = ""
    boxed = extract_boxed(text)
    if boxed:
        extracted = _clean_choice(boxed[-1])
        # Handle `\boxed{(A) some text}` or `\boxed{A. some text}`
        if allowed and extracted not in allowed:
            m = re.match(r"^\(?([A-Ja-j])\)?[\.\):\s]", boxed[-1].strip())
            if m and _clean_choice(m.group(1)) in allowed:
                extracted = _clean_choice(m.group(1))

    # 2. Fallback: explicit "Answer: X" / "Final Answer: (X)" pattern
    if not extracted or (allowed and extracted not in allowed):
        for pat in (
            r"(?:final\s+)?answer\s*(?:is|:)\s*\**\(?((?:invalid|valid|yes|no|[A-Ja-j]))\b\)?\**",
            r"^\s*\**\(?((?:invalid|valid|yes|no|[A-Ja-j]))\b\)?\**\s*\.?$",
        ):
            matches = re.findall(pat, text, flags=re.IGNORECASE | re.MULTILINE)
            if matches:
                cand = _clean_choice(matches[-1])
                if not allowed or cand in allowed:
                    extracted = cand
                    break

    if not extracted:
        return VerifyResult(False, 0.0, "no_choice_extracted", time.perf_counter() - t0, "")
    passed = extracted == gt_norm
    return VerifyResult(
        passed=passed,
        reward=1.0 if passed else 0.0,
        error="" if passed else f"mismatch:pred={extracted},gt={gt_norm}",
        elapsed_s=time.perf_counter() - t0,
        code_extracted=extracted,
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
    if domain == "mcq_choice":
        return verify_mcq_choice(
            completion=completion,
            ground_truth=str(task["ground_truth"]),
            valid_choices=task.get("valid_choices"),
        )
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
