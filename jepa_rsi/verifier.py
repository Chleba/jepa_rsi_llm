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

    import secrets
    sentinel = f"__JEPA_TESTS_OK_{secrets.token_hex(6)}__"
    full_script = code + "\n\n" + test_code + f"\nprint({sentinel!r})\n"
    rc, out, err, elapsed = _run_python_script(full_script, timeout_s=timeout_s)
    if rc == 0 and sentinel in out:
        return VerifyResult(True, 1.0, "", elapsed, code)
    if rc == 0 and sentinel not in out:
        return VerifyResult(False, 0.0, "early_exit_before_tests", elapsed, code)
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


_THREEJS_MOCK_HARNESS = r"""
const window = { innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1 };
class Vector2 {
  constructor(x = 0, y = 0) { this.x = x; this.y = y; }
  set(x, y) { this.x = x; this.y = y; return this; }
}
class Vector3 {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
  set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; }
  clone() { return new Vector3(this.x, this.y, this.z); }
  add(v) { this.x += v.x; this.y += v.y; this.z += v.z; return this; }
  sub(v) { this.x -= v.x; this.y -= v.y; this.z -= v.z; return this; }
  multiplyScalar(s) { this.x *= s; this.y *= s; this.z *= s; return this; }
  length() { return Math.hypot(this.x, this.y, this.z); }
  distanceTo(v) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); }
  normalize() { const l = this.length() || 1; this.x /= l; this.y /= l; this.z /= l; return this; }
  dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z; }
  cross(v) {
    const ax = this.x, ay = this.y, az = this.z;
    this.x = ay * v.z - az * v.y;
    this.y = az * v.x - ax * v.z;
    this.z = ax * v.y - ay * v.x;
    return this;
  }
  toArray() { return [this.x, this.y, this.z]; }
}
class Euler {
  constructor(x = 0, y = 0, z = 0, order = 'XYZ') { this.x = x; this.y = y; this.z = z; this.order = order; }
  set(x, y, z, order) { this.x = x; this.y = y; this.z = z; if (order) this.order = order; return this; }
  copy(e) { this.x = e.x; this.y = e.y; this.z = e.z; this.order = e.order; return this; }
  clone() { return new Euler(this.x, this.y, this.z, this.order); }
}
class Quaternion {
  constructor(x = 0, y = 0, z = 0, w = 1) { this.x = x; this.y = y; this.z = z; this.w = w; }
  set(x, y, z, w) { this.x = x; this.y = y; this.z = z; this.w = w; return this; }
  setFromAxisAngle(axis, angle) {
    const h = angle / 2, s = Math.sin(h);
    this.x = axis.x * s; this.y = axis.y * s; this.z = axis.z * s; this.w = Math.cos(h);
    return this;
  }
}
class Color {
  constructor(c = 0xffffff) { this.value = c; }
  set(c) { this.value = c; return this; }
  setHex(c) { this.value = c; return this; }
}
class Matrix4 {
  constructor() { this.elements = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]; }
  makeTranslation(x, y, z) { this.elements[12] = x; this.elements[13] = y; this.elements[14] = z; return this; }
  makeScale(x, y, z) { this.elements[0] = x; this.elements[5] = y; this.elements[10] = z; return this; }
  compose(pos, quat, scale) { this._pos = pos.clone(); this._scale = scale.clone(); return this; }
}
class Object3D {
  constructor() {
    this.type = 'Object3D';
    this.name = '';
    this.position = new Vector3(0, 0, 0);
    this.rotation = new Euler(0, 0, 0);
    this.quaternion = new Quaternion();
    this.scale = new Vector3(1, 1, 1);
    this.children = [];
    this.parent = null;
    this.userData = {};
    this.visible = true;
    this.castShadow = false;
    this.receiveShadow = false;
    this._lookAtTarget = null;
  }
  add(...objs) {
    for (const o of objs) {
      if (o && o !== this) { o.parent = this; this.children.push(o); }
    }
    return this;
  }
  remove(o) {
    const i = this.children.indexOf(o);
    if (i >= 0) { this.children.splice(i, 1); o.parent = null; }
    return this;
  }
  lookAt(x, y, z) {
    if (x && typeof x === 'object') this._lookAtTarget = new Vector3(x.x, x.y, x.z);
    else this._lookAtTarget = new Vector3(x || 0, y || 0, z || 0);
  }
  traverse(cb) { cb(this); for (const c of this.children) c.traverse(cb); }
  getObjectByName(name) {
    if (this.name === name) return this;
    for (const c of this.children) { const f = c.getObjectByName(name); if (f) return f; }
    return undefined;
  }
  getWorldPosition(target = new Vector3()) {
    let x = 0, y = 0, z = 0;
    const chain = [];
    let cur = this;
    while (cur) { chain.push(cur); cur = cur.parent; }
    chain.reverse();
    let sx = 1, sy = 1, sz = 1;
    for (const node of chain) {
      x += node.position.x * sx;
      y += node.position.y * sy;
      z += node.position.z * sz;
      sx *= node.scale.x; sy *= node.scale.y; sz *= node.scale.z;
    }
    target.set(x, y, z);
    return target;
  }
  updateMatrixWorld() {}
}
class Scene extends Object3D { constructor() { super(); this.type = 'Scene'; this.background = null; this.fog = null; } }
class Group extends Object3D { constructor() { super(); this.type = 'Group'; } }
class GeometryBase {
  constructor(type, params) { this.type = type; this.parameters = params; this.attributes = {}; }
  setAttribute(name, attr) { this.attributes[name] = attr; return this; }
  computeVertexNormals() {}
}
class BoxGeometry extends GeometryBase {
  constructor(width = 1, height = 1, depth = 1) { super('BoxGeometry', { width, height, depth }); }
}
class SphereGeometry extends GeometryBase {
  constructor(radius = 1, widthSegments = 32, heightSegments = 16) { super('SphereGeometry', { radius, widthSegments, heightSegments }); }
}
class CylinderGeometry extends GeometryBase {
  constructor(radiusTop = 1, radiusBottom = 1, height = 1, radialSegments = 32) { super('CylinderGeometry', { radiusTop, radiusBottom, height, radialSegments }); }
}
class ConeGeometry extends GeometryBase {
  constructor(radius = 1, height = 1, radialSegments = 32) { super('ConeGeometry', { radius, height, radialSegments }); }
}
class TorusGeometry extends GeometryBase {
  constructor(radius = 1, tube = 0.4, radialSegments = 12, tubularSegments = 48) { super('TorusGeometry', { radius, tube, radialSegments, tubularSegments }); }
}
class PlaneGeometry extends GeometryBase {
  constructor(width = 1, height = 1) { super('PlaneGeometry', { width, height }); }
}
class RingGeometry extends GeometryBase {
  constructor(innerRadius = 0.5, outerRadius = 1, thetaSegments = 32) { super('RingGeometry', { innerRadius, outerRadius, thetaSegments }); }
}
class OctahedronGeometry extends GeometryBase { constructor(radius = 1, detail = 0) { super('OctahedronGeometry', { radius, detail }); } }
class IcosahedronGeometry extends GeometryBase { constructor(radius = 1, detail = 0) { super('IcosahedronGeometry', { radius, detail }); } }
class DodecahedronGeometry extends GeometryBase { constructor(radius = 1, detail = 0) { super('DodecahedronGeometry', { radius, detail }); } }
class CircleGeometry extends GeometryBase { constructor(radius = 1, segments = 32) { super('CircleGeometry', { radius, segments }); } }
class CapsuleGeometry extends GeometryBase { constructor(radius = 1, length = 1) { super('CapsuleGeometry', { radius, length }); } }
class Fog { constructor(color, near = 1, far = 1000) { this.color = new Color(color); this.near = near; this.far = far; } }
class FogExp2 { constructor(color, density = 0.00025) { this.color = new Color(color); this.density = density; } }
class BufferGeometry extends GeometryBase { constructor() { super('BufferGeometry', {}); } }
class BufferAttribute { constructor(array, itemSize) { this.array = array; this.itemSize = itemSize; this.count = array.length / itemSize; } }
class Float32BufferAttribute extends BufferAttribute { constructor(array, itemSize) { super(new Float32Array(array), itemSize); } }
class MaterialBase { constructor(type, params = {}) { this.type = type; Object.assign(this, params); } }
class MeshStandardMaterial extends MaterialBase { constructor(p) { super('MeshStandardMaterial', p); } }
class MeshPhongMaterial extends MaterialBase { constructor(p) { super('MeshPhongMaterial', p); } }
class MeshBasicMaterial extends MaterialBase { constructor(p) { super('MeshBasicMaterial', p); } }
class MeshLambertMaterial extends MaterialBase { constructor(p) { super('MeshLambertMaterial', p); } }
class MeshPhysicalMaterial extends MaterialBase { constructor(p) { super('MeshPhysicalMaterial', p); } }
class Mesh extends Object3D {
  constructor(geometry = null, material = null) { super(); this.type = 'Mesh'; this.isMesh = true; this.geometry = geometry; this.material = material; }
}
class InstancedMesh extends Mesh {
  constructor(geometry, material, count) {
    super(geometry, material);
    this.type = 'InstancedMesh'; this.count = count; this._matrices = new Array(count).fill(null);
  }
  setMatrixAt(i, m) { this._matrices[i] = m; }
}
class Light extends Object3D {
  constructor(type, color = 0xffffff, intensity = 1) {
    super();
    this.type = type; this.isLight = true; this.color = new Color(color); this.intensity = intensity;
    this.shadow = { mapSize: new Vector2(512, 512), camera: { near: 0.5, far: 500, left: -10, right: 10, top: 10, bottom: -10 }, bias: 0 };
  }
}
class AmbientLight extends Light { constructor(c, i) { super('AmbientLight', c, i); } }
class DirectionalLight extends Light { constructor(c, i) { super('DirectionalLight', c, i); this.target = new Object3D(); } }
class PointLight extends Light { constructor(c, i, distance = 0, decay = 2) { super('PointLight', c, i); this.distance = distance; this.decay = decay; } }
class HemisphereLight extends Light { constructor(sky, ground, i = 1) { super('HemisphereLight', sky, i); this.groundColor = new Color(ground); } }
class SpotLight extends Light { constructor(c, i, distance = 0, angle = Math.PI / 3) { super('SpotLight', c, i); this.distance = distance; this.angle = angle; this.target = new Object3D(); } }
class PerspectiveCamera extends Object3D {
  constructor(fov = 50, aspect = 1, near = 0.1, far = 2000) { super(); this.type = 'PerspectiveCamera'; this.isCamera = true; this.fov = fov; this.aspect = aspect; this.near = near; this.far = far; }
}
class OrthographicCamera extends Object3D {
  constructor(l, r, t, b, near = 0.1, far = 2000) { super(); this.type = 'OrthographicCamera'; this.isCamera = true; this.left = l; this.right = r; this.top = t; this.bottom = b; this.near = near; this.far = far; }
}
const THREE = {
  Vector2, Vector3, Euler, Quaternion, Color, Matrix4, Object3D, Scene, Group, Mesh, InstancedMesh,
  BoxGeometry, SphereGeometry, CylinderGeometry, ConeGeometry, TorusGeometry, PlaneGeometry, RingGeometry,
  CircleGeometry, CapsuleGeometry, Fog, FogExp2,
  OctahedronGeometry, IcosahedronGeometry, DodecahedronGeometry, BufferGeometry, BufferAttribute, Float32BufferAttribute,
  MeshStandardMaterial, MeshPhongMaterial, MeshBasicMaterial, MeshLambertMaterial, MeshPhysicalMaterial,
  AmbientLight, DirectionalLight, PointLight, HemisphereLight, SpotLight,
  PerspectiveCamera, OrthographicCamera,
  DoubleSide: 2, FrontSide: 0, BackSide: 1,
  MathUtils: { degToRad: d => d * Math.PI / 180, radToDeg: r => r * 180 / Math.PI, clamp: (x, a, b) => Math.max(a, Math.min(b, x)) },
};
function assert(cond, msg) { if (!cond) throw new Error('AssertionError: ' + (msg || 'failed')); }
function approx(a, b, tol = 1e-3) { return Math.abs(a - b) <= tol; }
"""


def extract_js_code(text: str) -> str:
    """Extract JavaScript code from fenced blocks after `</think>`."""
    _, answer = split_thinking(text)
    search_text = answer if answer else text
    js_blocks = re.findall(r"```(?:javascript|js|mjs)\s*\n(.*?)```", search_text, flags=re.DOTALL | re.IGNORECASE)
    if js_blocks:
        return js_blocks[-1].strip()
    any_blocks = re.findall(r"```[a-zA-Z0-9_]*\s*\n(.*?)```", search_text, flags=re.DOTALL)
    if any_blocks:
        return any_blocks[-1].strip()
    if "function buildScene" in search_text or "const buildScene" in search_text:
        return search_text.strip()
    return ""


def verify_threejs_scene(completion: str, test_js: str, timeout_s: float = 5.0) -> VerifyResult:
    """Execute model's `buildScene(THREE)` JS in Node.js against a deterministic headless mock THREE."""
    t0 = time.perf_counter()
    think, answer = split_thinking(completion)
    if think and not answer:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0, "")
    js_code = extract_js_code(completion)
    if not js_code:
        return VerifyResult(False, 0.0, "empty_js_code", time.perf_counter() - t0, "")
    # Strip ES export/import boilerplate cleanly if model emitted `export function buildScene`
    js_clean = re.sub(r"^\s*import\s+.*?;?\s*$", "", js_code, flags=re.MULTILINE)
    js_clean = re.sub(r"\bexport\s+default\s+", "", js_clean)
    js_clean = re.sub(r"\bexport\s+(?=function|const|let|var)", "", js_clean)

    script = (
        _THREEJS_MOCK_HARNESS
        + "\n// --- MODEL CODE ---\n"
        + js_clean
        + "\n// --- VERIFICATION TESTS ---\n"
        + "if (typeof buildScene !== 'function') throw new Error('Missing function buildScene(THREE)');\n"
        + "const result = buildScene(THREE);\n"
        + test_js
        + "\n"
    )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".cjs", delete=False, encoding="utf-8") as f:
            f.write(script)
            tmp_path = f.name
        proc = subprocess.run(
            ["node", "--disallow-code-generation-from-strings", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode == 0:
            return VerifyResult(True, 1.0, "", elapsed, js_code)
        err = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
        return VerifyResult(False, 0.0, err[:400], elapsed, js_code)
    except subprocess.TimeoutExpired:
        return VerifyResult(False, 0.0, f"timeout>{timeout_s}s", time.perf_counter() - t0, js_code)
    except Exception as e:
        return VerifyResult(False, 0.0, str(e), time.perf_counter() - t0, js_code)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def extract_glsl_code(text: str) -> str:
    """Extract GLSL shader source from fenced blocks after `</think>`."""
    _, answer = split_thinking(text)
    search_text = answer if answer else text
    blocks = re.findall(
        r"```(?:glsl|frag|vert|shader|c|cpp)?\s*\n(.*?)```",
        search_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if blocks:
        for b in reversed(blocks):
            if "void main" in b:
                return b.strip()
        return blocks[-1].strip()
    if "void main" in search_text:
        return search_text.strip()
    return ""


def verify_glsl_shader(
    completion: str,
    stage: str = "frag",
    required_symbols: Optional[List[str]] = None,
    min_lines: int = 8,
    timeout_s: float = 5.0,
) -> VerifyResult:
    """Compile GLSL shader with `glslangValidator` and enforce required symbols + non-stub length."""
    t0 = time.perf_counter()
    think, answer = split_thinking(completion)
    if think and not answer:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0, "")
    src = extract_glsl_code(completion)
    if not src:
        return VerifyResult(False, 0.0, "empty_glsl_code", time.perf_counter() - t0, "")
    non_empty = [ln for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("//")]
    if len(non_empty) < min_lines:
        return VerifyResult(False, 0.0, f"too_short:{len(non_empty)}<{min_lines}", time.perf_counter() - t0, src)
    if "void main" not in src:
        return VerifyResult(False, 0.0, "missing_void_main", time.perf_counter() - t0, src)
    for sym in required_symbols or []:
        if sym not in src:
            return VerifyResult(False, 0.0, f"missing_symbol:{sym}", time.perf_counter() - t0, src)

    # Ensure #version directive is present so glslangValidator compiles strictly
    compile_src = src
    if not re.search(r"^\s*#version\s+\d+", compile_src, flags=re.MULTILINE):
        compile_src = "#version 300 es\nprecision highp float;\n" + compile_src

    try:
        proc = subprocess.run(
            ["glslangValidator", "--stdin", "-S", stage],
            input=compile_src,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
        elapsed = time.perf_counter() - t0
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode == 0 and "ERROR:" not in combined:
            return VerifyResult(True, 1.0, "", elapsed, src)
        err_lines = [ln for ln in combined.splitlines() if "ERROR:" in ln]
        err_msg = err_lines[0] if err_lines else combined[:300]
        return VerifyResult(False, 0.0, f"glsl_error:{err_msg[:260]}", elapsed, src)
    except subprocess.TimeoutExpired:
        return VerifyResult(False, 0.0, f"timeout>{timeout_s}s", time.perf_counter() - t0, src)
    except Exception as e:
        return VerifyResult(False, 0.0, f"glsl_exec_err:{e}", time.perf_counter() - t0, src)


def extract_rust_code(text: str) -> str:
    """Extract Rust source code from fenced blocks after `</think>`."""
    _, answer = split_thinking(text)
    search_text = answer if answer else text
    blocks = re.findall(r"```(?:rust|rs)\s*\n(.*?)```", search_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    any_blocks = re.findall(r"```[a-zA-Z0-9_]*\s*\n(.*?)```", search_text, flags=re.DOTALL)
    if any_blocks:
        return max(any_blocks, key=len).strip()
    if "fn " in search_text:
        return search_text.strip()
    return ""


def verify_rust_test(
    completion: str,
    test_code: str,
    timeout_s: float = 12.0,
) -> VerifyResult:
    """Compile and execute Rust solution against hidden deterministic unit tests with stdout sentinel."""
    import secrets

    t0 = time.perf_counter()
    think, answer = split_thinking(completion)
    if think and not answer:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0, "")
    code = extract_rust_code(completion)
    if not code:
        return VerifyResult(False, 0.0, "empty_rust_code", time.perf_counter() - t0, "")

    sentinel = f"__JEPA_RUST_OK_{secrets.token_hex(6)}__"
    harness = (
        "#![allow(dead_code, unused_imports, unused_variables, unused_mut)]\n"
        + code
        + "\n\n#[cfg(test)]\nmod __jepa_hidden_tests {\n"
        + "    use super::*;\n"
        + "    #[test]\n"
        + "    fn zzz_jepa_run_all() {\n"
        + test_code
        + f'\n        println!("{sentinel}");\n'
        + "    }\n"
        + "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="jepa_rust_") as tmpdir:
        src_path = os.path.join(tmpdir, "solution.rs")
        bin_path = os.path.join(tmpdir, "solution_test")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(harness)
        compile_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", tmpdir),
            "RUSTUP_HOME": os.environ.get("RUSTUP_HOME", os.path.expanduser("~/.rustup")),
            "CARGO_HOME": os.environ.get("CARGO_HOME", os.path.expanduser("~/.cargo")),
        }
        run_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": tmpdir}
        try:
            comp = subprocess.run(
                ["rustc", "--edition", "2021", "--test", "-O", src_path, "-o", bin_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                env=compile_env,
            )
            if comp.returncode != 0:
                err_lines = [ln for ln in comp.stderr.splitlines() if ln.strip().startswith("error")]
                err_msg = err_lines[0] if err_lines else comp.stderr.strip()[:260]
                return VerifyResult(False, 0.0, f"rustc_error:{err_msg[:260]}", time.perf_counter() - t0, code)
            run = subprocess.run(
                [bin_path, "__jepa_hidden_tests::zzz_jepa_run_all", "--exact", "--nocapture", "--test-threads=1"],
                capture_output=True,
                text=True,
                timeout=max(4.0, timeout_s / 2.0),
                cwd=tmpdir,
                env=run_env,
                start_new_session=True,
                preexec_fn=_sandbox_preexec(mem_mb=1024, cpu_s=6),
            )
            elapsed = time.perf_counter() - t0
            if run.returncode == 0 and sentinel in run.stdout:
                return VerifyResult(True, 1.0, "", elapsed, code)
            if run.returncode == 0 and sentinel not in run.stdout:
                return VerifyResult(False, 0.0, "early_exit_before_tests", elapsed, code)
            err = (run.stderr or run.stdout or f"rc={run.returncode}").strip()
            return VerifyResult(False, 0.0, f"rust_test_fail:{err[:260]}", elapsed, code)
        except subprocess.TimeoutExpired:
            return VerifyResult(False, 0.0, f"timeout>{timeout_s}s", time.perf_counter() - t0, code)
        except Exception as e:
            return VerifyResult(False, 0.0, f"rust_exec_err:{e}", time.perf_counter() - t0, code)


def verify_finqa_scalar(completion: str, ground_truth: str, rel_tol: float = 0.015) -> VerifyResult:
    """Strict FinQA scalar verifier: rejects prose/\\text{...}/parentheticals inside \\boxed{...}!"""
    t0 = time.perf_counter()
    think, ans = split_thinking(completion)
    if think and not ans:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0)
    search = ans if ans else completion
    boxed = extract_boxed(search)
    pred_raw = boxed[-1].strip() if boxed else ""
    if not pred_raw:
        return VerifyResult(False, 0.0, "no_boxed_answer", time.perf_counter() - t0)
    # Reject messy prose inside \boxed{...} — the exact cause of 4/7 FinQA losses in v5.1!
    if "\\text" in pred_raw or "(" in pred_raw or ")" in pred_raw or len(pred_raw) > 28:
        return VerifyResult(False, 0.0, f"messy_boxed:{pred_raw[:40]}", time.perf_counter() - t0)

    gt = str(ground_truth).strip()
    gt_low = gt.lower()
    p_low = re.sub(r"[^a-z0-9.%+-]", "", pred_raw.replace("\\%", "%").lower())
    if gt_low in ("yes", "no"):
        ok = p_low == gt_low
        return VerifyResult(ok, 1.0 if ok else 0.0, "" if ok else f"mismatch:{pred_raw}!={gt}", time.perf_counter() - t0, pred_raw)

    def _parse_num(s: str) -> Tuple[Optional[float], bool]:
        s2 = s.replace("\\%", "%").replace("$", "").replace(",", "").strip()
        is_pct = s2.endswith("%")
        s2 = s2.rstrip("%").strip()
        try:
            return float(s2), is_pct
        except Exception:
            return None, is_pct

    pv, p_pct = _parse_num(pred_raw)
    gv, g_pct = _parse_num(gt)
    if pv is None or gv is None:
        ok = p_low == re.sub(r"[^a-z0-9.%+-]", "", gt_low)
        return VerifyResult(ok, 1.0 if ok else 0.0, "" if ok else f"mismatch:{pred_raw}!={gt}", time.perf_counter() - t0, pred_raw)

    # Check direct equality or percent/decimal conversion (e.g. 0.32 vs 32%)
    cands = [pv]
    if p_pct and not g_pct:
        cands.append(pv / 100.0)
    elif g_pct and not p_pct:
        cands.append(pv * 100.0)
    for c in cands:
        denom = max(abs(gv), 1e-6)
        if abs(c - gv) <= max(1e-4, rel_tol * denom):
            return VerifyResult(True, 1.0, "", time.perf_counter() - t0, pred_raw)
    return VerifyResult(False, 0.0, f"mismatch:{pred_raw}!={gt}", time.perf_counter() - t0, pred_raw)


def verify_exact_clean(completion: str, ground_truth: str) -> VerifyResult:
    """Strict short-answer verifier inside \\boxed{...} rejecting markdown wrappers like **no.**."""
    t0 = time.perf_counter()
    think, ans = split_thinking(completion)
    if think and not ans:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0)
    search = ans if ans else completion
    boxed = extract_boxed(search)
    pred_raw = boxed[-1].strip() if boxed else ""
    if not pred_raw:
        return VerifyResult(False, 0.0, "no_boxed_answer", time.perf_counter() - t0)
    if "**" in pred_raw or "__" in pred_raw:
        return VerifyResult(False, 0.0, f"markdown_in_boxed:{pred_raw[:30]}", time.perf_counter() - t0)
    p_norm = re.sub(r"\s+", " ", pred_raw.strip().lower()).rstrip(".")
    g_norm = re.sub(r"\s+", " ", str(ground_truth).strip().lower()).rstrip(".")
    ok = p_norm == g_norm
    return VerifyResult(ok, 1.0 if ok else 0.0, "" if ok else f"mismatch:{p_norm}!={g_norm}", time.perf_counter() - t0, pred_raw)


def verify_ifeval_rlvr(completion: str, task: Dict[str, Any]) -> VerifyResult:
    """Deterministic IFEval verifier supporting both Matilda instruction_id_list and allenai/RLVR-IFeval."""
    t0 = time.perf_counter()
    think, ans = split_thinking(completion)
    if think and not ans:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0)
    text = (ans if ans else completion).strip()
    if not text:
        return VerifyResult(False, 0.0, "empty_response", time.perf_counter() - t0)

    # Path 1: Matilda/Google IFEval format
    if task.get("instruction_id_list"):
        from jepa_rsi.matilda_graders import verify_ifeval
        return verify_ifeval(completion, task["instruction_id_list"], task.get("kwargs_list") or [{}] * len(task["instruction_id_list"]))

    # Path 2: allenai/RLVR-IFeval ground_truth spec
    spec = task.get("rlvr_spec") or {}
    fn = str(spec.get("func_name") or "")
    N = spec.get("N")
    q = str(spec.get("quantifier") or "at least").lower()

    def _rel(actual: int, target: int) -> bool:
        if "less" in q or "at most" in q or "fewer" in q:
            return actual <= target if "most" in q else actual < target
        if "around" in q:
            return abs(actual - target) <= max(3, int(0.15 * target))
        if "exact" in q:
            return actual == target
        return actual >= target

    words = re.findall(r"[A-Za-z0-9'-]+", text)
    ok = False
    if fn == "validate_lowercase":
        ok = (text == text.lower()) and any(c.isalpha() for c in text)
    elif fn == "validate_uppercase":
        ok = (text == text.upper()) and any(c.isalpha() for c in text)
    elif fn == "validate_frequency_capital_words" and N is not None:
        cap_words = [w for w in re.findall(r"\b[A-Za-z]+\b", text) if len(w) >= 2 and w.isupper()]
        ok = _rel(len(cap_words), int(N))
    elif fn == "validate_highlighted_sections" and N is not None:
        hl = re.findall(r"\*[^*\n]+\*", text)
        ok = len(hl) >= int(N)
    elif fn == "verify_paragraph_count" and N is not None:
        paras = [p for p in re.split(r"\n\s*\n|\*\*\*", text) if p.strip()]
        ok = len(paras) == int(N)
    elif fn == "validate_sections" and N is not None:
        splitter = str(spec.get("section_splitter") or "Section")
        cnt = len(re.findall(re.escape(splitter), text, flags=re.I))
        ok = cnt >= int(N)
    elif fn == "validate_word_constraint" and N is not None:
        ok = _rel(len(words), int(N))
    elif fn == "validate_forbidden_words":
        forb = [str(w).lower() for w in (spec.get("forbidden_words") or []) if w]
        low = text.lower()
        ok = all(not re.search(rf"\b{re.escape(w)}\b", low) for w in forb)
    elif fn == "verify_keywords":
        kws = [str(w).lower() for w in (spec.get("keyword_list") or []) if w]
        low = text.lower()
        ok = all(w in low for w in kws)
    elif fn == "validate_end":
        ep = str(spec.get("end_phrase") or "").strip()
        ok = bool(ep) and text.rstrip().endswith(ep)
    elif fn == "verify_postscript":
        pm = str(spec.get("postscript_marker") or "P.S.").strip()
        ok = pm.lower() in text.lower()
    elif fn == "validate_quotation":
        ok = len(text) >= 2 and text[0] in ('"', "“") and text[-1] in ('"', "”")
    elif fn == "validate_two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        ok = len(parts) == 2
    elif fn == "validate_bullets" and N is not None:
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", text)
        ok = len(bullets) == int(N)
    else:
        return VerifyResult(False, 0.0, f"unsupported_rlvr_fn:{fn}", time.perf_counter() - t0)

    return VerifyResult(ok, 1.0 if ok else 0.0, "" if ok else f"rlvr_fail:{fn}", time.perf_counter() - t0)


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
    if domain == "finqa_scalar":
        return verify_finqa_scalar(completion=completion, ground_truth=str(task["ground_truth"]))
    if domain == "exact_clean":
        return verify_exact_clean(completion=completion, ground_truth=str(task["ground_truth"]))
    if domain == "ifeval_rlvr":
        return verify_ifeval_rlvr(completion=completion, task=task)
    if domain == "zebralogic_csp":
        from jepa_rsi.matilda_graders import verify_zebralogic
        return verify_zebralogic(completion=completion, solution=task["solution"])
    if domain == "mcq_choice":
        return verify_mcq_choice(
            completion=completion,
            ground_truth=str(task["ground_truth"]),
            valid_choices=task.get("valid_choices"),
        )
    if domain == "threejs_node":
        return verify_threejs_scene(
            completion=completion,
            test_js=task["test_js"],
            timeout_s=timeout_s,
        )
    if domain == "glsl_shader":
        return verify_glsl_shader(
            completion=completion,
            stage=str(task.get("stage", "frag")),
            required_symbols=task.get("required_symbols"),
            min_lines=int(task.get("min_lines", 8)),
            timeout_s=timeout_s,
        )
    if domain == "rust_test":
        return verify_rust_test(
            completion=completion,
            test_code=task["test_code"],
            timeout_s=max(timeout_s, 12.0),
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
