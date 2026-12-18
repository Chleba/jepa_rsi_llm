"""Deterministic, zero-LLM-judge graders for all 24 Matilda-Quokka-1-40B benchmarks.

Reuses `jepa_rsi/verifier.py` (`python_assert`, `python_io`, `math_boxed`, `mcq_choice`) and adds:
  - `math_numeric`   : SymPy symbolic + relative numeric tolerance (SciBench, FinQA, TheoremQA)
  - `exact_boxed`    : Case-insensitive normalized exact/set match inside \\boxed{...} (BBEH, LegalBench, RULER)
  - `cruxeval_out`   : Python `ast.literal_eval` exact structural match (CRUXEval)
  - `zebralogic`     : Cell-by-cell puzzle grid exact match (ZebraLogic)
  - `bfcl_ast`       : Function-call name & argument-value AST match against `possible_answer` (BFCL)
  - `ifeval`         : All 25 Google IFEval strict deterministic constraint checkers (IFEval)
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from jepa_rsi.verifier import (
    VerifyResult,
    extract_boxed,
    split_thinking,
    verify_math_boxed,
    verify_task as _base_verify_task,
)


def _strip_think(completion: str) -> Tuple[str, bool]:
    """Return `(answer_text, truncated_in_think)`."""
    think, ans = split_thinking(completion)
    if think and not ans:
        return "", True
    return (ans if ans else completion).strip(), False


def _to_float(s: str) -> Optional[float]:
    t = str(s).strip().replace(",", "").replace("$", "").replace(" ", "")
    t = re.sub(r"^\\text\{(.*)\}$", r"\1", t)
    pct = False
    if t.endswith("%") or t.endswith("\\%"):
        pct = True
        t = t.replace("\\%", "").rstrip("%")
    try:
        v = float(t)
        return v / 100.0 if pct else v
    except Exception:
        return None


def verify_math_numeric(completion: str, ground_truth: str, rel_tol: float = 0.015) -> VerifyResult:
    """Exact SymPy match OR close floating-point match (handles SciBench/FinQA/TheoremQA rounding & %)."""
    t0 = time.perf_counter()
    vr = verify_math_boxed(completion, ground_truth)
    if vr.passed:
        return vr
    ans, trunc = _strip_think(completion)
    if trunc:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0, "")
    boxed = extract_boxed(ans) or extract_boxed(completion)
    if not boxed:
        return VerifyResult(False, 0.0, "no_boxed_answer", time.perf_counter() - t0, "")
    pred_raw = boxed[-1]
    pv, gv = _to_float(pred_raw), _to_float(ground_truth)
    if pv is not None and gv is not None:
        # Handle percent-vs-decimal mismatch (e.g., FinQA gt="14.2%" vs pred="14.2" or "0.142")
        for cand in (pv, pv / 100.0, pv * 100.0):
            if math.isclose(cand, gv, rel_tol=rel_tol, abs_tol=1e-3):
                # Only allow 100x scaling when one side had a % sign
                if cand == pv or ("%" in str(ground_truth)) != ("%" in str(pred_raw)):
                    return VerifyResult(True, 1.0, "", time.perf_counter() - t0, pred_raw)
    # Boolean / string TheoremQA answers (e.g. "True", "False")
    if pred_raw.strip().lower() == str(ground_truth).strip().lower():
        return VerifyResult(True, 1.0, "", time.perf_counter() - t0, pred_raw)
    return VerifyResult(False, 0.0, f"mismatch:pred={pred_raw[:40]},gt={str(ground_truth)[:40]}", time.perf_counter() - t0, pred_raw)


def _norm_text(s: str) -> str:
    t = str(s).strip()
    t = re.sub(r"^\\text\{(.*)\}$", r"\1", t)
    t = t.strip("`\"'$. \t\n\r")
    t = re.sub(r"\s+", " ", t).lower()
    return t


def verify_exact_boxed(completion: str, ground_truth: str, expected_items: Optional[List[str]] = None) -> VerifyResult:
    """Normalized exact answer match inside \\boxed{...} (BBEH, LegalBench, RULER)."""
    t0 = time.perf_counter()
    ans, trunc = _strip_think(completion)
    if trunc:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0, "")
    boxed = extract_boxed(ans)
    pred = boxed[-1] if boxed else ""
    if not pred:
        # Fallback: last non-empty line or "Answer: ..."
        m = re.findall(r"(?:final\s+)?answer\s*(?:is|:)\s*(.+)", ans, flags=re.IGNORECASE)
        pred = m[-1].strip() if m else (ans.splitlines()[-1].strip() if ans else "")
    if not pred:
        return VerifyResult(False, 0.0, "empty_answer", time.perf_counter() - t0, "")

    if expected_items:
        # Multi-needle RULER: every expected needle must appear in normalized answer
        hay = _norm_text(pred) + " " + _norm_text(ans)
        ok = all(_norm_text(item) in hay for item in expected_items)
        return VerifyResult(ok, 1.0 if ok else 0.0, "" if ok else "missing_ruler_needle", time.perf_counter() - t0, pred)

    p_n = _norm_text(pred)
    g_n = _norm_text(ground_truth)
    # Also strip outer parens like "(A)" vs "A"
    p_n2 = p_n.strip("()")
    g_n2 = g_n.strip("()")
    ok = (p_n == g_n) or (p_n2 == g_n2)
    return VerifyResult(ok, 1.0 if ok else 0.0, "" if ok else f"mismatch:pred={p_n[:40]},gt={g_n[:40]}", time.perf_counter() - t0, pred)


def verify_cruxeval_output(completion: str, ground_truth: str) -> VerifyResult:
    """Verify CRUXEval-O predicted Python return value via `ast.literal_eval`."""
    t0 = time.perf_counter()
    ans, trunc = _strip_think(completion)
    if trunc:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0, "")
    boxed = extract_boxed(ans)
    pred = boxed[-1].strip() if boxed else ""
    if not pred:
        code_b = re.findall(r"```(?:python|py)?\s*\n(.*?)```", ans, flags=re.DOTALL | re.IGNORECASE)
        if code_b:
            pred = code_b[-1].strip()
        else:
            pred = ans.splitlines()[-1].strip() if ans else ""
    # Strip `assert f(...) == ` prefix if model echoed an assert line
    if "==" in pred:
        pred = pred.split("==")[-1].strip()
    pred = pred.strip("`").strip()
    if not pred:
        return VerifyResult(False, 0.0, "empty_answer", time.perf_counter() - t0, "")
    try:
        pv = ast.literal_eval(pred)
        gv = ast.literal_eval(str(ground_truth).strip())
        ok = (pv == gv) and (type(pv) is type(gv) or (isinstance(pv, (int, float)) and isinstance(gv, (int, float))))
        return VerifyResult(ok, 1.0 if ok else 0.0, "" if ok else f"mismatch:pred={pred[:40]}", time.perf_counter() - t0, pred)
    except Exception:
        ok = pred == str(ground_truth).strip()
        return VerifyResult(ok, 1.0 if ok else 0.0, "" if ok else f"parse_mismatch:{pred[:40]}", time.perf_counter() - t0, pred)


def verify_zebralogic(completion: str, solution: Dict[str, Any]) -> VerifyResult:
    """Verify ZebraLogic grid solution cell-by-cell from JSON block."""
    t0 = time.perf_counter()
    ans, trunc = _strip_think(completion)
    if trunc:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0, "")
    # Extract JSON object from fenced block or raw braces
    jblocks = re.findall(r"```(?:json)?\s*\n(.*?)```", ans, flags=re.DOTALL | re.IGNORECASE)
    cand_strs = list(reversed(jblocks))
    m_obj = re.findall(r"\{[^{}]*\"rows\"[\s\S]*\}", ans)
    cand_strs.extend(reversed(m_obj))
    parsed = None
    for s in cand_strs:
        try:
            obj = json.loads(s.strip())
            if isinstance(obj, dict) and "rows" in obj:
                parsed = obj
                break
        except Exception:
            continue
    if parsed is None:
        return VerifyResult(False, 0.0, "no_valid_json_grid", time.perf_counter() - t0, "")

    gt_rows = solution["rows"]
    pred_rows = parsed.get("rows")
    if not isinstance(pred_rows, list) or len(pred_rows) != len(gt_rows):
        return VerifyResult(False, 0.0, "row_count_mismatch", time.perf_counter() - t0, "")

    def _norm_row(r: List[Any]) -> List[str]:
        return [re.sub(r"\s+", " ", str(c).strip().lower()) for c in r]

    # Sort both by House number (column 0) so row order doesn't falsely penalize
    gt_norm = sorted([_norm_row(r) for r in gt_rows], key=lambda x: x[0] if x else "")
    pr_norm = sorted([_norm_row(r) for r in pred_rows if isinstance(r, list)], key=lambda x: x[0] if x else "")
    ok = pr_norm == gt_norm
    return VerifyResult(ok, 1.0 if ok else 0.0, "" if ok else "grid_cell_mismatch", time.perf_counter() - t0, "")


def _parse_bfcl_calls(ans: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Parse JSON list/dict or Python-syntax calls `[fn(a=1, b="x")]`."""
    # 1. Try fenced JSON or raw JSON
    jblocks = re.findall(r"```(?:json|python)?\s*\n(.*?)```", ans, flags=re.DOTALL | re.IGNORECASE)
    cands = list(reversed(jblocks)) + [ans]
    for txt in cands:
        s = txt.strip()
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                obj = [obj]
            if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
                out = []
                for item in obj:
                    if "name" in item and "arguments" in item:
                        args = item["arguments"]
                        if isinstance(args, str):
                            args = json.loads(args)
                        out.append((str(item["name"]), dict(args)))
                    elif len(item) == 1:
                        fn, args = next(iter(item.items()))
                        if isinstance(args, dict):
                            out.append((str(fn), dict(args)))
                if out:
                    return out
        except Exception:
            pass
        # 2. Try Python AST call parsing: `[func(k=v), ...]` or `func(k=v)`
        try:
            tree = ast.parse(s, mode="eval")
            nodes = tree.body.elts if isinstance(tree.body, (ast.List, ast.Tuple)) else [tree.body]
            out = []
            for n in nodes:
                if isinstance(n, ast.Call):
                    fn = ast.unparse(n.func)
                    kw = {k.arg: ast.literal_eval(k.value) for k in n.keywords if k.arg is not None}
                    out.append((fn, kw))
            if out:
                return out
        except Exception:
            pass
    return []


def _bfcl_val_matches(pred_val: Any, allowed_list: List[Any]) -> bool:
    for exp in allowed_list:
        if pred_val == exp:
            return True
        if isinstance(pred_val, (int, float)) and isinstance(exp, (int, float)) and math.isclose(float(pred_val), float(exp), rel_tol=1e-4, abs_tol=1e-4):
            return True
        if isinstance(pred_val, str) and isinstance(exp, str):
            p_s = re.sub(r"[\s,]+", " ", pred_val.strip().lower())
            e_s = re.sub(r"[\s,]+", " ", exp.strip().lower())
            if p_s == e_s:
                return True
    return False


def verify_bfcl_ast(completion: str, ground_truth_calls: List[Dict[str, Dict[str, List[Any]]]]) -> VerifyResult:
    """Deterministic AST function-call verifier matching official BFCL possible_answer semantics."""
    t0 = time.perf_counter()
    ans, trunc = _strip_think(completion)
    if trunc:
        return VerifyResult(False, 0.0, "truncated_in_think", time.perf_counter() - t0, "")
    preds = _parse_bfcl_calls(ans)
    if not preds:
        return VerifyResult(False, 0.0, "no_parseable_tool_call", time.perf_counter() - t0, "")
    if len(preds) != len(ground_truth_calls):
        return VerifyResult(False, 0.0, f"call_count_mismatch:{len(preds)}!={len(ground_truth_calls)}", time.perf_counter() - t0, "")

    used = [False] * len(preds)
    for gt_entry in ground_truth_calls:
        gt_fn, gt_args = next(iter(gt_entry.items()))
        matched = False
        for i, (p_fn, p_args) in enumerate(preds):
            if used[i]:
                continue
            # Allow `pkg.func` vs `pkg_func` normalization
            if p_fn.replace(".", "_") != gt_fn.replace(".", "_"):
                continue
            # Check all required args (where "" is NOT in allowed list) and every provided arg
            ok_args = True
            for k, allowed in gt_args.items():
                if k in p_args:
                    if not _bfcl_val_matches(p_args[k], allowed):
                        ok_args = False
                        break
                else:
                    if "" not in allowed and None not in allowed:
                        ok_args = False
                        break
            if ok_args:
                for k in p_args:
                    if k not in gt_args:
                        ok_args = False
                        break
            if ok_args:
                used[i] = True
                matched = True
                break
        if not matched:
            return VerifyResult(False, 0.0, f"tool_call_mismatch:{gt_fn}", time.perf_counter() - t0, "")
    return VerifyResult(True, 1.0, "", time.perf_counter() - t0, str(preds))


# ==============================================================================
# Google IFEval Deterministic Constraint Verifier (All 25 Official Instructions)
# ==============================================================================
def _count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _count_sentences(text: str) -> int:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return max(len(sents), 1 if text.strip() else 0)


def _check_rel(actual: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").lower()
    if "less" in rel:
        return actual < target
    return actual >= target


def _check_one_ifeval(inst_id: str, kw: Dict[str, Any], text: str) -> bool:
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "length_constraints:number_words":
        return _check_rel(_count_words(text), int(kw["num_words"]), kw.get("relation", "at least"))
    if inst_id == "length_constraints:number_sentences":
        return _check_rel(_count_sentences(text), int(kw["num_sentences"]), kw.get("relation", "at least"))
    if inst_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        return len(paras) == int(kw["num_paragraphs"])
    if inst_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        n_req = int(kw["num_paragraphs"])
        nth = int(kw["nth_paragraph"])
        first_w = str(kw["first_word"]).strip().lower()
        if len(paras) != n_req or nth < 1 or nth > len(paras):
            return False
        words = re.findall(r"[A-Za-z0-9'-]+", paras[nth - 1])
        return bool(words) and words[0].lower().strip(".,!?;:\"'") == first_w
    if inst_id == "keywords:existence":
        low = text.lower()
        return all(str(w).lower() in low for w in kw.get("keywords", []))
    if inst_id == "keywords:forbidden_words":
        low = text.lower()
        return all(re.search(r"\b" + re.escape(str(w).lower()) + r"\b", low) is None for w in kw.get("forbidden_words", []))
    if inst_id == "keywords:frequency":
        w = str(kw["keyword"]).lower()
        cnt = len(re.findall(r"\b" + re.escape(w) + r"\b", text.lower()))
        return _check_rel(cnt, int(kw["frequency"]), kw.get("relation", "at least"))
    if inst_id == "keywords:letter_frequency":
        ch = str(kw["letter"]).lower()
        cnt = text.lower().count(ch)
        return _check_rel(cnt, int(kw["let_frequency"]), kw.get("let_relation", "at least"))
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*(?:\*|-)\s+\S", text, flags=re.MULTILINE)
        return len(bullets) == int(kw["num_bullets"])
    if inst_id == "detectable_format:number_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", text)
        return len(hl) >= int(kw["num_highlights"])
    if inst_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "Section"))
        cnt = len(re.findall(rf"\b{re.escape(spl)}\s+\d+", text, flags=re.IGNORECASE))
        return cnt >= int(kw["num_sections"])
    if inst_id == "detectable_format:json_format":
        s = text.strip()
        m = re.match(r"^```(?:json)?\s*\n([\s\S]*?)```$", s, flags=re.IGNORECASE)
        if m:
            s = m.group(1).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if inst_id == "detectable_format:constrained_response":
        low = text.strip().lower()
        return any(opt in low for opt in ("my answer is yes.", "my answer is no.", "my answer is maybe."))
    if inst_id == "detectable_content:number_placeholders":
        ph = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(ph) >= int(kw["num_placeholders"])
    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).lower().replace(".", r"\.?")
        return bool(re.search(marker, text.lower()))
    if inst_id == "change_case:english_capital":
        return text == text.upper() and any(c.isalpha() for c in text)
    if inst_id == "change_case:english_lowercase":
        return text == text.lower() and any(c.isalpha() for c in text)
    if inst_id == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"\b[A-Za-z]+\b", text) if w.isupper() and len(w) > 1]
        return _check_rel(len(caps), int(kw["capital_frequency"]), kw.get("capital_relation", "at least"))
    if inst_id == "startend:end_checker":
        ep = str(kw["end_phrase"]).strip().lower()
        return text.strip().strip("\"'").lower().endswith(ep)
    if inst_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if inst_id == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return text.strip().lower().startswith(pr)
    if inst_id == "language:response_language":
        try:
            from langdetect import detect
            return detect(text) == str(kw["language"]).lower()
        except Exception:
            return False
    return False


def verify_ifeval(completion: str, instruction_id_list: List[str], kwargs_list: List[Dict[str, Any]]) -> VerifyResult:
    """Official prompt-level strict IFEval check: 1.0 iff EVERY instruction constraint passes."""
    t0 = time.perf_counter()
    ans, trunc = _strip_think(completion)
    if trunc or not ans:
        return VerifyResult(False, 0.0, "truncated_in_think" if trunc else "empty_answer", time.perf_counter() - t0, "")
    failed = []
    for iid, kw in zip(instruction_id_list, kwargs_list):
        if not _check_one_ifeval(iid, kw, ans):
            failed.append(iid)
    ok = len(failed) == 0
    return VerifyResult(ok, 1.0 if ok else 0.0, "" if ok else f"ifeval_fail:{','.join(failed[:3])}", time.perf_counter() - t0, "")


def verify_matilda_task(task: Dict[str, Any], completion: str, timeout_s: float = 8.0) -> VerifyResult:
    """Unified deterministic verifier for all 24 Matilda-Quokka benchmarks + v5 GLSL/Rust domains."""
    dom = task["domain"]
    if dom in ("python_assert", "python_io", "math_boxed", "mcq_choice", "threejs_node", "glsl_shader", "rust_test"):
        return _base_verify_task(task, completion, timeout_s=timeout_s)
    if dom == "math_numeric":
        return verify_math_numeric(completion, str(task["ground_truth"]), rel_tol=float(task.get("rel_tol", 0.015)))
    if dom == "exact_boxed":
        return verify_exact_boxed(completion, str(task.get("ground_truth", "")), expected_items=task.get("expected_items"))
    if dom == "cruxeval_out":
        return verify_cruxeval_output(completion, str(task["ground_truth"]))
    if dom == "zebralogic":
        return verify_zebralogic(completion, task["solution"])
    if dom == "bfcl_ast":
        return verify_bfcl_ast(completion, task["ground_truth_calls"])
    if dom == "ifeval":
        return verify_ifeval(completion, task["instruction_id_list"], task["kwargs_list"])
    raise ValueError(f"Unknown Matilda task domain: {dom}")
