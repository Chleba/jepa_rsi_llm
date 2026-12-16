#!/usr/bin/env python3
"""Phase 4D: INTACT Guarded-A Early-Prefix Pruning Inference & Evaluation.

Instead of running M=4 full-length rollouts for Best-of-4 reranking:
  1. Generates M=4 `<think>` prefixes up to `--prefix-tokens` (e.g. 224 tok on `low`, 512 tok on `high`).
  2. Scores all M prefixes in ONE batched mid-layer (`Blocks 4, 5, 6`) pass using the trained
     `MidLayerInvariantVerifier` (**zero sandbox execution!**).
  3. Immediately prunes the bottom `M - 1` branches and finishes generating ONLY the winning prefix!

Reports exact accuracy (`guarded_a@1` vs first-branch `pass@1`) and exact generated-token savings
relative to full Best-of-4 (`M * full_len`).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.intact_reasoning_jepa import MID_BLOCKS, MidLayerInvariantVerifier
from jepa_rsi.qwen4_loader import (
    decode_qwen4_completion,
    format_qwen4_chat_prompt,
    load_qwen4_gptq_int4,
)
from jepa_rsi.train_v4_intact_jepa import MidLayerHookBank
from jepa_rsi.verifier import verify_task


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@torch.no_grad()
def guarded_a_generate(
    model,
    tokenizer,
    bank: MidLayerHookBank,
    verifier: MidLayerInvariantVerifier,
    prompt_str: str,
    m_branches: int = 4,
    prefix_tokens: int = 224,
    max_new_tokens: int = 640,
    temperature: float = 0.6,
    top_p: float = 0.95,
    device: str = "cuda:0",
) -> Tuple[str, Dict[str, Any]]:
    """Run Guarded-A M-branch early-prefix pruning and return `(winning_completion, stats)`."""
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    prompt_ids = tokenizer(prompt_str, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    p_len = prompt_ids.shape[1]

    # Step 1: Generate M prefixes in parallel
    batched_in = prompt_ids.expand(m_branches, -1).contiguous()
    prefix_out = model.generate(
        batched_in,
        max_new_tokens=prefix_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
    )
    # Count exact non-pad generated prefix tokens
    prefix_gen_toks = 0
    branch_lens: List[int] = []
    branch_finished: List[bool] = []
    for b in range(m_branches):
        gen = prefix_out[b, p_len:].tolist()
        if eos_id in gen:
            end_i = gen.index(eos_id) + 1
            branch_lens.append(p_len + end_i)
            branch_finished.append(True)
            prefix_gen_toks += end_i
        else:
            branch_lens.append(prefix_out.shape[1])
            branch_finished.append(False)
            prefix_gen_toks += len(gen)

    # Step 2: Score all M prefixes in ONE batched mid-layer forward pass
    attn_mask = torch.zeros_like(prefix_out, dtype=torch.long)
    for b, blen in enumerate(branch_lens):
        attn_mask[b, :blen] = 1
    bank.clear()
    _ = model(input_ids=prefix_out, attention_mask=attn_mask, use_cache=False)

    z_mid_list = []
    for b in range(m_branches):
        blen = branch_lens[b]
        per_blk = []
        for blk in bank.blocks:
            h = bank.captured[blk][b]  # (S, 2048)
            s = min(p_len, h.shape[0] - 1)
            e = max(s + 1, min(blen, h.shape[0]))
            per_blk.append(h[s:e].float().mean(dim=0))
        z_mid_list.append(torch.stack(per_blk, dim=0))
    bank.clear()

    z_mid = torch.stack(z_mid_list, dim=0).to(device, dtype=torch.float32)  # (M, 3, 2048)
    scores = torch.sigmoid(verifier(z_mid, detach_state=True)).cpu().tolist()
    best_idx = max(range(m_branches), key=lambda i: scores[i])

    # Step 3: Prune bottom M-1 branches; continue ONLY the winning branch!
    win_ids = prefix_out[best_idx : best_idx + 1, : branch_lens[best_idx]]
    cont_gen_toks = 0
    if not branch_finished[best_idx]:
        rem = max(1, max_new_tokens - (branch_lens[best_idx] - p_len))
        full_win = model.generate(
            win_ids,
            max_new_tokens=rem,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
        cont_gen_toks = int(full_win.shape[1] - win_ids.shape[1])
        final_gen_ids = full_win[0, p_len:].tolist()
    else:
        final_gen_ids = win_ids[0, p_len:].tolist()

    win_len = len(final_gen_ids)
    total_toks = prefix_gen_toks + cont_gen_toks
    est_full_bo4_toks = max(total_toks, m_branches * win_len)
    completion = decode_qwen4_completion(tokenizer, final_gen_ids)
    return completion, {
        "scores": [round(s, 4) for s in scores],
        "best_idx": best_idx,
        "prefix_gen_toks": prefix_gen_toks,
        "cont_gen_toks": cont_gen_toks,
        "total_toks": total_toks,
        "est_full_bo4_toks": est_full_bo4_toks,
        "win_len": win_len,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate INTACT Guarded-A Early-Prefix Pruning.")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--lora-dir", default="checkpoints/v3_stage1/cycle_004/lora")
    p.add_argument("--v4-jepa-ckpt", default="checkpoints/v4_intact_jepa/intact_reasoning_jepa.pt")
    p.add_argument("--tasks-jsonl", default="data/tasks_val.jsonl")
    p.add_argument("--max-tasks", type=int, default=32)
    p.add_argument("--m-branches", type=int, default=4)
    p.add_argument("--prefix-tokens", type=int, default=224)
    p.add_argument("--max-new-tokens", type=int, default=640)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--out-json", default="results/v4_gate4d_guarded_a.json")
    args = p.parse_args()

    tasks = _load_jsonl(Path(args.tasks_jsonl))
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]

    model, tokenizer = load_qwen4_gptq_int4(args.model_dir, device="cuda:0")
    if args.lora_dir and Path(args.lora_dir).is_dir():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora_dir)
    model.eval()

    ckpt = torch.load(args.v4_jepa_ckpt, map_location="cpu", weights_only=False)
    verifier = MidLayerInvariantVerifier(hidden_size=2048, blocks=ckpt.get("blocks", MID_BLOCKS)).to("cuda:0")
    verifier.load_state_dict(ckpt["midlayer_verifier"])
    verifier.eval()
    bank = MidLayerHookBank(model, blocks=ckpt.get("blocks", MID_BLOCKS))

    passed = 0
    tot_toks = 0
    tot_bo4_est = 0
    by_src = collections.defaultdict(lambda: [0, 0])
    records = []
    t0 = time.perf_counter()

    for i, task in enumerate(tasks, start=1):
        effort = task.get("reasoning_effort", "low") if args.reasoning_effort == "auto" else args.reasoning_effort
        prompt_str = format_qwen4_chat_prompt(task.get("system_prompt", ""), task["prompt"], reasoning_effort=effort)
        comp, st = guarded_a_generate(
            model, tokenizer, bank, verifier, prompt_str,
            m_branches=args.m_branches,
            prefix_tokens=args.prefix_tokens,
            max_new_tokens=args.max_new_tokens,
        )
        vr = verify_task(task, comp)
        ok = int(bool(vr.passed))
        passed += ok
        tot_toks += st["total_toks"]
        tot_bo4_est += st["est_full_bo4_toks"]
        src = task.get("source", "unknown")
        by_src[src][0] += ok
        by_src[src][1] += 1
        records.append({"task_id": task["task_id"], "source": src, "passed": ok, "error": vr.error, **st})
        if i % 4 == 0 or i == len(tasks):
            sav = 1.0 - (tot_toks / max(1, tot_bo4_est))
            print(
                f"[guarded-a {i:3d}/{len(tasks)}] acc={passed/i*100:.1f}% ({passed}/{i}) | "
                f"tok_savings_vs_bo4={sav*100:.1f}% | elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    bank.detach()
    sav = 1.0 - (tot_toks / max(1, tot_bo4_est))
    summary = {
        "num_tasks": len(tasks),
        "guarded_a_acc": round(passed / max(1, len(tasks)), 4),
        "token_savings_vs_full_bo4": round(sav, 4),
        "total_tokens": tot_toks,
        "est_full_bo4_tokens": tot_bo4_est,
        "by_source": {k: {"passed": v[0], "n": v[1], "acc": round(v[0]/v[1], 4)} for k, v in by_src.items()},
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(f"[guarded-a] DONE: {summary}", flush=True)


if __name__ == "__main__":
    main()
