#!/usr/bin/env python3
"""Parity gate (EVAL_PLAN §1): PyTorch GPTQ greedy decode vs Basalt NVFP4 greedy decode.

Runs the 30 parity tasks greedy (temp=0, reasoning_effort=low, max_new_tokens=4096) through
the PyTorch path (base, and base+v3 LoRA) and writes records comparable to the Basalt runs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from jepa_rsi.qwen4_loader import (  # noqa: E402
    decode_qwen4_completion,
    format_qwen4_chat_prompt,
    load_qwen4_gptq_int4,
)
from audit.audit_eval import patched_verify  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--lora", default="", help="optional LoRA dir (empty = base)")
    p.add_argument("--label", required=True)
    p.add_argument("--tasks", default="data/audit/parity_tasks.jsonl")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    tasks = [json.loads(l) for l in open(args.tasks, encoding="utf-8") if l.strip()]
    model, tokenizer = load_qwen4_gptq_int4(model_dir=args.model_dir, device="cuda:0", verbose=True)
    if args.lora:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora)
        print(f"[parity-pt] attached LoRA {args.lora}", flush=True)
    model.eval()

    fout = open(args.out, "w", encoding="utf-8")
    t0 = time.perf_counter()
    with torch.no_grad():
        for idx, task in enumerate(tasks, 1):
            prompt_text = format_qwen4_chat_prompt(
                system_prompt=task["system_prompt"],
                user_prompt=task["prompt"],
                reasoning_effort="low",
            )
            ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            gen = model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            out_ids = gen[0][len(ids) :].tolist()
            completion = decode_qwen4_completion(tokenizer, out_ids)
            v = patched_verify(task, completion)
            rec = {
                "model": args.label,
                "task_id": task["task_id"],
                "prompt": task["prompt"],
                "completion": completion,
                "completion_tokens": len(out_ids),
                "finish_reason": "length" if len(out_ids) >= args.max_new_tokens else "stop",
                "elapsed_s": round(time.perf_counter() - t0, 1),
                **v,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[parity-pt {args.label} {idx}/{len(tasks)}] {task['task_id']} pass={v['verifier_passed_patched']}", flush=True)
    fout.close()
    print(f"[parity-pt] DONE {args.label} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
