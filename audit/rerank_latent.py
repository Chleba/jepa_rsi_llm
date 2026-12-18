#!/usr/bin/env python3
"""Step 4 (EVAL_PLAN §6): latent reranker scoring on saved completions (no regeneration).

For each (model, suite) with saved C1 completions: select tasks with MIXED pass/fail among
the 4 samples of a seed, then for every completion run one PyTorch forward pass with the
JEPA controller attached (inject=False) and record:
  - trained verifier logit (from the model's contrastive_jepa_verifier.pt)
  - tangent margin (ContrastiveBlockTangentPredictor)
  - 5 UNTRAINED verifier logits (random inits, torch seeds 0..4)
Output: results/audit/rerank/<model>__<suite>.jsonl with per-completion scores.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from jepa_rsi.qwen4_block_jepa import (  # noqa: E402
    BLOCK_EXIT_LAYERS,
    ContrastiveBlockTangentPredictor,
    LatentTrajectoryVerifier,
    Qwen4BlockJepaController,
)
from jepa_rsi.qwen4_loader import load_qwen4_gptq_int4  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--cycle-dir", required=True, help="checkpoint dir with lora/ + contrastive_jepa_verifier.pt")
    p.add_argument("--model-label", required=True)
    p.add_argument("--runs-glob", required=True, help="glob of saved run JSONLs, e.g. 'results/audit/runs/C1/v3/fresh_*__low__tok4096__s0-1-2.jsonl'")
    p.add_argument("--seed-filter", type=int, default=0, help="only score rollouts with this seed")
    p.add_argument("--out-dir", default="results/audit/rerank")
    p.add_argument("--max-seq", type=int, default=2560)
    args = p.parse_args()

    files = sorted(glob.glob(args.runs_glob))
    assert files, f"no files match {args.runs_glob}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # group completions by (suite, task_id) for the seed filter
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for f in files:
        suite = os.path.basename(f).split("__")[0]
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["seed"] != args.seed_filter:
                continue
            groups[(suite, r["task_id"])].append(r)

    mixed = {k: v for k, v in groups.items() if 0 < sum(x["verifier_passed_patched"] for x in v) < len(v)}
    n_comp = sum(len(v) for v in mixed.values())
    print(f"[rerank] {len(groups)} task-groups, {len(mixed)} mixed, {n_comp} completions to score", flush=True)

    model, tokenizer = load_qwen4_gptq_int4(model_dir=args.model_dir, device="cuda:0", verbose=True)
    from peft import PeftModel

    lora_dir = os.path.join(args.cycle_dir, "lora")
    if os.path.isdir(lora_dir):
        model = PeftModel.from_pretrained(model, lora_dir)
        print(f"[rerank] attached LoRA {lora_dir}", flush=True)
    hidden_size = model.config.hidden_size

    ckpt = torch.load(os.path.join(args.cycle_dir, "contrastive_jepa_verifier.pt"), map_location="cuda:0", weights_only=True)
    tangent = ContrastiveBlockTangentPredictor(
        hidden_size=hidden_size,
        bottleneck_dim=ckpt.get("bottleneck_dim", 512),
        fiber_rank=ckpt.get("fiber_rank", 16),
        num_blocks=len(BLOCK_EXIT_LAYERS),
    ).to(device="cuda:0", dtype=torch.bfloat16)
    tangent.load_state_dict(ckpt["tangent_predictor"])
    verifier = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device="cuda:0", dtype=torch.bfloat16)
    verifier.load_state_dict(ckpt["verifier"])
    model.eval()
    tangent.eval()
    verifier.eval()

    untrained = []
    for s in range(5):
        torch.manual_seed(s)
        v = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device="cuda:0", dtype=torch.bfloat16)
        v.eval()
        untrained.append(v)

    controller = Qwen4BlockJepaController(
        model=model,
        predictor=None,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=False,
    ).attach()

    done_key = set()
    out_path = out_dir / f"{args.model_label}__seed{args.seed_filter}.jsonl"
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done_key.add((r["suite"], r["task_id"], r["sample_idx"]))
    fout = open(out_path, "a", encoding="utf-8")

    n_done = 0
    with torch.no_grad():
        for (suite, task_id), recs in sorted(mixed.items()):
            task = recs[0]
            prompt_text = (
                (task.get("system_prompt") or "")
                and f"<|im_start|>system\n{task['system_prompt']}<|im_end|>\n"
            )
            # use the same prompt text saved in the run record: reconstruct via tokenizer on
            # system+user is unnecessary; we saved only the user prompt. Rebuild ChatML like
            # format_qwen4_chat_prompt with effort from the record.
            from jepa_rsi.qwen4_loader import format_qwen4_chat_prompt

            prompt_ids = tokenizer.encode(
                format_qwen4_chat_prompt(
                    system_prompt=task.get("system_prompt", ""),
                    user_prompt=task["prompt"],
                    reasoning_effort=task.get("effort", "low"),
                ),
                add_special_tokens=False,
            )
            for r in recs:
                key = (suite, task_id, r["sample_idx"])
                if key in done_key:
                    continue
                comp_ids = tokenizer.encode(r["completion"], add_special_tokens=False)[
                    : max(1, args.max_seq - len(prompt_ids))
                ]
                if not comp_ids:
                    comp_ids = [tokenizer.eos_token_id]
                full = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device="cuda:0")
                comp_mask = torch.zeros((1, full.shape[1]), dtype=torch.bool, device="cuda:0")
                comp_mask[0, len(prompt_ids) :] = True
                prompt_mask = ~comp_mask
                # think mask: tokens up to and including the last </think> in the completion
                text = tokenizer.decode(comp_ids)
                end = text.rfind("</think>")
                if end >= 0:
                    think_text = text[: end + len("</think>")]
                elif "<think>" in text:
                    think_text = text
                else:
                    think_text = ""
                t_len = len(tokenizer.encode(think_text, add_special_tokens=False)) if think_text else len(comp_ids)
                t_len = max(1, min(len(comp_ids), t_len))
                think_mask = torch.zeros((1, full.shape[1]), dtype=torch.bool, device="cuda:0")
                think_mask[0, len(prompt_ids) : len(prompt_ids) + t_len] = True

                with controller.record():
                    _ = model(input_ids=full, use_cache=False)
                    z_blocks = controller.get_block_latents(detach=True)
                    pooled = controller.pooled_final_latent(mask=think_mask, detach=True)
                    v_logit = float(verifier(pooled).float().item())
                    margin, _ = tangent.score_trajectory(z_blocks, prompt_mask, think_mask)
                    untrained_logits = [float(v(pooled).float().item()) for v in untrained]
                controller.clear()

                fout.write(
                    json.dumps(
                        {
                            "suite": suite,
                            "task_id": task_id,
                            "sample_idx": r["sample_idx"],
                            "seed": r["seed"],
                            "y": 1.0 if r["verifier_passed_patched"] else 0.0,
                            "v_logit": v_logit,
                            "tangent_margin": float(margin),
                            "untrained_v_logit": untrained_logits,
                            "completion_tokens": r.get("completion_tokens"),
                            "mean_logprob": r.get("mean_logprob"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fout.flush()
                n_done += 1
                if n_done % 100 == 0:
                    print(f"[rerank] {n_done}/{n_comp}", flush=True)
    fout.close()
    controller.detach()
    print(f"[rerank] DONE {n_done} completions -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
