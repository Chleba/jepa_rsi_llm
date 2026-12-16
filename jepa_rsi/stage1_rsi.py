#!/usr/bin/env python3
"""Stage 1: Verifiable Recursive Self-Improvement (RSI) Loop for Qwen4-35B-A3B.

Per RSI cycle:
  1. Rollout + Latent Prefix Pruning:
     - Generate M parallel thinking prefix trajectories (via on-policy PyTorch or MTP server).
     - Score all M prefixes via `LatentTrajectoryVerifier` on block-9 hidden states, prune the
       bottom half, and complete final answers for the top K candidates.
  2. External Grounded Verification:
     - Deterministic sandboxed Python unit tests / math verifiers -> rewards r_i in {0, 1}.
     - Skip zero-variance groups for GRPO policy updates.
  3. Dual Update (Clipped GRPO + Block JEPA + Verifier BCE):
     - GRPO on the 10 Sparse Attention LoRA adapters with exact frozen-base KL (`kl_coef=0.025`).
     - Block JEPA loss on passing rollouts (r_i == 1).
     - Verifier BCE loss across passing & failing rollouts.
  4. Curriculum Escalation:
     - Retire tasks with rolling pass@K > 0.80; generate stepping-stone hints for stubborn tasks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jepa_rsi.prepare_data import _query_openai_chat
from jepa_rsi.qwen4_block_jepa import (
    BLOCK_EXIT_LAYERS,
    BlockLatentDeltaPredictor,
    LatentTrajectoryVerifier,
    Qwen4BlockJepaController,
)
from jepa_rsi.qwen4_loader import (
    attach_qsa_lora,
    decode_qwen4_completion,
    format_qwen4_chat_prompt,
    load_qwen4_gptq_int4,
)
from jepa_rsi.verifier import batch_verify, split_thinking


def build_prompt_text(
    tokenizer,
    task: Dict[str, Any],
    stepping_stone: bool = False,
    reasoning_effort: str = "high",
) -> str:
    user_content = task["prompt"]
    if stepping_stone:
        user_content += (
            "\n\nHint: First outline the exact input/output contract, edge cases (empty inputs, "
            "negatives, ties, boundary sizes), and a concrete worked example in your thoughts "
            "before writing the final solution."
        )
    return format_qwen4_chat_prompt(
        system_prompt=task["system_prompt"],
        user_prompt=user_content,
        reasoning_effort=reasoning_effort,
    )


def _token_logprobs(
    model,
    input_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Compute per-token log-probabilities for completion tokens `[prompt_len:]`."""
    outputs = model(input_ids=input_ids, use_cache=False)
    logits = outputs.logits[:, prompt_len - 1 : -1, :].float()  # (1, comp_len, V)
    target_ids = input_ids[:, prompt_len:]  # (1, comp_len)
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)  # (1, comp_len)


@torch.no_grad()
def score_prefixes_with_verifier(
    model,
    tokenizer,
    controller: Qwen4BlockJepaController,
    verifier: LatentTrajectoryVerifier,
    prompt_ids: List[int],
    prefix_texts: List[str],
    max_seq_len: int,
    device: str = "cuda:0",
) -> List[float]:
    """Score M thinking prefixes using pooled block-9 hidden states + LatentTrajectoryVerifier."""
    scores: List[float] = []
    model.eval()
    for ptxt in prefix_texts:
        comp_ids = tokenizer.encode(ptxt, add_special_tokens=False)
        avail = max(1, max_seq_len - len(prompt_ids))
        comp_ids = comp_ids[:avail] if comp_ids else [tokenizer.eos_token_id]
        full_ids = prompt_ids + comp_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        mask = torch.zeros((1, len(full_ids)), dtype=torch.bool, device=device)
        mask[0, len(prompt_ids) :] = True
        with controller.record():
            _ = model(input_ids=inp, use_cache=False)
            pooled = controller.pooled_final_latent(mask=mask)
            s = torch.sigmoid(verifier(pooled).float()).item()
        controller.clear()
        scores.append(s)
    return scores


@torch.no_grad()
def generate_rollouts_pytorch(
    model,
    tokenizer,
    controller: Qwen4BlockJepaController,
    verifier: LatentTrajectoryVerifier,
    prompt_text: str,
    m_candidates: int,
    k_keep: int,
    prefix_tokens: int,
    answer_tokens: int,
    temperature: float,
    top_p: float,
    rollout_batch: int,
    max_seq_len: int,
    device: str = "cuda:0",
) -> Tuple[List[str], List[float]]:
    """Generate M thinking prefixes, prune bottom half via verifier, complete top K."""
    model.eval()
    # Temporarily disable grad checkpointing during cached decode
    was_gc = getattr(model, "is_gradient_checkpointing", False)
    if was_gc:
        model.gradient_checkpointing_disable()
    model.config.use_cache = True

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # 1. Generate M prefix trajectories (in micro-batches of rollout_batch)
    prefix_id_seqs: List[List[int]] = []
    prefix_texts: List[str] = []
    rem = m_candidates
    while rem > 0:
        bs = min(rem, rollout_batch)
        batch_in = prompt_tensor.expand(bs, -1).contiguous()
        attn_mask = torch.ones_like(batch_in)
        gen = model.generate(
            input_ids=batch_in,
            attention_mask=attn_mask,
            max_new_tokens=prefix_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        for row in gen:
            comp_slice = row[len(prompt_ids) :].tolist()
            # Trim after eos_token_id if present
            if tokenizer.eos_token_id in comp_slice:
                comp_slice = comp_slice[: comp_slice.index(tokenizer.eos_token_id) + 1]
            prefix_id_seqs.append(comp_slice)
            prefix_texts.append(decode_qwen4_completion(tokenizer, comp_slice))
        rem -= bs

    # 2. Score all M prefixes via LatentTrajectoryVerifier on block-9 hidden states
    scores = score_prefixes_with_verifier(
        model=model,
        tokenizer=tokenizer,
        controller=controller,
        verifier=verifier,
        prompt_ids=prompt_ids,
        prefix_texts=prefix_texts,
        max_seq_len=max_seq_len,
        device=device,
    )

    # 3. Prune bottom half, keep top K
    ranked = sorted(range(len(prefix_texts)), key=lambda i: scores[i], reverse=True)
    keep_idx = ranked[:k_keep]
    kept_scores = [scores[i] for i in keep_idx]

    # 4. Complete final answers for the top K candidates in batches (left-padded for speed)
    completions: List[str] = [""] * len(keep_idx)
    pending: List[Tuple[int, List[int]]] = []
    for pos, idx in enumerate(keep_idx):
        p_comp = prefix_id_seqs[idx]
        if (p_comp and p_comp[-1] == tokenizer.eos_token_id) or answer_tokens <= 0:
            completions[pos] = prefix_texts[idx]
        else:
            pending.append((pos, prompt_ids + p_comp))

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for b_start in range(0, len(pending), rollout_batch):
        chunk = pending[b_start : b_start + rollout_batch]
        max_len = max(len(seq) for _, seq in chunk)
        bs = len(chunk)
        seed_t = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        attn_m = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        pad_lens = []
        for row_i, (_, seq) in enumerate(chunk):
            pl = max_len - len(seq)
            pad_lens.append(pl)
            seed_t[row_i, pl:] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_m[row_i, pl:] = 1
        gen2 = model.generate(
            input_ids=seed_t,
            attention_mask=attn_m,
            max_new_tokens=answer_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        for row_i, (pos, _) in enumerate(chunk):
            start_comp = pad_lens[row_i] + len(prompt_ids)
            full_comp_ids = gen2[row_i, start_comp:].tolist()
            completions[pos] = decode_qwen4_completion(tokenizer, full_comp_ids)

    if was_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    return completions, kept_scores


def generate_rollouts_server(
    model,
    tokenizer,
    controller: Qwen4BlockJepaController,
    verifier: LatentTrajectoryVerifier,
    task: Dict[str, Any],
    prompt_text: str,
    endpoint: str,
    model_name: str,
    m_candidates: int,
    k_keep: int,
    max_tokens: int,
    temperature: float,
    max_seq_len: int,
    device: str = "cuda:0",
) -> Tuple[List[str], List[float]]:
    """MTP-accelerated rollouts via local `glm53f-sm80` server + latent prefix pruning."""
    raw_comps = [
        _query_openai_chat(
            endpoint=endpoint,
            model_name=model_name,
            system_prompt=task["system_prompt"],
            user_prompt=task["prompt"],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        for _ in range(m_candidates)
    ]
    prefixes = [split_thinking(c)[0] or c[: len(c) // 2] for c in raw_comps]
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    scores = score_prefixes_with_verifier(
        model=model,
        tokenizer=tokenizer,
        controller=controller,
        verifier=verifier,
        prompt_ids=prompt_ids,
        prefix_texts=prefixes,
        max_seq_len=max_seq_len,
        device=device,
    )
    ranked = sorted(range(len(raw_comps)), key=lambda i: scores[i], reverse=True)
    keep_idx = ranked[:k_keep]
    return [raw_comps[i] for i in keep_idx], [scores[i] for i in keep_idx]


def grpo_jepa_dual_step(
    model,
    tokenizer,
    controller: Qwen4BlockJepaController,
    predictor: BlockLatentDeltaPredictor,
    verifier: LatentTrajectoryVerifier,
    optimizer: torch.optim.Optimizer,
    trainable_params: List[torch.nn.Parameter],
    prompt_text: str,
    completions: List[str],
    rewards: List[float],
    max_seq_len: int,
    kl_coef: float = 0.025,
    clip_eps: float = 0.2,
    jepa_coef: float = 0.5,
    verifier_coef: float = 0.25,
    device: str = "cuda:0",
) -> Dict[str, float]:
    """Run one dual GRPO + Block JEPA + Verifier update over a group of K rollouts."""
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    max_prompt = max(64, max_seq_len // 2)
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    p_len = len(prompt_ids)

    # Encode all K rollouts
    encoded = []
    for comp, rew in zip(completions, rewards):
        comp_ids = tokenizer.encode(comp, add_special_tokens=False)
        avail = max_seq_len - p_len
        comp_ids = comp_ids[:avail]
        if not comp_ids:
            comp_ids = [tokenizer.eos_token_id]
        think_txt, _ = split_thinking(comp)
        think_len = len(tokenizer.encode(think_txt, add_special_tokens=False)) if think_txt else len(comp_ids)
        think_len = max(1, min(len(comp_ids), think_len))
        full_ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=device)
        encoded.append((full_ids, len(comp_ids), think_len, float(rew)))

    r_tensor = torch.tensor(rewards, dtype=torch.float32)
    r_std = float(r_tensor.std(unbiased=False).item())
    has_variance = r_std > 1e-6
    r_mean = float(r_tensor.mean().item())
    advantages = [(r - r_mean) / (r_std + 1e-6) if has_variance else 0.0 for r in rewards]

    # Precompute reference (frozen base) and old-policy logprobs under no_grad (0 extra model copy!)
    ref_logps: List[Optional[torch.Tensor]] = [None] * len(encoded)
    old_logps: List[Optional[torch.Tensor]] = [None] * len(encoded)

    if has_variance:
        model.eval()
        with torch.no_grad():
            # Frozen base reference: LoRA disabled + predictor injection disabled
            prev_inject = controller.inject
            controller.inject = False
            with model.disable_adapter():
                for i, (full_ids, _, _, _) in enumerate(encoded):
                    ref_logps[i] = _token_logprobs(model, full_ids, p_len).detach()
            controller.inject = prev_inject

            # Old policy snapshot right before update
            for i, (full_ids, _, _, _) in enumerate(encoded):
                old_logps[i] = _token_logprobs(model, full_ids, p_len).detach()

    # Gradient accumulation across the K rollouts in the group (peak VRAM ~23.5 GiB!)
    model.train()
    predictor.train()
    verifier.train()
    optimizer.zero_grad(set_to_none=True)

    k_count = max(len(encoded), 1)
    n_pass = sum(1 for r in rewards if r > 0.5)

    acc_grpo = 0.0
    acc_kl = 0.0
    acc_jepa = 0.0
    acc_sigreg = 0.0
    acc_vbce = 0.0
    did_backward = False

    for i, (full_ids, comp_len, think_len, rew) in enumerate(encoded):
        seq_len = full_ids.shape[1]
        comp_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
        comp_mask[0, p_len:] = True
        think_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
        think_mask[0, p_len : p_len + think_len] = True

        with controller.record():
            outputs = model(input_ids=full_ids, use_cache=False)
            step_loss = torch.zeros((), device=device, dtype=torch.float32)

            # 1. Clipped GRPO policy + KL loss (only when group has reward variance)
            if has_variance:
                logits = outputs.logits[:, p_len - 1 : -1, :].float()
                target_ids = full_ids[:, p_len:]
                curr_logp = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

                log_ratio = (curr_logp - old_logps[i]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                adv = torch.tensor(advantages[i], device=device, dtype=torch.float32)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                policy_loss = -torch.minimum(surr1, surr2).mean()

                # Schulman unbiased KL estimator: exp(ref - curr) - (ref - curr) - 1
                kl_diff = (ref_logps[i] - curr_logp).clamp(-10.0, 10.0)
                kl_pen = (torch.exp(kl_diff) - kl_diff - 1.0).mean()

                grpo_term = (policy_loss + kl_coef * kl_pen) / k_count
                step_loss = step_loss + grpo_term
                acc_grpo += policy_loss.item() / k_count
                acc_kl += kl_pen.item() / k_count

            # 2. Block JEPA loss on verified PASSING rollouts (r_i == 1)
            if rew > 0.5 and jepa_coef > 0.0:
                j_dict = controller.compute_jepa_loss(mask=comp_mask, detach_targets=True)
                step_loss = step_loss + (jepa_coef * j_dict["total"]) / max(n_pass, 1)
                acc_jepa += j_dict["total"].item() / max(n_pass, 1)
                acc_sigreg += j_dict["sigreg"].item() / max(n_pass, 1)

            # 3. Verifier BCE loss on ALL passing and failing rollouts
            if verifier_coef > 0.0:
                pooled = controller.pooled_final_latent(mask=think_mask)
                v_logit = verifier(pooled).float()
                v_tgt = torch.tensor([rew], device=device, dtype=torch.float32)
                v_bce = F.binary_cross_entropy_with_logits(v_logit, v_tgt)
                step_loss = step_loss + (verifier_coef * v_bce) / k_count
                acc_vbce += v_bce.item() / k_count

        if step_loss.requires_grad:
            step_loss.backward()
            did_backward = True
        controller.clear()

    grad_norm = 0.0
    if did_backward:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return {
        "has_variance": float(has_variance),
        "mean_reward": r_mean,
        "pass_at_k": float(n_pass > 0),
        "grpo_loss": acc_grpo,
        "kl": acc_kl,
        "jepa_loss": acc_jepa,
        "sigreg_loss": acc_sigreg,
        "verifier_bce": acc_vbce,
        "grad_norm": grad_norm,
        "gate_l2": float(predictor.gate.detach().float().norm().item()),
    }


def select_curriculum_tasks(
    tasks: List[Dict[str, Any]],
    curriculum: Dict[str, Dict[str, Any]],
    tasks_per_cycle: int,
    retire_threshold: float,
    rng: random.Random,
) -> List[Tuple[Dict[str, Any], bool]]:
    """Select active frontier tasks, retiring tasks with rolling pass@K > threshold."""
    boundary = []
    unseen_or_hard = []
    for t in tasks:
        st = curriculum.get(t["task_id"], {"attempts": 0, "passes": 0, "retired": False})
        if st.get("retired"):
            continue
        att = st["attempts"]
        rate = st["passes"] / att if att > 0 else -1.0
        if att >= 3 and rate > retire_threshold:
            st["retired"] = True
            curriculum[t["task_id"]] = st
            continue
        if 0.0 < rate <= retire_threshold:
            boundary.append((t, False))
        else:
            # Failed previously (rate == 0.0 and att > 0) -> escalate with stepping-stone hint
            stepping = att > 0 and rate == 0.0
            unseen_or_hard.append((t, stepping))

    rng.shuffle(boundary)
    rng.shuffle(unseen_or_hard)
    selected = boundary[: tasks_per_cycle // 2]
    selected.extend(unseen_or_hard[: tasks_per_cycle - len(selected)])
    if len(selected) < tasks_per_cycle:
        rem = [x for x in boundary + unseen_or_hard if x not in selected]
        selected.extend(rem[: tasks_per_cycle - len(selected)])
    return selected[:tasks_per_cycle]


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1 Verifiable RSI Loop (GRPO + Block JEPA) on Qwen4-35B-A3B.")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--tasks-train", default="data/tasks_train.jsonl")
    p.add_argument("--stage0-ckpt", default="checkpoints/stage0/jepa_verifier_latest.pt")
    p.add_argument("--out-dir", default="checkpoints/stage1")
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--tasks-per-cycle", type=int, default=16)
    p.add_argument("--rollout-backend", choices=["pytorch", "server"], default="pytorch")
    p.add_argument("--server-endpoint", default="http://127.0.0.1:8000")
    p.add_argument("--server-model", default="qwen4-35b-a3b")
    p.add_argument("--m-candidates", type=int, default=8, help="Parallel prefix trajectories M")
    p.add_argument("--k-keep", type=int, default=4, help="Top-K candidates kept after latent pruning")
    p.add_argument("--rollout-batch", type=int, default=4, help="Micro-batch size for PyTorch prefix generation")
    p.add_argument("--prefix-tokens", type=int, default=256)
    p.add_argument("--answer-tokens", type=int, default=384)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lr-lora", type=float, default=5e-5)
    p.add_argument("--lr-jepa", type=float, default=1e-4)
    p.add_argument("--kl-coef", type=float, default=0.025)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--jepa-coef", type=float, default=0.5)
    p.add_argument("--verifier-coef", type=float, default=0.25)
    p.add_argument("--retire-threshold", type=float, default=0.80)
    p.add_argument("--reasoning-effort", default="low", choices=["off", "low", "high", "xhigh"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    with open(args.tasks_train, "r", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    print(f"[stage1] Loaded {len(tasks)} verifiable training tasks from {args.tasks_train}", flush=True)

    model, tokenizer = load_qwen4_gptq_int4(model_dir=args.model_dir, device="cuda:0", verbose=True)
    hidden_size = model.config.hidden_size

    model = attach_qsa_lora(model, r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    predictor = BlockLatentDeltaPredictor(
        hidden_size=hidden_size, bottleneck_dim=512, num_blocks=len(BLOCK_EXIT_LAYERS)
    ).to(device="cuda:0", dtype=torch.bfloat16)
    verifier = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device="cuda:0", dtype=torch.bfloat16)

    if args.stage0_ckpt and os.path.exists(args.stage0_ckpt):
        ckpt = torch.load(args.stage0_ckpt, map_location="cuda:0", weights_only=True)
        predictor.load_state_dict(ckpt["predictor"])
        verifier.load_state_dict(ckpt["verifier"])
        print(f"[stage1] Loaded Stage 0 warm-start from {args.stage0_ckpt} (step={ckpt.get('step')})", flush=True)
    else:
        print("[stage1] No Stage 0 checkpoint found; starting predictor & verifier fresh (gate=0).", flush=True)

    # Unfreeze gate so Stage 1 GRPO + JEPA can open latent residual flow smoothly from 0
    predictor.gate.requires_grad_(True)

    controller = Qwen4BlockJepaController(
        model=model,
        predictor=predictor,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=True,
    ).attach()

    lora_params = [p for p in model.parameters() if p.requires_grad]
    jepa_params = list(predictor.parameters()) + list(verifier.parameters())
    trainable_params = lora_params + jepa_params

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": jepa_params, "lr": args.lr_jepa, "weight_decay": 0.01},
        ]
    )

    curr_path = os.path.join(args.out_dir, "curriculum_state.json")
    curriculum: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(curr_path):
        curriculum = json.load(open(curr_path, "r", encoding="utf-8"))

    metrics_path = os.path.join(args.out_dir, "stage1_metrics.jsonl")
    log_f = open(metrics_path, "a", encoding="utf-8")

    for cycle in range(1, args.cycles + 1):
        t_cyc = time.perf_counter()
        batch_tasks = select_curriculum_tasks(
            tasks=tasks,
            curriculum=curriculum,
            tasks_per_cycle=args.tasks_per_cycle,
            retire_threshold=args.retire_threshold,
            rng=rng,
        )
        print(
            f"\n=== [stage1] Cycle {cycle}/{args.cycles} | {len(batch_tasks)} active tasks "
            f"(retired={sum(1 for v in curriculum.values() if v.get('retired'))}) ===",
            flush=True,
        )

        cyc_stats: List[Dict[str, float]] = []
        for t_idx, (task, stepping_stone) in enumerate(batch_tasks, start=1):
            t0 = time.perf_counter()
            prompt_text = build_prompt_text(
                tokenizer, task, stepping_stone=stepping_stone, reasoning_effort=args.reasoning_effort
            )

            if args.rollout_backend == "server":
                completions, v_scores = generate_rollouts_server(
                    model=model,
                    tokenizer=tokenizer,
                    controller=controller,
                    verifier=verifier,
                    task=task,
                    prompt_text=prompt_text,
                    endpoint=args.server_endpoint,
                    model_name=args.server_model,
                    m_candidates=args.m_candidates,
                    k_keep=args.k_keep,
                    max_tokens=args.prefix_tokens + args.answer_tokens,
                    temperature=args.temperature,
                    max_seq_len=args.max_seq_len,
                )
            else:
                completions, v_scores = generate_rollouts_pytorch(
                    model=model,
                    tokenizer=tokenizer,
                    controller=controller,
                    verifier=verifier,
                    prompt_text=prompt_text,
                    m_candidates=args.m_candidates,
                    k_keep=args.k_keep,
                    prefix_tokens=args.prefix_tokens,
                    answer_tokens=args.answer_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    rollout_batch=args.rollout_batch,
                    max_seq_len=args.max_seq_len,
                )

            v_results = batch_verify([task] * len(completions), completions)
            rewards = [vr.reward for vr in v_results]

            # Update curriculum state
            st = curriculum.setdefault(task["task_id"], {"attempts": 0, "passes": 0, "retired": False})
            st["attempts"] += 1
            st["passes"] += int(any(r > 0.5 for r in rewards))

            upd = grpo_jepa_dual_step(
                model=model,
                tokenizer=tokenizer,
                controller=controller,
                predictor=predictor,
                verifier=verifier,
                optimizer=optimizer,
                trainable_params=trainable_params,
                prompt_text=prompt_text,
                completions=completions,
                rewards=rewards,
                max_seq_len=args.max_seq_len,
                kl_coef=args.kl_coef,
                clip_eps=args.clip_eps,
                jepa_coef=args.jepa_coef,
                verifier_coef=args.verifier_coef,
            )
            cyc_stats.append(upd)
            dt = time.perf_counter() - t0
            print(
                f"  [c{cycle} {t_idx:2d}/{len(batch_tasks)}] {task['task_id']:22s} "
                f"hint={int(stepping_stone)} | pass={int(sum(rewards))}/{len(rewards)} "
                f"| var={int(upd['has_variance'])} | kl={upd['kl']:.4f} jepa={upd['jepa_loss']:.3f} "
                f"sigreg={upd['sigreg_loss']:.3f} vbce={upd['verifier_bce']:.3f} "
                f"gate_l2={upd['gate_l2']:.4f} | {dt:.1f}s",
                flush=True,
            )

        # Cycle summary & checkpoint
        n_s = max(len(cyc_stats), 1)
        summary = {
            "cycle": cycle,
            "elapsed_s": round(time.perf_counter() - t_cyc, 1),
            "tasks": len(cyc_stats),
            "active_var_groups": int(sum(s["has_variance"] for s in cyc_stats)),
            "mean_reward": round(sum(s["mean_reward"] for s in cyc_stats) / n_s, 4),
            "pass_at_k": round(sum(s["pass_at_k"] for s in cyc_stats) / n_s, 4),
            "mean_kl": round(sum(s["kl"] for s in cyc_stats) / n_s, 5),
            "mean_jepa": round(sum(s["jepa_loss"] for s in cyc_stats) / n_s, 4),
            "mean_sigreg": round(sum(s["sigreg_loss"] for s in cyc_stats) / n_s, 4),
            "mean_vbce": round(sum(s["verifier_bce"] for s in cyc_stats) / n_s, 4),
            "gate_l2": round(float(predictor.gate.detach().float().norm().item()), 6),
            "retired_tasks": sum(1 for v in curriculum.values() if v.get("retired")),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        }
        log_f.write(json.dumps(summary) + "\n")
        log_f.flush()
        print(f"=== [stage1] Cycle {cycle} Summary: {json.dumps(summary)} ===", flush=True)

        cyc_dir = os.path.join(args.out_dir, f"cycle_{cycle:03d}")
        os.makedirs(cyc_dir, exist_ok=True)
        model.save_pretrained(os.path.join(cyc_dir, "lora"))
        torch.save(
            {
                "cycle": cycle,
                "hidden_size": hidden_size,
                "block_exit_layers": list(BLOCK_EXIT_LAYERS),
                "predictor": predictor.state_dict(),
                "verifier": verifier.state_dict(),
            },
            os.path.join(cyc_dir, "jepa_verifier.pt"),
        )
        with open(curr_path, "w", encoding="utf-8") as cf:
            json.dump(curriculum, cf, indent=2)

    log_f.close()
    controller.detach()
    print("[stage1] All RSI cycles complete.", flush=True)


if __name__ == "__main__":
    main()
