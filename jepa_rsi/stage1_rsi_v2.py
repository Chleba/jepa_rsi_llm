#!/usr/bin/env python3
"""Stage 1 (v2): Stabilized Verifiable RSI with `open_solved_jepa` Contrastive Tangent Reranking.

Key v2 upgrades over v1 (motivated by v1 forensics + `vanwayplus/open_solved_jepa`):
  1. Zero residual-stream corruption: `ContrastiveBlockTangentPredictor` & `LatentTrajectoryVerifier`
     operate strictly on `sg(z_b)` (`detach_state=True`), never perturbing Qwen4's hidden states.
  2. Dual latent prefix pruning (`M -> K`): ranks `<think>` prefixes by combining block-9
     `LatentTrajectoryVerifier` probability + multi-block contrastive tangent margin
     `cos(dz_b, m_hat(+1)) - cos(dz_b, m_hat(-1))` across all 9 Sparse Attention boundaries.
  3. Stabilized GRPO:
       - Starts from KL-anchored Verified SFT LoRA (`--init-lora`).
       - Balanced stratified task sampling across HumanEval+, MBPP+, LiveCodeBench, AIME25.
       - Accumulates gradients across `--grpo-accum-tasks` (default 4) active `var=1` groups
         before each LoRA optimizer step, with `lr_lora=1e-5` and stronger `kl_coef=0.08`.
       - Mild format shaping (`1.0` pass, `0.05` clean `</think>` + code fail, `0.0` truncation)
         to prevent verbosity drift while preserving exact pass-vs-fail dominance.
  4. Online contrastive tangent + verifier updates on every verified rollout (`+1` pass / `-1` fail).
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

from jepa_rsi.qwen4_block_jepa import (
    BLOCK_EXIT_LAYERS,
    ContrastiveBlockTangentPredictor,
    LatentTrajectoryVerifier,
    Qwen4BlockJepaController,
    effective_rank,
    tangent_hybrid_loss,
)
from jepa_rsi.qwen4_loader import (
    attach_qsa_lora,
    decode_qwen4_completion,
    format_qwen4_chat_prompt,
    load_qwen4_gptq_int4,
)
from jepa_rsi.verifier import batch_verify, extract_python_code, split_thinking


def build_prompt_text(
    task: Dict[str, Any],
    stepping_stone: bool = False,
    reasoning_effort: str = "low",
) -> str:
    user_content = task["prompt"]
    if stepping_stone:
        if task.get("domain") == "math_boxed":
            user_content += (
                "\n\nHint: Be concise and rigorous. Verify each algebraic step briefly inside <think>, "
                "then put your final simplified answer inside \\boxed{...}."
            )
        else:
            user_content += (
                "\n\nHint: Be concise. Outline the exact input/output contract and edge cases "
                "briefly inside <think>, then write clean, self-contained code."
            )
    return format_qwen4_chat_prompt(
        system_prompt=task["system_prompt"],
        user_prompt=user_content,
        reasoning_effort=reasoning_effort,
    )


def _token_logprobs(model, input_ids: torch.Tensor, prompt_len: int, chunk_sz: int = 256) -> torch.Tensor:
    outputs = model(input_ids=input_ids, use_cache=False)
    target_ids = input_ids[:, prompt_len:]
    n_tok = target_ids.shape[1]
    chunks = []
    for s0 in range(0, n_tok, chunk_sz):
        s1 = min(s0 + chunk_sz, n_tok)
        sub_logits = outputs.logits[:, prompt_len - 1 + s0 : prompt_len - 1 + s1, :].float()
        sub_tgt = target_ids[:, s0:s1]
        chunks.append(F.log_softmax(sub_logits, dim=-1).gather(-1, sub_tgt.unsqueeze(-1)).squeeze(-1))
    del outputs
    return torch.cat(chunks, dim=1)


@torch.no_grad()
def score_prefixes_dual(
    model,
    tokenizer,
    controller: Qwen4BlockJepaController,
    tangent_pred: ContrastiveBlockTangentPredictor,
    verifier: LatentTrajectoryVerifier,
    prompt_ids: List[int],
    prefix_texts: List[str],
    max_seq_len: int,
    tangent_weight: float = 0.35,
    device: str = "cuda:0",
) -> List[float]:
    """Score M thinking prefixes by combining block-9 verifier + 9-block tangent cosine margin."""
    v_probs: List[float] = []
    t_margins: List[float] = []
    model.eval()
    tangent_pred.eval()
    verifier.eval()

    for ptxt in prefix_texts:
        comp_ids = tokenizer.encode(ptxt, add_special_tokens=False)
        avail = max(1, max_seq_len - len(prompt_ids))
        comp_ids = comp_ids[:avail] if comp_ids else [tokenizer.eos_token_id]
        full_ids = prompt_ids + comp_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        comp_mask = torch.zeros((1, len(full_ids)), dtype=torch.bool, device=device)
        comp_mask[0, len(prompt_ids) :] = True
        prompt_mask = ~comp_mask

        with controller.record():
            _ = model(input_ids=inp, use_cache=False)
            z_blocks = controller.get_block_latents(detach=True)
            pooled = controller.pooled_final_latent(mask=comp_mask, detach=True)
            v_p = torch.sigmoid(verifier(pooled).float()).item()
            margin, _ = tangent_pred.score_trajectory(z_blocks, prompt_mask, comp_mask)
        controller.clear()
        v_probs.append(v_p)
        t_margins.append(margin)

    # Z-normalize within the M-candidate group so verifier and tangent margin combine cleanly
    def _znorm(vals: List[float]) -> List[float]:
        if len(vals) < 2:
            return [0.0] * len(vals)
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
        return [(v - mu) / (sd + 1e-6) for v in vals]

    zv = _znorm(v_probs)
    zt = _znorm(t_margins)
    return [(1.0 - tangent_weight) * a + tangent_weight * b for a, b in zip(zv, zt)]


@torch.no_grad()
def generate_rollouts_v2(
    model,
    tokenizer,
    controller: Qwen4BlockJepaController,
    tangent_pred: ContrastiveBlockTangentPredictor,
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
    model.eval()
    was_gc = getattr(model, "is_gradient_checkpointing", False)
    if was_gc:
        model.gradient_checkpointing_disable()
    model.config.use_cache = True

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    prefix_id_seqs: List[List[int]] = []
    prefix_texts: List[str] = []
    rem = m_candidates
    while rem > 0:
        bs = min(rem, rollout_batch)
        batch_in = prompt_tensor.expand(bs, -1).contiguous()
        gen = model.generate(
            input_ids=batch_in,
            attention_mask=torch.ones_like(batch_in),
            max_new_tokens=prefix_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        for row in gen:
            comp_slice = row[len(prompt_ids) :].tolist()
            if tokenizer.eos_token_id in comp_slice:
                comp_slice = comp_slice[: comp_slice.index(tokenizer.eos_token_id) + 1]
            prefix_id_seqs.append(comp_slice)
            prefix_texts.append(decode_qwen4_completion(tokenizer, comp_slice))
        rem -= bs

    scores = score_prefixes_dual(
        model=model,
        tokenizer=tokenizer,
        controller=controller,
        tangent_pred=tangent_pred,
        verifier=verifier,
        prompt_ids=prompt_ids,
        prefix_texts=prefix_texts,
        max_seq_len=max_seq_len,
        device=device,
    )
    ranked = sorted(range(len(prefix_texts)), key=lambda i: scores[i], reverse=True)
    keep_idx = ranked[:k_keep]
    kept_scores = [scores[i] for i in keep_idx]

    completions: List[str] = [""] * len(keep_idx)
    pending: List[Tuple[int, List[int]]] = []
    for pos, idx in enumerate(keep_idx):
        p_comp = prefix_id_seqs[idx]
        if (p_comp and p_comp[-1] == tokenizer.eos_token_id) or answer_tokens <= 0:
            completions[pos] = prefix_texts[idx]
        else:
            pending.append((pos, prompt_ids + p_comp))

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


def shaped_reward(task: Dict[str, Any], comp: str, passed: bool, format_bonus: float = 0.05) -> float:
    """Binary pass reward (1.0) + tiny non-truncation format bonus (0.05) for failed rollouts."""
    if passed:
        return 1.0
    if format_bonus <= 0.0:
        return 0.0
    think, ans = split_thinking(comp)
    if think and not ans:
        return 0.0  # Truncated inside <think>
    if task["domain"].startswith("python"):
        code = extract_python_code(comp, entry_point=task.get("entry_point"))
        return format_bonus if code else 0.0
    if task["domain"] == "threejs_node":
        return format_bonus if ("buildScene" in ans) else 0.0
    return format_bonus if ("\\boxed{" in ans) else 0.0


def select_balanced_tasks(
    tasks: List[Dict[str, Any]],
    curriculum: Dict[str, Dict[str, Any]],
    tasks_per_cycle: int,
    retire_threshold: float,
    rng: random.Random,
) -> List[Tuple[Dict[str, Any], bool]]:
    """Stratified balanced selection across sources so no single benchmark dominates."""
    by_src: Dict[str, List[Tuple[Dict[str, Any], bool]]] = {}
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
        stepping = att > 0 and rate == 0.0
        by_src.setdefault(t["source"], []).append((t, stepping))

    for src in by_src:
        rng.shuffle(by_src[src])

    # Round-robin across coding sources (and occasional math) for strict balance
    sources = sorted(by_src.keys())
    selected: List[Tuple[Dict[str, Any], bool]] = []
    idx_map = {s: 0 for s in sources}
    while len(selected) < tasks_per_cycle:
        progressed = False
        for s in sources:
            if len(selected) >= tasks_per_cycle:
                break
            if idx_map[s] < len(by_src[s]):
                selected.append(by_src[s][idx_map[s]])
                idx_map[s] += 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1 v2: Stabilized GRPO + Contrastive Tangent JEPA.")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--tasks-train", default="data/tasks_train.jsonl")
    p.add_argument("--init-lora", default="checkpoints/v2_sft/lora")
    p.add_argument("--init-jepa", default="checkpoints/v2_sft/contrastive_jepa_verifier.pt")
    p.add_argument("--out-dir", default="checkpoints/v2_stage1")
    p.add_argument("--cycles", type=int, default=4)
    p.add_argument("--tasks-per-cycle", type=int, default=12)
    p.add_argument("--grpo-accum-tasks", type=int, default=4, help="Active var=1 tasks per LoRA step")
    p.add_argument("--m-candidates", type=int, default=8)
    p.add_argument("--k-keep", type=int, default=4)
    p.add_argument("--rollout-batch", type=int, default=4)
    p.add_argument("--prefix-tokens", type=int, default=256)
    p.add_argument("--answer-tokens", type=int, default=384)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--dual-effort", action="store_true", help="Route hard tasks (`recommended_effort=high`) to deep reasoning budgets")
    p.add_argument("--high-prefix-tokens", type=int, default=1024)
    p.add_argument("--high-answer-tokens", type=int, default=1024)
    p.add_argument("--high-max-seq-len", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--lr-lora", type=float, default=1e-5)
    p.add_argument("--lr-jepa", type=float, default=1e-4)
    p.add_argument("--kl-coef", type=float, default=0.08)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--format-bonus", type=float, default=0.05)
    p.add_argument("--retire-threshold", type=float, default=0.80)
    p.add_argument("--reasoning-effort", default="low", choices=["off", "low", "high", "xhigh"])
    p.add_argument("--seed", type=int, default=101)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    tasks = [json.loads(l) for l in open(args.tasks_train, "r", encoding="utf-8") if l.strip()]
    print(f"[v2-stage1] Loaded {len(tasks)} tasks from {args.tasks_train}", flush=True)

    model, tokenizer = load_qwen4_gptq_int4(model_dir=args.model_dir, device="cuda:0", verbose=True)
    hidden_size = model.config.hidden_size

    if args.init_lora and os.path.isdir(args.init_lora):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.init_lora, is_trainable=True)
        model.enable_input_require_grads()
        print(f"[v2-stage1] Loaded init SFT LoRA from {args.init_lora}", flush=True)
    else:
        model = attach_qsa_lora(model, r=16, lora_alpha=32, lora_dropout=0.0)
        print("[v2-stage1] Attached fresh 10-layer QSA LoRA", flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    tangent_pred = ContrastiveBlockTangentPredictor(
        hidden_size=hidden_size, bottleneck_dim=512, fiber_rank=16, num_blocks=len(BLOCK_EXIT_LAYERS)
    ).to(device="cuda:0", dtype=torch.bfloat16)
    verifier = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device="cuda:0", dtype=torch.bfloat16)

    init_reranker_weights = None
    if args.init_jepa and os.path.exists(args.init_jepa):
        ckpt = torch.load(args.init_jepa, map_location="cuda:0", weights_only=True)
        tangent_pred.load_state_dict(ckpt["tangent_predictor"])
        verifier.load_state_dict(ckpt["verifier"])
        init_reranker_weights = ckpt.get("reranker_weights")
        print(f"[v2-stage1] Loaded Contrastive Tangent JEPA + Verifier from {args.init_jepa}", flush=True)

    # Pure capture-only hooks (predictor=None, inject=False -> zero residual corruption!)
    controller = Qwen4BlockJepaController(
        model=model,
        predictor=None,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=False,
    ).attach()

    lora_params = [p for p in model.parameters() if p.requires_grad]
    jepa_params = list(tangent_pred.parameters()) + list(verifier.parameters())
    opt_lora = torch.optim.AdamW(lora_params, lr=args.lr_lora, weight_decay=0.01)
    opt_jepa = torch.optim.AdamW(jepa_params, lr=args.lr_jepa, weight_decay=0.01)

    curr_path = os.path.join(args.out_dir, "curriculum_state.json")
    curriculum: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(curr_path):
        curriculum = json.load(open(curr_path, "r", encoding="utf-8"))

    metrics_f = open(os.path.join(args.out_dir, "v2_stage1_metrics.jsonl"), "a", encoding="utf-8")

    for cycle in range(1, args.cycles + 1):
        t_cyc = time.perf_counter()
        batch_tasks = select_balanced_tasks(
            tasks=tasks,
            curriculum=curriculum,
            tasks_per_cycle=args.tasks_per_cycle,
            retire_threshold=args.retire_threshold,
            rng=rng,
        )
        print(
            f"\n=== [v2-stage1] Cycle {cycle}/{args.cycles} | {len(batch_tasks)} balanced tasks "
            f"(retired={sum(1 for v in curriculum.values() if v.get('retired'))}) ===",
            flush=True,
        )

        opt_lora.zero_grad(set_to_none=True)
        accum_active = 0
        lora_steps = 0
        cyc_pass_rates, cyc_pass_k, cyc_kls, cyc_tcos, cyc_vbces = [], [], [], [], []
        cyc_var_groups = 0

        for t_idx, (task, stepping_stone) in enumerate(batch_tasks, start=1):
            t0 = time.perf_counter()
            if args.dual_effort and task.get("recommended_effort") in ("high", "xhigh"):
                t_effort = task["recommended_effort"]
                t_prefix = args.high_prefix_tokens
                t_answer = args.high_answer_tokens
                t_max_seq = args.high_max_seq_len
            else:
                t_effort = args.reasoning_effort
                t_prefix = args.prefix_tokens
                t_answer = args.answer_tokens
                t_max_seq = args.max_seq_len

            prompt_text = build_prompt_text(task, stepping_stone=stepping_stone, reasoning_effort=t_effort)
            completions, _ = generate_rollouts_v2(
                model=model,
                tokenizer=tokenizer,
                controller=controller,
                tangent_pred=tangent_pred,
                verifier=verifier,
                prompt_text=prompt_text,
                m_candidates=args.m_candidates,
                k_keep=args.k_keep,
                prefix_tokens=t_prefix,
                answer_tokens=t_answer,
                temperature=args.temperature,
                top_p=args.top_p,
                rollout_batch=args.rollout_batch,
                max_seq_len=t_max_seq,
            )

            v_results = batch_verify([task] * len(completions), completions)
            bin_rewards = [1.0 if vr.passed else 0.0 for vr in v_results]
            rewards = [shaped_reward(task, c, vr.passed, args.format_bonus) for c, vr in zip(completions, v_results)]
            n_pass = int(sum(bin_rewards))

            st = curriculum.setdefault(task["task_id"], {"attempts": 0, "passes": 0, "retired": False})
            st["attempts"] += 1
            st["passes"] += int(n_pass > 0)

            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            max_prompt = max(64, t_max_seq // 2)
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[-max_prompt:]
            p_len = len(prompt_ids)

            encoded = []
            for comp, b_rew, s_rew in zip(completions, bin_rewards, rewards):
                c_ids = tokenizer.encode(comp, add_special_tokens=False)[: t_max_seq - p_len]
                if not c_ids:
                    c_ids = [tokenizer.eos_token_id]
                think_txt, _ = split_thinking(comp)
                t_len = len(tokenizer.encode(think_txt, add_special_tokens=False)) if think_txt else len(c_ids)
                t_len = max(1, min(len(c_ids), t_len))
                full_ids = torch.tensor([prompt_ids + c_ids], dtype=torch.long, device="cuda:0")
                encoded.append((full_ids, len(c_ids), t_len, b_rew, s_rew))

            # GRPO variance check on binary pass/fail (avoid updating on 0-pass noise groups!)
            r_t = torch.tensor(rewards, dtype=torch.float32)
            r_std = float(r_t.std(unbiased=False).item())
            has_pass_var = (0 < n_pass < len(completions)) and (r_std > 1e-6)
            r_mean = float(r_t.mean().item())
            advantages = [(r - r_mean) / (r_std + 1e-6) if has_pass_var else 0.0 for r in rewards]

            # 1. Online detached Contrastive Tangent JEPA + Verifier update (ZERO backbone grad!)
            model.eval()
            tangent_pred.train()
            verifier.train()
            opt_jepa.zero_grad(set_to_none=True)
            j_cos_acc = 0.0
            j_bce_acc = 0.0
            k_n = len(encoded)
            for full_ids, _, t_len, b_rew, _ in encoded:
                seq_len = full_ids.shape[1]
                comp_mask = torch.zeros((1, seq_len), dtype=torch.bool, device="cuda:0")
                comp_mask[0, p_len:] = True
                prompt_mask = ~comp_mask
                think_mask = torch.zeros((1, seq_len), dtype=torch.bool, device="cuda:0")
                think_mask[0, p_len : p_len + t_len] = True

                with torch.no_grad(), controller.record():
                    _ = model(input_ids=full_ids, use_cache=False)
                    z_blocks = controller.get_block_latents(detach=True)
                controller.clear()

                pm = prompt_mask.to(dtype=z_blocks[0].dtype).unsqueeze(-1)
                e_locus = (z_blocks[0] * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)
                pol = 1.0 if b_rew > 0.5 else -1.0

                tan_l = torch.zeros((), device="cuda:0", dtype=torch.float32)
                c_idx = comp_mask.reshape(-1)
                n_tr = len(z_blocks) - 1
                for b in range(n_tr):
                    dz_true = z_blocks[b + 1] - z_blocks[b]
                    m_hat = tangent_pred(z_blocks[b], e_locus, b, polarity=pol, detach_state=True)
                    pm_v = m_hat.reshape(-1, hidden_size)[c_idx]
                    dz_v = dz_true.reshape(-1, hidden_size)[c_idx]
                    if pm_v.shape[0] >= 4:
                        th = tangent_hybrid_loss(pm_v, dz_v)
                        tan_l = tan_l + th["total"] / n_tr
                        j_cos_acc += th["mean_cos"].item() / (n_tr * k_n)

                tm = think_mask.to(dtype=z_blocks[-1].dtype).unsqueeze(-1)
                pooled = (z_blocks[-1] * tm).sum(dim=1) / tm.sum(dim=1).clamp_min(1.0)
                v_logit = verifier(pooled.detach()).float()
                v_bce = F.binary_cross_entropy_with_logits(
                    v_logit, torch.tensor([b_rew], device="cuda:0", dtype=torch.float32)
                )
                j_bce_acc += v_bce.item() / k_n
                ((tan_l + v_bce) / k_n).backward()

            torch.nn.utils.clip_grad_norm_(jepa_params, 1.0)
            opt_jepa.step()
            opt_jepa.zero_grad(set_to_none=True)

            # 2. Gradient-accumulated GRPO update on 10-layer QSA LoRA (only on pass-variance groups!)
            task_kl = 0.0
            if has_pass_var:
                cyc_var_groups += 1
                model.eval()
                ref_logps, old_logps = [], []
                with torch.no_grad():
                    with model.disable_adapter():
                        for full_ids, _, _, _, _ in encoded:
                            ref_logps.append(_token_logprobs(model, full_ids, p_len).detach())
                    for full_ids, _, _, _, _ in encoded:
                        old_logps.append(_token_logprobs(model, full_ids, p_len).detach())

                model.train()
                denom = float(k_n * args.grpo_accum_tasks)
                for i, (full_ids, _, _, _, _) in enumerate(encoded):
                    curr_logp = _token_logprobs(model, full_ids, p_len)
                    log_ratio = (curr_logp - old_logps[i]).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    adv = torch.tensor(advantages[i], device="cuda:0", dtype=torch.float32)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    pol_loss = -torch.minimum(surr1, surr2).mean()

                    kl_diff = (ref_logps[i] - curr_logp).clamp(-10.0, 10.0)
                    kl_pen = (torch.exp(kl_diff) - kl_diff - 1.0).mean()
                    task_kl += kl_pen.item() / k_n

                    ((pol_loss + args.kl_coef * kl_pen) / denom).backward()

                accum_active += 1
                if accum_active >= args.grpo_accum_tasks:
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt_lora.step()
                    opt_lora.zero_grad(set_to_none=True)
                    accum_active = 0
                    lora_steps += 1

            cyc_pass_rates.append(n_pass / k_n)
            cyc_pass_k.append(float(n_pass > 0))
            cyc_kls.append(task_kl)
            cyc_tcos.append(j_cos_acc)
            cyc_vbces.append(j_bce_acc)

            dt = time.perf_counter() - t0
            print(
                f"  [v2 c{cycle} {t_idx:2d}/{len(batch_tasks)}] {task['task_id']:22s} "
                f"pass={n_pass}/{k_n} var={int(has_pass_var)} | kl={task_kl:.4f} "
                f"t_cos={j_cos_acc:.3f} vbce={j_bce_acc:.3f} | lora_steps={lora_steps} | {dt:.1f}s",
                flush=True,
            )

        # Flush any partial accumulated active gradients at end of cycle
        if accum_active > 0:
            scale = float(args.grpo_accum_tasks) / float(accum_active)
            for p_l in lora_params:
                if p_l.grad is not None:
                    p_l.grad.mul_(scale)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt_lora.step()
            opt_lora.zero_grad(set_to_none=True)
            lora_steps += 1

        n_t = max(len(batch_tasks), 1)
        summary = {
            "cycle": cycle,
            "elapsed_s": round(time.perf_counter() - t_cyc, 1),
            "tasks": len(batch_tasks),
            "active_var_groups": cyc_var_groups,
            "lora_steps": lora_steps,
            "mean_pass_rate": round(sum(cyc_pass_rates) / n_t, 4),
            "pass_at_k": round(sum(cyc_pass_k) / n_t, 4),
            "mean_kl": round(sum(cyc_kls) / max(cyc_var_groups, 1), 5),
            "mean_tangent_cos": round(sum(cyc_tcos) / n_t, 4),
            "mean_vbce": round(sum(cyc_vbces) / n_t, 4),
            "retired_tasks": sum(1 for v in curriculum.values() if v.get("retired")),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        }
        metrics_f.write(json.dumps(summary) + "\n")
        metrics_f.flush()
        print(f"=== [v2-stage1] Cycle {cycle} Summary: {json.dumps(summary)} ===", flush=True)

        cyc_dir = os.path.join(args.out_dir, f"cycle_{cycle:03d}")
        os.makedirs(cyc_dir, exist_ok=True)
        model.save_pretrained(os.path.join(cyc_dir, "lora"))
        save_payload = {
            "cycle": cycle,
            "hidden_size": hidden_size,
            "bottleneck_dim": 512,
            "fiber_rank": 16,
            "block_exit_layers": list(BLOCK_EXIT_LAYERS),
            "tangent_predictor": tangent_pred.state_dict(),
            "verifier": verifier.state_dict(),
        }
        if init_reranker_weights is not None:
            save_payload["reranker_weights"] = init_reranker_weights
        torch.save(save_payload, os.path.join(cyc_dir, "contrastive_jepa_verifier.pt"))
        with open(curr_path, "w", encoding="utf-8") as cf:
            json.dump(curriculum, cf, indent=2)

    metrics_f.close()
    controller.detach()
    print("[v2-stage1] All v2 RSI cycles complete.", flush=True)


if __name__ == "__main__":
    main()
