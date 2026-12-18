#!/usr/bin/env python3
"""Stage 0.5 (v2): KL-Anchored Verified RFT/Distillation SFT + Contrastive Tangent JEPA Warm-Start.

Two cleanly decoupled phases on a single RTX 5090:
  Phase 1 — KL-Anchored Verified SFT on the 10 Qwen Sparse Attention LoRA layers:
    - Domain-balanced sampling across HumanEval+, MBPP+, LiveCodeBench v6, and AIME25
      (so MBPP+ never drowns out HumanEval+ completion format!).
    - Assistant-only CE loss + zero-copy frozen-base KL anchor (`kl_coef=0.05` via
      `model.disable_adapter()`) so Qwen4 absorbs concise `<think>` discipline & solved
      algorithms without forgetting base capabilities.
  Phase 2 — `open_solved_jepa` Contrastive Tangent-Bundle Predictor + Detached Verifier:
    - Trains `ContrastiveBlockTangentPredictor` (`sg(z_b)`, problem-locus + odd-symmetric
      `+1/-1` polarity fiber, `tangent_hybrid_loss`) + `LatentTrajectoryVerifier` on all
      verified pass/fail on-policy traces.
    - Tracks Roy & Vetterli `effective_rank`, tangent cosine, CKA, and contrast margin.
    - Strictly `detach_state=True`: zero perturbation of Qwen4's residual stream.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List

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
from jepa_rsi.qwen4_loader import attach_qsa_lora, format_qwen4_chat_prompt, load_qwen4_gptq_int4
from jepa_rsi.stage0_warmstart import _compute_auroc, format_trace_tokens


def tokenize_sft_example(tokenizer, rec: Dict[str, Any], max_seq_len: int = 1024):
    prompt_text = format_qwen4_chat_prompt(
        system_prompt=rec["system_prompt"],
        user_prompt=rec["prompt"],
        reasoning_effort=rec.get("reasoning_effort", "low"),
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    comp_ids = tokenizer.encode(rec["completion"], add_special_tokens=False) + [tokenizer.eos_token_id]

    max_prompt = max(64, max_seq_len // 2)
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    avail = max_seq_len - len(prompt_ids)
    comp_ids = comp_ids[:avail]
    if not comp_ids:
        comp_ids = [tokenizer.eos_token_id]

    full_ids = prompt_ids + comp_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long)
    return input_ids, len(prompt_ids)


def main() -> None:
    p = argparse.ArgumentParser(description="v2 KL-anchored Verified SFT + Contrastive Tangent JEPA.")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B-GPTQ-Int4")
    p.add_argument("--sft-data", default="data/verified_sft.jsonl")
    p.add_argument("--traces", default="data/warmstart_traces.jsonl")
    p.add_argument("--out-dir", default="checkpoints/v2_sft")
    p.add_argument("--sft-steps", type=int, default=120, help="Optimizer steps for KL-anchored SFT")
    p.add_argument("--grad-accum", type=int, default=4, help="Examples accumulated per SFT optimizer step")
    p.add_argument("--lr-lora", type=float, default=3e-5)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--include-shared-experts", action="store_true", help="Also attach LoRA to all 40 BF16 Shared Expert MLPs (160 targets total)")
    p.add_argument("--qsa-r", type=int, default=None, help="Optional gentler rank for global QSA attention layers when --include-shared-experts is set")
    p.add_argument("--qsa-alpha", type=int, default=None, help="Optional gentler alpha for global QSA attention layers when --include-shared-experts is set")
    p.add_argument("--jepa-steps", type=int, default=800, help="Contrastive tangent JEPA + verifier steps")
    p.add_argument("--lr-jepa", type=float, default=3e-4)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--domain-balanced", action="store_true", help="Cap domain shares: ~46%% Code, ~24%% Math, ~20%% 3D, ~10%% Repair")
    p.add_argument("--domain-balanced-v5", action="store_true", help="v5 6-domain balance: 28%% Code, 20%% Math, 22%% 3D+Shaders, 14%% Creative, 8%% IF/LongCtx, 8%% Repair")
    p.add_argument("--domain-balanced-v51", action="store_true", help="v5.1 100%% on-policy 6-domain balance: 22%% Code+Rust, 20%% Math, 26%% 3D+GLSL+Vis3D, 10%% OnPolicyCreative, 14%% IF+LongCtx, 8%% Repair")
    p.add_argument("--domain-balanced-v52", action="store_true", help="v5.2 100%% on-policy 9-domain balance (Math+Code+3D+Prof+IF+Logic+MultiMath+Creative+Repair)")
    p.add_argument("--init-lora", default="", help="Optional existing PEFT LoRA dir to warm-start SFT from instead of zero-init.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    # Load domain-grouped SFT rows for balanced sampling
    sft_rows = [json.loads(l) for l in open(args.sft_data, "r", encoding="utf-8") if l.strip()]
    by_source: Dict[str, List[Dict[str, Any]]] = {}
    for r in sft_rows:
        by_source.setdefault(r["source"], []).append(r)
    sources = sorted(by_source.keys())
    print(f"[v2-sft] Loaded {len(sft_rows)} verified SFT rows across {sources}: "
          f"{ {k: len(v) for k, v in by_source.items()} }", flush=True)

    model, tokenizer = load_qwen4_gptq_int4(model_dir=args.model_dir, device="cuda:0", verbose=True)
    hidden_size = model.config.hidden_size

    # -----------------------------------------------------------------
    # Phase 1: KL-Anchored Verified SFT on 10-layer QSA (+ Shared Experts) LoRA
    # -----------------------------------------------------------------
    if args.init_lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_lora, is_trainable=True)
        print(f"[v2-sft] Warm-started trainable LoRA from {args.init_lora}", flush=True)
    else:
        model = attach_qsa_lora(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            include_shared_experts=args.include_shared_experts,
            qsa_r=args.qsa_r,
            qsa_alpha=args.qsa_alpha,
        )
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[v2-sft] Trainable LoRA params: {n_train:,} (include_shared_experts={args.include_shared_experts}, r={args.lora_r}, qsa_r={args.qsa_r})", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt_lora = torch.optim.AdamW(lora_params, lr=args.lr_lora, weight_decay=0.01)
    sched_lora = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_lora, T_max=max(args.sft_steps, 1), eta_min=args.lr_lora * 0.1
    )

    # Balanced source weights
    if args.domain_balanced_v52:
        def _dom_group_v52(s: str) -> str:
            if s.startswith("3d_") or s in ("glsl_shader", "visual_3d_scene", "threejs_rich", "cad_3d_code"):
                return "3d"
            if s in ("finqa_train", "legal_train", "medqa_train"):
                return "prof"
            if s in ("zebralogic_train",):
                return "logic"
            if s in ("ifeval_train", "ifeval_rlvr", "longctx_anchor"):
                return "if_long"
            if s in ("creative_writing", "creative_onpolicy", "general_craft"):
                return "creative"
            if s == "self_repair" or s.startswith("repair_"):
                return "repair"
            if s in ("mbpp_plus", "humaneval_plus", "livecodebench_v6", "rust_systems"):
                return "code"
            if s in ("gsm8k_multi",):
                return "multi_math"
            return "math"
        target_group_w = {
            "math": 0.18,
            "code": 0.16,
            "3d": 0.22,
            "prof": 0.12,
            "if_long": 0.10,
            "logic": 0.06,
            "multi_math": 0.05,
            "creative": 0.05,
            "repair": 0.06,
        }
        group_sq_sums: Dict[str, float] = {}
        for s in sources:
            g = _dom_group_v52(s)
            group_sq_sums[g] = group_sq_sums.get(g, 0.0) + math.sqrt(len(by_source[s]))
        src_weights = [
            target_group_w[_dom_group_v52(s)] * (math.sqrt(len(by_source[s])) / max(group_sq_sums[_dom_group_v52(s)], 1e-8))
            for s in sources
        ]
        tot_w = sum(src_weights)
        print(
            "[v2-sft] v5.2 9-domain sampling weights:",
            {s: f"{w/tot_w*100:.1f}%" for s, w in zip(sources, src_weights)},
            flush=True,
        )
    elif args.domain_balanced_v5 or args.domain_balanced_v51:
        def _dom_group_v5(s: str) -> str:
            if s.startswith("3d_") or s in ("glsl_shader", "visual_3d_scene", "threejs_rich"):
                return "3d"
            if s in ("creative_writing", "creative_onpolicy", "general_craft"):
                return "creative"
            if s in ("ifeval_train", "longctx_anchor"):
                return "if_long"
            if s == "self_repair" or s.startswith("repair_"):
                return "repair"
            if s in ("mbpp_plus", "humaneval_plus", "livecodebench_v6", "rust_systems"):
                return "code"
            return "math"
        if args.domain_balanced_v51:
            target_group_w = {"code": 0.22, "math": 0.20, "3d": 0.26, "creative": 0.10, "if_long": 0.14, "repair": 0.08}
        else:
            target_group_w = {"code": 0.28, "math": 0.20, "3d": 0.22, "creative": 0.14, "if_long": 0.08, "repair": 0.08}
        present_groups = {_dom_group_v5(s) for s in sources}
        group_sq_sums: Dict[str, float] = {}
        for s in sources:
            g = _dom_group_v5(s)
            group_sq_sums[g] = group_sq_sums.get(g, 0.0) + math.sqrt(len(by_source[s]))
        src_weights = [
            target_group_w[_dom_group_v5(s)] * (math.sqrt(len(by_source[s])) / max(group_sq_sums[_dom_group_v5(s)], 1e-8))
            for s in sources
        ]
        tot_w = sum(src_weights)
        print(
            "[v2-sft] v5 6-domain sampling weights:",
            {s: f"{w/tot_w*100:.1f}%" for s, w in zip(sources, src_weights)},
            flush=True,
        )
    elif args.domain_balanced:
        def _dom_group(s: str) -> str:
            if s.startswith("3d_"):
                return "3d"
            if s == "self_repair" or s.startswith("repair_"):
                return "repair"
            if s in ("mbpp_plus", "humaneval_plus", "livecodebench_v6"):
                return "code"
            return "math"
        target_group_w = {"code": 0.46, "math": 0.24, "3d": 0.20, "repair": 0.10}
        group_sq_sums: Dict[str, float] = {}
        for s in sources:
            g = _dom_group(s)
            group_sq_sums[g] = group_sq_sums.get(g, 0.0) + math.sqrt(len(by_source[s]))
        src_weights = [
            target_group_w[_dom_group(s)] * (math.sqrt(len(by_source[s])) / max(group_sq_sums[_dom_group(s)], 1e-8))
            for s in sources
        ]
        tot_w = sum(src_weights)
        print(
            "[v2-sft] Domain-balanced sampling weights:",
            {s: f"{w/tot_w*100:.1f}%" for s, w in zip(sources, src_weights)},
            flush=True,
        )
    else:
        src_weights = [math.sqrt(len(by_source[s])) for s in sources]

    sft_log = open(os.path.join(args.out_dir, "sft_metrics.jsonl"), "a", encoding="utf-8")
    t0 = time.perf_counter()
    win_ce, win_kl = [], []

    print(f"\n=== [v2-sft] Phase 1: KL-Anchored Verified SFT ({args.sft_steps} steps x accum {args.grad_accum}) ===", flush=True)
    for step in range(1, args.sft_steps + 1):
        opt_lora.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_kl = 0.0

        for _ in range(args.grad_accum):
            src = rng.choices(sources, weights=src_weights, k=1)[0]
            rec = rng.choice(by_source[src])
            input_ids, p_len = tokenize_sft_example(tokenizer, rec, max_seq_len=args.max_seq_len)
            input_ids = input_ids.to("cuda:0")
            target_ids = input_ids[:, p_len:]

            # Reference base logprobs (zero extra model copy; chunked to keep VRAM flat at S=2048!)
            ref_logp = None
            n_tok = target_ids.shape[1]
            chunk_sz = 256
            if args.kl_coef > 0.0:
                model.eval()
                with torch.no_grad(), model.disable_adapter():
                    ref_out = model(input_ids=input_ids, use_cache=False)
                    ref_chunks = []
                    for s0 in range(0, n_tok, chunk_sz):
                        s1 = min(s0 + chunk_sz, n_tok)
                        r_log = ref_out.logits[:, p_len - 1 + s0 : p_len - 1 + s1, :].float()
                        t_sub = target_ids[:, s0:s1]
                        ref_chunks.append(F.log_softmax(r_log, dim=-1).gather(-1, t_sub.unsqueeze(-1)).squeeze(-1))
                    ref_logp = torch.cat(ref_chunks, dim=1).detach()
                    del ref_out, ref_chunks

            model.train()
            out = model(input_ids=input_ids, use_cache=False)
            ce_sum = torch.zeros((), device="cuda:0", dtype=torch.float32)
            kl_sum = torch.zeros((), device="cuda:0", dtype=torch.float32)
            for s0 in range(0, n_tok, chunk_sz):
                s1 = min(s0 + chunk_sz, n_tok)
                c_log = out.logits[:, p_len - 1 + s0 : p_len - 1 + s1, :].float()
                t_sub = target_ids[:, s0:s1]
                lp = F.log_softmax(c_log, dim=-1).gather(-1, t_sub.unsqueeze(-1)).squeeze(-1)
                ce_sum = ce_sum + (-lp.sum())
                if ref_logp is not None:
                    kl_diff = (ref_logp[:, s0:s1] - lp).clamp(-10.0, 10.0)
                    kl_sum = kl_sum + (torch.exp(kl_diff) - kl_diff - 1.0).sum()

            ce_loss = ce_sum / max(n_tok, 1)
            ce_val = ce_loss.item()
            loss = ce_loss
            kl_val = 0.0
            if ref_logp is not None:
                kl_pen = kl_sum / max(n_tok, 1)
                loss = loss + args.kl_coef * kl_pen
                kl_val = kl_pen.item()

            (loss / args.grad_accum).backward()
            del out, ref_logp, loss, ce_loss, ce_sum, kl_sum
            step_ce += ce_val / args.grad_accum
            step_kl += kl_val / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        opt_lora.step()
        sched_lora.step()
        win_ce.append(step_ce)
        win_kl.append(step_kl)

        if step % 10 == 0 or step == args.sft_steps:
            dt = time.perf_counter() - t0
            m_ce = sum(win_ce) / len(win_ce)
            m_kl = sum(win_kl) / len(win_kl)
            vram = torch.cuda.max_memory_allocated() / (1024**3)
            log_rec = {
                "step": step,
                "ce_loss": round(m_ce, 4),
                "kl": round(m_kl, 5),
                "grad_norm": round(grad_norm, 3),
                "lr": round(sched_lora.get_last_lr()[0], 7),
                "vram_gib": round(vram, 2),
                "elapsed_s": round(dt, 1),
            }
            sft_log.write(json.dumps(log_rec) + "\n")
            sft_log.flush()
            print(
                f"[v2-sft] step {step:3d}/{args.sft_steps} | ce={m_ce:.4f} kl={m_kl:.5f} "
                f"gnorm={grad_norm:.2f} | vram={vram:.2f} GiB | {dt:.1f}s",
                flush=True,
            )
            win_ce.clear()
            win_kl.clear()

    sft_log.close()
    lora_dir = os.path.join(args.out_dir, "lora")
    model.save_pretrained(lora_dir)
    print(f"[v2-sft] Saved SFT LoRA -> {lora_dir}", flush=True)

    # -----------------------------------------------------------------
    # Phase 2: `open_solved_jepa` Contrastive Tangent Predictor + Verifier
    # -----------------------------------------------------------------
    if args.jepa_steps <= 0:
        print("[v2-jepa] --jepa-steps 0 specified — skipping Phase 2.", flush=True)
        return

    traces = [json.loads(l) for l in open(args.traces, "r", encoding="utf-8") if l.strip()]
    pos_tr = [r for r in traces if float(r.get("reward", 1.0 if r.get("passed") else 0.0)) > 0.5]
    neg_tr = [r for r in traces if float(r.get("reward", 1.0 if r.get("passed") else 0.0)) <= 0.5]
    print(
        f"\n=== [v2-jepa] Phase 2: Contrastive Tangent-Bundle JEPA ({args.jepa_steps} steps; "
        f"pass={len(pos_tr)}, fail={len(neg_tr)}) ===",
        flush=True,
    )

    model.eval()
    for p_m in model.parameters():
        p_m.requires_grad_(False)

    tangent_pred = ContrastiveBlockTangentPredictor(
        hidden_size=hidden_size, bottleneck_dim=512, fiber_rank=16, num_blocks=len(BLOCK_EXIT_LAYERS)
    ).to(device="cuda:0", dtype=torch.bfloat16)
    verifier = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device="cuda:0", dtype=torch.bfloat16)

    # Pure capture-only hooks (predictor=None, inject=False -> zero residual perturbation!)
    controller = Qwen4BlockJepaController(
        model=model,
        predictor=None,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=False,
    ).attach()

    jepa_params = list(tangent_pred.parameters()) + list(verifier.parameters())
    opt_jepa = torch.optim.AdamW(jepa_params, lr=args.lr_jepa, weight_decay=1e-2)
    sched_jepa = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_jepa, T_max=max(args.jepa_steps, 1), eta_min=args.lr_jepa * 0.1
    )

    jepa_log = open(os.path.join(args.out_dir, "jepa_metrics.jsonl"), "a", encoding="utf-8")
    t1 = time.perf_counter()
    w_loss, w_cos, w_cka, w_bce, w_rank = [], [], [], [], []
    w_labels, w_vscores, w_margins = [], [], []

    for step in range(1, args.jepa_steps + 1):
        rec = rng.choice(neg_tr) if (neg_tr and step % 2 == 0) else rng.choice(pos_tr)
        reward = float(rec.get("reward", 1.0 if rec.get("passed") else 0.0))
        polarity = 1.0 if reward > 0.5 else -1.0

        input_ids, comp_mask, think_mask = format_trace_tokens(tokenizer, rec, max_seq_len=args.max_seq_len)
        prompt_mask = ~comp_mask
        input_ids = input_ids.to("cuda:0")
        comp_mask = comp_mask.to("cuda:0")
        think_mask = think_mask.to("cuda:0")
        prompt_mask = prompt_mask.to("cuda:0")

        with torch.no_grad(), controller.record():
            _ = model(input_ids=input_ids, use_cache=False)
            z_blocks = controller.get_block_latents(detach=True)
        controller.clear()

        # Problem locus e_locus from prompt tokens at block 0 (strictly detached)
        pm = prompt_mask.to(dtype=z_blocks[0].dtype).unsqueeze(-1)
        e_locus = (z_blocks[0] * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)

        opt_jepa.zero_grad(set_to_none=True)
        n_trans = len(z_blocks) - 1
        tan_loss_acc = torch.zeros((), device="cuda:0", dtype=torch.float32)
        cos_acc = 0.0
        cka_acc = 0.0

        for b in range(n_trans):
            dz_true = z_blocks[b + 1] - z_blocks[b]
            m_hat = tangent_pred(z_blocks[b], e_locus, b, polarity=polarity, detach_state=True)
            # Filter to valid completion tokens
            c_idx = comp_mask.reshape(-1)
            pm_valid = m_hat.reshape(-1, hidden_size)[c_idx]
            dz_valid = dz_true.reshape(-1, hidden_size)[c_idx]
            if pm_valid.shape[0] < 4:
                continue
            th = tangent_hybrid_loss(pm_valid, dz_valid)
            tan_loss_acc = tan_loss_acc + th["total"] / n_trans
            cos_acc += th["mean_cos"].item() / n_trans
            cka_acc += (1.0 - th["cka"].item()) / n_trans

        # Detached block-9 verifier BCE on <think> prefix
        tm = think_mask.to(dtype=z_blocks[-1].dtype).unsqueeze(-1)
        pooled_z9 = (z_blocks[-1] * tm).sum(dim=1) / tm.sum(dim=1).clamp_min(1.0)
        v_logit = verifier(pooled_z9.detach()).float()
        v_tgt = torch.tensor([reward], device="cuda:0", dtype=torch.float32)
        v_bce = F.binary_cross_entropy_with_logits(v_logit, v_tgt)

        total_loss = tan_loss_acc + v_bce
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(jepa_params, 1.0)
        opt_jepa.step()
        sched_jepa.step()

        # Diagnostic trajectory margin + effective rank
        margin, _ = tangent_pred.score_trajectory(z_blocks, prompt_mask, think_mask)
        w_loss.append(tan_loss_acc.item())
        w_cos.append(cos_acc)
        w_cka.append(cka_acc)
        w_bce.append(v_bce.item())
        w_labels.append(reward)
        w_vscores.append(torch.sigmoid(v_logit).item())
        w_margins.append(margin)
        if step % 25 == 0:
            c_idx = comp_mask.reshape(-1)
            z9_flat = z_blocks[-1].reshape(-1, hidden_size)[c_idx]
            w_rank.append(effective_rank(z9_flat))

        if step % 25 == 0 or step == args.jepa_steps:
            dt = time.perf_counter() - t1
            v_auroc = _compute_auroc(w_labels, w_vscores)
            m_auroc = _compute_auroc(w_labels, w_margins)
            log_rec = {
                "step": step,
                "tangent_loss": round(sum(w_loss) / len(w_loss), 4),
                "tangent_cos": round(sum(w_cos) / len(w_cos), 4),
                "tangent_cka": round(sum(w_cka) / len(w_cka), 4),
                "verifier_bce": round(sum(w_bce) / len(w_bce), 4),
                "verifier_auroc": None if math.isnan(v_auroc) else round(v_auroc, 4),
                "tangent_margin_auroc": None if math.isnan(m_auroc) else round(m_auroc, 4),
                "eff_rank_z9": round(w_rank[-1], 2) if w_rank else None,
                "elapsed_s": round(dt, 1),
            }
            jepa_log.write(json.dumps(log_rec) + "\n")
            jepa_log.flush()
            print(
                f"[v2-jepa] step {step:3d}/{args.jepa_steps} | tan_loss={log_rec['tangent_loss']:.4f} "
                f"cos={log_rec['tangent_cos']:.3f} cka={log_rec['tangent_cka']:.3f} | "
                f"ver_bce={log_rec['verifier_bce']:.3f} v_auroc={v_auroc:.3f} m_auroc={m_auroc:.3f} | "
                f"eff_rank={log_rec['eff_rank_z9']} | {dt:.1f}s",
                flush=True,
            )
            w_loss.clear(); w_cos.clear(); w_cka.clear(); w_bce.clear()
            w_labels.clear(); w_vscores.clear(); w_margins.clear()

    jepa_log.close()
    controller.detach()
    ckpt_path = os.path.join(args.out_dir, "contrastive_jepa_verifier.pt")
    torch.save(
        {
            "hidden_size": hidden_size,
            "bottleneck_dim": 512,
            "fiber_rank": 16,
            "block_exit_layers": list(BLOCK_EXIT_LAYERS),
            "tangent_predictor": tangent_pred.state_dict(),
            "verifier": verifier.state_dict(),
        },
        ckpt_path,
    )
    print(f"[v2-jepa] Saved Contrastive Tangent JEPA + Verifier -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
