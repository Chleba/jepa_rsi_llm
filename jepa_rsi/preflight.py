#!/usr/bin/env python3
"""Step 1 + Step 2 Preflight Gate for Qwen4-35B-A3B Latent JEPA + Verifiable RSI.

Verifies on real RTX 5090 + local `./models/Qwen4-35B-A3B-GPTQ-Int4`:
  1. Triton W4A16 dequant matches pure PyTorch reference bit-for-bit.
  2. Full 40-layer Qwen4 loads within < 22 GiB GPU VRAM with 19.07 GiB FP8 PLE in CPU RAM.
  3. Coherent forward pass & greedy decode from the loaded model.
  4. Zero-init BlockLatentDeltaPredictor gives bitwise-identical logits (`max_diff == 0.0`).
  5. 2-step forward+backward with 10-layer QSA LoRA + BlockLatentDeltaPredictor +
     LatentTrajectoryVerifier + gradient checkpointing produces finite non-zero gradients
     on every trainable module while keeping peak VRAM < 28 GiB.
"""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jepa_rsi.qwen4_block_jepa import (
    BLOCK_EXIT_LAYERS,
    BlockLatentDeltaPredictor,
    LatentTrajectoryVerifier,
    Qwen4BlockJepaController,
)
from jepa_rsi.qwen4_loader import (
    attach_qsa_lora,
    dequant_w4a16,
    dequant_w4a16_ref,
    load_qwen4_gptq_int4,
)


def check_triton_dequant() -> None:
    print("\n=== [0] Triton W4A16 Dequant Parity & Speed ===", flush=True)
    for n, k in [(1024, 2048), (2048, 512)]:
        packed = torch.randint(-2**31, 2**31 - 1, (n, k // 8), dtype=torch.int32, device="cuda")
        scale = (torch.randn((n, k // 128), device="cuda") * 0.05).to(torch.bfloat16)
        ref = dequant_w4a16_ref(packed, scale)
        tri = dequant_w4a16(packed, scale)
        max_diff = (ref.float() - tri.float()).abs().max().item()
        assert max_diff == 0.0, f"Dequant mismatch for ({n},{k}): max_diff={max_diff}"

        # Benchmark
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = dequant_w4a16(packed, scale)
        torch.cuda.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / 100.0
        print(f"  shape=({n:4d}, {k:4d}) | bitwise max_diff={max_diff:.1f} | latency={us:.1f} us", flush=True)


def main() -> None:
    model_dir = os.environ.get("QWEN4_MODEL_DIR", "models/Qwen4-35B-A3B-GPTQ-Int4")
    check_triton_dequant()

    print("\n=== [1] Step 1 Gate: Load Qwen4-35B-A3B-GPTQ-Int4 (< 22 GiB VRAM) ===", flush=True)
    model, tokenizer = load_qwen4_gptq_int4(model_dir=model_dir, device="cuda:0", verbose=True)
    model.eval()

    alloc_gib = torch.cuda.memory_allocated() / (1024**3)
    res_gib = torch.cuda.memory_reserved() / (1024**3)
    ple_emb = model.model.layers[1].ple.ple_embedding.ngram_embedding
    ple_gib = ple_emb.weight.numel() * ple_emb.weight.element_size() / (1024**3)
    print(f"  GPU VRAM allocated : {alloc_gib:.2f} GiB (reserved: {res_gib:.2f} GiB)", flush=True)
    print(f"  CPU PLE FP8 table  : {ple_gib:.2f} GiB on {ple_emb.weight.device}", flush=True)
    assert alloc_gib < 22.0, f"Step 1 VRAM gate failed: {alloc_gib:.2f} GiB >= 22.0 GiB"
    assert ple_emb.weight.device.type == "cpu", "PLE table must reside on CPU"

    # Coherent forward + short greedy generation sanity check
    prompt = "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"
    inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        t0 = time.perf_counter()
        out_base = model(input_ids=inp["input_ids"], use_cache=False)
        torch.cuda.synchronize()
        dt_fwd = time.perf_counter() - t0
        logits_base = out_base.logits[:, -1, :].float().clone()
        top5 = torch.topk(logits_base[0], 5)
        top5_str = [(tokenizer.decode([int(i)]), round(float(v), 2)) for i, v in zip(top5.indices, top5.values)]
        print(f"  Prefill ({inp['input_ids'].shape[1]} tok) in {dt_fwd*1e3:.1f} ms | top-5 next: {top5_str}", flush=True)

        t0 = time.perf_counter()
        gen = model.generate(
            input_ids=inp["input_ids"],
            max_new_tokens=24,
            do_sample=False,
            use_cache=True,
        )
        torch.cuda.synchronize()
        dt_gen = time.perf_counter() - t0
        gen_text = tokenizer.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  Greedy 24-tok decode ({24/dt_gen:.1f} tok/s): {gen_text!r}", flush=True)

    print("\n=== [2] Zero-Init BlockLatentDeltaPredictor Bitwise Parity ===", flush=True)
    hidden_size = model.config.hidden_size
    predictor = BlockLatentDeltaPredictor(hidden_size=hidden_size, bottleneck_dim=512, num_blocks=10).to(
        device="cuda:0", dtype=torch.bfloat16
    )
    verifier = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device="cuda:0", dtype=torch.bfloat16)
    controller = Qwen4BlockJepaController(
        model=model,
        predictor=predictor,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=True,
    ).attach()

    with torch.no_grad(), controller.record():
        out_hooked = model(input_ids=inp["input_ids"], use_cache=False)
        logits_hooked = out_hooked.logits[:, -1, :].float()
        max_diff = (logits_base - logits_hooked).abs().max().item()
        print(f"  Captured blocks: {sorted(controller.captured_z.keys())} (shape={tuple(controller.captured_z[0].shape)})", flush=True)
        print(f"  Zero-init logit max_abs_diff = {max_diff:.6e}", flush=True)
        assert len(controller.captured_z) == 10
        assert max_diff == 0.0, f"Expected bitwise-identical zero-init logits, got {max_diff}"

    controller.detach()
    del logits_base, logits_hooked, out_base, out_hooked
    torch.cuda.empty_cache()

    print("\n=== [3] Step 2 Gate: 10-Layer QSA LoRA + JEPA + Verifier Backward Pass ===", flush=True)
    model = attach_qsa_lora(model, r=16, lora_alpha=32, lora_dropout=0.0)
    lora_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    print(f"  Trainable LoRA tensors: {len(lora_params)} ({sum(p.numel() for _, p in lora_params):,} params)", flush=True)
    assert len(lora_params) == 80, f"Expected 40 modules x 2 = 80 LoRA tensors, got {len(lora_params)}"
    for n, _ in lora_params:
        assert ".self_attn." in n, f"Unexpected trainable tensor outside QSA: {n}"
        assert ".linear_attn." not in n and ".mlp.experts." not in n

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()

    controller = Qwen4BlockJepaController(
        model=model,
        predictor=predictor,
        block_exit_layers=BLOCK_EXIT_LAYERS,
        hc_count=model.config.hc_count,
        hidden_size=hidden_size,
        inject=True,
    ).attach()

    all_trainable = (
        [p for _, p in lora_params]
        + list(predictor.parameters())
        + list(verifier.parameters())
    )
    optimizer = torch.optim.AdamW(all_trainable, lr=1e-4)

    # Synthetic realistic training batch (B=1, S=512)
    seq_len = int(os.environ.get("PREFLIGHT_SEQ_LEN", "512"))
    torch.manual_seed(42)
    input_ids = torch.randint(100, 50000, (1, seq_len), device="cuda:0")
    attention_mask = torch.ones_like(input_ids)
    target_reward = torch.tensor([1.0], device="cuda:0", dtype=torch.float32)

    torch.cuda.reset_peak_memory_stats()
    for step in range(1, 3):
        optimizer.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        with controller.record():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = outputs.logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            lm_loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)).float(), shift_labels.view(-1))
            jepa_dict = controller.compute_jepa_loss(mask=attention_mask)
            pooled = controller.pooled_final_latent(mask=attention_mask)
            v_logit = verifier(pooled).float()
            v_loss = F.binary_cross_entropy_with_logits(v_logit, target_reward)
            total_loss = lm_loss + 0.5 * jepa_dict["total"] + 0.2 * v_loss

        total_loss.backward()
        controller.clear()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gib = torch.cuda.max_memory_allocated() / (1024**3)

        lora_nz = sum(1 for _, p in lora_params if p.grad is not None and p.grad.abs().max().item() > 0)
        pred_nz = sum(1 for p in predictor.parameters() if p.grad is not None and p.grad.abs().max().item() > 0)
        ver_nz = sum(1 for p in verifier.parameters() if p.grad is not None and p.grad.abs().max().item() > 0)
        all_finite = all(
            p.grad is not None and torch.isfinite(p.grad).all().item()
            for p in all_trainable
        )
        print(
            f"  Step {step} (S={seq_len}) in {dt:.2f}s | loss={total_loss.item():.3f} "
            f"(lm={lm_loss.item():.3f}, jepa={jepa_dict['total'].item():.3f}, "
            f"cka={jepa_dict['cka'].item():.3f}, sigreg={jepa_dict['sigreg'].item():.3f}, v={v_loss.item():.3f}) | "
            f"grads nz: lora={lora_nz}/80, pred={pred_nz}/{len(list(predictor.parameters()))}, "
            f"ver={ver_nz}/{len(list(verifier.parameters()))} | finite={all_finite} | peak VRAM={peak_gib:.2f} GiB",
            flush=True,
        )
        assert all_finite, "Found NaN/Inf gradients!"
        assert peak_gib < 28.0, f"Peak VRAM {peak_gib:.2f} GiB >= 28.0 GiB!"
        if step == 2:
            assert lora_nz == 80, f"Expected all 80 LoRA grads non-zero on step 2, got {lora_nz}"
            assert pred_nz == len(list(predictor.parameters())), "Expected all predictor grads non-zero on step 2"
            assert ver_nz == len(list(verifier.parameters())), "Expected all verifier grads non-zero on step 2"

        optimizer.step()

    print("\nPREFLIGHT PASS: Step 1 (VRAM < 22 GiB, CPU PLE, bitwise zero-init) & Step 2 (backward < 28 GiB) VERIFIED!", flush=True)


if __name__ == "__main__":
    main()
