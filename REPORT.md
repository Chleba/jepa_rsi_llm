# Qwen4-35B-A3B Latent JEPA + Verifiable RSI — Full Engineering Report

**Period:** 2026-12-15 – 2026-12-16  
**Environment:** Single NVIDIA GeForce RTX 5090 (32 GiB VRAM, Blackwell `sm_120`), 62 GiB host RAM, `torch 2.11.0+cu128`, `transformers 5.27.1`, `peft 0.22.0`, `triton 3.6.0`, `tiktoken 0.14.0`.

---

## 1. Architectural Foundations & Memory Engineering

### Why Local `Qwen4-35B-A3B-GPTQ-Int4` Beat Downloading `RedHatAI/NVFP4`
- **Local `Qwen4-35B-A3B-GPTQ-Int4` (43 GB):**
  - Routed MoE experts (40 layers × 256 experts): symmetric group-128 W4A16 packed `int32` + `bf16` scales = **15.47 GiB VRAM**.
  - All non-expert weights (`embed_tokens`, `lm_head`, 30 GDN layers, **all 10 Qwen Sparse Attention layers**, 40 shared experts, Hyper-Connections, norms): **native BF16** = **5.26 GiB VRAM**.
  - Total GPU text backbone (skipping `visual.*` and `mtp.*`): **20.73 GiB VRAM** (`< 22 GiB` gate passed; loads in **7–10s**).
  - Layer-2 PLE 10M-row n-gram table (`[160,003,584, 128]`): **FP8 E4M3FN = 19.07 GiB CPU RAM** (`0 GiB` VRAM, leaving ~40 GiB host RAM free).
- **`RedHatAI/Qwen4-35B-A3B-NVFP4` (65.1 GB):** Ships a **40.96 GB BF16** PLE table (`ple_embedding_dtype: None`, risky on 62 GiB RAM during training) and FP8-quantized attention weights.

### Custom Triton W4A16 Frozen-Expert Autograd (`jepa_rsi/qwen4_loader.py`)
- `_dequant_w4a16_kernel` (Triton 1D word kernel): **bitwise `max_diff = 0.0`** vs. PyTorch reference at **7.8–9.4 µs** per expert.
- `_W4A16FrozenLinearFn` (`torch.autograd.Function`): dequantizes on-the-fly in `forward`, saves *only* resident `(w_packed, w_scale)` (**0 bytes** extra activation VRAM), and re-dequantizes in `backward` (`grad_x = grad_out @ W`).
- `FP8CPUNgramEmbedding`: keeps 19.07 GiB FP8 PLE on CPU RAM and casts only gathered batch rows to BF16 before H2D transfer.

### Hyper-Connection (`hc_count = 4`) Adaptation
Every `Qwen4MoeTextDecoderLayer` outputs `(B, S, 4 * 2048) = (B, S, 8192)` (4 parallel Hyper-Connection streams). `Qwen4BlockJepaController` collapses streams by mean to `(B, S, 2048)` at the 10 Sparse Attention exits (`layers 3, 7, 11, ..., 39`), with verified zero-init bitwise parity (`max_abs_logit_diff = 0.0`).

---

## 2. Preflight & Critical Bugs Caught Early

1. **Preflight (`jepa_rsi/preflight.py`) — PASS:** 20.73 GiB base VRAM, 19.07 GiB CPU FP8 PLE, `0.0` zero-init logit diff, 3.14 s/step (`S=512`), 23.14 GiB peak VRAM, all 80/80 LoRA + 7/7 predictor + 5/5 verifier grads finite and non-zero.
2. **`nvidia/OpenCodeReasoning-2` unusable:** Ships `question="-"` in every row. Replaced with a 100%-verifiable, zero-leakage split of **588 train / 104 val** tasks (EvalPlus MBPP+ 378, EvalPlus HumanEval+ 164, LiveCodeBench v6 120 stratified, AIME 2025 30).
3. **MTP server (`glm53f-sm80`) prompt-adherence bug:** Hit only `2.1%` pass rate (`7/332`, turning `add_two` into `add` even at `temp=0`). Switching Phase A to batched on-policy PyTorch (`reasoning_effort=low`, `max_tokens=640`) immediately restored exact Qwen4 quality (**46.2% = 148/320** pass rate: HumanEval+ `64.7%`, LCB `46.9%`, MBPP+ `42.9%`, AIME25 `10.0%`).
4. **`<think>` / `</think>` stripped by `skip_special_tokens=True`:** Registered as `additional_special_tokens` (`248068`/`248069`). Fixed via `decode_qwen4_completion()` preserving think tags while stripping only `<|im_end|>` / `<|endoftext|>` / `<|im_start|>`.

---

## 3. V1 Forensics & The `--zero-gate` Ablation Smoking Gun

V1 completed 5 phases in 5h 11m (24.88 GiB peak VRAM):
- Stage 0 (1,000 steps): `jepa_loss 8.67 → 3.23`, `sigreg 5.03 → 3.02`, `ver_bce 0.625 → 0.015`, `gate_l2 = 0.0`.
- Stage 1 (5 cycles × 12 tasks): 24 active `var=1` updates; `gate_l2: 0.0 → 0.0373`.
- **Failure:** Held-out 24-task `pass@1` regressed `47.92% → 39.58%` (`−8.33%`), HumanEval+ crashed `95.8% → 50.0%`, and eval runtime increased `+24.4%` (`1,734s → 2,156s`).
- **Root cause:** On `var=0` steps where GRPO was skipped, `verifier_bce` still backpropped through block-9 hidden states into `predictor.gate` with zero KL anchor.
- **Ablation proof (`--zero-gate` on `cycle_005`):** Zeroing only `predictor.gate` immediately recovered HumanEval+ (`50.0% → 91.7%`) and beat Base on both `pass@1` (**`48.96%`**, `+1.04%`) and `pass@4` (**`62.50%`**, `+4.17%`).

---

## 4. V2 (`open_solved_jepa` + KL-SFT + Stabilized GRPO) & Confirmed 104-Task Proof

Adapting [`vanwayplus/open_solved_jepa`](https://github.com/vanwayplus/open_solved_jepa) (`src/models.py`, `src/cka_losses.py`):
1. **Strict `detach_state=True` (`sg(z_b)`):** Zero residual-stream corruption (`gate_l2 = 0.0`).
2. **`ContrastiveBlockTangentPredictor`:** Decouples detached problem locus $e_{\text{locus}}$ (block-0 prompt mean latent) from a bias-free odd-symmetric pass/fail polarity fiber $p \in \{+1, -1\}$ (`odd_err = 1.49e-8`), trained with `tangent_hybrid_loss` (`valid = dz_norm > 1e-4`, `beta=0.05` smooth-L1, linear CKA, shifted pairwise delta) + Roy-Vetterli `effective_rank`.
3. **Stage 0.5 (`stage0_5_sft.py`):** 120 optimizer steps (`accum=4`, `lr=3e-5`, frozen-base `kl_coef=0.05`, `sqrt(count)` balanced sampling) on **505** 100%-sandbox-verified SFT traces (`89` shortest on-policy RFT + `416` AST-grounded canonical traces) → 800 steps of `ContrastiveBlockTangentPredictor` + detached verifier (`tangent_loss 4.23 → 1.85`, `cos 0.055 → 0.492`, `cka 0.538 → 0.742`).
4. **Stage 1 v2 (`stage1_rsi_v2.py`):** 4 balanced cycles × 12 tasks, `grpo_accum_tasks=4` (5 clean LoRA steps), `lr_lora=1e-5`, `kl_coef=0.08`, `+0.05` non-truncation format bonus, plus online `sg(z_b)` contrastive tangent & verifier updates.

### Confirmed Full 104-Task Held-Out Results (`results/eval_full104_summary.txt`, 832 Rollouts)

| Benchmark | Tasks | Base `p@1` | **v2 C4 `p@1`** | Δ `p@1` | Zero-Exec `bo4_dual` | Base `p@4` | **v2 C4 `p@4`** | Δ `p@4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HumanEval+** | 25 | `86.0%` | **`90.0%`** | **`+4.0%`** | **`100.0%`** | `92.0%` | **`100.0%`** | **`+8.0%`** |
| **MBPP+** | 57 | `45.6%` | **`68.0%`** | **`+22.4%`** | **`70.2%`** | `66.7%` | **`82.5%`** | **`+15.8%`** |
| **LiveCodeBench v6** | 18 | `45.8%` | `40.3%` | `−5.6%` | `44.4%` | `50.0%` | `50.0%` | `0.0%` |
| **AIME 2025** | 4 | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| **ALL 104 TASKS** | **104** | **`53.61%`** | **`65.87%`** | **`+12.26%`** | **`70.19%`** *(ver-only: **`72.12%`**)* | **`67.31%`** | **`77.88%`** | **`+10.57%`** |

- **Statistical proof:** `34` tasks improved vs. `13` regressed (`57` tied) → two-sided sign-test **`p = 0.003088`**; `pass@4` flips: **`13` newly solved vs. `2` lost** → exact McNemar **`p = 0.007385`**.
- **Generation speed:** **−17.1% faster** (`7,495s → 6,212s`).
- **Zero-execution rerankers (30 mixed tasks where random `pass@1 = 58.3%`):**
  - `LatentTrajectoryVerifier` (`bo4_ver`): **`24/30` (`80.0%`)**, overall **`72.12%`** (`+18.51%` vs. Base `pass@1`), `verifier_auroc = 0.8567`.
  - `ContrastiveBlockTangentPredictor` cosine margin alone: **`tangent_margin_auroc = 0.7700`** (zero classifier head), `bo4_dual = 70.19%` (`100.0%` on HumanEval+), `eff_rank_z9 = 53.54`, `sigreg = 2.2032`.

---

## 5. Merging Into Standalone Weights & Local Basalt `.basalt`

All 40 LoRA targets (`layers.{3,7,...,39}.self_attn.{q,k,v,o}_proj`) are **unquantized BF16** across just 3 safetensors shards (`model-w4a16-00004/00005/00006.safetensors`):
- **Lossless Safetensors Merge:** Exact `BF16(W_base + 2.0 * B @ A)` on those 40 tensors; hardlink or copy the other 14 untouched shards → brand-new standalone checkpoint ready to stack future LoRA rounds (v3 Rust/SQL/LCB).
- **Surgical Local Basalt Merge (`Qwen4-35B-A3B-NVFP4.basalt`):** Basalt has no runtime `--lora` flag, but those exact 40 matrices live only in Basalt's `dense` (Q6_K/Q8_0) + `dense_i8` (rowwise INT8) sections. Using `/home/chleba/Documents/basalt-git/tools/{model_file.py, ggufq.py, convert/verify_pack.py}`, we can re-quantize only those 40 merged BF16 matrices and stream-copy all untouched sections (`experts`, `gguf`/PLE, `mtp`, `vision`, `dflash2`) into `Qwen4-35B-A3B-NVFP4-JEPA-RSI-v2.basalt` for 100+ tok/s Blackwell NVFP4 serving!
