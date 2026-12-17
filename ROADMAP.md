# Roadmap: Scaling `jepa_rsi` / `breadwen4-35b-a3b` Across Reasoning, 3D Modeling, Creativity & Deployment

Evolution from Base `Qwen4-35B-A3B` on a single RTX 5090 (32 GiB VRAM, 62 GiB host RAM). Full empirical logs for every milestone live in [docs/JEPA_GENERALIZATION_RESEARCH.md](docs/JEPA_GENERALIZATION_RESEARCH.md).

---

## Completed Milestones (`v2` → `v3` → `v4` → **`v4.1`**)

### Tier 0 — Fast Kernels & Non-Destructive Mergers **[DONE]**
- Installed `flash-linear-attention 0.6.1` + native Blackwell `sm_120` `causal_conv1d 1.7.0`.
- Built read-only lossless safetensors merger ([jepa_rsi/merge_safetensors.py](jepa_rsi/merge_safetensors.py)) and surgical bit-exact Basalt `.basalt` `dense_i8` merger ([jepa_rsi/merge_to_basalt.py](jepa_rsi/merge_to_basalt.py), 40/40 QSA + 9/9 Shared-Expert bit-exact parity verified).
- Published portable setup & gated/tagged manual HF release pipeline ([scripts/setup_env.sh](scripts/setup_env.sh), [hf/release_breadwen4.sh](hf/release_breadwen4.sh)).

### Tier 1 (`v3`) — Dual-Effort Algorithms, Olympiad Math & Anti-Benchmaxing **[DONE]**
- Upgraded `jepa_rsi/verifier.py` with `sympy` algebraic equivalence + GPQA/MMLU-Pro/BBH MCQ verifier.
- Collected `619` high-effort Basalt traces (`75/102` LCB v6, `49/56` AIME 24/25, `193/209` MATH-500 L4–5) → `1,047` verified SFT rows.
- Confirmed genuine non-coding generalization (`GPQA-Diamond +10%`, `MMLU-Pro +5%`, `0.8609` zero-shot verifier AUROC). Published `chleba/breadwen4-35b-a3b-lora` tag `v3`.

### `v4` & `v4.1` — `INTACT-JEPA`, 4-Pillar 3D Suite & Basalt-Accelerated On-Policy GRPO **[DONE — Current Champion]**
- **Experiments 1–4 (`INTACT-JEPA` + Guarded-A):** Proved Qwen4's reasoning peak sits at `Blocks 4–6` (`Layers 19, 23, 27`); trained 3-domain `MidLayerInvariantVerifier` + `IntactReasoningOperator` (`EppsPulleySIGReg`, 4-slot dual-intent grammar, zero-`gt=` self-repair). Achieved **`0.811` ZERO-SHOT `Code+Math → 3D` AUROC at 25% `<think>`** and **`−37.2%` tokens / `+6.25%` acc** via Guarded-A early pruning.
- **Basalt-Accelerated On-Policy GRPO ([jepa_rsi/stage1_basalt_grpo.py](jepa_rsi/stage1_basalt_grpo.py)):** Achieved **`9.5×` effective RL throughput speedup** (`384` full on-policy rollouts across `96` tasks in `38.1 min`, peak VRAM `25.83 GiB`).
- **`breadwen4 v4.1` (`r=32` QSA LoRA + Domain-Balanced SFT + 4-Pillar 3D + Basalt GRPO):**
  - **Non-Coding General (`n=60`, 0% train):** **`75.00% → 81.67%` (`+6.67%`!)** — **GPQA-Diamond `50% → 70%` (`+20%`!)**, MMLU-Pro `80%`, BBH `95%`.
  - **Held-Out 3D (`n=55`, Basalt `~95s`):** Unseen 3D Graphics/Robotics Code **`10% → 40%` (`4×` Base!)**, Node-verified Three.js **`53.3% → 66.7%` (`+13.3%`!)**.
  - **Coding (`n=24 × 4`):** `pass@1 = 63.54%` (`+15.6%` vs Base, `−8%` faster than `v3`); Hard-42 Verifier AUROC **`0.9433`**.
  - Published `chleba/breadwen4-35b-a3b-lora` tag **`v4.1`** and forged standalone `breadwen4-35b-a3b-v4_1-NVFP4.basalt` (Vision `gpu0` active).

---

## Next Milestone: `breadwen4 v5` — Rich 3D Modeling + Visual-3D RSI + Creative Craft + Shared-Expert Capacity **[PLANNED — Ready on Approval]**

Full step-by-step execution blueprint with verified paths, schemas, and pass/fail gates: **[runbooks/v5_rich3d_creative_shared_expert_plan.md](runbooks/v5_rich3d_creative_shared_expert_plan.md)**.

1. **Phase 5A — `160`-Target QSA + Shared-Expert LoRA (`16.71M` params, `2.4×` capacity):**
   - Extend `attach_qsa_lora()` & `merge_to_basalt.py` to Qwen4's **40 BF16 Shared Experts** (`blk.{0..39}.ffn_{gate,up,down}_shexp.weight` — **9/9 bit-exact parity already verified** inside `dense_i8`, `0%` Basalt runtime overhead!).
2. **Phase 5B — New Local Deterministic Verifiers (Binaries Already Installed!):**
   - **GLSL Shaders:** `/usr/bin/glslangValidator` Vulkan/OpenGL shader compiler.
   - **Rust Systems:** `/usr/bin/rustc --test` / `cargo test`.
   - **Visual-3D Recursive Self-Improvement:** Headless `/usr/bin/chromium` WebGL screenshot of Three.js scenes → **`breadwen4`'s OWN Vision (`vision=gpu0`)** critiques geometry/lighting/framing → Turn-2 visual self-repair loop!
3. **Phase 5C — Curated 6-Domain `v5` Corpus (Anti-Slop Filtered, 0% Val Leakage):**
   - Rich 3D modeling (`3dcodeverse/3dcodeverse-2m` Blender `bpy`/GLSL/Three.js/CAD + `ccore/ThreeJS-3D-Scenes-v2` + `liumindmind/Fable-Kawaii-3D-ThreeJS` + Visual-3D verified scenes).
   - High-craft creative writing & rich voice (`stindardlogic/creative-writing-sft-50k` Apache 2.0 + `HuggingFaceTB/smoltalk` / `allenai/tulu-3-sft-mixture`, strictly scrubbed of AI-slop clichés).
   - Core Coding (Python + Rust), Olympiad Math, Concise Self-Repair, and optional Czech technical coding.
4. **Phase 5D–5E — `S=3072` Shared-Expert KL-SFT + 12-Cycle Basalt-Accelerated GRPO (`1,152` Rollouts in ~2h!):**
   - Adds **length-efficiency reward shaping** (fixes `3d_spatial_rotation` token-cap timeouts) + triples GRPO budget across Python, Rust, Math, 3D, Three.js, and GLSL Shaders.
5. **Phase 5F — 5-Suite Held-Out Promotion Gate + Vision Sanity Check:**
   - Must preserve/beat `v4.1` on General (`>= 80%`), lift 3D overall to `>= 72%`, lift Hard-42 to `>= 64%`, beat Base on Suite 5 (GLSL + Rust + Visual-3D + Anti-Slop Creative), and keep Vision `gpu0` 100% sharp before any manual HF release!

---

## Longer-Term Future (`v6+`)
- **Basalt-Native Guarded-A Inference:** Expose `Blocks 4–6` mid-layer pooling in Basalt to run Guarded-A early-prefix pruning (`−37%` tokens) at `260 tok/s`.
- **SQL (DuckDB), TypeScript (`tsc`/`vitest`), & Multi-File SWE-bench Verifiers.**
- **Port to `Inkling-2-Mini`** ([runbooks/inkling_2_mini_latent_jepa_verifiable_rsi_runbook.md](runbooks/inkling_2_mini_latent_jepa_verifiable_rsi_runbook.md)).
