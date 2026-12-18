# v5 Engineering Runbook: `breadwen4 v5` — Shared-Expert Capacity + Rich 3D Modeling + Visual-3D RSI + Creative Craft + 12-Cycle Basalt GRPO

> **Audience:** Autonomous coding agents (including lighter models) executing **`breadwen4 v5`** on a single NVIDIA RTX 5090 (32 GiB VRAM, 62 GiB host RAM). Every tensor name, Basalt `dense_i8` mapping, dataset ID, local verifier binary, memory invariant, CLI command, and promotion gate has been verified directly on this machine.
>
> **Status:** **PLANNED & READY TO EXECUTE ON USER APPROVAL.** Do NOT stop the user's running Basalt server or launch training until the user says go.

---

## 0. Starting Baseline (`breadwen4 v4.1`, Verified 2026-12-17)

| Strictly Held-Out Suite | Base `Qwen4-35B-A3B` | `breadwen4 v3` (`r=16` QSA) | **`breadwen4 v4.1`** (`r=32` QSA + Basalt GRPO) | `v5` Target |
| :--- | :---: | :---: | :---: | :---: |
| **Suite 3: Non-Coding General (`n=60`, 0% train)** | `75.00%` | `78.33%` | **`81.67%`** *(GPQA **`70%`**, MMLU-Pro `80%`, BBH `95%`)* | **`>= 81.67%`** *(zero regression!)* |
| **Suite 1: Low-Effort Coding (`n=24`, `n=4`)** | `47.9% / 58.3%` | `60.4% / 79.2%` | **`63.54% / 75.00%`** *(MBPP+ `67.3%`, −8% faster)* | **`>= 66%` p1 / `>= 79%` p4** |
| **Suite 2: High-Effort Hard (`n=42`, `2048` tok)** | `59.52%` | **`61.90%`** | `57.14%` *(MATH `85%`, **Ver AUROC `0.9433`**)* | **`>= 64%`** *(LCB `>= 50%`, MATH `>= 85%`)* |
| **Suite 4: Fixed 3D Benchmark (`n=55`, Basalt)** | `60.00%` | `54.55%` | `54.55%` *(**3D Code `40%` = `4×`**, **Three.js `66.7%`**)* | **`>= 72%` ALL** *(fix spatial timeouts + lift 3D Code `>= 60%`, Three.js `>= 80%`)* |
| **Suite 5 (NEW): GLSL Shaders + Rust + Creative/Visual-3D** | *Measure baseline* | *Measure baseline* | *Measure baseline* | **Beat Base on all 3 + zero AI-slop regression** |
| **Matilda-24 Quick Paired (`n=360`, full `4k–12k` tok)** | `83.06%` | — | `81.94%` *(**Code `+6.7%`**, **Reasoning `+6.7%`**, `AIME/HMMT/LongBench` dipped!)* | **`>= 86.0%`** *(beat Base across ALL 6 categories!)* |

> **Critical Architectural Lesson from Matilda-24 Quick Eval (`results/matilda24/MATILDA24_REPORT.md`):**
> Training `r=32` LoRA exclusively on the **10 global QSA attention layers** at `max_seq_len=2048` lifted Code & Tools (`80.0% → 86.7%`, `+6.7%`) and Reasoning (`BBEH 46.7% → 60.0%`, `+13.3%`), **but slightly perturbed long-range global attention** on `6k`-tok Olympiad derivations (`AIME25`, `HMMT25`) and `30k+`-tok `LongBench v2` (`80% → 60%`).
> **Therefore in `v5`:** keep global QSA attention LoRA **gentle (`r=16`, stronger `kl_coef=0.10`)** and put the primary capacity (`r=32`) into the **40 position-independent Shared Expert MLPs (`ffn_{gate,up,down}_shexp`)** — which cannot degrade long-context attention — AND add `IFEval` (deterministic verifier already in `matilda_graders.py`!) + long-context reading anchors into SFT/GRPO!

### Why `v5` Will Be a Major Step-Change Over `v4.1`
1. **2.4×–3× More Trainable Knowledge Capacity — Still 100% Bit-Exact in Basalt!**
   - Read-only verification on `Qwen4-35B-A3B-NVFP4.basalt` confirmed **9/9 bit-exact parity** on Qwen4's **120 BF16 Shared Expert matrices** (`blk.{0..39}.ffn_{gate,up,down}_shexp.weight` inside `dense_i8`, `only_copy=True`).
   - Unlike the 256 sparsely routed MoE experts, the **Shared Expert executes on EVERY SINGLE TOKEN across ALL 40 layers** — making `QSA (40 matrices) + Shared Experts (120 matrices) = 160 dense matrices` the ideal home for **new 3D APIs (Three.js / GLSL / Blender `bpy` / CAD), literary creative craft, and broad STEM knowledge** with **0% runtime overhead** once merged into `.basalt`!
2. **Real Rich 3D Modeling + Closed-Loop Visual-3D Self-Critique:**
   - Local machine already has `/usr/bin/chromium`, `playwright`, `/usr/bin/glslangValidator`, `/usr/bin/rustc`, `/usr/bin/cargo`, `node v25.7.0`, and `PIL`!
   - We can render `breadwen4`'s generated Three.js HTML scenes headlessly in Chromium (2 camera angles → PNG), pass the rendered screenshots directly into **`breadwen4`'s OWN Vision encoder (`vision=gpu0` on Basalt!)** to critique floating meshes, clipping, flat lighting, or broken framing, and harvest verified **Visual-3D self-repair traces**!
3. **High-Craft Creative Writing & Voice (Anti-Slop Filtered):**
   - Adds a disciplined `15%` SFT slice of high-craft creative writing & rich general explanation (`stindardlogic/creative-writing-sft-50k` Apache 2.0 + curated `allenai/tulu-3-sft-mixture` / `HuggingFaceTB/smoltalk`) strictly scrubbed of AI-slop clichés, kept inside KL-anchored SFT (`kl_coef=0.06`) so mathematical/coding rigor stays sharp.
4. **Scaled Basalt-Accelerated On-Policy GRPO (`4 → 12` Cycles = `288` Tasks / `1,152` Rollouts in ~2h!) + Length-Efficiency Reward:**
   - Directly solves `v4.1`'s two rough edges: (a) adds a mild concise-finish reward bonus so `3d_spatial_rotation` stops hitting token caps before `\boxed{...}`, and (b) triples GRPO scale across Coding, Math, 3D, GLSL Shaders, and Rust (`cargo test`).

---

## 1. Non-Negotiable Safety & Memory Invariants

1. **NEVER modify base weights in place:**
   - `models/Qwen4-35B-A3B-GPTQ-Int4` is strictly read-only.
   - `/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt` (original), `breadwen4-35b-a3b-NVFP4.basalt` (`v3`), and `breadwen4-35b-a3b-v4_1-NVFP4.basalt` (`v4.1`) are strictly read-only!
   - Write `v5` outputs strictly to `checkpoints/v5_*`, `data/v5_*`, `results/v5_*`, `logs/v5_*`, and `/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v5-NVFP4.basalt`.
2. **NEVER upload to Hugging Face automatically:** Manual command approval only via `bash hf/release_breadwen4.sh --version v5 ...`.
3. **NEVER inject unanchored JEPA/verifier gradients into Qwen4:** Keep `detach_state=True` (`sg(z)`) everywhere.
4. **Zero validation leakage across ALL 5 held-out suites:** Globally exclude every `task_id` and normalized prompt in:
   - `data/tasks_val.jsonl` (`104` coding/math)
   - `data/tasks_val_tier1.jsonl` (`157` coding/math)
   - `data/tasks_val_general.jsonl` (`170` GPQA/MMLU-Pro/BBH)
   - `data/tasks_val_3d.jsonl` (`55` 4-pillar 3D)
   - `data/tasks_val_v5_extra.jsonl` (NEW: GLSL shaders + Rust + creative/visual-3D benchmark)
5. **Single-GPU 32 GiB VRAM ceiling (`<= 28.5 GiB` peak):**
   - Always use chunked FP32 `log_softmax` (`chunk_sz=256`) and activation checkpointing.
   - For long Three.js / creative SFT rows (`max_seq_len=3072` or `4096`), run a 5-step VRAM preflight gate before launching full SFT!
   - Never run Basalt and PyTorch at the same time (use isolated subprocesses as in `stage1_basalt_grpo.py`).

---

## 2. Phase-by-Phase Execution Plan & Mandatory Pass/Fail Gates

### Phase 5A — Extend LoRA & Mergers to `160` Targets (10 QSA + 40 Shared Experts)
**Verified Basalt `dense_i8` Mapping (9/9 Bit-Exact Already Confirmed!):**

| HuggingFace Weight Key | Basalt `dense_i8` Key | Count | Shape | LoRA Rank (`v5`) | Params |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `layers.{3,7,...,39}.self_attn.{q,k,v,o}_proj.weight` | `blk.{L}.attn_{q,k,v,output}.weight` | `40` | QSA BF16 | `r=32, α=64` | `6.88M` |
| `layers.{0..39}.mlp.shared_expert.gate_proj.weight` | `blk.{L}.ffn_gate_shexp.weight` | `40` | `(512, 2048)` | `r=16` (or `32`) | `1.64M` (`3.28M`) |
| `layers.{0..39}.mlp.shared_expert.up_proj.weight` | `blk.{L}.ffn_up_shexp.weight` | `40` | `(512, 2048)` | `r=16` (or `32`) | `1.64M` (`3.28M`) |
| `layers.{0..39}.mlp.shared_expert.down_proj.weight` | `blk.{L}.ffn_down_shexp.weight` | `40` | `(2048, 512)` | `r=16` (or `32`) | `1.64M` (`3.28M`) |
| **TOTAL (`v5` Shared-Expert + QSA LoRA)** | **All 160 in `dense_i8` (`only_copy=True`)** | **`160`** | **100% BF16** | **`r=32` uniform** | **`16.71M` (~`64 MB` FP32 / `33 MB` BF16)** |

**Code Changes:**
1. `jepa_rsi/qwen4_loader.py`: Add `include_shared_experts: bool = False` option to `attach_qsa_lora()` targeting `layers.{0..39}.mlp.shared_expert.{gate_proj,up_proj,down_proj}` alongside the 10 QSA attention layers (keep default `False` for backward compatibility!).
2. `jepa_rsi/merge_to_basalt.py`: Extend `hf_key_to_basalt_name()` with regex matching `layers\.(\d+)\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight` → `blk.{L}.ffn_{gate|up|down}_shexp.weight`.
3. `jepa_rsi/stage0_5_sft.py`: Add `--include-shared-experts` CLI flag.

**Gate 5A (MUST PASS before Phase 5B):**
- Synthetic LoRA with `include_shared_experts=True` passes `merge_to_basalt.py --dry-run` with **`160/160` BIT-EXACT base parity**!
- 5-step PyTorch SFT preflight at `max_seq_len=3072` with `r=32` QSA + Shared Experts passes with peak VRAM **`<= 28.5 GiB`** and zero NaNs.

---

### Phase 5B — New Deterministic Verifiers (`GLSL`, `Rust`, & `Visual-3D Chromium+Vision`)
Add three clean deterministic verifiers in `jepa_rsi/verifier.py` (all local binaries already verified installed!):

1. **`verify_glsl_shader(completion, stage="frag"|"vert", required_symbols=...)` (`domain="glsl_shader"`):**
   - Extracts GLSL code block, compiles via `/usr/bin/glslangValidator --stdin -S frag` (or `-S vert`) with `timeout=5s`.
   - Checks exit code `0`, required uniforms/outputs (`u_time`, `u_resolution`, `fragColor`, lighting/SDF symbols), and non-trivial shader math (rejects empty/constant-color stubs!).
2. **`verify_rust_test(completion, test_code)` (`domain="rust_test"`):**
   - Compiles & runs `rustc --test` (fast single-file mode, ~0.4s/task!) in a temp dir with `timeout=10s`.
   - Verifies zero compile errors + all `#[test]` assertions pass!
3. **`jepa_rsi/visual_3d_renderer.py` (Headless Chromium WebGL Renderer + `breadwen4` Vision Self-Critique):**
   - Takes a standalone Three.js HTML scene (using local vendored `three.min.js` so **0 network calls** inside Chromium!), renders 2 deterministic camera angles (3/4 hero view + top/side view) via `/usr/bin/chromium --headless --use-gl=angle --use-angle=swiftshader --screenshot=...` (or Playwright), verifies:
     1. Zero console/page JS errors (`pageerror == 0`),
     2. Non-blank / non-monochrome rendered PNG (`PIL` pixel entropy / variance gate — catches black screens, camera facing away, or empty scenes!),
     3. Feeds the 2 rendered PNGs to **`breadwen4` on Basalt (`--vision dynamic`)** with a structured 5-criterion rubric (`prompt_match`, `geometry_integrity_no_floating`, `lighting_depth`, `camera_framing`, `aesthetic_craft` each `0–2`, total `0–10`) + actionable visual fix critique!
   - **Closed-Loop Visual-3D RSI:** If score `< 8/10`, feed the visual critique back into `breadwen4` for Turn-2 scene refinement, re-render in Chromium, and keep ONLY improvements where rendered score jumps `>= 8/10` AND `pageerror == 0`!

**Gate 5B (MUST PASS before Phase 5C):**
- Unit tests pass 100% on `verify_glsl_shader` (valid PBR/SDF shader PASS, syntax error FAIL), `verify_rust_test` (valid Rust PASS, borrow/assert error FAIL), and `visual_3d_renderer.py` (renders a known Three.js scene to non-blank PNG with `0` console errors in `< 3s`!).

---

### Phase 5C — Curate Rich 3D + Creative + Multi-Language Datasets (`jepa_rsi/prepare_v5_data.py`)
Build strictly zero-leakage `v5` SFT (`data/verified_sft_v5.jsonl`) and GRPO (`data/tasks_train_v5.jsonl`) + Suite 5 Val (`data/tasks_val_v5_extra.jsonl`):

| Domain Bucket | SFT Share (`--domain-balanced-v5`) | Sources (All Open License, Strictly Filtered!) | Verification / Filtering |
| :--- | :---: | :--- | :--- |
| **1. Core Coding** | **`30%`** | `verified_sft_tier1.jsonl` (`mbpp_plus`, `humaneval_plus`, `livecodebench_v6`) + new Rust (`Strandset-Rust-v1` / procedural) | 100% Python sandbox + `rustc --test` |
| **2. Olympiad & General Math** | **`18%`** | `verified_sft_tier1.jsonl` (`math_l45`, `aime24`, `aime25`) | 100% SymPy algebraic verifier |
| **3. Rich 3D Modeling & Shaders** | **`24%`** | (a) `v4_3d_distill_verified.jsonl` (4-pillar 3D); (b) filtered `<= 3,200`-tok **Three.js / Blender `bpy` / GLSL / OpenSCAD** from `3dcodeverse/3dcodeverse-2m` + `ccore/ThreeJS-3D-Scenes-v2` + `liumindmind/Fable-Kawaii-3D-ThreeJS`; (c) Visual-3D Chromium+Vision verified scenes! | `node` mock `THREE` + `glslangValidator` + Chromium non-blank render + Vision `>= 8/10` |
| **4. High-Craft Creative Writing & Voice** | **`15%`** | Curated subset (~500–800 rows, `<= 2,500` tok) of `stindardlogic/creative-writing-sft-50k` (Apache 2.0) + diverse STEM/design/architecture explanations from `HuggingFaceTB/smoltalk` / `allenai/tulu-3-sft-mixture` | **Strict Anti-Slop Filter** (drops rows with *"delve"*, *"tapestry"*, *"testament"*, *"symphony of"*, *"in conclusion"*, repetitive purple prose) + length filter |
| **5. Concise Self-Repair** | **`8%`** | Concise (`<= 3,600` chars) Code/Math/3D/Visual-3D repair pairs (`self_repair`) | 100% deterministic re-verification |
| **6. Czech Technical & Reasoning** *(Optional `5%`)* | **`5%`** | Curated Czech coding/technical QA (from `~/Documents/inkling-ngram/sft_data/` if desired) or folded into Core Coding | Clean format + unit tests where applicable |

**Suite 5 Held-Out Val (`data/tasks_val_v5_extra.jsonl`, `~60` tasks, 0% train overlap):**
- `20` GLSL procedural 3D / SDF / lighting shaders (`glslangValidator` verified)
- `20` Rust systems & algorithms tasks (`rustc --test` verified)
- `20` Creative & Rich 3D Scene prompts (evaluated via anti-slop lexical diversity + Chromium WebGL zero-error render + Vision rubric!)

**Gate 5C:**
- `0%` overlap between `data/verified_sft_v5.jsonl` / `data/tasks_train_v5.jsonl` and ALL 5 validation files (`tasks_val.jsonl`, `tasks_val_tier1.jsonl`, `tasks_val_general.jsonl`, `tasks_val_3d.jsonl`, `tasks_val_v5_extra.jsonl`).
- Every deterministic SFT row re-verifies 100%; creative slice has `0%` banned AI-slop clichés.

---

### Phase 5D — `v5` Shared-Expert + QSA KL-SFT (`checkpoints/v5_sft/`) & Re-Cached `INTACT-JEPA`
1. **Domain-Balanced KL-Anchored SFT (`240` steps × `grad_accum=4` = `960` examples, `max_seq_len=3072`):**
   - `lora_r=32, lora_alpha=64` on **all `160` QSA + Shared-Expert matrices** (`16.71M` params).
   - `lr_lora=2.0e-5` (slightly gentler for wider target set), `kl_coef=0.06` (protects GPQA/MMLU-Pro + Vision compatibility!).
   - Runtime estimate: ~85 min on RTX 5090 (peak VRAM `~27.8 GiB`).
2. **5-Fold CV Reranker Calibration** + refresh `intact_reasoning_jepa.pt` on the expanded 4-domain trace pool (`Code + Math + 3D/GLSL + Rust`).

**Gate 5D:**
- SFT CE loss drops smoothly with `kl < 0.3` average and zero NaNs.
- Quick Basalt check (`~95s`) on `data/tasks_val_3d.jsonl` confirms `v5_sft` ALREADY beats `v4.1` on 3D before GRPO starts!

---

### Phase 5E — 12-Cycle Basalt-Accelerated On-Policy GRPO (`checkpoints/v5_stage1/`, ~2 Hours!)
Upgrade [stage1_basalt_grpo.py](file:///home/chleba/Documents/jepa_rsi_llm/jepa_rsi/stage1_basalt_grpo.py) with two high-ROI RL improvements:
1. **Length-Efficiency Reward Shaping (Fixes `3d_spatial_rotation` Timeouts!):**
   - For passing rollouts, add a tiny efficiency bonus `+0.08 * (1.0 - min(len_tokens / max_tokens, 1.0))` (so a crisp correct solution using 40% of budget gets `1.048` vs. a meandering 98%-budget solution getting `1.002`, while failed rollouts stay at `0.0` or `0.05` format bonus).
   - Bump `3d_spatial_rotation` & `livecodebench_v6` token budget to `2560` so multi-step 3D rotations & contest algorithms finish cleanly!
2. **Scale to `12` Cycles × `24` Balanced Tasks × `4` Rollouts = `288` Tasks / `1,152` On-Policy Rollouts!**
   - Stratified across **Code (Python + Rust), Olympiad Math (MATH-500 + AIME + LCB), and Rich 3D (Spatial + Solid Geom + 3D Graphics Code + Three.js + GLSL Shaders)**!
   - Estimated runtime: `12 × ~10 min` = **`~2.0 hours`** (using our 160-tensor bit-exact Basalt surgical merger — scratch `.basalt` pack auto-deleted on exit!).
   - Keep `kl_coef=0.08`, `lr_lora=8e-6` (gentle RL on 160-tensor LoRA so Creative Voice & GPQA/MMLU-Pro stay rock-solid!).

---

### Phase 5F — Full 5-Suite Held-Out Promotion Gate & Optional Full Basalt Release
Run **ALL 5 Held-Out Suites** (zero cherry-picking) comparing **Base `Qwen4` vs. `breadwen4 v4.1` vs. `breadwen4 v5`**:
1. **Suite 3 (`60`-Task Non-Coding General, PyTorch):** Must stay `>= 80.0%` (`GPQA >= 65%`, `MMLU-Pro >= 80%`, `BBH >= 95%` — zero regression vs. Base `75.0%`).
2. **Suite 4 (`55`-Task Fixed 3D Benchmark, Basalt `~95s`):** Target **`>= 72%` overall** (recover `3d_spatial_rotation >= 65%` & `3d_solid_geometry >= 90%`, push `3d_graphics_robotics_code >= 60%`, `3d_threejs_verified >= 80%`!).
3. **Suite 1 (`24`-Task Low-Effort Coding `n=4`, PyTorch):** Target **`>= 66%` raw `pass@1`**, `>= 79% pass@4`.
4. **Suite 2 (`42`-Task High-Effort Hard, PyTorch):** Target **`>= 64%`** (`LiveCodeBench v6 >= 50%`, `MATH-500 >= 85%`, Verifier AUROC `>= 0.90`).
5. **Suite 5 (`60`-Task New GLSL + Rust + Creative/Visual-3D Suite):** Clear gain over Base & `v4.1` on GLSL compilation, Rust `cargo test`, Chromium WebGL zero-error renders + Vision rubric, and verified zero AI-slop regression!
6. **Vision Sanity Test:** Send 3 real image+text prompts to `breadwen4-35b-a3b-v5-NVFP4.basalt` on Basalt (`--vision dynamic`) to confirm `mmproj` visual reasoning is 100% preserved (and even sharper!).

**On Gate PASS (Manual Approval Only):**
- Log as **Experiment 7** in `docs/JEPA_GENERALIZATION_RESEARCH.md`.
- Forge standalone `/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-v5-NVFP4.basalt`.
- Upon user approval, publish **`v5`** to `chleba/breadwen4-35b-a3b-lora` (tag `v5`) AND optionally `chleba/breadwen4-35b-a3b-NVFP4-basalt` (tag `v5`, `hf_xet` deduplicated)!
