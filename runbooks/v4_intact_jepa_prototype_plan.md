# v4 Prototype Engineering Runbook: Mid-Layer + `INTACT-JEPA` Reasoning-Step & Self-Repair Prototype

> **Audience:** Autonomous coding agents (including smaller/lighter models) executing the **v4 JEPA Generalization Prototype** on a single RTX 5090 (32 GiB VRAM, 62 GiB host RAM). Every tensor shape, formula, file path, invariant, CLI command, and pass/fail gate is specified verbatim so nothing is left to guesswork.

---

## 0. Empirical Motivation (Why v4 Looks Exactly Like This)

This design is NOT speculative — every component is forced by two concrete empirical sources:

1. **Our Experiment 1 Cross-Domain Probe ([docs/JEPA_GENERALIZATION_RESEARCH.md](../docs/JEPA_GENERALIZATION_RESEARCH.md), `798` balanced Code+Math traces, strict zero-task-leakage splits):**
   - **Mid-network dominance (`Blocks 4–6` = Qwen4 Layers `19, 23, 27`):**
     - `Block 5 (Layer 23)` outperformed `Block 9 (Layer 39)` everywhere: Math AUROC **`0.797` vs `0.670` (`+0.127`)**, zero-shot `Math→Code` **`0.696` vs `0.597` (`+0.099`)**, and cross-domain `(pass − fail)` mean-shift cosine **`+0.448`** (a **>20σ** shared semantic direction in 2,048-D space!).
     - By Layer 39, Qwen4 rotates into surface token-prediction space, washing out abstract reasoning geometry.
   - **Asymmetric zero-shot transfer:** Math-trained Tangent JEPA transferred zero-shot to Python Code at **`0.7323` AUROC** (`0.7473` at 75% `<think>`), whereas Code-only probes latched onto Python syntax shortcuts (`cos(w_code, w_math) ≈ 0`).
   - **Early `<think>` prefix divergence:** At `25%–50%` of `<think>`, Tangent JEPA already separates passing vs. failing trajectories (`0.692` All at 25%, `0.715` at 50%; Code verifier hits `0.806` at 50% vs `0.816` at 100%).
2. **`zju3dv/INTACT-JEPA` ([arXiv:2607.26056](https://arxiv.org/abs/2607.26056), Junhan Sun, Hao Zhao, Guofeng Zhang):**
   - Exact **Epps-Pulley characteristic-function `SIGReg`** (17 knots × 1,024 projections) replaces 4-moment approximations.
   - **Isomorphic 4-slot dual-intent grammar** `[z_t, m_t, z_t * m_t, A(a_{t-1})]` shared across both `m_local = z_{t+1} - z_t` and `m_goal = sg(z_solved) - z_t` — with **NO pointwise `‖m_goal − m_local‖₂` penalty** (*Conditional Action Quotient*: states across Python & Math are grouped together if they induce the same next reasoning/repair move, even when their raw embeddings differ).
   - **Guarded-A local verification:** Use the learned prefix/intent scorer to prune doomed trajectories early instead of wasting compute on full blind rollouts.

---

## 1. Non-Negotiable Invariants (READ BEFORE TOUCHING ANY FILE)

1. **NEVER modify base weights in place:** `models/Qwen4-35B-A3B-GPTQ-Int4` and `/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt` are strictly read-only.
2. **NEVER overwrite v2 or v3 checkpoints:** Put ALL v4 artifacts in `checkpoints/v4_*`, `data/v4_*`, `results/v4_*`, `logs/v4_*`.
3. **NEVER inject unanchored JEPA/verifier gradients into Qwen4's residual stream:** Always enforce `detach_state=True` (`sg(z)`) on every JEPA, verifier, and intent head. Only KL-anchored SFT (`kl_coef >= 0.05`) and GRPO (`kl_coef >= 0.08`) touch LoRA parameters.
4. **NEVER train on ANY validation suite:** Strictly exclude ALL `task_id`s and normalized prompts from:
   - `data/tasks_val.jsonl` (104 coding/math tasks)
   - `data/tasks_val_tier1.jsonl` (157 coding/math tasks)
   - `data/tasks_val_general.jsonl` (170 non-coding general intelligence tasks: GPQA-Diamond, MMLU-Pro, BBH)
   - `data/tasks_val_3d.jsonl` (60 strictly held-out 3D spatial, solid geometry, 3D graphics/robotics, and Three.js tasks)
5. **ALWAYS decode Qwen4 with `decode_qwen4_completion()`** from `jepa_rsi/qwen4_loader.py` (never `skip_special_tokens=True`, which deletes `<think>`/`</think>`).
6. **ALWAYS chunk FP32 `log_softmax` (`chunk_sz=256`)** whenever training at `max_seq_len >= 1536` so VRAM stays `<= 27 GiB` on the 32 GiB RTX 5090.
7. **ALWAYS use `/home/chleba/Documents/inkling-ngram/.venv-torch/bin/python`** (has `torch 2.11+cu128`, `fla 0.6.1`, `causal_conv1d 1.7.0` for `sm_120`, `sympy 1.14.0`, `datasets 4.8.5`).

---

## 2. Architecture Blueprint (`jepa_rsi/intact_reasoning_jepa.py`)

Create ONE clean, self-contained new module `jepa_rsi/intact_reasoning_jepa.py` (do NOT break `jepa_rsi/qwen4_block_jepa.py`, so v2/v3 checkpoints remain 100% loadable!).

### Component 1 — `EppsPulleySIGReg(nn.Module)` (Ported Directly from `zju3dv/INTACT-JEPA/module.py`)
Replaces 4-moment `sigreg_loss` with the exact characteristic-function isotropic Gaussian test:
- Buffers: `t = torch.linspace(0, 3, 17)` (FP32), trapezoidal weights `w` (`w[0]=w[-1]=dt`, interior `2*dt`), `phi = exp(-t^2 / 2)`, `weights = w * phi`.
- Input `proj`: `[N, D]` (cast to FP32, `LayerNorm`ed).
- Sample `num_proj=1024` unit-norm directions `[D, 1024]`, compute `x_t = (proj @ dirs).unsqueeze(-1) * t` → `[N, 1024, 17]`.
- `err = (x_t.cos().mean(0) - phi)^2 + (x_t.sin().mean(0) - 0)^2` → `[1024, 17]`.
- Return `((err @ weights) * N).mean()`.
- **Unit Test Gate:** Must return `< 0.5` on `torch.randn(512, 256)` and `> 20.0` on a rank-1 collapsed tensor `torch.randn(512, 1).expand(512, 256)`.

### Component 2 — `MidLayerInvariantVerifier(nn.Module)` (Fixes Discovery #2 & #3)
Instead of pooling only Block 9 (`L39`), pools **Blocks 4, 5, 6 (`L19, L23, L27`)** — where our probe measured peak Math AUROC (`0.797`) and `+0.448` cross-domain shift cosine!
- Input: `z_mid` = list/tensor of `[B, S, H]` for blocks `(4, 5, 6)`, plus `think_mask [B, S]`.
- Per-block masked mean pool (strictly `.detach()`) → `z4, z5, z6` (`[B, H]` each) → learnable softmax layer weights `alpha = softmax(layer_logits)` (`[3]`) + concatenated projection `[z4, z5, z6]` → `LayerNorm(3*H) -> Linear(3*H, 512) -> SiLU -> Dropout(0.1) -> Linear(512, 1)`.
- **Cross-Domain Invariance Regularizer (`domain_invariance_loss`):**
  During joint multi-domain training, compute the hidden bottleneck `h_code` (`[B_c, 512]`) and `h_math` (`[B_m, 512]`) for passing/failing examples in each batch, and add:
  ```python
  shift_c = h_code[y_c == 1].mean(0) - h_code[y_c == 0].mean(0)
  shift_m = h_math[y_m == 1].mean(0) - h_math[y_m == 0].mean(0)
  loss_inv = 1.0 - F.cosine_similarity(shift_c.unsqueeze(0), shift_m.unsqueeze(0))
  ```
  Plus `0.02 * EppsPulleySIGReg(h_all)` to prevent collapse!
- **Target size:** `~3.1M` params (`~6.2 MB` in BF16).

### Component 3 — `IntactReasoningOperator(nn.Module)` (INTACT 4-Slot Temporal Step & Self-Repair JEPA)
Models **reasoning trajectories over discrete steps/turns `t = 0..T`** (NOT layer depth!):
- **State representation `z_t` (`[B, d_z]`, `d_z = 512`):** Learned bottleneck projector `E_proj` mapping detached mid-layer pooled state `[z4, z5, z6]` (`3*2048 = 6144`) → `d_z = 512` (regularized by `0.02 * EppsPulleySIGReg`).
- **Discrete Reasoning/Repair Action Vocabulary (`NUM_ACTIONS = 8`, learned embedding `A(a_t) in R^{128}`):**
  Deterministic rule-labeled from `<think>` segments & sandbox errors (NO LLM judge required!):
  - `0: START_BOUNDARY` (initial history padding at `t=0`, matching INTACT's boundary-aware contract)
  - `1: DECOMPOSE_PLAN` (problem restatement / subproblem breakdown)
  - `2: ALGEBRA_OR_ALGO_DERIVE` (equation derivation / algorithm design)
  - `3: EDGE_CASE_CHECK` (boundary / complexity / counterexample check)
  - `4: WRITE_SOLUTION` (emitting code block or `\boxed{...}`)
  - `5: REPAIR_SYNTAX_OR_RUNTIME` (fixing `SyntaxError` / `IndexError` / `TypeError` / `timeout`)
  - `6: REPAIR_LOGIC_OR_WRONG_ANSWER` (fixing `AssertionError` / `wrong_answer` / math mismatch)
  - `7: VERIFY_AND_CONCLUDE` (final self-verification before `</think>`)
- **Two Matched Sub-Modules (INTACT Contract):**
  1. **Forward Latent Predictor `F_psi(z_t, A(a_t)) -> z_hat_{t+1}`:** Residual 2-layer MLP (`512 + 128 -> 1024 -> 512`) predicting next reasoning-step latent `z_{t+1}` (`L_forward = MSE(z_hat_{t+1}, sg(z_{t+1}))`).
  2. **Isomorphic 4-Slot Intent Operator `G_eta(z_t, m_t, A(a_{t-1})) -> logits(a_t) in R^8`:**
     - Exact INTACT 4-slot input grammar:
       ```python
       x = torch.cat([z_t, m_t, z_t * m_t, prev_act_emb], dim=-1)  # dim = 3*512 + 128 = 1664
       ```
     - 3-layer LayerNorm + GELU MLP (`1664 -> 1024 -> 1024 -> 8`).
     - Called **twice with identical shared weights** on every step `t`:
       - **Local physical intent:** `m_local = z_{t+1} - z_t` (both `z_t` and `z_{t+1}` attached to `E_proj`, detached from Qwen4!) → `L_local = CE(G_eta(z_t, m_local, a_{t-1}), a_t)`
       - **Goal intent:** `m_goal = z_solved.detach() - z_t` (`z_t` attached to `E_proj`, `z_solved` detached!) → `L_goal = CE(G_eta(z_t, m_goal, a_{t-1}), a_t)`
     - **NO pointwise `‖m_goal − m_local‖₂` penalty!**
     - Combined objective (exact INTACT weight ratios):
       ```python
       L_intact = 1.0 * L_forward + 0.02 * L_sigreg + 0.10 * L_local + 0.05 * L_goal
       ```
- **Target size:** `~10M` params (`~20 MB` in BF16). Total v4-Compact bundle (10 QSA LoRA + MidLayerVerifier + IntactReasoningOperator) = **`~40 MB`**!

---

## 3. Step-by-Step Execution Phases & Mandatory Verification Gates

### Phase 4A — Fast Proof-of-Concept on Cached Latents (ZERO GPU Reload, `< 2 min`!)
**Before writing any multi-turn data collector**, validate Discovery #2 (`Blocks 4–6` pooling + `domain_invariance_loss` + `EppsPulleySIGReg`) directly on the **already-cached** `results/jepa_probe_features_cache.pt` (`798` traces)!

1. Create `jepa_rsi/intact_reasoning_jepa.py` containing `EppsPulleySIGReg`, `MidLayerInvariantVerifier`, and `IntactReasoningOperator`.
2. Create `jepa_rsi/test_v4_midlayer_probe.py` that loads `results/jepa_probe_features_cache.pt` (CPU/GPU, 5 seconds!) and compares on the exact same strict task-grouped splits:
   - Baseline v3 Block-9 `LatentTrajectoryVerifier`
   - New v4 `MidLayerInvariantVerifier(blocks=(4,5,6))` + `domain_invariance_loss` + `EppsPulleySIGReg`
3. **Gate 4A (MUST PASS before Phase 4B):**
   - `EppsPulleySIGReg` unit test passes (`randn < 0.5`, rank-1 collapsed `> 20.0`).
   - `MidLayerInvariantVerifier` beats Block-9 verifier on **Math AUROC (`>= 0.80` vs `0.764`)** AND lifts **zero-shot `Code→Math` and `Math→Code` AUROC** over Experiment 1 baselines (`0.576` / `0.574`)!
   - Log exact numbers into `docs/JEPA_GENERALIZATION_RESEARCH.md` under **Experiment 2**.

---

### Phase 4B — 3D Intelligence Benchmark Suite + Basalt Multi-Turn Self-Repair Collection (`jepa_rsi/prepare_3d_data.py`, `jepa_rsi/collect_repair_trajectories.py`)
Build BOTH the **3rd domain (3D Spatial Reasoning, Solid Geometry, 3D Graphics/Robotics, and Executable Three.js Scene Graphs)** and the **multi-turn self-repair corpus** using our standalone `breadwen4-35b-a3b-NVFP4.basalt` server at `260 tok/s` (original base pack stays 100% read-only!):

1. **Deterministic 3D Verifier (`jepa_rsi/verifier.py:verify_threejs_scene`):**
   - Executes model-generated `buildScene(THREE)` JavaScript inside `node` against a deterministic headless mock `THREE` scene-graph runtime (`Scene`, `Group`, `Mesh`, `PerspectiveCamera`, `Vector3`, `BoxGeometry`, `SphereGeometry`, `CylinderGeometry`, `ConeGeometry`, `TorusGeometry`, `PlaneGeometry`, `DirectionalLight`, `AmbientLight`, `PointLight`, `MeshStandardMaterial`, etc.) and runs per-task geometric assertions (syntax, object hierarchy, bounding positions, counts, materials, lighting, camera framing) with `0` LLM-judge ambiguity!
2. **4-Pillar 3D Train & Held-Out Val Suites (`jepa_rsi/prepare_3d_data.py`):**
   - Produces strictly disjoint `data/tasks_train_3d.jsonl` (`~240` tasks) and `data/tasks_val_3d.jsonl` (`60` strictly held-out tasks, 15 per pillar, zero parameter/prompt overlap):
     1. **`3d_spatial_rotation`** (`math_boxed`): Chained 3D `SO(3)` 90° yaw/pitch/roll orientation & movement tracking, 3D polycube surface area & shadow projections, 3D Manhattan/Euclidean obstacle pathing.
     2. **`3d_solid_geometry`** (`math_boxed`, `sympy`-verified): Tetrahedron volume via scalar triple product, 3D skew-line distance, point-to-plane distance & reflection, sphere-plane circle radius, ray-plane intersections, dihedral/vector angles.
     3. **`3d_graphics_robotics_code`** (`python_assert`): Quaternion multiplication & rotation, Rodrigues axis-angle rotation, pinhole camera projection `K[R|t]X`, Möller–Trumbore ray-triangle hit, ray-sphere & ray-AABB slabs, 3D AABB IoU, watertight triangle mesh signed volume & face normals, 3D multi-joint forward kinematics, 3D cubic Bézier evaluation, 3D voxel BFS shortest path.
     4. **`3d_threejs_verified`** (`threejs_node`): Compact self-contained `buildScene(THREE)` scene-graph construction tasks (architectural assemblies, voxel structures, solar/planetary orbits, mechanical rigs, camera/lighting composition) executed and geometrically asserted in `node`.
   - **Rule:** `data/tasks_val_3d.jsonl` is added to the global forbidden-ID exclusion list in all collectors and trainers — **0% training leakage**.
3. **Basalt Collection (`breadwen4-35b-a3b-NVFP4.basalt`, `260 tok/s`):**
   - Start Basalt:
     ```bash
     Q4_ENGINE_BIN=/home/chleba/Documents/basalt/engine/bin/basalt \
     Q4_PACK_FILE=/home/chleba/Documents/basalt/model/Inkling-2-Mini/breadwen4-35b-a3b-NVFP4.basalt \
     Q4_HOST=127.0.0.1 Q4_PORT=8080 Q4_VISION=off Q4_PARALLEL=1 \
     /home/chleba/Documents/tmuxscripts/basalt-qwen4-35b.sh start
     ```
   - **4B-1 (Verified 3D Distillation):** Run `jepa_rsi/collect_tier1_distill.py` on `data/tasks_train_3d.jsonl` → `data/v4_3d_distill_verified.jsonl` + `data/v4_3d_traces_all.jsonl` (gives verified passing 3D traces + pass/fail contrast pairs for 3D!).
   - **4B-2 (Verified Self-Repair Pairs across Code + Math + 3D):** Run `jepa_rsi/collect_repair_trajectories.py` over failed traces from `data/tier1_traces_combined.jsonl` + `data/v4_3d_traces_all.jsonl` → `data/v4_repair_pairs.jsonl` (`>= 150` verified `fail -> error -> pass` trajectories) + `data/v4_repair_all.jsonl` (repairable vs. unrepairable labels for Gate 4C) + `data/v4_step_trajectories.jsonl` (`>= 1,000` segmented reasoning trajectories).
   - Stop Basalt cleanly to free all 32 GiB VRAM.
4. **Gate 4B (MUST PASS before Phase 4C):**
   - `data/tasks_val_3d.jsonl` (`60` tasks) passes 100% synthetic unit-test validation with 0 overlap against `data/tasks_train_3d.jsonl`.
   - `>= 150` verified `(fail → error → pass)` repair trajectories across Code, Math, and 3D.
   - `>= 150` verified 3D distillation traces in `data/v4_3d_distill_verified.jsonl`.
   - `>= 1,000` segmented multi-step trajectories in `data/v4_step_trajectories.jsonl`.
   - **100%** of passing traces re-verify deterministically with `verify_task()`, and **0%** overlap with any of the 4 val files (`tasks_val.jsonl`, `tasks_val_tier1.jsonl`, `tasks_val_general.jsonl`, `tasks_val_3d.jsonl`).

---

### Phase 4C — Train & Probe `IntactReasoningOperator` (`jepa_rsi/train_v4_intact_jepa.py`)
1. Extract and cache mid-layer (`Blocks 4–6`) step latents `z_0, z_1, ..., z_T` for every trajectory in `data/v4_step_trajectories.jsonl` and `data/v4_repair_pairs.jsonl` (one frozen pass over Qwen4 + `v3` LoRA, cached to `results/v4_step_latents_cache.pt`).
2. Train `IntactReasoningOperator` + `MidLayerInvariantVerifier` on the cached step & repair latents using the exact INTACT objective:
   `L = 1.0 * L_forward + 0.02 * L_sigreg + 0.10 * L_local + 0.05 * L_goal + 0.5 * L_ver_bce + 0.1 * L_domain_inv`.
3. **Gate 4C (Falsifiable Scientific Test — MUST PASS before LoRA/Inference integration):**
   Measure on strictly held-out tasks (grouped by `task_id`, **Code→Math** and **Math→Code** zero-shot):
   - **Forward step prediction:** `cos(F_psi(z_t, a_t), z_{t+1}) > 0.65` on unseen tasks (both in-domain and cross-domain).
   - **Goal-intent action accuracy (`G_eta` using ONLY `m_goal = sg(z_solved) - z_t`):** Beats majority-class baseline by `>= +20%` macro-F1 on unseen tasks, AND shows **positive zero-shot transfer** across `Code ↔ Math`.
   - **Repairability prediction:** Predicts whether a failed attempt is repairable in 1 turn with `AUROC >= 0.72`.
   - **Zero collapse:** `EppsPulleySIGReg < 1.0` and `effective_rank(z) > 64`.
   - Log all numbers into `docs/JEPA_GENERALIZATION_RESEARCH.md` under **Experiment 3**.

---

### Phase 4D — Guarded-A Early-Prefix Pruning & Multi-Turn Self-Repair Inference (`jepa_rsi/guarded_a_inference.py`)
Implement INTACT's **"Guarded A"** deployment strategy for LLM reasoning:
1. Generate `M = 4` `<think>` prefixes up to **35%–50% of token budget** (e.g., `256` tokens on `low`, `512` tokens on `high`).
2. Score all `M` prefixes in ONE batched forward pass using `MidLayerInvariantVerifier(blocks=(4,5,6))` + `IntactReasoningOperator` goal-progress consistency (**zero code execution**!).
3. **Prune the bottom `M - 1` prefixes immediately** (saving `~50–65%` of generation tokens vs. full Best-of-4!) and finish generating ONLY the winning trajectory!
4. Optional **Turn-2 Guided Repair mode** (when a sandbox/compiler exists, e.g., Rust/Python/SQL): if Turn 1 fails, feed `(problem, attempt_1, error)` to generate a single targeted repair guided by the trained repair policy!
5. **Gate 4D:**
   - On `data/tasks_val.jsonl` (104 unseen tasks): Guarded-A early pruning achieves **`>= 72%` accuracy** (matching/beating full-rollout `bo4_ver`) while cutting total generated tokens by **`>= 35%`**!

---

### Phase 4E — Multi-Turn Repair + 3D Intelligence + Dual-Effort SFT/GRPO (`checkpoints/v4_stage1/`) & 4-Suite Anti-Benchmaxing Eval
1. Combine `data/verified_sft_tier1.jsonl` + `data/v4_3d_distill_verified.jsonl` + `data/v4_repair_pairs.jsonl` (formatted as verified 2-turn self-correction conversations) into `data/verified_sft_v4.jsonl`, keeping `kl_coef = 0.05` in SFT (`checkpoints/v4_sft/`) and `kl_coef = 0.08` in 4-cycle dual-effort GRPO (`checkpoints/v4_stage1/cycle_001..004/`, sampling from `tasks_train_tier1.jsonl` + `tasks_train_3d.jsonl`).
2. Attach the trained `MidLayerInvariantVerifier` + `IntactReasoningOperator` (`checkpoints/v4_intact_jepa/intact_reasoning_jepa.pt`) into `checkpoints/v4_stage1/cycle_004/`.
3. **Final Promotion Gate (ALL 4 SUITES MUST BE REPORTED — ZERO CHERRY-PICKING):**
   - **Suite 1 (Coding `low` effort, `data/tasks_val.jsonl`):** Preserves/beats v2 & v3 on HumanEval+, MBPP+, and LCB v6.
   - **Suite 2 (High-Effort Hard Reasoning, `data/tasks_val_hard_42.jsonl`):** Beats Base Qwen4 (`59.52%`) and matches/beats v3 (`61.90%`).
   - **Suite 3 (Anti-Benchmaxing Non-Coding General Intelligence, `data/tasks_val_general_60.jsonl`):** Zero regression vs. Base Qwen4 (`75.00%`), preserving `v3` GPQA-Diamond (`60%`) & MMLU-Pro (`80%`) gains.
   - **Suite 4 (Strictly Held-Out 3D Intelligence Benchmark, `data/tasks_val_3d.jsonl`, 60 tasks across all 4 3D pillars):** Clear positive gain over BOTH Base Qwen4 and `breadwen4 v3` across spatial rotation, 3D solid geometry, 3D graphics/robotics code, and verified Three.js scene graphs!

---

## 4. Quick Failure-Mode Guardrails (For Lesser Models)

- **If `MidLayerInvariantVerifier` overfits in Phase 4A:** Increase `weight_decay` to `5e-2`, `Dropout` to `0.2`, and `l_domain_inv` weight from `0.1` to `0.3`. Never drop `EppsPulleySIGReg`.
- **If `IntactReasoningOperator` collapses to predicting one dominant action class:** Use inverse-frequency class weights in `F.cross_entropy` for `L_local` and `L_goal`.
- **If `OOM` occurs during step-latent caching:** Keep `model.eval()` + `torch.no_grad()`, extract only `blocks=(4, 5, 6)`, cast immediately to `.to(torch.float16).cpu()`, and `controller.clear()` after every single trace.
- **If GPQA-Diamond or MMLU-Pro drops `> 1.5%` vs. Base:** Immediately increase `kl_coef` (`0.05 -> 0.10` in SFT, `0.08 -> 0.12` in GRPO) and cut `lr_lora` in half — do NOT promote a checkpoint that regresses general intelligence!
