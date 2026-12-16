#!/usr/bin/env python3
"""v4 Gate 4A: Fast (< 60s) validation of Epps-Pulley SIGReg + MidLayerInvariantVerifier(blocks 4,5,6).

Runs directly on the cached Experiment 1 latent features (`results/jepa_probe_features_cache.pt`,
798 balanced Code + Math traces, strict zero-task-leakage splits) — zero 35B reload needed!

Compares head-to-head:
  1. v3 Block-9 `LatentTrajectoryVerifier` (layer 39)
  2. v4 `MidLayerInvariantVerifier(blocks=(4, 5, 6))` (layers 19, 23, 27) + `EppsPulleySIGReg`
     + `cross_domain_shift_invariance_loss`

Across:
  - `train_code_only` -> Code (in-domain) & Math (ZERO-SHOT!)
  - `train_math_only` -> Math (in-domain) & Code (ZERO-SHOT!)
  - `train_joint`     -> Code, Math, All + early `<think>` prefix curve (`25% / 50% / 75% / 100%`)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.intact_reasoning_jepa import (
    MID_BLOCKS,
    EppsPulleySIGReg,
    IntactReasoningOperator,
    MidLayerInvariantVerifier,
    cross_domain_shift_invariance_loss,
)
from jepa_rsi.probe_jepa_generalization import PREFIX_FRACS, split_indices_by_task
from jepa_rsi.qwen4_block_jepa import LatentTrajectoryVerifier, effective_rank
from jepa_rsi.stage0_warmstart import _compute_auroc


def check_sigreg_and_intact_unit_tests(device: torch.device) -> None:
    torch.manual_seed(0)
    sigreg = EppsPulleySIGReg(knots=17, num_proj=1024, normalize=True).to(device)
    gauss = torch.randn(512, 256, device=device)
    collapsed = torch.randn(512, 1, device=device).expand(512, 256).contiguous()
    s_gauss = float(sigreg(gauss).item())
    s_coll = float(sigreg(collapsed).item())
    print(f"[Gate 4A unit] EppsPulleySIGReg: isotropic_randn={s_gauss:.4f} (<1.0), rank1_collapsed={s_coll:.2f} (>20x)")
    assert s_gauss < 1.0, f"SIGReg too high on isotropic Gaussian: {s_gauss}"
    assert s_coll > 20.0 * s_gauss, f"SIGReg failed to separate rank-1 collapse: {s_coll} vs {s_gauss}"

    # Verify IntactReasoningOperator forward + backward + exact 4-slot contract
    op = IntactReasoningOperator(hidden_size=64, blocks=MID_BLOCKS, latent_dim=32, action_emb_dim=16, actor_hidden=64).to(device)
    zm_t = torch.randn(16, 3, 64, device=device, requires_grad=True)
    zm_n = torch.randn(16, 3, 64, device=device, requires_grad=True)
    zm_g = torch.randn(16, 3, 64, device=device, requires_grad=True)
    z_t = op.encode_state(zm_t, detach_backbone=True)
    z_n = op.encode_state(zm_n, detach_backbone=True)
    z_g = op.encode_state(zm_g, detach_backbone=True)
    prev_a = torch.randint(0, 8, (16,), device=device)
    tgt_a = torch.randint(0, 8, (16,), device=device)
    out = op.intact_loss(z_t, z_n, z_g, prev_a, tgt_a)
    out["total"].backward()
    assert zm_t.grad is None and zm_n.grad is None and zm_g.grad is None, "Backbone must stay strictly detached!"
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in op.parameters())
    print(f"[Gate 4A unit] IntactReasoningOperator fwd+bwd+sg(z) contract PASS! total={out['total'].item():.4f}")


def train_eval_verifier(
    kind: str,
    z_prefixes: torch.Tensor,
    y_all: torch.Tensor,
    dom_ids: torch.Tensor,
    train_idx: List[int],
    eval_splits: Dict[str, List[int]],
    hidden_size: int,
    steps: int = 350,
    batch_size: int = 48,
    lr: float = 4e-4,
    w_inv: float = 0.25,
    w_sigreg: float = 0.02,
    seed: int = 42,
    device: torch.device = torch.device("cuda:0"),
) -> Dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)

    zp_dev = z_prefixes.to(device, dtype=torch.float32)  # (N, 4, 10, H)
    z_full = zp_dev[:, -1]                                # (N, 10, H)
    y_dev = y_all.to(device, dtype=torch.float32)
    d_dev = dom_ids.to(device, dtype=torch.long)

    pos_idx = [i for i in train_idx if y_all[i].item() > 0.5]
    neg_idx = [i for i in train_idx if y_all[i].item() <= 0.5]

    if kind == "v3_blk9":
        model = LatentTrajectoryVerifier(hidden_size=hidden_size).to(device, dtype=torch.float32)
    else:
        model = MidLayerInvariantVerifier(hidden_size=hidden_size, blocks=MID_BLOCKS, bottleneck_dim=512, dropout=0.2).to(
            device, dtype=torch.float32
        )
    sigreg = EppsPulleySIGReg(knots=17, num_proj=512, normalize=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    half_b = max(8, batch_size // 2)

    model.train()
    for _ in range(steps):
        batch = [rng.choice(pos_idx) for _ in range(half_b)] + [rng.choice(neg_idx) for _ in range(half_b)]
        idx_t = torch.tensor(batch, device=device)
        opt.zero_grad(set_to_none=True)

        if kind == "v3_blk9":
            logits = model(z_full[idx_t, 9, :])
            loss = F.binary_cross_entropy_with_logits(logits, y_dev[idx_t])
        else:
            z_mid = z_full[idx_t][:, list(MID_BLOCKS), :]
            logits, h = model(z_mid, detach_state=True, return_hidden=True)
            bce = F.binary_cross_entropy_with_logits(logits, y_dev[idx_t])
            l_inv = cross_domain_shift_invariance_loss(h, y_dev[idx_t], d_dev[idx_t])
            l_sig = sigreg(h)
            loss = bce + w_inv * l_inv + w_sigreg * l_sig

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    res: Dict[str, object] = {}
    with torch.no_grad():
        for name, idxs in eval_splits.items():
            idx_t = torch.tensor(idxs, device=device)
            ys = y_all[idxs].tolist()
            pref_auroc = {}
            last_h = None
            for fi, frac in enumerate(PREFIX_FRACS):
                if kind == "v3_blk9":
                    probs = torch.sigmoid(model(zp_dev[idx_t, fi, 9, :])).cpu().tolist()
                else:
                    logits, h = model(zp_dev[idx_t, fi][:, list(MID_BLOCKS), :], detach_state=True, return_hidden=True)
                    probs = torch.sigmoid(logits).cpu().tolist()
                    if fi == len(PREFIX_FRACS) - 1:
                        last_h = h
                pref_auroc[f"{int(frac * 100)}%"] = round(_compute_auroc(ys, probs), 4)
            entry = {
                "auroc": pref_auroc["100%"],
                "prefix_auroc": pref_auroc,
            }
            if last_h is not None:
                entry["eff_rank"] = round(effective_rank(last_h), 2)
                entry["sigreg"] = round(float(sigreg(last_h).item()), 4)
            res[name] = entry
        if kind != "v3_blk9":
            res["learned_layer_weights"] = [round(float(x), 4) for x in F.softmax(model.layer_logits, dim=0).cpu().tolist()]
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 4A: Validate v4 MidLayerInvariantVerifier vs v3 Block-9 on cached latents.")
    p.add_argument("--cache-path", default="results/jepa_probe_features_cache.pt")
    p.add_argument("--out-json", default="results/v4_gate4a_midlayer.json")
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    check_sigreg_and_intact_unit_tests(device)

    feat = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    z_prefixes = feat["z_prefixes"]  # (N, 4, 10, H)
    meta = feat["meta"]
    hidden_size = int(feat["hidden_size"])
    y_all = torch.tensor([m["y"] for m in meta], dtype=torch.float32)
    dom_ids = torch.tensor([0 if m["domain"] == "code" else 1 for m in meta], dtype=torch.long)

    splits = split_indices_by_task(meta, test_frac=0.25, seed=args.seed)
    eval_splits = {
        "code_test": splits["code"]["test"],
        "math_test": splits["math"]["test"],
        "all_test": splits["code"]["test"] + splits["math"]["test"],
    }
    regimes = {
        "train_code_only": splits["code"]["train"],
        "train_math_only": splits["math"]["train"],
        "train_joint": splits["code"]["train"] + splits["math"]["train"],
    }

    report = {"v3_blk9": {}, "v4_mid_blk456": {}}
    for kind in ("v3_blk9", "v4_mid_blk456"):
        for reg_name, tr_idx in regimes.items():
            report[kind][reg_name] = train_eval_verifier(
                kind=kind,
                z_prefixes=z_prefixes,
                y_all=y_all,
                dom_ids=dom_ids,
                train_idx=tr_idx,
                eval_splits=eval_splits,
                hidden_size=hidden_size,
                steps=args.steps,
                seed=args.seed,
                device=device,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== GATE 4A HEAD-TO-HEAD: v3 Block-9 (L39) vs v4 Mid-Layer (L19,23,27) + Inv + Epps-Pulley SIGReg ===")
    for reg in regimes:
        b3 = report["v3_blk9"][reg]
        b4 = report["v4_mid_blk456"][reg]
        print(
            f"  {reg:16s} | Code: {b3['code_test']['auroc']:.4f} -> {b4['code_test']['auroc']:.4f} "
            f"| Math: {b3['math_test']['auroc']:.4f} -> {b4['math_test']['auroc']:.4f} "
            f"| All: {b3['all_test']['auroc']:.4f} -> {b4['all_test']['auroc']:.4f}"
        )
    print("\n=== EARLY PREFIX COMPARISON (train_joint, All test) ===")
    print("  v3 Block-9 :", report["v3_blk9"]["train_joint"]["all_test"]["prefix_auroc"])
    print("  v4 Mid-Blk :", report["v4_mid_blk456"]["train_joint"]["all_test"]["prefix_auroc"])
    print("  v4 Math    :", report["v4_mid_blk456"]["train_joint"]["math_test"]["prefix_auroc"])
    print("  v4 Code    :", report["v4_mid_blk456"]["train_joint"]["code_test"]["prefix_auroc"])
    print("  v4 Weights :", report["v4_mid_blk456"]["train_joint"]["learned_layer_weights"])
    print(f"\n[Gate 4A] Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
