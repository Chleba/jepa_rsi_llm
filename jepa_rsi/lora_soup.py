#!/usr/bin/env python3
"""Exact FP32 Weight-Space LoRA Soup (Linear / Per-Group Delta Blending + SVD Refitting).

Blends multiple Qwen4-35B-A3B PEFT LoRAs on the same frozen base (even with heterogeneous
ranks like v4.1 r=32 QSA-only, v5 r=32 Shared+QSA, v5.1 r=8 Shared + r=24 QSA) in exact
FP32 delta space:
    dW[m] = sum_k w_k(m) * (alpha_k(m) / r_k(m)) * (B_k[m] @ A_k[m])
and refits each blended dW[m] via exact truncated SVD into canonical LoRA factors
(default: r=8, alpha=16 Shared Experts + r=24, alpha=48 QSA -> 160 BF16 targets, 7.62M params).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors.torch import load_file, save_file


def _lookup_pattern(pattern: Dict[str, float], key: str, default: float) -> float:
    if not pattern:
        return default
    for pat, val in pattern.items():
        if re.search(pat, key):
            return float(val)
    return default


def _load_deltas(adapter_dir: Path, w_qsa: float, w_shared: float) -> Dict[str, torch.Tensor]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    st = load_file(str(adapter_dir / "adapter_model.safetensors"))
    base_r = float(cfg["r"])
    base_a = float(cfg["lora_alpha"])
    r_pat = cfg.get("rank_pattern") or {}
    a_pat = cfg.get("alpha_pattern") or {}

    prefixes = sorted({k.rsplit(".lora_A.", 1)[0] for k in st if ".lora_A." in k})
    deltas: Dict[str, torch.Tensor] = {}
    for pref in prefixes:
        is_shared = "shared_expert" in pref
        w = w_shared if is_shared else w_qsa
        if abs(w) < 1e-12:
            continue
        A = st[f"{pref}.lora_A.weight"].to(torch.float32)  # (r, in)
        B = st[f"{pref}.lora_B.weight"].to(torch.float32)  # (out, r)
        r = _lookup_pattern(r_pat, pref, base_r)
        alpha = _lookup_pattern(a_pat, pref, base_a)
        scale = w * (alpha / r)
        deltas[pref] = (B @ A) * scale
    return deltas


def build_lora_soup(
    specs: List[Tuple[Path, float, float]],
    out_dir: Path,
    template_dir: Path,
    shared_r: int = 8,
    shared_alpha: int = 16,
    qsa_r: int = 24,
    qsa_alpha: int = 48,
) -> Dict[str, float]:
    merged: Dict[str, torch.Tensor] = {}
    for path, w_qsa, w_shared in specs:
        deltas = _load_deltas(path, w_qsa=w_qsa, w_shared=w_shared)
        print(f"[soup] Loaded {path} ({len(deltas)} targets, w_qsa={w_qsa}, w_shared={w_shared})")
        for k, dw in deltas.items():
            if k in merged:
                merged[k] = merged[k] + dw
            else:
                merged[k] = dw.clone()

    # Ensure every target from template is present (so target count stays exact 160)
    tpl_cfg = json.loads((template_dir / "adapter_config.json").read_text(encoding="utf-8"))
    tpl_st = load_file(str(template_dir / "adapter_model.safetensors"))
    tpl_prefixes = sorted({k.rsplit(".lora_A.", 1)[0] for k in tpl_st if ".lora_A." in k})

    out_st: Dict[str, torch.Tensor] = {}
    energies: List[float] = []
    for pref in tpl_prefixes:
        is_shared = "shared_expert" in pref
        r = shared_r if is_shared else qsa_r
        alpha = shared_alpha if is_shared else qsa_alpha
        scale = float(alpha) / float(r)
        if pref not in merged:
            A_shape = tpl_st[f"{pref}.lora_A.weight"].shape
            B_shape = tpl_st[f"{pref}.lora_B.weight"].shape
            out_st[f"{pref}.lora_A.weight"] = torch.zeros((r, A_shape[1]), dtype=torch.bfloat16)
            out_st[f"{pref}.lora_B.weight"] = torch.zeros((B_shape[0], r), dtype=torch.bfloat16)
            continue

        # Target matrix M = dW / scale so that (alpha/r) * B @ A == dW
        M = merged[pref] / scale
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        tot_e = float((S ** 2).sum().item())
        k = min(r, S.shape[0])
        kept_e = float((S[:k] ** 2).sum().item())
        energies.append(kept_e / max(tot_e, 1e-12))

        sq = torch.sqrt(S[:k].clamp_min(0.0))
        B = U[:, :k] * sq.unsqueeze(0)   # (out, k)
        A = sq.unsqueeze(1) * Vh[:k, :]  # (k, in)
        if k < r:
            B = torch.cat([B, torch.zeros((B.shape[0], r - k))], dim=1)
            A = torch.cat([A, torch.zeros((r - k, A.shape[1]))], dim=0)
        out_st[f"{pref}.lora_A.weight"] = A.to(torch.bfloat16).contiguous()
        out_st[f"{pref}.lora_B.weight"] = B.to(torch.bfloat16).contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_st, str(out_dir / "adapter_model.safetensors"))

    out_cfg = dict(tpl_cfg)
    out_cfg["r"] = shared_r
    out_cfg["lora_alpha"] = shared_alpha
    out_cfg["rank_pattern"] = {"self_attn\\.(q|k|v|o)_proj": qsa_r}
    out_cfg["alpha_pattern"] = {"self_attn\\.(q|k|v|o)_proj": qsa_alpha}
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    mean_e = sum(energies) / max(1, len(energies))
    min_e = min(energies) if energies else 1.0
    print(f"[soup] Saved {len(tpl_prefixes)} targets ({len(out_st)} tensors) -> {out_dir}")
    print(f"[soup] SVD energy retained: mean={mean_e*100:.2f}%, min={min_e*100:.2f}%")
    return {"targets": len(tpl_prefixes), "mean_svd_energy": mean_e, "min_svd_energy": min_e}


def main() -> None:
    p = argparse.ArgumentParser(description="Blend multiple Qwen4 LoRA adapters in FP32 delta space.")
    p.add_argument(
        "--spec",
        action="append",
        required=True,
        help="Adapter spec as PATH:WEIGHT or PATH:W_QSA:W_SHARED (repeatable).",
    )
    p.add_argument("--template", default="checkpoints/v5_1_stage1/cycle_006/lora")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--shared-r", type=int, default=8)
    p.add_argument("--shared-alpha", type=int, default=16)
    p.add_argument("--qsa-r", type=int, default=24)
    p.add_argument("--qsa-alpha", type=int, default=48)
    args = p.parse_args()

    specs: List[Tuple[Path, float, float]] = []
    for raw in args.spec:
        parts = raw.split(":")
        if len(parts) == 2:
            specs.append((Path(parts[0]), float(parts[1]), float(parts[1])))
        elif len(parts) == 3:
            specs.append((Path(parts[0]), float(parts[1]), float(parts[2])))
        else:
            raise ValueError(f"Invalid --spec {raw!r}; expected PATH:W or PATH:W_QSA:W_SHARED")

    build_lora_soup(
        specs=specs,
        out_dir=Path(args.out_dir),
        template_dir=Path(args.template),
        shared_r=args.shared_r,
        shared_alpha=args.shared_alpha,
        qsa_r=args.qsa_r,
        qsa_alpha=args.qsa_alpha,
    )


if __name__ == "__main__":
    main()
