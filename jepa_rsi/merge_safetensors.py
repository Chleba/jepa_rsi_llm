#!/usr/bin/env python3
"""Lossless, non-destructive safetensors LoRA merger for Qwen4-35B-A3B-GPTQ-Int4.

Merges a PEFT LoRA adapter (`W_merged = W_base + scaling * (B @ A)`) directly into
a **separate standalone output directory**, without EVER modifying the base checkpoint.

Key properties:
  - **Zero in-place mutation:** Refuses if `--out-dir` resolves to or overlaps `--base-model`.
    Base shards are opened strictly read-only.
  - **Minimal disk footprint (~9.9 GB instead of 44 GB):** Only the shards containing
    LoRA-targeted weights (e.g., 3 shards for the 40 BF16 QSA matrices) are rewritten.
    All untouched shards (routed INT4 experts, PLE FP8 shards, etc.) are hardlinked
    (or symlinked/copied via `--link-mode`) into `--out-dir`.
  - **Lossless FP32 accumulation:** Computes `W_base.float() + scaling * (B.float() @ A.float())`
    and casts back to the exact original dtype (e.g. BF16), preserving all untouched
    tensors and safetensors metadata byte-for-byte.
  - **Dry-run & verification:**
      `--dry-run` validates every LoRA key, shape, dtype, scaling factor, and delta norm
      without writing any files.
      `--verify-tensors` re-reads written shards and asserts bitwise equality with the
      FP32 merge formula (0 VRAM).
      `--verify-logits` compares full-model forward logits between `base + PEFT` and the
      standalone merged directory on GPU.

Example usage (when ready to create a standalone merged checkpoint):
    python jepa_rsi/merge_safetensors.py \\
        --base-model models/Qwen4-35B-A3B-GPTQ-Int4 \\
        --lora checkpoints/v2_stage1/cycle_004/lora \\
        --out-dir models/Qwen4-35B-A3B-GPTQ-Int4-jepa-rsi-v2 \\
        --verify-tensors

Dry-run only (touches nothing on disk):
    python jepa_rsi/merge_safetensors.py \\
        --base-model models/Qwen4-35B-A3B-GPTQ-Int4 \\
        --lora checkpoints/v2_stage1/cycle_004/lora \\
        --dry-run
"""

from __future__ import annotations

import argparse
import datetime as dt
import errno
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


SKIP_DIR_NAMES = {".cache", "__pycache__", ".git"}


@dataclass(frozen=True)
class LoraMergeSpec:
    """Resolved merge instruction for a single target weight matrix."""

    module_key: str        # e.g. "model.layers.11.self_attn.q_proj"
    base_key: str          # e.g. "model.language_model.layers.11.self_attn.q_proj.weight"
    shard_name: str        # e.g. "model-w4a16-00005-of-00006.safetensors"
    lora_a_key: str
    lora_b_key: str
    r: int
    lora_alpha: float
    scaling: float
    fan_in_fan_out: bool


def _resolve_pattern_override(
    pattern_dict: Optional[Dict[str, float]],
    module_key: str,
    default_val: float,
) -> float:
    """Match PEFT `rank_pattern` / `alpha_pattern` overrides by regex suffix/fullmatch."""
    if not pattern_dict:
        return default_val
    for pat, val in pattern_dict.items():
        if re.search(pat, module_key):
            return val
    return default_val


def _resolve_base_weight_key(
    module_key: str,
    weight_map: Dict[str, str],
) -> str:
    """Map a PEFT module path (stripped of `base_model.model.`) to a safetensors weight key."""
    candidates = [f"{module_key}.weight"]
    if module_key.startswith("model.") and not module_key.startswith("model.language_model."):
        candidates.append(module_key.replace("model.", "model.language_model.", 1) + ".weight")
    elif not module_key.startswith("model."):
        candidates.append(f"model.{module_key}.weight")
        candidates.append(f"model.language_model.{module_key}.weight")

    for cand in candidates:
        if cand in weight_map:
            return cand
    raise KeyError(
        f"Could not find base weight for LoRA module {module_key!r}. "
        f"Tried candidates: {candidates}"
    )


def load_weight_map(base_model_dir: Path) -> Tuple[Dict[str, str], Optional[Path]]:
    """Return `(weight_map, index_path)` for sharded or single-file safetensors models."""
    index_path = base_model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        with open(index_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return dict(data["weight_map"]), index_path

    single_path = base_model_dir / "model.safetensors"
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as sf:
            return {k: "model.safetensors" for k in sf.keys()}, None

    raise FileNotFoundError(
        f"Neither model.safetensors.index.json nor model.safetensors found in {base_model_dir}"
    )


def plan_lora_merge(
    base_model_dir: Path,
    lora_dir: Path,
    scale_override: Optional[float] = None,
) -> Tuple[dict, List[LoraMergeSpec], Dict[str, List[LoraMergeSpec]], Dict[str, str]]:
    """Inspect adapter_config.json, adapter_model.safetensors, and base index to build a merge plan."""
    cfg_path = lora_dir / "adapter_config.json"
    adapter_path = lora_dir / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing LoRA config: {cfg_path}")
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Missing LoRA weights: {adapter_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if cfg.get("peft_type", "LORA").upper() != "LORA":
        raise ValueError(f"Unsupported peft_type={cfg.get('peft_type')!r}; expected 'LORA'")
    if cfg.get("use_dora", False):
        raise NotImplementedError("DoRA merging (`use_dora=True`) is not supported by this script.")
    if cfg.get("bias", "none") != "none" or cfg.get("lora_bias", False):
        raise NotImplementedError("LoRA bias merging is not yet supported (`bias != 'none'`).")
    if cfg.get("modules_to_save"):
        raise NotImplementedError(f"`modules_to_save` ({cfg['modules_to_save']}) is not yet supported.")

    default_r = int(cfg["r"])
    default_alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))
    rank_pattern = cfg.get("rank_pattern") or {}
    alpha_pattern = cfg.get("alpha_pattern") or {}

    weight_map, _ = load_weight_map(base_model_dir)

    with safe_open(str(adapter_path), framework="pt", device="cpu") as lf:
        lora_keys = sorted(lf.keys())

    a_keys: Dict[str, str] = {}
    b_keys: Dict[str, str] = {}
    unrecognized: List[str] = []

    for k in lora_keys:
        if ".lora_A." in k and k.endswith(".weight"):
            prefix = k.split(".lora_A.", 1)[0]
            a_keys[prefix] = k
        elif ".lora_B." in k and k.endswith(".weight"):
            prefix = k.split(".lora_B.", 1)[0]
            b_keys[prefix] = k
        else:
            unrecognized.append(k)

    if unrecognized:
        raise ValueError(f"Unrecognized non-LoRA A/B keys in {adapter_path}: {unrecognized[:5]}")
    if set(a_keys.keys()) != set(b_keys.keys()):
        missing_b = sorted(set(a_keys) - set(b_keys))
        missing_a = sorted(set(b_keys) - set(a_keys))
        raise ValueError(f"Unpaired LoRA weights: missing B={missing_b[:3]}, missing A={missing_a[:3]}")
    if not a_keys:
        raise ValueError(f"No LoRA A/B pairs found in {adapter_path}")

    specs: List[LoraMergeSpec] = []
    by_shard: Dict[str, List[LoraMergeSpec]] = {}

    for prefix in sorted(a_keys.keys()):
        module_key = prefix
        for strip in ("base_model.model.", "base_model."):
            if module_key.startswith(strip):
                module_key = module_key[len(strip):]
                break

        base_key = _resolve_base_weight_key(module_key, weight_map)
        shard_name = weight_map[base_key]

        r_mod = int(_resolve_pattern_override(rank_pattern, module_key, default_r))
        alpha_mod = float(_resolve_pattern_override(alpha_pattern, module_key, default_alpha))
        scaling = (alpha_mod / math.sqrt(r_mod)) if use_rslora else (alpha_mod / r_mod)
        if scale_override is not None:
            scaling *= float(scale_override)

        spec = LoraMergeSpec(
            module_key=module_key,
            base_key=base_key,
            shard_name=shard_name,
            lora_a_key=a_keys[prefix],
            lora_b_key=b_keys[prefix],
            r=r_mod,
            lora_alpha=alpha_mod,
            scaling=scaling,
            fan_in_fan_out=fan_in_fan_out,
        )
        specs.append(spec)
        by_shard.setdefault(shard_name, []).append(spec)

    return cfg, specs, by_shard, weight_map


def compute_merged_weight(
    w_base: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    spec: LoraMergeSpec,
    compute_device: torch.device,
) -> Tuple[torch.Tensor, float, float]:
    """Compute `W_merged = (W_base + scaling * B @ A).to(W_base.dtype)` in FP32.

    Returns `(w_merged_cpu, delta_max_abs, delta_rel_fro)`.
    """
    if not w_base.is_floating_point():
        raise TypeError(
            f"Refusing to merge LoRA into non-floating tensor {spec.base_key} (dtype={w_base.dtype}). "
            "LoRA targets must be dense floating-point weights (BF16/FP16/FP32)."
        )
    if w_base.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise TypeError(
            f"Refusing to merge LoRA directly into FP8 tensor {spec.base_key} (dtype={w_base.dtype})."
        )

    orig_dtype = w_base.dtype
    a_f = lora_a.to(device=compute_device, dtype=torch.float32)
    b_f = lora_b.to(device=compute_device, dtype=torch.float32)

    if a_f.ndim != 2 or b_f.ndim != 2:
        raise ValueError(f"Expected 2D LoRA A/B for {spec.base_key}, got {a_f.shape} and {b_f.shape}")
    if a_f.shape[0] != spec.r or b_f.shape[1] != spec.r:
        raise ValueError(
            f"Rank mismatch for {spec.base_key}: expected r={spec.r}, "
            f"got A={tuple(a_f.shape)}, B={tuple(b_f.shape)}"
        )

    delta = (b_f @ a_f) * spec.scaling
    if spec.fan_in_fan_out:
        delta = delta.transpose(0, 1)

    if tuple(delta.shape) != tuple(w_base.shape):
        raise ValueError(
            f"Shape mismatch for {spec.base_key}: base={tuple(w_base.shape)}, "
            f"delta={tuple(delta.shape)} (B={tuple(b_f.shape)} @ A={tuple(a_f.shape)})"
        )

    w_f = w_base.to(device=compute_device, dtype=torch.float32)
    w_merged = (w_f + delta).to(dtype=orig_dtype).cpu().contiguous()

    delta_max_abs = float(delta.abs().max().item())
    base_norm = float(torch.linalg.norm(w_f).item())
    delta_norm = float(torch.linalg.norm(delta).item())
    delta_rel_fro = delta_norm / max(base_norm, 1e-12)
    return w_merged, delta_max_abs, delta_rel_fro


def validate_output_dir(base_model_dir: Path, out_dir: Path, overwrite: bool) -> None:
    """Strictly prevent in-place mutation or overlap with `base_model_dir`."""
    base_res = base_model_dir.resolve()
    out_res = out_dir.resolve()

    if out_res == base_res:
        raise ValueError(
            f"Refusing to merge in-place: --out-dir ({out_res}) equals --base-model ({base_res})."
        )
    if base_res in out_res.parents or out_res in base_res.parents:
        raise ValueError(
            f"Refusing overlapping directories: --out-dir ({out_res}) overlaps --base-model ({base_res})."
        )
    if out_res.exists():
        entries = list(out_res.iterdir())
        if entries and not overwrite:
            raise FileExistsError(
                f"--out-dir {out_res} already exists and is non-empty ({len(entries)} items). "
                "Pass --overwrite to replace it, or pick a fresh directory."
            )


def _link_or_copy_file(src: Path, dst: Path, mode: str) -> str:
    """Place an untouched file into `dst` without ever modifying `src`."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()

    if mode == "hardlink":
        try:
            os.link(src.resolve(), dst)
            return "hardlink"
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                os.symlink(src.resolve(), dst)
                return "symlink (cross-device fallback)"
            raise
    elif mode == "symlink":
        os.symlink(src.resolve(), dst)
        return "symlink"
    elif mode == "copy":
        shutil.copy2(src.resolve(), dst)
        return "copy"
    else:
        raise ValueError(f"Unknown link mode: {mode!r}")


def run_dry_run(
    base_model_dir: Path,
    lora_dir: Path,
    specs: List[LoraMergeSpec],
    by_shard: Dict[str, List[LoraMergeSpec]],
    weight_map: Dict[str, str],
    compute_device: torch.device,
) -> dict:
    """Validate every tensor shape, dtype, and delta norm in memory without writing to disk."""
    adapter_path = lora_dir / "adapter_model.safetensors"
    all_shards = sorted(set(weight_map.values()))
    untouched_shards = [s for s in all_shards if s not in by_shard]

    rewrite_bytes = sum((base_model_dir / s).stat().st_size for s in by_shard)
    untouched_bytes = sum((base_model_dir / s).stat().st_size for s in untouched_shards)

    print(f"[dry-run] Base model : {base_model_dir.resolve()}")
    print(f"[dry-run] LoRA dir   : {lora_dir.resolve()}")
    print(f"[dry-run] Targets    : {len(specs)} weight tensors across {len(by_shard)}/{len(all_shards)} shards")
    print(
        f"[dry-run] Disk delta : {rewrite_bytes / (1024**3):.2f} GiB rewritten | "
        f"{untouched_bytes / (1024**3):.2f} GiB untouched (0 GiB extra via hardlink/symlink)"
    )

    stats = []
    with safe_open(str(adapter_path), framework="pt", device="cpu") as lf:
        for shard_name, shard_specs in sorted(by_shard.items()):
            shard_path = base_model_dir / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                meta = sf.metadata()
                print(
                    f"[dry-run] Shard {shard_name} "
                    f"({shard_path.stat().st_size / (1024**3):.2f} GiB, "
                    f"{len(shard_specs)}/{len(sf.keys())} tensors targeted, meta={meta}):"
                )
                for spec in shard_specs:
                    w_base = sf.get_tensor(spec.base_key)
                    lora_a = lf.get_tensor(spec.lora_a_key)
                    lora_b = lf.get_tensor(spec.lora_b_key)
                    _, d_max, d_rel = compute_merged_weight(w_base, lora_a, lora_b, spec, compute_device)
                    stats.append(
                        {
                            "base_key": spec.base_key,
                            "shape": list(w_base.shape),
                            "dtype": str(w_base.dtype),
                            "scaling": spec.scaling,
                            "delta_max_abs": d_max,
                            "delta_rel_fro": d_rel,
                        }
                    )

    max_abs = max(s["delta_max_abs"] for s in stats)
    max_rel = max(s["delta_rel_fro"] for s in stats)
    mean_rel = sum(s["delta_rel_fro"] for s in stats) / len(stats)
    print(
        f"[dry-run] PASS: All {len(stats)} tensors verified cleanly | "
        f"max|dW|={max_abs:.5f}, rel_fro mean={mean_rel:.4%}, max={max_rel:.4%}"
    )
    print("[dry-run] No files were created or modified.")
    return {"tensors": stats, "rewrite_bytes": rewrite_bytes, "untouched_bytes": untouched_bytes}


def execute_merge(
    base_model_dir: Path,
    lora_dir: Path,
    out_dir: Path,
    cfg: dict,
    specs: List[LoraMergeSpec],
    by_shard: Dict[str, List[LoraMergeSpec]],
    weight_map: Dict[str, str],
    link_mode: str,
    compute_device: torch.device,
    overwrite: bool,
) -> Path:
    """Create standalone merged checkpoint in `out_dir` without touching `base_model_dir`."""
    validate_output_dir(base_model_dir, out_dir, overwrite=overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    adapter_path = lora_dir / "adapter_model.safetensors"
    all_shards = sorted(set(weight_map.values()))
    modified_set = set(by_shard.keys())

    # 1. Copy non-safetensors files (config, index, tokenizer, python files, etc.)
    copied_aux: List[str] = []
    for entry in sorted(base_model_dir.iterdir()):
        if entry.name in SKIP_DIR_NAMES:
            continue
        if entry.is_dir():
            continue
        if entry.name.endswith(".safetensors"):
            continue
        dst = out_dir / entry.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        shutil.copy2(entry.resolve(), dst)
        copied_aux.append(entry.name)

    # 2. Hardlink/symlink/copy untouched shards
    linked_shards: Dict[str, str] = {}
    for shard_name in all_shards:
        if shard_name in modified_set:
            continue
        src = base_model_dir / shard_name
        dst = out_dir / shard_name
        actual_mode = _link_or_copy_file(src, dst, link_mode)
        linked_shards[shard_name] = actual_mode
    print(
        f"[merge] Placed {len(linked_shards)} untouched shards ({link_mode}) "
        f"+ {len(copied_aux)} config/tokenizer files in {out_dir}"
    )

    # 3. Rewrite ONLY modified shards atomically (never mutating base files)
    merged_records: List[dict] = []
    with safe_open(str(adapter_path), framework="pt", device="cpu") as lf:
        for shard_name in sorted(modified_set):
            t_shard = time.perf_counter()
            src_shard = base_model_dir / shard_name
            dst_shard = out_dir / shard_name
            tmp_shard = out_dir / f".{shard_name}.tmp"

            spec_map = {s.base_key: s for s in by_shard[shard_name]}
            tensors: Dict[str, torch.Tensor] = {}

            with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
                for k in sf.keys():
                    t = sf.get_tensor(k)
                    if k in spec_map:
                        spec = spec_map[k]
                        lora_a = lf.get_tensor(spec.lora_a_key)
                        lora_b = lf.get_tensor(spec.lora_b_key)
                        t_merged, d_max, d_rel = compute_merged_weight(
                            t, lora_a, lora_b, spec, compute_device
                        )
                        tensors[k] = t_merged
                        merged_records.append(
                            {
                                "base_key": k,
                                "shard": shard_name,
                                "shape": list(t_merged.shape),
                                "dtype": str(t_merged.dtype),
                                "r": spec.r,
                                "lora_alpha": spec.lora_alpha,
                                "scaling": spec.scaling,
                                "delta_max_abs": d_max,
                                "delta_rel_fro": d_rel,
                            }
                        )
                    else:
                        tensors[k] = t

            if tmp_shard.exists():
                tmp_shard.unlink()
            save_file(tensors, str(tmp_shard), metadata=meta if meta else None)
            # Atomic replace guarantees any prior hardlink at dst_shard is unlinked, not overwritten
            os.replace(tmp_shard, dst_shard)

            del tensors
            gc.collect()
            dt_s = time.perf_counter() - t_shard
            print(
                f"[merge] Wrote {shard_name} ({dst_shard.stat().st_size / (1024**3):.2f} GiB, "
                f"{len(spec_map)} merged tensors) in {dt_s:.1f}s"
            )

    # 4. Write provenance manifest
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_model_dir": str(base_model_dir.resolve()),
        "lora_dir": str(lora_dir.resolve()),
        "adapter_config": {
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "use_rslora": cfg.get("use_rslora", False),
            "target_modules": cfg.get("target_modules"),
        },
        "link_mode": link_mode,
        "rewritten_shards": sorted(modified_set),
        "linked_shards": linked_shards,
        "merged_tensors": merged_records,
    }
    manifest_path = out_dir / "merge_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"[merge] DONE in {time.perf_counter() - t0:.1f}s | "
        f"{len(merged_records)} tensors merged into {out_dir}"
    )
    return manifest_path


def verify_merged_tensors(
    base_model_dir: Path,
    lora_dir: Path,
    out_dir: Path,
    by_shard: Dict[str, List[LoraMergeSpec]],
    weight_map: Dict[str, str],
    compute_device: torch.device,
) -> None:
    """Fast 0-VRAM verification: bitwise-check all merged weights and confirm base is unchanged."""
    print("[verify-tensors] Re-reading merged shards for bitwise parity check...")
    adapter_path = lora_dir / "adapter_model.safetensors"

    # Confirm all shards exist in out_dir
    for shard_name in sorted(set(weight_map.values())):
        p = out_dir / shard_name
        if not p.is_file():
            raise FileNotFoundError(f"Missing shard in merged output: {p}")

    # Confirm merged shards are NOT hardlinked to base shards
    for shard_name in sorted(by_shard.keys()):
        st_base = (base_model_dir / shard_name).stat()
        st_out = (out_dir / shard_name).stat()
        if (st_base.st_dev, st_base.st_ino) == (st_out.st_dev, st_out.st_ino):
            raise RuntimeError(f"SAFETY VIOLATION: {shard_name} shares inode with base model!")

    n_checked = 0
    with safe_open(str(adapter_path), framework="pt", device="cpu") as lf:
        for shard_name, shard_specs in sorted(by_shard.items()):
            with (
                safe_open(str(base_model_dir / shard_name), framework="pt", device="cpu") as sf_base,
                safe_open(str(out_dir / shard_name), framework="pt", device="cpu") as sf_out,
            ):
                if set(sf_base.keys()) != set(sf_out.keys()):
                    raise RuntimeError(f"Tensor key set mismatch in {shard_name}!")
                for spec in shard_specs:
                    w_base = sf_base.get_tensor(spec.base_key)
                    w_out = sf_out.get_tensor(spec.base_key)
                    lora_a = lf.get_tensor(spec.lora_a_key)
                    lora_b = lf.get_tensor(spec.lora_b_key)
                    w_expected, _, _ = compute_merged_weight(w_base, lora_a, lora_b, spec, compute_device)
                    if w_out.dtype != w_expected.dtype or w_out.shape != w_expected.shape:
                        raise RuntimeError(
                            f"Dtype/shape mismatch on {spec.base_key}: "
                            f"got {w_out.dtype} {tuple(w_out.shape)}, expected {w_expected.dtype} {tuple(w_expected.shape)}"
                        )
                    diff = (w_out.float() - w_expected.float()).abs().max().item()
                    if diff != 0.0:
                        raise RuntimeError(f"Non-zero tensor diff on {spec.base_key}: max_abs_diff={diff}")
                    n_checked += 1

    print(f"[verify-tensors] PASS: {n_checked} merged tensors match bitwise (max_abs_diff=0.0), separate inodes verified.")


def verify_logit_parity(
    base_model_dir: Path,
    lora_dir: Path,
    out_dir: Path,
    tol: float = 1e-3,
    device: str = "cuda:0",
) -> None:
    """Full-model GPU verification: compare logits of (base + PEFT) vs standalone merged model."""
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from peft import PeftModel
    from jepa_rsi.qwen4_loader import load_qwen4_gptq_int4

    prompt = (
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
        "<|im_start|>user\nWrite a Python function `is_prime(n: int) -> bool`.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    print("[verify-logits] Loading base + PEFT LoRA...")
    model_base, tok = load_qwen4_gptq_int4(str(base_model_dir), device=device, verbose=False)
    peft_model = PeftModel.from_pretrained(model_base, str(lora_dir))
    peft_model.eval()
    inp = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        logits_peft = peft_model(input_ids=inp["input_ids"], use_cache=False).logits.float().cpu()
    del peft_model, model_base
    gc.collect()
    torch.cuda.empty_cache()

    print("[verify-logits] Loading standalone merged model...")
    model_merged, _ = load_qwen4_gptq_int4(str(out_dir), device=device, verbose=False)
    model_merged.eval()
    with torch.no_grad():
        logits_merged = model_merged(input_ids=inp["input_ids"], use_cache=False).logits.float().cpu()
    del model_merged
    gc.collect()
    torch.cuda.empty_cache()

    diff = (logits_peft - logits_merged).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    top1_peft = int(logits_peft[0, -1].argmax().item())
    top1_merged = int(logits_merged[0, -1].argmax().item())
    print(
        f"[verify-logits] max_abs_diff={max_diff:.6f} (tol={tol}), mean_abs_diff={mean_diff:.6f}, "
        f"next_token match={top1_peft == top1_merged} ({top1_peft} vs {top1_merged})"
    )
    if max_diff > tol:
        raise RuntimeError(
            f"Logit parity exceeded tolerance: max_abs_diff={max_diff:.6f} > tol={tol}. "
            "(Note: BF16 sequential matmul rounding across 40 layers can occasionally reach ~1e-2; "
            "pass --verify-tol if needed.)"
        )
    print("[verify-logits] PASS!")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Losslessly merge a PEFT LoRA adapter into a standalone safetensors checkpoint "
        "without ever modifying the base model."
    )
    p.add_argument(
        "--base-model",
        type=Path,
        default=Path("models/Qwen4-35B-A3B-GPTQ-Int4"),
        help="Path to read-only base safetensors checkpoint directory.",
    )
    p.add_argument(
        "--lora",
        type=Path,
        default=Path("checkpoints/v2_stage1/cycle_004/lora"),
        help="Path to PEFT LoRA adapter directory (adapter_config.json + adapter_model.safetensors).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination directory for the new standalone merged checkpoint (required unless --dry-run).",
    )
    p.add_argument(
        "--link-mode",
        choices=("hardlink", "symlink", "copy"),
        default="hardlink",
        help="How to place untouched shards in --out-dir (default: hardlink, 0 extra disk space).",
    )
    p.add_argument(
        "--scale-override",
        type=float,
        default=None,
        help="Optional multiplier applied on top of LoRA scaling (e.g. 0.5 for half-strength merge).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for FP32 B@A matmul (default: cpu; uses 0 VRAM).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate keys, shapes, dtypes, and delta norms without writing any files.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing non-empty --out-dir (base model is still strictly protected).",
    )
    p.add_argument(
        "--verify-tensors",
        action="store_true",
        help="After merging, re-read written shards and assert bitwise tensor parity (0 VRAM).",
    )
    p.add_argument(
        "--verify-logits",
        action="store_true",
        help="After merging, run full-model forward pass on GPU to verify logit parity vs base+PEFT.",
    )
    p.add_argument(
        "--verify-tol",
        type=float,
        default=1e-2,
        help="Max abs logit diff tolerance for --verify-logits (default: 1e-2 for 40-layer BF16).",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    compute_device = torch.device(args.device)

    cfg, specs, by_shard, weight_map = plan_lora_merge(
        base_model_dir=args.base_model,
        lora_dir=args.lora,
        scale_override=args.scale_override,
    )

    if args.dry_run:
        run_dry_run(
            base_model_dir=args.base_model,
            lora_dir=args.lora,
            specs=specs,
            by_shard=by_shard,
            weight_map=weight_map,
            compute_device=compute_device,
        )
        return

    if args.out_dir is None:
        raise SystemExit("ERROR: --out-dir is required unless --dry-run is set.")

    execute_merge(
        base_model_dir=args.base_model,
        lora_dir=args.lora,
        out_dir=args.out_dir,
        cfg=cfg,
        specs=specs,
        by_shard=by_shard,
        weight_map=weight_map,
        link_mode=args.link_mode,
        compute_device=compute_device,
        overwrite=args.overwrite,
    )

    if args.verify_tensors:
        verify_merged_tensors(
            base_model_dir=args.base_model,
            lora_dir=args.lora,
            out_dir=args.out_dir,
            by_shard=by_shard,
            weight_map=weight_map,
            compute_device=compute_device,
        )

    if args.verify_logits:
        verify_logit_parity(
            base_model_dir=args.base_model,
            lora_dir=args.lora,
            out_dir=args.out_dir,
            tol=args.verify_tol,
        )


if __name__ == "__main__":
    main()
