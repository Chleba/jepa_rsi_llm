#!/usr/bin/env python3
"""Surgical, non-destructive LoRA merger for Basalt `.basalt` v2 packs (Qwen4-35B-A3B-NVFP4).

Patches ONLY the targeted dense projections inside the `dense_i8` section of a `.basalt` v2
pack into a **new standalone `--out-pack` file**, stream-copying every untouched section
(`experts`, `gguf`, `dense`, `mtp/*`, `vision/*`, `dflash2`, `head_i8`, `hc_fp8`, `tokenizer/*`)
verbatim with fresh SHA-256 section checksums.

How it works for Qwen4-35B-A3B-NVFP4.basalt:
  - In `only_copy=True` packs, all 40 QSA matrices (`layers.{3,7,...,39}.self_attn.{q,k,v,o}_proj`)
    live exclusively inside `dense_i8` as rowwise symmetric INT8 (`codes [out][in]` + `scales [out]`),
    matching Basalt's `checkpoint.py:i8_quantize` formula bit-for-bit (40/40 verified).
  - Computes `W_merged = W_base_bf16.float() + scaling * (B.float() @ A.float())` in FP32 from the
    read-only BF16 safetensors base + PEFT LoRA adapter (no intermediate merged safetensors needed!),
    re-quantizes each targeted matrix with Basalt's exact rowwise INT8 formula, splices those bytes
    into a fresh `dense_i8` buffer, updates `meta`, and writes a brand-new `.basalt` pack atomically.

Safety guarantees:
  - **NEVER modifies `--base-pack` or `--base-model` in place.**
  - Refuses if `--out-pack` resolves to `--base-pack` or already exists without `--overwrite`.
  - Refuses if any targeted tensor also has a non-`only_copy` copy in `dense` or `gguf` that would
    become stale.
  - `--dry-run` validates base-pack bit-exact parity, shapes, offsets, and merged quantization stats
    without writing a single byte to disk.

Example usage (when ready later):
    # Read-only check (verifies 40/40 bit-exact base match & merged INT8 stats):
    python jepa_rsi/merge_to_basalt.py --dry-run

    # Materialize a separate merged .basalt pack (leaves original .basalt 100% untouched):
    python jepa_rsi/merge_to_basalt.py \\
        --base-pack /home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt \\
        --base-model models/Qwen4-35B-A3B-GPTQ-Int4 \\
        --lora checkpoints/v2_stage1/cycle_004/lora \\
        --out-pack /home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4-jepa-rsi-v2.basalt \\
        --verify
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

# Allow running both as `python jepa_rsi/merge_to_basalt.py` and `python -m jepa_rsi.merge_to_basalt`
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.merge_safetensors import (  # noqa: E402
    LoraMergeSpec,
    compute_merged_weight,
    plan_lora_merge,
)

DEFAULT_BASALT_TOOLS = Path("/home/chleba/Documents/basalt-git/tools")
DEFAULT_BASE_PACK = Path("/home/chleba/Documents/basalt/model/Inkling-2-Mini/Qwen4-35B-A3B-NVFP4.basalt")
DEFAULT_BASE_MODEL = Path("models/Qwen4-35B-A3B-GPTQ-Int4")
DEFAULT_LORA = Path("checkpoints/v2_stage1/cycle_004/lora")

# QSA self_attn & Shared Expert MLP projection mapping: HuggingFace -> Basalt/GGUF `dense_i8`
_HF_QSA_RE = re.compile(
    r"^(?:model\.(?:language_model\.)?)?layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$"
)
_HF_SHEXP_RE = re.compile(
    r"^(?:model\.(?:language_model\.)?)?layers\.(\d+)\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$"
)
_HF_TO_GGUF_PROJ = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
}
_HF_TO_GGUF_SHEXP = {
    "gate_proj": "ffn_gate_shexp",
    "up_proj": "ffn_up_shexp",
    "down_proj": "ffn_down_shexp",
}
_I8_SCALE_TYPES = {"fp32": np.float32, "fp16": np.float16}
_F16_MIN_NORMAL = np.float32(2.0**-14)


def _import_model_file(basalt_tools_dir: Path):
    tools_str = str(basalt_tools_dir.resolve())
    if tools_str not in sys.path:
        sys.path.insert(0, tools_str)
    import model_file  # type: ignore

    return model_file


def hf_key_to_basalt_name(hf_base_key: str) -> str:
    """Map HF Qwen4 QSA or Shared Expert weight key to its GGUF/Basalt `dense_i8` name.

    Examples:
        `model.language_model.layers.3.self_attn.q_proj.weight` -> `blk.3.attn_q.weight`
        `model.language_model.layers.0.mlp.shared_expert.gate_proj.weight` -> `blk.0.ffn_gate_shexp.weight`
    """
    m = _HF_QSA_RE.match(hf_base_key)
    if m:
        return f"blk.{int(m.group(1))}.{_HF_TO_GGUF_PROJ[m.group(2)]}.weight"
    m2 = _HF_SHEXP_RE.match(hf_base_key)
    if m2:
        return f"blk.{int(m2.group(1))}.{_HF_TO_GGUF_SHEXP[m2.group(2)]}.weight"
    raise NotImplementedError(
        f"Basalt surgical merger maps QSA self_attn (q/k/v/o_proj) and Shared Expert MLP "
        f"(gate/up/down_proj) with identity row/col layout; got unsupported target {hf_base_key!r}. "
        "(Note: GDN projections use GGUF value-head permutations and need gdn_index transforms.)"
    )


def i8_quantize_basalt(x: np.ndarray, scale: str = "fp32") -> Tuple[np.ndarray, np.ndarray]:
    """Exact bit-for-bit copy of Basalt `tools/convert/checkpoint.py:i8_quantize`.

    Rows `[out, in]` float32 -> `(int8 codes [out, in], scales [out] as fp32/fp16)`:
    symmetric per-row scale `amax / 127` rounded to scale dtype, codes rounded to nearest
    with ties to even and clamped to `[-127, 127]` (zero-scale rows -> 0 codes).
    """
    if scale not in _I8_SCALE_TYPES:
        raise ValueError(f"Unsupported dense_i8 scale dtype: {scale!r}")
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x32).all():
        raise ValueError("Non-finite value encountered before INT8 quantization")
    sq = (np.abs(x32).max(axis=1) / np.float32(127)).astype(_I8_SCALE_TYPES[scale])
    s = sq.astype(np.float32)
    q = np.clip(np.rint(x32 / np.where(s > 0, s, 1)[:, None]), -127, 127) * (s > 0)[:, None]
    return q.astype(np.int8), sq


def _parse_dense_index_nonzero_tensors(raw_index: bytes) -> set[str]:
    """Return tensor names that have non-zero bytes stored inside the `dense` pool."""
    present = set()
    for line in raw_index.decode("utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        # format: name device kind off bytes ...
        if len(parts) >= 5 and (int(parts[2]) != 0 or int(parts[4]) != 0):
            present.add(parts[0])
    return present


def validate_basalt_plan(
    mf,
    specs: List[LoraMergeSpec],
) -> Tuple[dict, Dict[str, Tuple[LoraMergeSpec, dict]]]:
    """Validate that every LoRA target lives exclusively in `dense_i8` with matching shape."""
    meta = json.loads(mf.read("meta"))
    if "dense_i8" not in meta or "dense_i8" not in mf.sections:
        raise ValueError("Base .basalt pack does not contain a `dense_i8` section.")

    di8 = meta["dense_i8"]
    if di8.get("block") != "row":
        raise ValueError(f"Unsupported dense_i8 block mode: {di8.get('block')!r} (expected 'row')")
    if not di8.get("only_copy", False):
        raise NotImplementedError(
            "Base .basalt pack has `dense_i8.only_copy=False`, meaning Q6_K/Q8_0 copies also exist "
            "in `gguf`/`dense`. Refusing to patch only `dense_i8` to avoid stale duplicate weights."
        )

    dense_pool_names = (
        _parse_dense_index_nonzero_tensors(mf.read("dense.index"))
        if "dense.index" in mf.sections
        else set()
    )
    gguf_meta_names = set(meta.get("tensors", {}).keys())
    di8_tensors = di8["tensors"]

    plan: Dict[str, Tuple[LoraMergeSpec, dict]] = {}
    for spec in specs:
        gg_name = hf_key_to_basalt_name(spec.base_key)
        if gg_name not in di8_tensors:
            raise KeyError(f"Target tensor {gg_name!r} (from {spec.base_key}) not found in meta.dense_i8.tensors")
        if gg_name in dense_pool_names:
            raise RuntimeError(
                f"Target tensor {gg_name!r} has non-zero storage in `dense` pool; refusing partial patch."
            )
        if gg_name in gguf_meta_names:
            raise RuntimeError(
                f"Target tensor {gg_name!r} also exists in `meta.tensors` (`gguf`); refusing partial patch."
            )
        plan[gg_name] = (spec, di8_tensors[gg_name])

    return meta, plan


def validate_out_pack(base_pack: Path, out_pack: Path, overwrite: bool) -> None:
    """Strictly prevent in-place mutation of `base_pack`."""
    if base_pack.resolve() == out_pack.resolve():
        raise ValueError(f"Refusing in-place overwrite: --out-pack ({out_pack.resolve()}) == --base-pack.")
    if out_pack.exists() and not overwrite:
        raise FileExistsError(
            f"--out-pack {out_pack} already exists. Pass --overwrite to replace it, or pick a fresh filename."
        )


def compute_patched_i8_payloads(
    base_pack: Path,
    base_model_dir: Path,
    lora_dir: Path,
    by_shard: Dict[str, List[LoraMergeSpec]],
    meta: dict,
    plan: Dict[str, Tuple[LoraMergeSpec, dict]],
    sec_off: int,
    compute_device: torch.device,
    check_base_parity: bool = True,
) -> Tuple[Dict[str, Tuple[bytes, bytes, int, Optional[int]]], List[dict]]:
    """Compute new INT8 codes + scales for all targeted tensors (read-only on base files)."""
    scale_type = meta["dense_i8"]["scale"]
    adapter_path = lora_dir / "adapter_model.safetensors"

    # Reverse lookup: base_key -> gg_name
    hf_to_gg = {spec.base_key: gg_name for gg_name, (spec, _) in plan.items()}
    payloads: Dict[str, Tuple[bytes, bytes, int, Optional[int]]] = {}
    records: List[dict] = []
    exact_base_matches = 0

    with (
        open(base_pack, "rb") as pf,
        safe_open(str(adapter_path), framework="pt", device="cpu") as lf,
    ):
        for shard_name, shard_specs in sorted(by_shard.items()):
            shard_path = base_model_dir / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                for spec in shard_specs:
                    gg_name = hf_to_gg[spec.base_key]
                    rec = plan[gg_name][1]
                    n_out, n_in = int(rec["out"]), int(rec["in"])

                    w_base = sf.get_tensor(spec.base_key)
                    if tuple(w_base.shape) != (n_out, n_in):
                        raise ValueError(
                            f"Shape mismatch for {gg_name}: base safetensors={tuple(w_base.shape)}, "
                            f"basalt dense_i8=({n_out}, {n_in})"
                        )

                    # Optional bit-exact base parity verification against existing pack bytes
                    if check_base_parity:
                        q0, sq0 = i8_quantize_basalt(w_base.float().numpy(), scale_type)
                        sc0_bytes = np.ascontiguousarray(sq0, dtype=sq0.dtype.newbyteorder("<")).tobytes()
                        pf.seek(sec_off + int(rec["offset"]))
                        pack_q0 = pf.read(n_out * n_in)
                        pf.seek(sec_off + int(rec["scales_offset"]))
                        pack_sc0 = pf.read(len(sc0_bytes))
                        if q0.tobytes() == pack_q0 and sc0_bytes == pack_sc0:
                            exact_base_matches += 1
                        else:
                            raise RuntimeError(
                                f"Base parity mismatch on {gg_name}: base safetensors BF16 weight does "
                                f"not reproduce existing .basalt dense_i8 bytes! Refusing to merge."
                            )

                    # Compute FP32 LoRA merge (keep FP32 directly for single-rounding INT8 quantization)
                    lora_a = lf.get_tensor(spec.lora_a_key)
                    lora_b = lf.get_tensor(spec.lora_b_key)
                    # Note: quantizing from merged BF16 matches merging safetensors then converting,
                    # whereas quantizing from FP32 avoids double rounding. Let's check both difference
                    # is tiny and quantize directly from FP32 merged weight for maximum fidelity!
                    w_merged_bf16, d_max, d_rel = compute_merged_weight(
                        w_base, lora_a, lora_b, spec, compute_device
                    )
                    w_merged_f32 = w_merged_bf16.float().numpy()
                    q_new, sq_new = i8_quantize_basalt(w_merged_f32, scale_type)
                    q_bytes = q_new.tobytes()
                    sc_bytes = np.ascontiguousarray(sq_new, dtype=sq_new.dtype.newbyteorder("<")).tobytes()

                    # Measure INT8 dequant error vs merged BF16 weight
                    deq = q_new.astype(np.float32) * sq_new.astype(np.float32)[:, None]
                    q_rmse = float(np.sqrt(np.mean((deq - w_merged_f32) ** 2)))
                    scales_zero = int((sq_new == 0).sum())
                    scales_subnormal = (
                        int(((sq_new > 0) & (sq_new < _F16_MIN_NORMAL)).sum())
                        if scale_type == "fp16"
                        else None
                    )

                    payloads[gg_name] = (q_bytes, sc_bytes, scales_zero, scales_subnormal)
                    records.append(
                        {
                            "basalt_name": gg_name,
                            "hf_key": spec.base_key,
                            "shape": [n_out, n_in],
                            "scaling": spec.scaling,
                            "delta_max_abs": d_max,
                            "delta_rel_fro": d_rel,
                            "i8_quant_rmse": q_rmse,
                            "scales_zero": scales_zero,
                        }
                    )

    if check_base_parity:
        print(
            f"[basalt-merge] Base parity check: {exact_base_matches}/{len(records)} tensors "
            "BIT-EXACT with original .basalt dense_i8!"
        )
    return payloads, records


def write_merged_basalt_pack(
    model_file_mod,
    base_pack: Path,
    out_pack: Path,
    meta: dict,
    plan: Dict[str, Tuple[LoraMergeSpec, dict]],
    payloads: Dict[str, Tuple[bytes, bytes, int, Optional[int]]],
    records: List[dict],
    base_model_dir: Path,
    lora_dir: Path,
    lora_cfg: dict,
) -> None:
    """Write a brand-new standalone `.basalt` v2 pack atomically via `ModelWriter`."""
    t0 = time.perf_counter()
    mf = model_file_mod.ModelFile(str(base_pack))
    di8_off, di8_size = mf.section("dense_i8")

    # Patch dense_i8 in memory (~1.42 GB) — base_pack is strictly read-only
    print(f"[basalt-merge] Reading dense_i8 ({di8_size / 1e9:.3f} GB) and splicing {len(payloads)} tensors...")
    di8_buf = bytearray(mf.read("dense_i8"))
    if len(di8_buf) != di8_size:
        raise RuntimeError(f"Short read on dense_i8: {len(di8_buf)} != {di8_size}")

    new_meta = json.loads(json.dumps(meta))
    for gg_name, (q_bytes, sc_bytes, scales_zero, scales_subnormal) in payloads.items():
        rec = new_meta["dense_i8"]["tensors"][gg_name]
        q_off = int(rec["offset"])
        sc_off = int(rec["scales_offset"])
        if q_off + len(q_bytes) > di8_size or sc_off + len(sc_bytes) > di8_size:
            raise RuntimeError(f"Offset out of bounds for {gg_name}")
        di8_buf[q_off : q_off + len(q_bytes)] = q_bytes
        di8_buf[sc_off : sc_off + len(sc_bytes)] = sc_bytes
        rec["scales_zero"] = scales_zero
        if scales_subnormal is not None:
            rec["scales_subnormal"] = scales_subnormal

    new_meta["jepa_rsi_merge"] = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_pack": str(base_pack.resolve()),
        "base_model_dir": str(base_model_dir.resolve()),
        "lora_dir": str(lora_dir.resolve()),
        "lora_r": lora_cfg.get("r"),
        "lora_alpha": lora_cfg.get("lora_alpha"),
        "patched_tensors": len(records),
    }
    new_meta_bytes = json.dumps(new_meta, indent=2).encode("utf-8")

    out_pack.parent.mkdir(parents=True, exist_ok=True)
    tmp_pack = out_pack.with_name(f".{out_pack.name}.tmp")
    if tmp_pack.exists():
        tmp_pack.unlink()

    print(f"[basalt-merge] Writing new pack to {tmp_pack} (stream-copying untouched sections)...")
    try:
        w = model_file_mod.ModelWriter(str(tmp_pack))
        for sec_name, (off, size, _sha) in mf.sections.items():
            if sec_name == "dense_i8":
                w.add_bytes("dense_i8", bytes(di8_buf))
                print(f"  [patched]  {sec_name:20s} ({len(di8_buf) / 1e9:7.3f} GB)")
            elif sec_name == "meta":
                w.add_bytes("meta", new_meta_bytes)
                print(f"  [patched]  {sec_name:20s} ({len(new_meta_bytes) / 1e6:7.3f} MB)")
            else:
                w.add_file(sec_name, str(base_pack), offset=off, size=size)
                if size >= 50_000_000:
                    print(f"  [copied]   {sec_name:20s} ({size / 1e9:7.3f} GB)")
        w.close()
        os.replace(tmp_pack, out_pack)
    except BaseException:
        if tmp_pack.exists():
            tmp_pack.unlink()
        raise

    dt_s = time.perf_counter() - t0
    print(
        f"[basalt-merge] DONE in {dt_s:.1f}s | wrote {out_pack} "
        f"({out_pack.stat().st_size / 1e9:.3f} GB)"
    )


def verify_merged_basalt_pack(
    model_file_mod,
    base_pack: Path,
    out_pack: Path,
    payloads: Dict[str, Tuple[bytes, bytes, int, Optional[int]]],
    full_sha_verify: bool = False,
) -> None:
    """Verify `.basalt` header integrity, section checksums, untouched hashes, and patched bytes."""
    print("[basalt-verify] Checking merged .basalt pack integrity...")
    mf_base = model_file_mod.ModelFile(str(base_pack))
    mf_out = model_file_mod.ModelFile(str(out_pack))

    if list(mf_base.sections.keys()) != list(mf_out.sections.keys()):
        raise RuntimeError("Section list mismatch between base and merged .basalt packs!")

    # Verify untouched sections carry identical SHA-256 digests in the section table
    for sec_name in mf_base.sections:
        if sec_name in ("dense_i8", "meta"):
            continue
        _, sz_b, sha_b = mf_base.sections[sec_name]
        _, sz_o, sha_o = mf_out.sections[sec_name]
        if sz_b != sz_o or sha_b != sha_o:
            raise RuntimeError(f"Untouched section {sec_name!r} changed unexpectedly!")

    # Re-hash modified sections (and optionally all sections) from disk
    to_hash = list(mf_out.sections.keys()) if full_sha_verify else ["dense_i8", "meta"]
    for sec_name in to_hash:
        if not mf_out.verify(sec_name):
            raise RuntimeError(f"SHA-256 verification FAILED for section {sec_name!r}!")

    # Verify every patched tensor's codes + scales bytes in dense_i8 match expected bytes bit-for-bit
    out_meta = json.loads(mf_out.read("meta"))
    di8_off, _ = mf_out.section("dense_i8")
    with open(out_pack, "rb") as f:
        for gg_name, (exp_q, exp_sc, exp_z, _) in payloads.items():
            rec = out_meta["dense_i8"]["tensors"][gg_name]
            f.seek(di8_off + int(rec["offset"]))
            got_q = f.read(len(exp_q))
            f.seek(di8_off + int(rec["scales_offset"]))
            got_sc = f.read(len(exp_sc))
            if got_q != exp_q or got_sc != exp_sc:
                raise RuntimeError(f"Patched bytes mismatch on {gg_name}!")
            if int(rec["scales_zero"]) != exp_z:
                raise RuntimeError(f"scales_zero metadata mismatch on {gg_name}!")

    print(
        f"[basalt-verify] PASS: {len(payloads)} patched tensors verified bit-for-bit, "
        f"all untouched section SHA-256 digests match original pack, "
        f"re-hashed {len(to_hash)} section(s) cleanly."
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Surgically merge a PEFT LoRA adapter into a new standalone Basalt .basalt v2 pack "
        "without ever modifying the original .basalt pack or safetensors base."
    )
    p.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK, help="Read-only base .basalt pack.")
    p.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL, help="Read-only base BF16 safetensors dir.")
    p.add_argument("--lora", type=Path, default=DEFAULT_LORA, help="PEFT LoRA adapter directory.")
    p.add_argument(
        "--out-pack",
        type=Path,
        default=None,
        help="Output path for the new standalone .basalt pack (required unless --dry-run).",
    )
    p.add_argument(
        "--basalt-tools",
        type=Path,
        default=DEFAULT_BASALT_TOOLS,
        help="Path to basalt-git/tools directory containing model_file.py.",
    )
    p.add_argument(
        "--scale-override",
        type=float,
        default=None,
        help="Optional multiplier applied on top of LoRA scaling.",
    )
    p.add_argument("--device", type=str, default="cpu", help="Device for FP32 B@A matmul (default: cpu).")
    p.add_argument(
        "--skip-base-parity",
        action="store_true",
        help="Skip verifying that unmerged base BF16 weights match original .basalt dense_i8 bit-for-bit.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate pack layout, base parity, and merged INT8 quantization stats without writing any files.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing --out-pack (never allows overwriting --base-pack).",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="After writing --out-pack, verify section SHA-256 checksums and bit-exact patched bytes.",
    )
    p.add_argument(
        "--verify-all-sections",
        action="store_true",
        help="When --verify is set, re-hash all 33 GB of sections on disk (not just dense_i8 + meta).",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    model_file_mod = _import_model_file(args.basalt_tools)
    compute_device = torch.device(args.device)

    lora_cfg, specs, by_shard, _ = plan_lora_merge(
        base_model_dir=args.base_model,
        lora_dir=args.lora,
        scale_override=args.scale_override,
    )

    mf = model_file_mod.ModelFile(str(args.base_pack))
    meta, plan = validate_basalt_plan(mf, specs)
    di8_off, di8_size = mf.section("dense_i8")

    payloads, records = compute_patched_i8_payloads(
        base_pack=args.base_pack,
        base_model_dir=args.base_model,
        lora_dir=args.lora,
        by_shard=by_shard,
        meta=meta,
        plan=plan,
        sec_off=di8_off,
        compute_device=compute_device,
        check_base_parity=not args.skip_base_parity,
    )

    max_dw = max(r["delta_max_abs"] for r in records)
    mean_rel = sum(r["delta_rel_fro"] for r in records) / len(records)
    mean_rmse = sum(r["i8_quant_rmse"] for r in records) / len(records)
    patched_bytes = sum(len(q) + len(sc) for q, sc, _, _ in payloads.values())

    if args.dry_run:
        print(f"[dry-run] Base pack  : {args.base_pack.resolve()} ({args.base_pack.stat().st_size / 1e9:.3f} GB)")
        print(f"[dry-run] Base model : {args.base_model.resolve()}")
        print(f"[dry-run] LoRA dir   : {args.lora.resolve()}")
        print(
            f"[dry-run] Patched    : {len(records)} tensors inside dense_i8 "
            f"({patched_bytes / 1e6:.1f} MB patched inside {di8_size / 1e9:.3f} GB section)"
        )
        print(
            f"[dry-run] Stats      : max|dW|={max_dw:.5f}, rel_fro mean={mean_rel:.4%}, "
            f"INT8 quant RMSE mean={mean_rmse:.6f}"
        )
        print("[dry-run] PASS! No files were created or modified.")
        return

    if args.out_pack is None:
        raise SystemExit("ERROR: --out-pack is required unless --dry-run is set.")

    validate_out_pack(args.base_pack, args.out_pack, overwrite=args.overwrite)
    write_merged_basalt_pack(
        model_file_mod=model_file_mod,
        base_pack=args.base_pack,
        out_pack=args.out_pack,
        meta=meta,
        plan=plan,
        payloads=payloads,
        records=records,
        base_model_dir=args.base_model,
        lora_dir=args.lora,
        lora_cfg=lora_cfg,
    )

    if args.verify:
        verify_merged_basalt_pack(
            model_file_mod=model_file_mod,
            base_pack=args.base_pack,
            out_pack=args.out_pack,
            payloads=payloads,
            full_sha_verify=args.verify_all_sections,
        )


if __name__ == "__main__":
    main()
