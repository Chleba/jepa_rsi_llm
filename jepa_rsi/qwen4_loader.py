"""Memory-lean PyTorch loader for local Qwen4-35B-A3B-GPTQ-Int4 on a single RTX 5090.

Memory layout (32 GiB VRAM / 62 GiB host RAM):
  - 40 layers x 256 routed experts: packed W4A16 (int32 + bf16 scale) on GPU (~15.5 GiB VRAM).
    Dequantized on-the-fly per active expert via Triton kernel inside a custom autograd.Function
    so backward recomputes W_dequant with 0 extra activation VRAM.
  - Dense weights (embed, lm_head, 30 GDN, 10 QSA, 40 shared experts, HC, norms): BF16 on GPU
    (~5.2 GiB VRAM). Note that all 10 Sparse Attention layers are natively BF16 in this checkpoint.
  - Layer-2 PLE 10M-row n-gram table: 128 FP8 E4M3 shards concatenated on CPU RAM (~19.07 GiB RAM,
    0 GiB VRAM), gathered per batch on CPU and transferred as BF16 to GPU (<1 ms/batch).
  - Vision tower and MTP head: skipped during PyTorch training (saves ~2.6 GiB VRAM).
"""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import os
import re
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen4MoeConfig, Qwen4MoeForCausalLM


class _SuppressExpectedPleDilationFallback(logging.Filter):
    """Silence transformers' one-time `causal_conv1d_fn` fallback warning ONLY when `causal_conv1d`
    is actually installed. (All 30 GDN layers use native CUDA `causal_conv1d`; only layer 1's PLE
    short conv passes `dilation > 1`, which triggers the expected PyTorch fallback.)"""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not ("`causal_conv1d_fn` is falling back" in msg and "causal_conv1d" in msg)


if importlib.util.find_spec("causal_conv1d") is not None:
    logging.getLogger("transformers.integrations.hub_kernels").addFilter(
        _SuppressExpectedPleDilationFallback()
    )

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# W4A16 symmetric group-128 dequantization (Triton + pure PyTorch reference)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _dequant_w4a16_kernel(
        packed_ptr,
        scale_ptr,
        out_ptr,
        n_words,
        BLOCK_WORDS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        word_offs = pid * BLOCK_WORDS + tl.arange(0, BLOCK_WORDS)
        mask = word_offs < n_words

        w = tl.load(packed_ptr + word_offs, mask=mask, other=0)
        # 16 int32 words = 128 elements = 1 scale group (K is always a multiple of 128)
        s = tl.load(scale_ptr + (word_offs >> 4), mask=mask, other=0.0).to(tl.float32)

        shifts = tl.arange(0, 8) * 4  # [8]
        # Broadcast [BLOCK_WORDS, 1] >> [1, 8] -> [BLOCK_WORDS, 8]
        nibbles = (w[:, None] >> shifts[None, :]) & 0xF
        vals = (nibbles.to(tl.float32) - 8.0) * s[:, None]

        out_offs = word_offs[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(out_ptr + out_offs, vals.to(tl.bfloat16), mask=mask[:, None])


def dequant_w4a16_ref(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch W4A16 symmetric group-128 dequantization.

    Args:
        packed: int32 tensor of shape `[N, K // 8]`.
        scale: bf16/fp32 tensor of shape `[N, K // 128]`.
    Returns:
        bf16 tensor of shape `[N, K]`.
    """
    n, k_div8 = packed.shape
    k = k_div8 * 8
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    nibbles = ((packed.unsqueeze(-1) >> shifts) & 0xF).reshape(n, k)
    q = nibbles.to(torch.float32) - 8.0
    sc = scale.to(torch.float32).repeat_interleave(128, dim=1)
    return (q * sc).to(torch.bfloat16)


def dequant_w4a16(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Fast W4A16 symmetric group-128 dequantization (Triton on CUDA, PyTorch fallback)."""
    if not (_HAS_TRITON and packed.is_cuda):
        return dequant_w4a16_ref(packed, scale)

    packed_c = packed.contiguous()
    scale_c = scale.contiguous()
    n, k_div8 = packed_c.shape
    k = k_div8 * 8
    out = torch.empty((n, k), device=packed_c.device, dtype=torch.bfloat16)
    n_words = n * k_div8
    block_words = 256
    grid = (triton.cdiv(n_words, block_words),)
    _dequant_w4a16_kernel[grid](
        packed_c,
        scale_c,
        out,
        n_words,
        BLOCK_WORDS=block_words,
    )
    return out


class _W4A16FrozenLinearFn(torch.autograd.Function):
    """Linear op against frozen W4A16 weights with zero saved dequantized weight VRAM."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_packed: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
        w = dequant_w4a16(w_packed, w_scale)
        y = F.linear(x.to(w.dtype), w)
        ctx.save_for_backward(w_packed, w_scale)
        ctx.in_dtype = x.dtype
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_packed, w_scale = ctx.saved_tensors
        w = dequant_w4a16(w_packed, w_scale)
        grad_x = torch.matmul(grad_out.to(w.dtype), w)
        return grad_x.to(ctx.in_dtype), None, None


class PackedW4A16Experts(nn.Module):
    """Drop-in replacement for `Qwen4MoeTextExperts` keeping all 256 experts in packed INT4."""

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int, act_fn, device="cuda"):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_size
        self.intermediate_dim = intermediate_size
        self.act_fn = act_fn

        self.register_buffer(
            "gate_up_packed",
            torch.empty((num_experts, 2 * intermediate_size, hidden_size // 8), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "gate_up_scale",
            torch.empty((num_experts, 2 * intermediate_size, hidden_size // 128), dtype=torch.bfloat16, device=device),
        )
        self.register_buffer(
            "down_packed",
            torch.empty((num_experts, hidden_size, intermediate_size // 8), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "down_scale",
            torch.empty((num_experts, hidden_size, intermediate_size // 128), dtype=torch.bfloat16, device=device),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            e = int(expert_idx_t[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            gu = _W4A16FrozenLinearFn.apply(current_state, self.gate_up_packed[e], self.gate_up_scale[e])
            gate, up = gu.chunk(2, dim=-1)
            inter = self.act_fn(gate) * up
            out = _W4A16FrozenLinearFn.apply(inter, self.down_packed[e], self.down_scale[e])
            out = out * top_k_weights[token_idx, top_k_pos, None].to(out.dtype)
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


# ---------------------------------------------------------------------------
# CPU-resident FP8 PLE n-gram embedding table (19.07 GiB RAM, 0 GiB VRAM)
# ---------------------------------------------------------------------------


class FP8CPUNgramEmbedding(nn.Module):
    """Drop-in replacement for `Qwen4MoeTextNGramEmbedding.ngram_embedding`.

    Stores `[padded_vocab_size, 128]` in FP8 E4M3FN on host CPU RAM (19.07 GiB) and scales
    gathered rows to BF16 on the fly. Exposes `.weight` on CPU so transformers' native
    `Qwen4MoeTextNGramEmbedding.forward` dispatches `ngram_ids` to CPU automatically.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, pin_memory: bool = False):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        w = torch.empty((num_embeddings, embedding_dim), dtype=torch.float8_e4m3fn, device="cpu")
        if pin_memory:
            w = w.pin_memory()
        self.register_buffer("weight", w, persistent=True)
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.bfloat16, device="cpu"), persistent=True)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        # `indices` arrives on CPU from Qwen4MoeTextNGramEmbedding.forward
        gathered = self.weight[indices]
        return gathered.to(torch.bfloat16) * self.weight_scale


# ---------------------------------------------------------------------------
# Streaming loader from local GPTQ-Int4 checkpoint
# ---------------------------------------------------------------------------

_EXPERT_KEY_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight_packed|weight_scale|weight_shape)$"
)
_PLE_SHARD_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)


def _set_nested_tensor(root: nn.Module, dotted_name: str, tensor: torch.Tensor) -> None:
    parts = dotted_name.split(".")
    mod = root
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        raise KeyError(f"Unknown parameter/buffer '{dotted_name}' on {type(mod)}")


def load_qwen4_gptq_int4(
    model_dir: str = "models/Qwen4-35B-A3B-GPTQ-Int4",
    device: str = "cuda:0",
    pin_ple_table: bool = False,
    verbose: bool = True,
) -> Tuple[Qwen4MoeForCausalLM, AutoTokenizer]:
    """Load Qwen4-35B-A3B-GPTQ-Int4 with W4A16 GPU experts and CPU FP8 PLE table."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    cfg = Qwen4MoeConfig.from_pretrained(model_dir)
    text_cfg = cfg.text_config
    text_cfg.dtype = torch.bfloat16

    if verbose:
        print(f"[loader] Building meta Qwen4MoeForCausalLM ({text_cfg.num_hidden_layers} layers)...", flush=True)

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)

    # Replace routed experts on all 40 layers with packed W4A16 GPU buffers
    for layer_idx, layer in enumerate(model.model.layers):
        act_fn = layer.mlp.experts.act_fn
        layer.mlp.experts = PackedW4A16Experts(
            num_experts=text_cfg.num_experts,
            hidden_size=text_cfg.hidden_size,
            intermediate_size=text_cfg.moe_intermediate_size,
            act_fn=act_fn,
            device=dev,
        )

    # Replace PLE n-gram embedding on PLE layer(s) with CPU FP8 table
    ple_modules: Dict[int, FP8CPUNgramEmbedding] = {}
    for layer_idx, layer in enumerate(model.model.layers):
        if layer.ple is not None:
            orig_emb = layer.ple.ple_embedding.ngram_embedding
            fp8_emb = FP8CPUNgramEmbedding(
                num_embeddings=orig_emb.num_embeddings,
                embedding_dim=orig_emb.embedding_dim,
                pin_memory=pin_ple_table,
            )
            layer.ple.ple_embedding.ngram_embedding = fp8_emb
            ple_modules[layer_idx] = fp8_emb

    # Group checkpoint keys by safetensors file so each shard is opened once
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_path, "r", encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]

    by_file: Dict[str, list[str]] = {}
    for k, fname in weight_map.items():
        if k.startswith("mtp.") or k.startswith("model.visual."):
            continue
        by_file.setdefault(fname, []).append(k)

    # Verify shard row count for PLE
    ple_shard_rows = None
    n_dense = 0
    n_experts_tensors = 0
    n_ple_shards = 0

    for fname in sorted(by_file.keys()):
        fpath = os.path.join(model_dir, fname)
        keys = by_file[fname]
        with safe_open(fpath, framework="pt", device="cpu") as sf:
            for k in keys:
                # 1. PLE FP8 shard
                m_ple = _PLE_SHARD_RE.match(k)
                if m_ple:
                    l_idx = int(m_ple.group(1))
                    s_idx = int(m_ple.group(2))
                    t = sf.get_tensor(k)
                    if ple_shard_rows is None:
                        ple_shard_rows = t.shape[0]
                    start = s_idx * ple_shard_rows
                    end = start + t.shape[0]
                    ple_modules[l_idx].weight[start:end].copy_(t)
                    n_ple_shards += 1
                    continue

                # 2. PLE scalar scale
                if k.endswith("ple_embedding.ngram_embedding.weight_scale"):
                    l_idx = int(k.split(".")[3])
                    t = sf.get_tensor(k).to(torch.bfloat16)
                    ple_modules[l_idx].weight_scale.copy_(t)
                    continue

                # 3. Routed expert W4A16 packed / scale
                m_exp = _EXPERT_KEY_RE.match(k)
                if m_exp:
                    l_idx = int(m_exp.group(1))
                    e_idx = int(m_exp.group(2))
                    proj = m_exp.group(3)
                    kind = m_exp.group(4)
                    if kind == "weight_shape":
                        continue
                    t = sf.get_tensor(k)
                    exp_mod: PackedW4A16Experts = model.model.layers[l_idx].mlp.experts
                    inter = exp_mod.intermediate_dim
                    if proj == "gate_proj":
                        if kind == "weight_packed":
                            exp_mod.gate_up_packed[e_idx, :inter].copy_(t, non_blocking=True)
                        else:
                            exp_mod.gate_up_scale[e_idx, :inter].copy_(t.to(torch.bfloat16), non_blocking=True)
                    elif proj == "up_proj":
                        if kind == "weight_packed":
                            exp_mod.gate_up_packed[e_idx, inter:].copy_(t, non_blocking=True)
                        else:
                            exp_mod.gate_up_scale[e_idx, inter:].copy_(t.to(torch.bfloat16), non_blocking=True)
                    else:  # down_proj
                        if kind == "weight_packed":
                            exp_mod.down_packed[e_idx].copy_(t, non_blocking=True)
                        else:
                            exp_mod.down_scale[e_idx].copy_(t.to(torch.bfloat16), non_blocking=True)
                    n_experts_tensors += 1
                    continue

                # 4. Dense non-expert, non-PLE parameter/buffer
                mk = k.replace("model.language_model.", "model.", 1) if k.startswith("model.language_model.") else k
                t = sf.get_tensor(k)
                if t.is_floating_point():
                    t = t.to(dtype=torch.bfloat16, device=dev)
                else:
                    t = t.to(device=dev)
                _set_nested_tensor(model, mk, t)
                n_dense += 1

        if verbose:
            alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
            print(f"[loader] loaded {fname:42s} | GPU alloc: {alloc_gb:5.2f} GiB", flush=True)

    # Materialize rotary_emb non-persistent buffers on target device
    model.model.rotary_emb = type(model.model.rotary_emb)(text_cfg).to(dev)

    # Verify zero remaining meta tensors
    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    meta_bufs = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if meta_params or meta_bufs:
        raise RuntimeError(f"Remaining meta tensors! params={meta_params[:5]}, bufs={meta_bufs[:5]}")

    # Freeze all base weights
    for p in model.parameters():
        p.requires_grad_(False)

    torch.cuda.synchronize(dev)
    gc.collect()

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if verbose:
        dt = time.perf_counter() - t0
        alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
        res_gb = torch.cuda.memory_reserved(dev) / (1024**3)
        print(
            f"[loader] DONE in {dt:.1f}s | dense={n_dense}, expert_tensors={n_experts_tensors}, "
            f"ple_shards={n_ple_shards} | VRAM alloc={alloc_gb:.2f} GiB, reserved={res_gb:.2f} GiB",
            flush=True,
        )

    return model, tokenizer


def decode_qwen4_completion(tokenizer, token_ids: list[int]) -> str:
    """Decode Qwen4 completion preserving `<think>` / `</think>` special tags."""
    if tokenizer.eos_token_id in token_ids:
        token_ids = token_ids[: token_ids.index(tokenizer.eos_token_id)]
    text = tokenizer.decode(token_ids, skip_special_tokens=False)
    for tok_str in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        text = text.replace(tok_str, "")
    return text.strip()


def format_qwen4_chat_prompt(
    system_prompt: str,
    user_prompt: str,
    reasoning_effort: str = "high",
) -> str:
    """Format a Qwen4 ChatML prompt matching `encoding_qwen4.py` natively."""
    parts = []
    if reasoning_effort:
        parts.append(f"<|im_start|>system\nReasoning effort is set to {reasoning_effort}.<|im_end|>\n")
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


def attach_qsa_lora(
    model: Qwen4MoeForCausalLM,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    include_shared_experts: bool = False,
    qsa_r: int | None = None,
    qsa_alpha: int | None = None,
):
    """Attach PEFT LoRA to Qwen4's 10 Sparse Attention layers (3, 7, ..., 39) and optionally
    all 40 position-independent BF16 Shared Experts (`mlp.shared_expert.{gate,up,down}_proj`).

    When `include_shared_experts=True` and `qsa_r`/`qsa_alpha` are set (e.g. `r=32, qsa_r=16`),
    the 40 Shared Experts absorb heavy 3D/creative/knowledge capacity while the 10 global QSA
    attention layers stay gentle so 6k-262k long-context attention is preserved!
    """
    from peft import LoraConfig, get_peft_model

    qsa_pat = r".*\.layers\.(3|7|11|15|19|23|27|31|35|39)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
    if include_shared_experts:
        shexp_pat = r".*\.layers\.\d+\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)$"
        target_regex = f"(?:{qsa_pat})|(?:{shexp_pat})"
    else:
        target_regex = qsa_pat

    rank_pattern = {}
    alpha_pattern = {}
    if include_shared_experts and qsa_r is not None and qsa_r != r:
        rank_pattern[r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"] = int(qsa_r)
    if include_shared_experts and qsa_alpha is not None and qsa_alpha != lora_alpha:
        alpha_pattern[r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"] = int(qsa_alpha)

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=target_regex,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    # Ensure input embeddings require grad for gradient checkpointing through frozen early layers
    peft_model.enable_input_require_grads()
    return peft_model
