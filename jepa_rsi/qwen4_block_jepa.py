"""Block-level tangent-bundle JEPA predictors, verifier, losses, and Qwen4 HC hooks.

Includes:
  1. v1 `BlockLatentDeltaPredictor` (from the Qwen4 runbook).
  2. v2 `ContrastiveBlockTangentPredictor` incorporating the core mechanisms from
     `vanwayplus/open_solved_jepa` (`siglip_cka_delta_hybrid`):
       - Strict `detach_state=True` (`sg(z_b)`) so auxiliary tangent/verifier gradients
         never corrupt Qwen4's residual stream.
       - Problem-locus conditioning `e_locus` (detached mean-pooled prompt latent at block 0)
         decoupled from a bias-free odd-symmetric outcome polarity fiber `v_dir in {-1, +1}`
         (`m_hat(sg(z_b), e_locus, +1) == -m_hat(sg(z_b), e_locus, -1)`).
       - `tangent_hybrid_loss` (`valid = dz_norm > 1e-4`, `beta=0.05` smooth-L1 on tangent
         vector & velocity norm, linear CKA on tangent vectors, shifted pairwise differences).
       - Roy & Vetterli spectral-entropy `effective_rank` collapse monitor.
       - Zero-execution multi-block tangent alignment scorer `score_trajectory(...)` for
         latent Best-of-N reranking and rollout pruning.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Qwen4-35B-A3B has 10 uniform blocks of (3 x Gated DeltaNet + 1 x Qwen Sparse Attention).
# The 10 Sparse Attention exits are 0-indexed layers 3, 7, 11, ..., 39.
BLOCK_EXIT_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)


def _flatten_valid(z: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Flatten `(..., D)` into `(N, D)` FP32, filtering by optional boolean `mask`."""
    d = z.shape[-1]
    if mask is not None:
        flat_mask = mask.reshape(-1).bool()
        flat_z = z.reshape(-1, d)[flat_mask]
    else:
        flat_z = z.reshape(-1, d)
    return flat_z.float()


def linear_cka_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Centered Linear CKA loss `1 - CKA(x, y)` in `[0, 1]`, computed in FP32."""
    x = z_pred.reshape(-1, z_pred.shape[-1]).float()
    y = z_target.reshape(-1, z_target.shape[-1]).float()
    if x.shape[0] < 2:
        return torch.zeros((), device=z_pred.device, dtype=torch.float32)
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y
    hsic_xy = (xty * xty).sum()
    norm_x = torch.sqrt((xtx * xtx).sum().clamp_min(eps))
    norm_y = torch.sqrt((yty * yty).sum().clamp_min(eps))
    cka = (hsic_xy / (norm_x * norm_y + eps)).clamp(0.0, 1.0)
    return 1.0 - cka


def effective_rank(z: torch.Tensor, eps: float = 1e-8) -> float:
    """Roy & Vetterli (2007) spectral entropy effective rank of centered `[N, D]` features."""
    with torch.no_grad():
        zf = z.reshape(-1, z.shape[-1]).float()
        if zf.shape[0] < 2:
            return 1.0
        zf = zf - zf.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(zf)
        p = s * s
        p = p / p.sum().clamp_min(eps)
        ent = -(p * (p + eps).log()).sum()
        return float(torch.exp(ent).item())


def sigreg_loss(z: torch.Tensor, num_projections: int = 64) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (StepJEPA / LeJEPA) preventing collapse."""
    x = z.reshape(-1, z.shape[-1]).float()
    if x.shape[0] < 4:
        return torch.zeros((), device=z.device, dtype=torch.float32)
    z_norm = F.layer_norm(x, (x.shape[-1],))
    dirs = F.normalize(
        torch.randn(x.shape[-1], num_projections, device=x.device, dtype=torch.float32),
        dim=0,
    )
    proj = z_norm @ dirs
    mean_l = (proj.mean(dim=0) ** 2).mean()
    var_l = ((proj.var(dim=0, unbiased=False) - 1.0) ** 2).mean()
    skew_l = ((proj**3).mean(dim=0) ** 2).mean()
    kurt_l = (((proj**4).mean(dim=0) - 3.0) ** 2).mean()
    return mean_l + var_l + 0.1 * (skew_l + kurt_l)


def tangent_hybrid_loss(
    pred_m: torch.Tensor,
    target_dz: torch.Tensor,
    w_cos: float = 1.0,
    w_l1: float = 1.0,
    w_norm: float = 0.5,
    w_cka: float = 0.5,
    w_pair: float = 0.5,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """`open_solved_jepa` tangent-space hybrid loss on `[N, D]` tangent vectors.

    Aligns predicted tangent vectors `pred_m` to block displacements `target_dz` in:
      - direction (`1 - cos`, masked by `dz_norm > 1e-4`),
      - L1 vector alignment (`smooth_l1`, `beta=0.05`),
      - velocity magnitude (`smooth_l1` on norms, `beta=0.05`),
      - relational Gram geometry (`1 - linear_cka`),
      - shifted pairwise tangent differences (`pm - roll(pm, 1)`).
    """
    pm = pred_m.reshape(-1, pred_m.shape[-1]).float()
    dz = target_dz.reshape(-1, target_dz.shape[-1]).float()
    if pm.shape[0] < 2:
        zero = torch.zeros((), device=pm.device, dtype=torch.float32)
        return {"total": zero, "cos": zero, "l1": zero, "norm": zero, "cka": zero, "pair": zero, "mean_cos": zero}

    dz_norm = dz.norm(dim=-1)
    pm_norm = pm.norm(dim=-1)
    valid = dz_norm > 1e-4

    if valid.any():
        cos_sim = F.cosine_similarity(pm[valid], dz[valid], dim=-1, eps=eps)
        loss_cos = (1.0 - cos_sim).mean()
        mean_cos = cos_sim.mean().detach()
    else:
        loss_cos = pm.sum() * 0.0
        mean_cos = torch.zeros((), device=pm.device, dtype=torch.float32)

    loss_l1 = F.smooth_l1_loss(pm, dz, beta=0.05)
    loss_norm = F.smooth_l1_loss(pm_norm, dz_norm, beta=0.05)
    loss_cka = linear_cka_loss(pm, dz, eps=eps)

    # Shifted pairwise tangent difference alignment (O(N*D) instead of O(N^2*D))
    pm_diff = pm - torch.roll(pm, shifts=1, dims=0)
    dz_diff = dz - torch.roll(dz, shifts=1, dims=0)
    diff_valid = dz_diff.norm(dim=-1) > 1e-4
    if diff_valid.any():
        loss_pair = (1.0 - F.cosine_similarity(pm_diff[diff_valid], dz_diff[diff_valid], dim=-1, eps=eps)).mean()
    else:
        loss_pair = pm.sum() * 0.0

    total = w_cos * loss_cos + w_l1 * loss_l1 + w_norm * loss_norm + w_cka * loss_cka + w_pair * loss_pair
    return {
        "total": total,
        "cos": loss_cos.detach(),
        "l1": loss_l1.detach(),
        "norm": loss_norm.detach(),
        "cka": loss_cka.detach(),
        "pair": loss_pair.detach(),
        "mean_cos": mean_cos,
    }


class BlockLatentDeltaPredictor(nn.Module):
    """Tangent-bundle latent dynamics predictor attached at Qwen4's 10 Sparse Attention exits.

    Zero-init `gate` guarantees bitwise-identical base Qwen4-35B-A3B behavior at step 0.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        bottleneck_dim: int = 512,
        num_blocks: int = 10,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.bottleneck_dim = bottleneck_dim
        self.num_blocks = num_blocks

        self.block_embed = nn.Embedding(num_blocks, hidden_size)
        self.down = nn.Linear(hidden_size, bottleneck_dim, bias=False)
        self.transition = nn.Sequential(
            nn.SiLU(),
            nn.Linear(bottleneck_dim, bottleneck_dim, bias=False),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, hidden_size, bias=False),
        )
        # 4-slot interaction fusion: [z_curr, delta_z, z_curr * delta_z, z_curr - delta_z]
        self.fusion = nn.Linear(hidden_size * 4, hidden_size, bias=False)
        self.norm = nn.RMSNorm(hidden_size)
        # Zero-init gate guarantees exact base Qwen4-35B-A3B behavior at step 0
        self.gate = nn.Parameter(torch.zeros(1, 1, hidden_size))

    def forward(self, z_curr: torch.Tensor, block_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        b_vec = self.block_embed.weight[block_idx].view(1, 1, -1).to(dtype=z_curr.dtype)
        delta_z = self.transition(self.down(z_curr + b_vec))
        slots = torch.cat(
            [z_curr, delta_z, z_curr * delta_z, z_curr - delta_z],
            dim=-1,
        )
        fused = self.norm(self.fusion(slots))
        z_next = z_curr + self.gate.to(dtype=z_curr.dtype) * fused
        return z_next, delta_z


class ContrastiveBlockTangentPredictor(nn.Module):
    """`open_solved_jepa`-inspired contrastive tangent-bundle predictor for Qwen4 blocks.

    Decouples the shared problem locus `e_locus` (mean-pooled prompt latent at block 0)
    from a strictly bias-free odd-symmetric outcome polarity fiber `polarity in {-1, +1}`:

        m_hat_b(sg(z_b), e_locus, polarity) = m_base(sg(z_b), e_locus, b)
                                            + polarity * m_contrast(sg(z_b), e_locus, b)

    where:
      - `m_base` captures the shared base block transition common to all rollouts on the prompt,
      - `m_contrast` captures the odd-symmetric winning (+1) vs failing (-1) tangent direction
        in `T_{z_b} M_z`, trained contrastively on verified pass/fail trajectories of the same
        problem distribution using `tangent_hybrid_loss`.

    At test time, `score_trajectory(...)` computes the multi-block cosine margin:
        cos(actual_dz_b, m_hat(+1)) - cos(actual_dz_b, m_hat(-1))
    averaged across all 9 block boundaries — giving a zero-execution geometric trajectory score!
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        bottleneck_dim: int = 512,
        fiber_rank: int = 16,
        num_blocks: int = 10,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.bottleneck_dim = bottleneck_dim
        self.fiber_rank = fiber_rank
        self.num_blocks = num_blocks

        self.block_embed = nn.Embedding(num_blocks, bottleneck_dim)
        self.state_proj = nn.Sequential(
            nn.RMSNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_dim, bias=False),
        )
        self.locus_proj = nn.Sequential(
            nn.RMSNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_dim, bias=False),
        )
        # Shared base tangent field m_base(sg(z_b), e_locus, b)
        self.base_net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(bottleneck_dim, bottleneck_dim, bias=False),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, hidden_size, bias=False),
        )
        # Contrastive Jacobian-fiber morphism: J_psi(sg(z_b), e_locus, b) @ v_dir(polarity)
        # Low-rank factorized: J_down [B, S, fiber_rank] * v_dir -> J_up [B, S, hidden_size]
        self.contrast_down = nn.Sequential(
            nn.SiLU(),
            nn.Linear(bottleneck_dim, bottleneck_dim, bias=False),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, fiber_rank, bias=False),
        )
        # Strictly bias-free odd-symmetric fiber map: f(-p) == -f(p)
        self.fiber_dir = nn.Linear(1, fiber_rank, bias=False)
        self.contrast_up = nn.Linear(fiber_rank, hidden_size, bias=False)

    def predict_components(
        self,
        z_curr: torch.Tensor,
        e_locus: torch.Tensor,
        block_idx: int,
        detach_state: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(m_base, m_contrast)` in BF16/FP32 with strict `sg(z_curr)` by default."""
        z_in = z_curr.detach() if detach_state else z_curr
        loc_in = e_locus.detach() if detach_state else e_locus
        # Broadcast locus (B, 1, D) to (B, S, D)
        if loc_in.ndim == 2:
            loc_in = loc_in.unsqueeze(1)
        b_vec = self.block_embed.weight[block_idx].view(1, 1, -1).to(dtype=z_in.dtype)

        cond = self.state_proj(z_in) + self.locus_proj(loc_in) + b_vec
        m_base = self.base_net(cond)

        # Bias-free odd-symmetric fiber for polarity = +1
        p_pos = torch.ones((1, 1, 1), device=z_in.device, dtype=z_in.dtype)
        v_pos = F.normalize(self.fiber_dir(p_pos).float(), dim=-1, eps=1e-6).to(dtype=z_in.dtype)
        jac_coeff = self.contrast_down(cond)  # (B, S, fiber_rank)
        m_contrast = self.contrast_up(jac_coeff * v_pos)
        return m_base, m_contrast

    def forward(
        self,
        z_curr: torch.Tensor,
        e_locus: torch.Tensor,
        block_idx: int,
        polarity: float = 1.0,
        detach_state: bool = True,
    ) -> torch.Tensor:
        m_base, m_contrast = self.predict_components(z_curr, e_locus, block_idx, detach_state=detach_state)
        return m_base + float(polarity) * m_contrast

    @torch.no_grad()
    def score_trajectory(
        self,
        z_blocks: Sequence[torch.Tensor],
        prompt_mask: torch.Tensor,
        comp_mask: torch.Tensor,
    ) -> Tuple[float, float]:
        """Score a rollout trajectory purely geometrically across all 9 block transitions.

        Returns:
            `(contrast_margin, pos_cos)`:
              - `contrast_margin`: mean over blocks of `cos(dz_b, m_hat(+1)) - cos(dz_b, m_hat(-1))`
              - `pos_cos`: mean over blocks of `cos(dz_b, m_hat(+1))`
        """
        pm = prompt_mask.to(device=z_blocks[0].device, dtype=z_blocks[0].dtype).unsqueeze(-1)
        e_locus = (z_blocks[0] * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)  # (B, D)

        margins = []
        pos_coss = []
        for b in range(len(z_blocks) - 1):
            dz = _flatten_valid(z_blocks[b + 1] - z_blocks[b], comp_mask)
            if dz.shape[0] < 2:
                continue
            valid = dz.norm(dim=-1) > 1e-4
            if not valid.any():
                continue
            m_base, m_con = self.predict_components(z_blocks[b], e_locus, b, detach_state=True)
            m_pos = _flatten_valid(m_base + m_con, comp_mask)[valid]
            m_neg = _flatten_valid(m_base - m_con, comp_mask)[valid]
            dz_v = dz[valid]
            c_pos = F.cosine_similarity(m_pos, dz_v, dim=-1, eps=1e-6).mean().item()
            c_neg = F.cosine_similarity(m_neg, dz_v, dim=-1, eps=1e-6).mean().item()
            margins.append(c_pos - c_neg)
            pos_coss.append(c_pos)

        if not margins:
            return 0.0, 0.0
        return float(sum(margins) / len(margins)), float(sum(pos_coss) / len(pos_coss))


class LatentTrajectoryVerifier(nn.Module):
    """Fast latent reward head scoring pooled block-9 hidden states before rollout completion."""

    def __init__(self, hidden_size: int = 2048):
        super().__init__()
        self.hidden_size = hidden_size
        self.head = nn.Sequential(
            nn.RMSNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 4),
            nn.SiLU(),
            nn.Linear(hidden_size // 4, 1),
        )

    def forward(self, pooled_z: torch.Tensor) -> torch.Tensor:
        return self.head(pooled_z).squeeze(-1)


def block_jepa_loss_detailed(
    pred_deltas: Sequence[torch.Tensor],
    target_deltas: Sequence[torch.Tensor],
    z_out_pred: torch.Tensor,
    z_out_target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    max_cdist_tokens: int = 256,
    sigreg_projections: int = 64,
) -> Dict[str, torch.Tensor]:
    """Compute Block JEPA loss + individual diagnostic components in FP32."""
    device = z_out_pred.device
    zero = torch.zeros((), device=device, dtype=torch.float32)

    cos_acc = zero
    norm_acc = zero
    pair_acc = zero
    n_blocks = max(len(pred_deltas), 1)

    for p_raw, t_raw in zip(pred_deltas, target_deltas):
        p_d = _flatten_valid(p_raw, mask)
        t_d = _flatten_valid(t_raw, mask)
        if p_d.shape[0] == 0:
            continue

        valid = t_d.norm(dim=-1) > 1e-4
        if valid.any():
            cos_l = (1.0 - F.cosine_similarity(p_d[valid], t_d[valid], dim=-1, eps=1e-8)).mean()
        else:
            cos_l = zero
        norm_l = F.smooth_l1_loss(p_d.norm(dim=-1), t_d.norm(dim=-1), beta=0.05)

        if p_d.shape[0] > max_cdist_tokens:
            idx = torch.linspace(0, p_d.shape[0] - 1, max_cdist_tokens, device=device).long()
            p_sub = p_d[idx]
            t_sub = t_d[idx]
        else:
            p_sub = p_d
            t_sub = t_d
        p_dist = torch.cdist(p_sub, p_sub, p=2)
        t_dist = torch.cdist(t_sub, t_sub, p=2)
        pair_l = F.smooth_l1_loss(p_dist, t_dist, beta=0.05)

        cos_acc = cos_acc + cos_l / n_blocks
        norm_acc = norm_acc + norm_l / n_blocks
        pair_acc = pair_acc + pair_l / n_blocks

    z_p = _flatten_valid(z_out_pred, mask)
    z_t = _flatten_valid(z_out_target, mask)
    cka_l = linear_cka_loss(z_p, z_t)
    reg_l = sigreg_loss(z_p, num_projections=sigreg_projections)

    delta_total = cos_acc + 0.5 * norm_acc + 0.25 * pair_acc
    total = delta_total + 0.5 * cka_l + 0.1 * reg_l
    return {
        "total": total,
        "cos": cos_acc.detach(),
        "norm": norm_acc.detach(),
        "pair": pair_acc.detach(),
        "cka": cka_l.detach(),
        "sigreg": reg_l.detach(),
    }


def block_jepa_loss(
    pred_deltas: Sequence[torch.Tensor],
    target_deltas: Sequence[torch.Tensor],
    z_out_pred: torch.Tensor,
    z_out_target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    max_cdist_tokens: int = 256,
) -> torch.Tensor:
    """Scalar Block JEPA loss matching the runbook specification."""
    return block_jepa_loss_detailed(
        pred_deltas=pred_deltas,
        target_deltas=target_deltas,
        z_out_pred=z_out_pred,
        z_out_target=z_out_target,
        mask=mask,
        max_cdist_tokens=max_cdist_tokens,
    )["total"]


class Qwen4BlockJepaController:
    """Attaches block-exit hooks to Qwen4's 10 Sparse Attention exits (`layers 3, 7, ..., 39`).

    Supports:
      - Capture-only mode (`predictor=None` or `inject=False`): captures canonical 2048-dim
        stream-averaged block latents `z_0 .. z_9` with zero residual perturbation.
      - Optional gated injection mode (`predictor=BlockLatentDeltaPredictor`, `inject=True`).
    """

    def __init__(
        self,
        model: nn.Module,
        predictor: Optional[BlockLatentDeltaPredictor] = None,
        block_exit_layers: Sequence[int] = BLOCK_EXIT_LAYERS,
        hc_count: int = 4,
        hidden_size: int = 2048,
        inject: bool = True,
    ):
        self.model = model
        self.predictor = predictor
        self.block_exit_layers = tuple(block_exit_layers)
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.inject = inject and (predictor is not None)

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._recording: bool = False
        self.captured_z: Dict[int, torch.Tensor] = {}
        self.captured_z_next: Dict[int, torch.Tensor] = {}
        self.captured_delta: Dict[int, torch.Tensor] = {}

    def _get_decoder_layers(self) -> nn.ModuleList:
        m = self.model
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            m = m.base_model.model
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            return m.model.layers
        if hasattr(m, "layers"):
            return m.layers
        raise AttributeError(f"Cannot locate Qwen4 decoder layers on {type(self.model)}")

    def attach(self) -> "Qwen4BlockJepaController":
        self.detach()
        layers = self._get_decoder_layers()
        for block_idx, layer_idx in enumerate(self.block_exit_layers):
            layer = layers[layer_idx]
            handle = layer.register_forward_hook(self._make_hook(block_idx))
            self._handles.append(handle)
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear()

    def clear(self) -> None:
        self.captured_z.clear()
        self.captured_z_next.clear()
        self.captured_delta.clear()

    @contextmanager
    def record(self):
        self.clear()
        self._recording = True
        try:
            yield self
        finally:
            self._recording = False

    def _make_hook(self, block_idx: int):
        hc = self.hc_count
        hid = self.hidden_size

        def hook(_module, _inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output

            if h.shape[-1] == hc * hid:
                z_b = h.unflatten(-1, (hc, hid)).mean(dim=-2)
                is_hc = True
            else:
                z_b = h
                is_hc = False

            if self.predictor is None:
                if self._recording:
                    self.captured_z[block_idx] = z_b
                return output

            z_next, delta_z = self.predictor(z_b, block_idx)

            if self._recording:
                self.captured_z[block_idx] = z_b
                self.captured_z_next[block_idx] = z_next
                self.captured_delta[block_idx] = delta_z

            if not self.inject:
                return output

            resid = z_next - z_b
            if is_hc:
                h_out = h + resid.unsqueeze(-2).expand(-1, -1, hc, -1).flatten(-2)
            else:
                h_out = h + resid

            if is_tuple:
                return (h_out, *output[1:])
            return h_out

        return hook

    def get_block_latents(self, detach: bool = True) -> List[torch.Tensor]:
        num_blocks = len(self.block_exit_layers)
        if len(self.captured_z) != num_blocks:
            raise RuntimeError(f"Expected {num_blocks} captured blocks, got {len(self.captured_z)}")
        return [self.captured_z[b].detach() if detach else self.captured_z[b] for b in range(num_blocks)]

    def compute_jepa_loss(
        self,
        mask: Optional[torch.Tensor] = None,
        max_cdist_tokens: int = 256,
        detach_targets: bool = True,
    ) -> Dict[str, torch.Tensor]:
        num_blocks = len(self.block_exit_layers)
        if len(self.captured_z) != num_blocks:
            raise RuntimeError(
                f"Expected {num_blocks} captured block exits, got {len(self.captured_z)}. "
                "Wrap the forward call in `with controller.record():`."
            )

        pred_deltas = []
        target_deltas = []
        for b in range(num_blocks - 1):
            pred_deltas.append(self.captured_delta[b])
            td = self.captured_z[b + 1] - self.captured_z[b]
            target_deltas.append(td.detach() if detach_targets else td)

        z_out_pred = self.captured_z[num_blocks - 2].detach() + self.captured_delta[num_blocks - 2]
        z_out_target = (
            self.captured_z[num_blocks - 1].detach()
            if detach_targets
            else self.captured_z[num_blocks - 1]
        )

        return block_jepa_loss_detailed(
            pred_deltas=pred_deltas,
            target_deltas=target_deltas,
            z_out_pred=z_out_pred,
            z_out_target=z_out_target,
            mask=mask,
            max_cdist_tokens=max_cdist_tokens,
        )

    def pooled_final_latent(self, mask: Optional[torch.Tensor] = None, detach: bool = False) -> torch.Tensor:
        """Mean-pool block-9 hidden states `(B, S, D)` -> `(B, D)` for `LatentTrajectoryVerifier`."""
        last_idx = len(self.block_exit_layers) - 1
        z_last = self.captured_z[last_idx].detach() if detach else self.captured_z[last_idx]
        if mask is None:
            return z_last.mean(dim=1)
        m = mask.to(device=z_last.device, dtype=z_last.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp_min(1.0)
        return (z_last * m).sum(dim=1) / denom
