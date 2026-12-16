"""v4 Prototype: Mid-Layer Invariant Verifier & INTACT-JEPA Reasoning-Step / Self-Repair Operator.

Directly implements the architecture specified in `runbooks/v4_intact_jepa_prototype_plan.md`,
combining:
  1. `EppsPulleySIGReg`: Exact characteristic-function isotropic Gaussian regularizer from
     `zju3dv/INTACT-JEPA` (arXiv:2607.26056, 17 knots x 1,024 random projections).
  2. `MidLayerInvariantVerifier`: Pools Qwen4's mid-network semantic peak (`Blocks 4, 5, 6` =
     Layers 19, 23, 27, where Experiment 1 measured +0.127 Math AUROC over Layer 39 and a
     >20-sigma cross-domain mean-shift alignment `cos = +0.448`), trained with cross-domain
     shift-cosine invariance + `EppsPulleySIGReg`.
  3. `IntactReasoningOperator`: Temporal reasoning-step & self-repair world model using INTACT's
     isomorphic 4-slot dual-intent grammar `[z_t, m_t, z_t * m_t, A(a_{t-1})]` shared across
     both `m_local = z_{t+1} - z_t` and `m_goal = sg(z_solved) - z_t` with NO pointwise
     `||m_goal - m_local||_2` collapse penalty (Conditional Action Quotient).

All modules enforce strict `detach_state=True` (`sg(z)`) on backbone representations so auxiliary
gradients never corrupt Qwen4's residual stream.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MID_BLOCKS: Tuple[int, ...] = (4, 5, 6)  # Qwen4 layers 19, 23, 27

# Deterministic 8-action reasoning & self-repair vocabulary (no LLM judge required)
ACTION_NAMES: Tuple[str, ...] = (
    "START_BOUNDARY",              # 0: INTACT boundary-aware initial previous-action slot
    "DECOMPOSE_PLAN",              # 1: Problem restatement / subproblem breakdown
    "ALGEBRA_OR_ALGO_DERIVE",      # 2: Core equation derivation / algorithmic logic
    "EDGE_CASE_CHECK",             # 3: Boundary, complexity, or counterexample check
    "WRITE_SOLUTION",              # 4: Final code block or \boxed{...} emission
    "REPAIR_SYNTAX_OR_RUNTIME",    # 5: Fixing SyntaxError / runtime / timeout errors
    "REPAIR_LOGIC_OR_WRONG_ANSWER",# 6: Fixing wrong_answer / assertion / math mismatch
    "VERIFY_AND_CONCLUDE",         # 7: Final sanity verification before </think>
)
NUM_ACTIONS: int = len(ACTION_NAMES)


def label_reasoning_step(text: str, is_final_answer: bool = False, prev_error: str = "") -> int:
    """Deterministically map a reasoning segment or repair step into `0..7`."""
    if is_final_answer:
        return 4  # WRITE_SOLUTION
    low = text.lower()
    if prev_error:
        err_l = prev_error.lower()
        if any(k in err_l for k in ("syntax", "indent", "runtime", "timeout", "nameerror", "typeerror", "indexerror")):
            return 5  # REPAIR_SYNTAX_OR_RUNTIME
        return 6  # REPAIR_LOGIC_OR_WRONG_ANSWER
    if any(k in low for k in ("edge case", "corner case", "boundary", "empty", "zero", "overflow", "time complexity", "o(n")):
        return 3  # EDGE_CASE_CHECK
    if any(k in low for k in ("let's verify", "double check", "sanity check", "matches", "therefore the final", "so the answer is", "checks out")):
        return 7  # VERIFY_AND_CONCLUDE
    if any(k in low for k in ("we need to", "the problem asks", "break this down", "subproblem", "approach:", "plan:", "first,")):
        return 1  # DECOMPOSE_PLAN
    return 2  # ALGEBRA_OR_ALGO_DERIVE


def segment_reasoning_trace(completion: str, max_steps: int = 6) -> List[Tuple[str, int]]:
    """Split a `<think>...</think>answer` trace into `2..max_steps` `(segment_text, action_id)` pairs."""
    end_tag = "</think>"
    if end_tag in completion:
        idx = completion.rfind(end_tag)
        think_body = completion[:idx].replace("<think>", "").strip()
        answer_body = completion[idx + len(end_tag) :].strip()
    else:
        think_body = completion.replace("<think>", "").strip()
        answer_body = ""

    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", think_body) if p.strip()]
    if not raw_paras and think_body:
        raw_paras = [think_body]

    # Merge tiny fragments or compress to at most `max_steps - 1` think steps
    max_think = max(1, max_steps - (1 if answer_body else 0))
    if len(raw_paras) > max_think:
        # Evenly group paragraphs into `max_think` contiguous chunks
        grouped: List[str] = []
        n = len(raw_paras)
        for g in range(max_think):
            s = (g * n) // max_think
            e = ((g + 1) * n) // max_think
            grouped.append("\n\n".join(raw_paras[s:e]))
        raw_paras = grouped

    steps: List[Tuple[str, int]] = []
    for p in raw_paras:
        steps.append((p, label_reasoning_step(p, is_final_answer=False)))
    if answer_body:
        steps.append((answer_body, 4))  # WRITE_SOLUTION
    return steps


class EppsPulleySIGReg(nn.Module):
    """Exact Epps-Pulley characteristic-function SIGReg from `zju3dv/INTACT-JEPA`."""

    def __init__(self, knots: int = 17, num_proj: int = 1024, normalize: bool = True) -> None:
        super().__init__()
        self.num_proj = num_proj
        self.normalize = normalize
        t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
        dt = 3.0 / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        x = proj.reshape(-1, proj.shape[-1]).float()
        if x.shape[0] < 4:
            return torch.zeros((), device=proj.device, dtype=torch.float32)
        if self.normalize:
            x = (x - x.mean(dim=0, keepdim=True)) / x.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-5)
        dirs = torch.randn(x.shape[-1], self.num_proj, device=x.device, dtype=torch.float32)
        dirs = dirs / dirs.norm(p=2, dim=0, keepdim=True).clamp_min(1e-8)
        # (N, P, K)
        x_t = (x @ dirs).unsqueeze(-1) * self.t.to(device=x.device)
        err = (x_t.cos().mean(dim=0) - self.phi.to(device=x.device)).square() + x_t.sin().mean(dim=0).square()
        stat = (err @ self.weights.to(device=x.device)) * x.shape[0]
        return stat.mean()


class MidLayerInvariantVerifier(nn.Module):
    """Mid-layer (`Blocks 4, 5, 6` = Layers 19, 23, 27) trajectory verifier with invariance bottleneck."""

    def __init__(
        self,
        hidden_size: int = 2048,
        blocks: Sequence[int] = MID_BLOCKS,
        bottleneck_dim: int = 512,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.blocks = tuple(blocks)
        self.bottleneck_dim = bottleneck_dim
        n_blk = len(self.blocks)

        self.block_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(n_blk)])
        self.layer_logits = nn.Parameter(torch.zeros(n_blk))
        # Combines learned weighted-sum + full concat projection into shared invariant bottleneck
        self.encoder = nn.Sequential(
            nn.Linear(hidden_size * (n_blk + 1), bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
        )
        self.head = nn.Linear(bottleneck_dim, 1)

    def encode_mid(self, z_mid: torch.Tensor, detach_state: bool = True) -> torch.Tensor:
        """Map `z_mid` of shape `(B, len(blocks), H)` -> invariant bottleneck `h` `(B, bottleneck_dim)`."""
        z = z_mid.detach() if detach_state else z_mid
        normed = [self.block_norms[i](z[:, i, :]) for i in range(len(self.blocks))]
        stacked = torch.stack(normed, dim=1)  # (B, K, H)
        w = F.softmax(self.layer_logits, dim=0).view(1, -1, 1)
        wsum = (stacked * w).sum(dim=1)  # (B, H)
        feat = torch.cat([wsum] + normed, dim=-1)  # (B, (K+1)*H)
        return self.encoder(feat)

    def forward(
        self,
        z_mid: torch.Tensor,
        detach_state: bool = True,
        return_hidden: bool = False,
    ):
        h = self.encode_mid(z_mid, detach_state=detach_state)
        logit = self.head(h).squeeze(-1)
        if return_hidden:
            return logit, h
        return logit


def cross_domain_shift_invariance_loss(
    h: torch.Tensor,
    y: torch.Tensor,
    domain_ids: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Align `(mu_pass - mu_fail)` bottleneck directions across domains (`0=code`, `1=math`, ...)."""
    shifts: List[torch.Tensor] = []
    for dom in torch.unique(domain_ids).tolist():
        m_pos = (domain_ids == dom) & (y > 0.5)
        m_neg = (domain_ids == dom) & (y <= 0.5)
        if int(m_pos.sum().item()) >= 2 and int(m_neg.sum().item()) >= 2:
            sh = h[m_pos].mean(dim=0) - h[m_neg].mean(dim=0)
            shifts.append(sh)
    if len(shifts) < 2:
        return torch.zeros((), device=h.device, dtype=torch.float32)

    loss = torch.zeros((), device=h.device, dtype=torch.float32)
    n_pairs = 0
    for i in range(len(shifts)):
        for j in range(i + 1, len(shifts)):
            cos = F.cosine_similarity(shifts[i].float().unsqueeze(0), shifts[j].float().unsqueeze(0), eps=eps)
            loss = loss + (1.0 - cos).squeeze(0)
            n_pairs += 1
    return loss / max(n_pairs, 1)


class IntactReasoningOperator(nn.Module):
    """INTACT-JEPA isomorphic 4-slot reasoning-step & self-repair world model.

    Maps detached Qwen4 mid-layer step latents `[z4, z5, z6]` -> `z_t in R^{d_z}`, then jointly trains:
      1. Forward latent predictor `F_psi(z_t, A(a_t)) -> z_hat_{t+1}`
      2. Shared 4-slot Intent Operator `G_eta([z_t, m_t, z_t * m_t, A(a_{t-1})]) -> logits(a_t)`
         evaluated identically on:
           - `m_local = z_{t+1} - z_t` (attached to `z_t, z_{t+1}`)
           - `m_goal  = sg(z_solved) - z_t` (`z_t` attached, `z_solved` detached; NO `||m_goal - m_local||_2`!)
      3. `EppsPulleySIGReg` preventing bottleneck collapse.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        blocks: Sequence[int] = MID_BLOCKS,
        latent_dim: int = 512,
        action_emb_dim: int = 128,
        num_actions: int = NUM_ACTIONS,
        actor_hidden: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.blocks = tuple(blocks)
        self.latent_dim = latent_dim
        self.action_emb_dim = action_emb_dim
        self.num_actions = num_actions

        in_dim = hidden_size * len(self.blocks)
        self.state_encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.action_embed = nn.Embedding(num_actions, action_emb_dim)

        # Forward predictor F_psi(z_t, A(a_t)) -> residual delta_z
        self.forward_pred = nn.Sequential(
            nn.LayerNorm(latent_dim + action_emb_dim),
            nn.Linear(latent_dim + action_emb_dim, actor_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(actor_hidden, latent_dim),
        )

        # INTACT exact 4-slot Intent-to-Action Operator: [z_t, m_t, z_t * m_t, A(a_{t-1})]
        slot_dim = 3 * latent_dim + action_emb_dim
        self.intent_actor = nn.Sequential(
            nn.Linear(slot_dim, actor_hidden),
            nn.LayerNorm(actor_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(actor_hidden, actor_hidden),
            nn.LayerNorm(actor_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(actor_hidden, num_actions),
        )
        # Optional repairability / goal-reachability head on `[z_t, m_goal]`
        self.sigreg = EppsPulleySIGReg(knots=17, num_proj=1024, normalize=True)

    def encode_state(self, z_mid: torch.Tensor, detach_backbone: bool = True) -> torch.Tensor:
        """`z_mid`: `(..., len(blocks), H)` -> `z`: `(..., latent_dim)`."""
        x = z_mid.detach() if detach_backbone else z_mid
        x = x.reshape(*x.shape[:-2], len(self.blocks) * self.hidden_size)
        return self.state_encoder(x)

    def predict_next(self, z_t: torch.Tensor, action_ids: torch.Tensor) -> torch.Tensor:
        a_emb = self.action_embed(action_ids)
        return z_t + self.forward_pred(torch.cat([z_t, a_emb], dim=-1))

    def intent_logits(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        prev_action_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Exact INTACT 4-slot grammar `[z_t, m_t, z_t * m_t, A(a_{t-1})]`."""
        prev_emb = self.action_embed(prev_action_ids)
        slots = torch.cat([z_t, m_t, z_t * m_t, prev_emb], dim=-1)
        return self.intent_actor(slots)

    def intact_loss(
        self,
        z_t: torch.Tensor,
        z_next: torch.Tensor,
        z_goal: torch.Tensor,
        prev_action_ids: torch.Tensor,
        target_action_ids: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
        w_forward: float = 1.0,
        w_sigreg: float = 0.02,
        w_local: float = 0.10,
        w_goal: float = 0.05,
    ) -> Dict[str, torch.Tensor]:
        """Exact INTACT dual-intent + forward + Epps-Pulley SIGReg objective."""
        # 1. Forward prediction loss (stop-grad on target z_next for stability)
        z_hat_next = self.predict_next(z_t, target_action_ids)
        l_fwd = F.mse_loss(z_hat_next.float(), z_next.detach().float())
        fwd_cos = F.cosine_similarity(z_hat_next.float(), z_next.detach().float(), dim=-1).mean().detach()

        # 2. Epps-Pulley SIGReg on bottleneck latents
        l_sig = self.sigreg(torch.cat([z_t, z_next], dim=0))

        # 3. Isomorphic dual-intent calls (exact INTACT gradient contract!)
        m_local = z_next - z_t                   # current & successor attached
        m_goal = z_goal.detach() - z_t           # current attached, future goal detached!
        logits_local = self.intent_logits(z_t, m_local, prev_action_ids)
        logits_goal = self.intent_logits(z_t, m_goal, prev_action_ids)

        l_local = F.cross_entropy(logits_local.float(), target_action_ids, weight=class_weights)
        l_goal = F.cross_entropy(logits_goal.float(), target_action_ids, weight=class_weights)

        total = w_forward * l_fwd + w_sigreg * l_sig + w_local * l_local + w_goal * l_goal
        return {
            "total": total,
            "forward": l_fwd.detach(),
            "fwd_cos": fwd_cos,
            "sigreg": l_sig.detach(),
            "local_ce": l_local.detach(),
            "goal_ce": l_goal.detach(),
            "local_acc": (logits_local.argmax(dim=-1) == target_action_ids).float().mean().detach(),
            "goal_acc": (logits_goal.argmax(dim=-1) == target_action_ids).float().mean().detach(),
        }
