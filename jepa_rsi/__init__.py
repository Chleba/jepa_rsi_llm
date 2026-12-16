"""Latent-Space JEPA + Verifiable RSI for Qwen4-35B-A3B on a single RTX 5090."""

from .qwen4_block_jepa import (
    BLOCK_EXIT_LAYERS,
    BlockLatentDeltaPredictor,
    LatentTrajectoryVerifier,
    Qwen4BlockJepaController,
    block_jepa_loss,
    block_jepa_loss_detailed,
    linear_cka_loss,
    sigreg_loss,
)

__all__ = [
    "BLOCK_EXIT_LAYERS",
    "BlockLatentDeltaPredictor",
    "LatentTrajectoryVerifier",
    "Qwen4BlockJepaController",
    "block_jepa_loss",
    "block_jepa_loss_detailed",
    "linear_cka_loss",
    "sigreg_loss",
]
