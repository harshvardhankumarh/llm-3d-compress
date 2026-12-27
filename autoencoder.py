"""Clean residual autoencoder definition for LLM weight compression.

Modify `WeightAutoencoder` (`encode` and `decode`) for your research.
No external transforms, normalization buffers, or STE quantization.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class AEConfig:
    """Configuration for WeightAutoencoder and multi-epoch layer training."""

    block_size: int = 32
    latent_dim: int = 8
    hidden_dim: int = 64
    epochs: int = 15
    batch_size: int = 4096
    lr: float = 1e-4
    max_batches_per_layer: int | None = None
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        # "v_proj",
        # "o_proj",
        # "gate_proj",
        # "up_proj",
        # "down_proj",
    )
    skip_modules: tuple[str, ...] = ("lm_head",)


class WeightAutoencoder(nn.Module):
    """Simple residual MLP autoencoder mapping (N, block_size) <-> (N, latent_dim)."""

    def __init__(self, cfg: AEConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.encoder = nn.Sequential(
            nn.Linear(cfg.block_size, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.latent_dim),
            nn.GELU(),
            nn.Linear(cfg.latent_dim, cfg.latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.latent_dim),
            nn.GELU(),
            nn.Linear(cfg.latent_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.block_size),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode (N, block_size) weight blocks into (N, latent_dim) vectors."""
        x_f32 = x.to(torch.float32) * 100
        return self.encoder(x_f32)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode (N, latent_dim) vectors back into (N, block_size) weight blocks."""
        z_f32 = z.to(torch.float32)
        return self.decoder(z_f32)/100

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))
