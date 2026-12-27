"""2D-tile Learned Split-Matrix Autoencoder for LLM weight compression.

Slices a weight matrix (out_features, in_features) into 2D tiles of shape
`(tile_h, tile_w)` (default 8x8 = 64 weights), encodes via a depthwise-separable
2D Conv + skip residual, quantizes per-tile latents (`int8` or `int4`), and
decodes with a two-stage split-matrix SiLU decoder (`8.0` MACs/weight).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AE2DConfig:
    """Configuration for the 2D-tile Transform-Coding Autoencoder."""

    tile_h: int = 8           # Patch height along out_features (must be even)
    tile_w: int = 8           # Patch width along in_features (must be even)
    latent_dim: int = 64      # Keep full 8x8=64 dim with quantized latents to avoid ~3 dB PCA ceiling
    latent_bits: int = 8      # Bit-width for stored latents: 8 (int8, 8.25 bpw), 4 (int4, 4.25 bpw), or 16 (fp16)
    channels: int = 8         # Base Conv2d channel width (c1=8, c2=16)
    weight_scale: float = 25.0  # Rescale ~0.02 weights into active SiLU range (~0.5)
    epochs: int = 15
    batch_size: int = 4096
    lr: float = 1e-3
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


def reshape_weight_to_tiles_2d(
    weight: torch.Tensor,
    tile_h: int,
    tile_w: int,
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
    """Pad a 2D weight matrix and split it into 2D tiles of shape (N, tile_h, tile_w)."""
    out_features, in_features = weight.shape

    pad_h = (tile_h - (out_features % tile_h)) % tile_h
    pad_w = (tile_w - (in_features % tile_w)) % tile_w
    w_pad = F.pad(weight, (0, pad_w, 0, pad_h)) if (pad_h > 0 or pad_w > 0) else weight

    padded_h, padded_w = w_pad.shape
    grid_h = padded_h // tile_h
    grid_w = padded_w // tile_w

    tiles = (
        w_pad.reshape(grid_h, tile_h, grid_w, tile_w)
        .permute(0, 2, 1, 3)  # -> (grid_h, grid_w, tile_h, tile_w)
        .reshape(-1, tile_h, tile_w)
    )
    return tiles, (out_features, in_features), (padded_h, padded_w)


def tiles_2d_to_weight(
    tiles: torch.Tensor,
    orig_shape: tuple[int, int],
    padded_shape: tuple[int, int],
) -> torch.Tensor:
    """Inverse of `reshape_weight_to_tiles_2d`: stitch (N, tile_h, tile_w) back into (out, in)."""
    tile_h, tile_w = tiles.shape[1], tiles.shape[2]
    padded_h, padded_w = padded_shape
    grid_h = padded_h // tile_h
    grid_w = padded_w // tile_w

    w_pad = (
        tiles.reshape(grid_h, grid_w, tile_h, tile_w)
        .permute(0, 2, 1, 3)  # -> (grid_h, tile_h, grid_w, tile_w)
        .reshape(padded_h, padded_w)
    )
    out_features, in_features = orig_shape
    return w_pad[:out_features, :in_features]


def _choose_split_groups(latent_dim: int, flat_dim: int) -> tuple[int, int]:
    """Choose `(g1, g2)` split-matrix group counts so stage1 -> shuffle -> stage2 stays lightweight."""
    if latent_dim == flat_dim and latent_dim % 4 == 0 and latent_dim >= 16:
        g = latent_dim // 4
        return g, g

    max_g2 = max(1, flat_dim // 8) if flat_dim >= 32 else max(1, flat_dim // 4)
    if latent_dim > max_g2 and math.gcd(latent_dim, flat_dim) >= 12 and flat_dim >= 64:
        max_g2 = flat_dim // 4

    common = math.gcd(latent_dim, flat_dim)
    g2 = 1
    for cand in range(min(common, max_g2), 0, -1):
        if common % cand == 0 and (latent_dim // cand >= 2 or cand == 1):
            g2 = cand
            break

    g1 = latent_dim // g2
    if g1 * g2 != latent_dim or g1 < 2 or (latent_dim // g1 > 8 and latent_dim >= 16):
        g1 = next(
            (d for d in range(min(latent_dim, 16), 0, -1) if latent_dim % d == 0 and 2 <= latent_dim // d <= 8),
            next((d for d in (4, 3, 2, 1) if latent_dim % d == 0), 1),
        )
    return g1, g2


class WeightAutoencoder2D(nn.Module):
    """2D Transform-Coding Autoencoder: depthwise-separable Conv2d encoder + split-matrix decoder."""

    def __init__(self, cfg: AE2DConfig) -> None:
        super().__init__()
        if cfg.tile_h % 2 != 0 or cfg.tile_w % 2 != 0:
            raise ValueError(f"tile_h and tile_w must be even, got ({cfg.tile_h}, {cfg.tile_w})")
        if cfg.latent_bits not in (4, 8, 16):
            raise ValueError(f"latent_bits must be 4, 8, or 16, got {cfg.latent_bits}")
        self.cfg = cfg

        flat_dim = cfg.tile_h * cfg.tile_w
        half_h, half_w = cfg.tile_h // 2, cfg.tile_w // 2
        c1, c2 = cfg.channels, cfg.channels * 2

        # --- Efficient Depthwise-Separable 2D Conv Encoder (offline compression) ---
        k2_h = 3 if half_h >= 3 else half_h
        k2_w = 3 if half_w >= 3 else half_w
        p2_h = 1 if k2_h == 3 else 0
        p2_w = 1 if k2_w == 3 else 0
        self.encoder_conv = nn.Sequential(
            # (N, 1, H, W) -> (N, c1, H/2, W/2)
            nn.Conv2d(1, c1, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            # Depthwise + pointwise 2D downsample: (N, c1, H/2, W/2) -> (N, c2, H/4, W/4)
            nn.Conv2d(c1, c1, kernel_size=(k2_h, k2_w), stride=2, padding=(p2_h, p2_w), groups=c1),
            nn.Conv2d(c1, c2, kernel_size=1),
            nn.SiLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, cfg.tile_h, cfg.tile_w)
            conv_flat_dim = self.encoder_conv(dummy).flatten(start_dim=1).shape[1]

        self.encoder_head = nn.Linear(conv_flat_dim, cfg.latent_dim)

        # --- Split-Matrix Nonlinear Decoder (fast inference, no Hadamard) ---
        self.g1, self.g2 = _choose_split_groups(cfg.latent_dim, flat_dim)
        self.dec_stage1 = nn.Conv1d(cfg.latent_dim, cfg.latent_dim, kernel_size=1, groups=self.g1)

        if cfg.latent_dim == flat_dim:
            self.encoder_skip: nn.Module | None = None
            self.dec_stage2 = nn.Conv1d(cfg.latent_dim, flat_dim, kernel_size=1, groups=self.g2)
            out_g = flat_dim // self.g2
            eye_block = torch.eye(out_g, out_g, dtype=torch.float32)
            with torch.no_grad():
                nn.init.normal_(self.encoder_head.weight, std=1e-4)
                nn.init.zeros_(self.encoder_head.bias)
                nn.init.normal_(self.dec_stage1.weight, std=1e-4)
                if self.dec_stage1.bias is not None:
                    nn.init.zeros_(self.dec_stage1.bias)
                self.dec_stage2.weight.copy_(eye_block.repeat(self.g2, 1).unsqueeze(-1))
                if self.dec_stage2.bias is not None:
                    self.dec_stage2.bias.zero_()
        else:
            self.encoder_skip = nn.Linear(flat_dim, cfg.latent_dim, bias=False)
            self.dec_stage2 = nn.Conv1d(cfg.latent_dim, flat_dim, kernel_size=1, groups=self.g2)
            if cfg.latent_dim < flat_dim and flat_dim % self.g2 == 0 and cfg.latent_dim % self.g2 == 0:
                in_g = cfg.latent_dim // self.g2
                out_g = flat_dim // self.g2
                eye_slice = torch.eye(out_g, in_g, dtype=torch.float32)
                with torch.no_grad():
                    self.encoder_skip.weight.zero_()
                    for b in range(self.g2):
                        self.encoder_skip.weight[b * in_g : (b + 1) * in_g, b * out_g : (b + 1) * out_g].copy_(eye_slice.t())
                    self.dec_stage2.weight.copy_(eye_slice.repeat(self.g2, 1).unsqueeze(-1))
                    if self.dec_stage2.bias is not None:
                        self.dec_stage2.bias.zero_()
                    nn.init.normal_(self.encoder_head.weight, std=1e-4)
                    nn.init.zeros_(self.encoder_head.bias)
                    nn.init.normal_(self.dec_stage1.weight, std=1e-4)
                    if self.dec_stage1.bias is not None:
                        nn.init.zeros_(self.dec_stage1.bias)

    def _quantize_latents_ste(self, z: torch.Tensor) -> torch.Tensor:
        """Simulate per-tile signed int8/int4 latent quantization with STE during training."""
        if self.cfg.latent_bits >= 16:
            return z
        qmax = (1 << (self.cfg.latent_bits - 1)) - 1  # 127 for int8, 7 for int4
        qmin = -(1 << (self.cfg.latent_bits - 1))     # -128 for int8, -8 for int4
        scale = z.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
        z_scaled = z / scale
        z_q = torch.clamp(torch.round(z_scaled), qmin, qmax)
        z_ste = z_scaled + (z_q - z_scaled).detach()
        return z_ste * scale

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Compress 2D weight tiles (N, tile_h, tile_w) into (N, latent_dim) vectors."""
        x_f32 = x.to(torch.float32) * self.cfg.weight_scale
        batch_size = x_f32.shape[0]
        if x_f32.dim() == 2:
            x_f32 = x_f32.reshape(batch_size, self.cfg.tile_h, self.cfg.tile_w)

        spatial_feats = self.encoder_conv(x_f32.unsqueeze(1)).flatten(start_dim=1)
        if self.encoder_skip is None:
            skip_z = x_f32.reshape(batch_size, -1)
        else:
            skip_z = self.encoder_skip(x_f32.reshape(batch_size, -1))
        return self.encoder_head(spatial_feats) + skip_z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct 2D tiles via split stage-1 matrices -> SiLU + cross-group mix -> stage-2."""
        z_f32 = z.to(torch.float32)
        batch_size = z_f32.shape[0]

        # Stage 1: g1 independent small matrices + SiLU nonlinearity
        nl = F.silu(self.dec_stage1(z_f32.unsqueeze(-1)).squeeze(-1))

        # Zero-MAC cross-group mixing so stage-2 blocks see non-linear features across groups
        if self.g1 * self.g2 == self.cfg.latent_dim:
            nl_mixed = nl.reshape(batch_size, self.g1, self.g2).transpose(1, 2).reshape(batch_size, -1)
        elif self.g1 >= 2 and self.cfg.latent_dim % self.g1 == 0:
            nl_mixed = nl.reshape(batch_size, self.g1, self.cfg.latent_dim // self.g1).transpose(1, 2).reshape(batch_size, -1)
        else:
            nl_mixed = torch.roll(nl, shifts=max(1, self.cfg.latent_dim // max(self.g1, 2)), dims=1)

        h = z_f32 + nl_mixed
        out_2d = self.dec_stage2(h.unsqueeze(-1)).squeeze(-1).reshape(batch_size, self.cfg.tile_h, self.cfg.tile_w)
        return out_2d / self.cfg.weight_scale

    def decoder_macs_per_weight(self) -> float:
        """Return exact dense decoder multiply-accumulate ops per reconstructed weight."""
        tile_area = self.cfg.tile_h * self.cfg.tile_w
        stage1_macs = (self.cfg.latent_dim * self.cfg.latent_dim) // self.g1
        stage2_macs = (self.cfg.latent_dim * tile_area) // self.g2
        return (stage1_macs + stage2_macs) / tile_area

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self._quantize_latents_ste(self.encode(x)))
