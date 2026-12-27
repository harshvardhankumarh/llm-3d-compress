"""Fast SIMD/SIMT 3D Cross-Layer Autoencoder (no Hadamard, no GroupRTN, no transcendentals in decode).

Pairs consecutive transformer layers (`depth=2`, `tile_h=8`, `tile_w=8` -> `128` dims)
and processes `(2 paired layers x 2 adjacent weights)` 4-element micro-blocks:
- Encoder (offline): `4 -> 32 -> 32 -> 4` MLP compressing 4-tuple outliers into 4-bit latents
- Decoder (online, 5.0 MACs/weight, 0 exp/LUT ops): odd quadratic de-compander
  `z + c * z * |z|` followed by a full-rank `4x4` `float4` SIMD linear projection.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


_LAYER_IDX_RE = re.compile(r"\.(\d+)\.")


@dataclass
class AE3DConfig:
    """Configuration for the fast 3D (2-layer pair) cross-layer autoencoder."""

    depth: int = 2              # Consecutive layers paired (or self-folds per single matrix)
    tile_h: int = 8             # Patch height along out_features (multiple of 4)
    tile_w: int = 8             # Patch width along in_features (multiple of 4)
    latent_dim: int = 128       # Full depth*tile_h*tile_w latent space with reduced bitwidth
    latent_bits: int = 4        # 16 (fp16), 8 (int8), 4 (int4), 3 (3-bit), or 2 (2-bit)
    scale_group_size: int = 64  # 1 float16 scale per 8x8 slice/fold (4.25 BPW at 4-bit)
    self_fold: bool = False     # True: fold each single matrix upon itself into depth slices
    fold_axis: str = "auto"     # Self-folding mode: "auto" (paired row+col), "row", or "col"
    use_compander: bool = True  # Odd quadratic de-compander z + c * z * |z| (ablatable)
    channels: int = 16          # Kept for config compatibility
    weight_scale: float = 1.0   # Initial value for per-layer learnable weight_scale (no RMS norm)
    num_groups: int = 1         # Number of projection groups (auto-deduced in train_autoencoder)
    epochs: int = 15
    batch_size: int = 512
    lr: float = 2e-3
    max_batches_per_layer: int | None = None
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    skip_modules: tuple[str, ...] = ("lm_head",)


def find_projection_layer_groups(
    model: nn.Module,
    group_size: int = 2,
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    skip_modules: tuple[str, ...] = ("lm_head",),
) -> list[tuple[str, list[tuple[str, nn.Linear]]]]:
    """Group consecutive layers of each projection type into chunks of `group_size` (default 2)."""
    by_proj: dict[str, list[tuple[int, str, nn.Linear]]] = {k: [] for k in target_modules}

    for idx_fallback, (name, mod) in enumerate(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if any(skip in name for skip in skip_modules):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in by_proj:
            continue
        m = _LAYER_IDX_RE.search(name + ".")
        layer_idx = int(m.group(1)) if m else idx_fallback
        by_proj[leaf].append((layer_idx, name, mod))

    grouped: list[tuple[str, list[tuple[str, nn.Linear]]]] = []
    for proj_key in target_modules:
        items = sorted(by_proj[proj_key], key=lambda item: (item[0], item[1]))
        for start in range(0, len(items), group_size):
            chunk = items[start : start + group_size]
            group_id = f"{proj_key}:layers_{chunk[0][0]}-{chunk[-1][0]}"
            grouped.append((group_id, [(name, mod) for _, name, mod in chunk]))
    return grouped


def _stack_n_to_cubes(
    mats: torch.Tensor,
    tile_h: int,
    tile_w: int,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Slice a (D, H, W) tensor into (N, D, tile_h, tile_w) 3D cubes."""
    depth, h, w = mats.shape
    pad_h = (tile_h - (h % tile_h)) % tile_h
    pad_w = (tile_w - (w % tile_w)) % tile_w
    padded = F.pad(mats, (0, pad_w, 0, pad_h)) if (pad_h > 0 or pad_w > 0) else mats
    ph, pw = padded.shape[1], padded.shape[2]
    gh, gw = ph // tile_h, pw // tile_w
    cubes = (
        padded.reshape(depth, gh, tile_h, gw, tile_w)
        .permute(1, 3, 0, 2, 4)
        .reshape(-1, depth, tile_h, tile_w)
    )
    return cubes, (ph, pw)


def _cubes_to_stack_n(
    cubes: torch.Tensor,
    orig_hw: tuple[int, int],
    padded_hw: tuple[int, int],
) -> torch.Tensor:
    """Inverse of `_stack_n_to_cubes`: stitch (N, D, tile_h, tile_w) back into (D, H, W)."""
    depth, th, tw = cubes.shape[1], cubes.shape[2], cubes.shape[3]
    ph, pw = padded_hw
    gh, gw = ph // th, pw // tw
    restored = (
        cubes.reshape(gh, gw, depth, th, tw)
        .permute(2, 0, 3, 1, 4)
        .reshape(depth, ph, pw)
    )
    return restored[:, : orig_hw[0], : orig_hw[1]]


def stack_layer_group_volumes(
    weights: Sequence[torch.Tensor],
    depth: int,
    tile_h: int,
    tile_w: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Stack up to `depth` raw weight matrices directly into `(N, depth, tile_h, tile_w)` cubes."""
    if not weights:
        raise ValueError("Cannot stack empty layer group.")
    if len(weights) > depth:
        raise ValueError(f"Group has {len(weights)} matrices, exceeding depth={depth}.")

    shapes = [list(w.shape) for w in weights]
    max_h = max(s[0] for s in shapes)
    max_w = max(s[1] for s in shapes)

    aligned = [
        F.pad(w, (0, max_w - w.shape[1], 0, max_h - w.shape[0]))
        if (w.shape[0] != max_h or w.shape[1] != max_w)
        else w
        for w in weights
    ]
    stack_k = torch.stack(aligned, dim=0)
    if len(weights) < depth:
        stack_k = F.pad(stack_k, (0, 0, 0, 0, 0, depth - len(weights)))

    cubes, padded_hw = _stack_n_to_cubes(stack_k, tile_h=tile_h, tile_w=tile_w)
    meta: dict[str, Any] = {
        "num_layers": len(weights),
        "depth": int(depth),
        "shapes": shapes,
        "max_hw": [int(max_h), int(max_w)],
        "padded_hw": list(padded_hw),
    }
    return cubes, meta


def unstack_layer_group_volumes(
    cubes: torch.Tensor,
    meta: dict[str, Any],
) -> list[torch.Tensor]:
    """Inverse of `stack_layer_group_volumes`: recover each layer matrix in the group."""
    num_layers = int(meta["num_layers"])
    shapes = meta["shapes"]
    max_hw = tuple(meta["max_hw"])
    padded_hw = tuple(meta["padded_hw"])

    full = _cubes_to_stack_n(cubes, (max_hw[0], max_hw[1]), (padded_hw[0], padded_hw[1]))
    return [full[i, : shapes[i][0], : shapes[i][1]] for i in range(num_layers)]


def _fold_grid(depth: int, fold_axis: str) -> tuple[int, int]:
    """Return `(grid_h, grid_w)` whose product is `depth` for `"row"` or `"col"` folding."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    if fold_axis == "row":
        return depth, 1
    if fold_axis == "col":
        return 1, depth
    raise ValueError(f"fold_axis must be 'row' or 'col', got {fold_axis!r}")


def fold_weight_matrix_to_cubes(
    weight: torch.Tensor,
    depth: int,
    tile_h: int,
    tile_w: int,
    fold_axis: str = "row",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Fold a single 2D matrix into `depth` depth-aligned slices and tile into 3D cubes."""
    orig_h, orig_w = int(weight.shape[0]), int(weight.shape[1])
    gh_fold, gw_fold = _fold_grid(depth, fold_axis)
    sub_h = math.ceil(orig_h / gh_fold)
    sub_w = math.ceil(orig_w / gw_fold)
    pad_h = gh_fold * sub_h - orig_h
    pad_w = gw_fold * sub_w - orig_w
    padded = F.pad(weight, (0, pad_w, 0, pad_h)) if (pad_h > 0 or pad_w > 0) else weight
    slices = padded.reshape(gh_fold, sub_h, gw_fold, sub_w).permute(0, 2, 1, 3).reshape(depth, sub_h, sub_w)
    cubes, padded_hw = _stack_n_to_cubes(slices, tile_h=tile_h, tile_w=tile_w)
    meta: dict[str, Any] = {
        "fold_axis": fold_axis,
        "depth": int(depth),
        "fold_grid": [int(gh_fold), int(gw_fold)],
        "orig_shape": [orig_h, orig_w],
        "sub_hw": [int(sub_h), int(sub_w)],
        "padded_hw": list(padded_hw),
    }
    return cubes, meta


def unfold_cubes_to_weight_matrix(
    cubes: torch.Tensor,
    meta: dict[str, Any],
) -> torch.Tensor:
    """Inverse of `fold_weight_matrix_to_cubes`: stitch folded slices back to `(orig_h, orig_w)`."""
    fold_axis = str(meta["fold_axis"])
    gh_fold, gw_fold = _fold_grid(int(meta["depth"]), fold_axis)
    sub_h, sub_w = (int(v) for v in meta["sub_hw"])
    orig_h, orig_w = (int(v) for v in meta["orig_shape"])
    padded_hw = (int(meta["padded_hw"][0]), int(meta["padded_hw"][1]))
    slices = _cubes_to_stack_n(cubes, (sub_h, sub_w), padded_hw)
    return (
        slices.reshape(gh_fold, gw_fold, sub_h, sub_w)
        .permute(0, 2, 1, 3)
        .reshape(gh_fold * sub_h, gw_fold * sub_w)[:orig_h, :orig_w]
    )


class WeightAutoencoder3D(nn.Module):
    """Learned 3D cross-layer autoencoder (`5.0` MACs/weight, 0 exp/transcendentals in decode)."""

    def __init__(self, cfg: AE3DConfig) -> None:
        super().__init__()
        if cfg.depth < 1 or cfg.tile_h % 4 != 0 or cfg.tile_w % 4 != 0:
            raise ValueError(
                f"depth must be >= 1 and tile_h, tile_w must be multiples of 4, "
                f"got ({cfg.depth}, {cfg.tile_h}, {cfg.tile_w})"
            )
        if cfg.latent_bits not in (2, 3, 4, 8, 16):
            raise ValueError(f"latent_bits must be 2, 3, 4, 8, or 16, got {cfg.latent_bits}")
        self.cfg = cfg
        self.num_groups = max(int(cfg.num_groups), 1)
        init_scale = max(float(cfg.weight_scale), 1e-4)
        self.log_weight_scale = nn.Parameter(
            torch.full((self.num_groups, cfg.depth), math.log(init_scale), dtype=torch.float32)
        )

        flat_dim = cfg.depth * cfg.tile_h * cfg.tile_w
        self.full_dim_mode = cfg.latent_dim == flat_dim
        self.paired_quad_layout = (
            cfg.depth >= 2 and cfg.depth % 2 == 0 and cfg.tile_w % 2 == 0
        )

        if self.full_dim_mode:
            # Shared 4-element (2 paired layers x 2 adjacent cols) micro-blocks:
            # bias=False keeps zero-mean weights centered (no DC offset inflating absmax scales).
            self.encoder = nn.Sequential(
                nn.Linear(4, 32, bias=False),
                nn.SiLU(),
                nn.Linear(32, 32, bias=False),
                nn.SiLU(),
                nn.Linear(32, 4, bias=False),
            )
            # Transcendental-free SIMD/SIMT decoder: odd quadratic de-compand (1 MAC) + 4x4 float4 matmul (4 MACs)
            if cfg.use_compander:
                self.dec_c: nn.Parameter | None = nn.Parameter(torch.zeros(4))
            else:
                self.register_parameter("dec_c", None)
            self.dec_proj = nn.Linear(4, 4)
            nn.init.zeros_(self.dec_proj.bias)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(flat_dim, min(flat_dim, 256)),
                nn.SiLU(),
                nn.Linear(min(flat_dim, 256), cfg.latent_dim),
            )
            self.decoder_fc = nn.Sequential(
                nn.Linear(cfg.latent_dim, min(flat_dim, 256)),
                nn.SiLU(),
                nn.Linear(min(flat_dim, 256), flat_dim),
            )

    def _to_quads(self, x: torch.Tensor) -> torch.Tensor:
        """Pack (B, depth, H, W) into (M, 4) cross-layer (2 layers x 2 cols) micro-blocks."""
        b, d, h, w = x.shape
        if self.paired_quad_layout:
            return (
                x.reshape(b, d // 2, 2, h, w // 2, 2)
                .permute(0, 1, 3, 4, 2, 5)
                .reshape(-1, 4)
            )
        return x.reshape(-1, 4)

    def _from_quads(self, q: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Unpack (M, 4) micro-blocks back into (B, depth, H, W)."""
        d, h, w = self.cfg.depth, self.cfg.tile_h, self.cfg.tile_w
        if self.paired_quad_layout:
            return (
                q.reshape(batch_size, d // 2, h, w // 2, 2, 2)
                .permute(0, 1, 4, 2, 3, 5)
                .reshape(batch_size, d, h, w)
            )
        return q.reshape(batch_size, d, h, w)

    def _quantize_latents_ste(self, z: torch.Tensor) -> torch.Tensor:
        """Simulate uniform group-wise 2/3/4/8-bit latent quantization with scaled STE."""
        bits = self.cfg.latent_bits
        if bits >= 16:
            return z

        batch_size, latent_dim = z.shape
        group_size = min(max(int(self.cfg.scale_group_size), 1), latent_dim)
        num_groups = math.ceil(latent_dim / group_size)
        pad_lat = num_groups * group_size - latent_dim
        z_g = F.pad(z, (0, pad_lat)) if pad_lat > 0 else z
        z_g = z_g.reshape(batch_size, num_groups, group_size)

        absmax = z_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        if bits in (2, 3):
            n_levels = 1 << bits
            qmin, qmax, offset = 0, n_levels - 1, (n_levels - 1) / 2.0
            span = offset
        else:
            qmax = (1 << (bits - 1)) - 1
            qmin, offset, span = -(1 << (bits - 1)), 0.0, float(qmax)

        step = absmax / span
        z_shifted = z_g / step + offset
        q = torch.clamp(torch.round(z_shifted), qmin, qmax)
        deq = ((z_shifted + (q - z_shifted).detach()) - offset) * step
        return deq.reshape(batch_size, -1)[:, :latent_dim]

    def get_weight_scale(self, group_idx: int | None = None) -> torch.Tensor:
        """Positive per-layer learnable weight scale of shape `(depth,)` for one group."""
        idx = 0 if (group_idx is None or self.num_groups == 1) else min(max(int(group_idx), 0), self.num_groups - 1)
        return torch.exp(self.log_weight_scale[idx].clamp(-8.0, 8.0))

    @property
    def weight_scale(self) -> torch.Tensor:
        """Positive learnable weight scales of shape `(num_groups, depth)`."""
        return torch.exp(self.log_weight_scale.clamp(-8.0, 8.0))

    def encode(self, x: torch.Tensor, group_idx: int | None = None) -> torch.Tensor:
        """Encode 3D weight cubes (N, depth, tile_h, tile_w) into (N, latent_dim) vectors."""
        scale = self.get_weight_scale(group_idx).view(1, self.cfg.depth, 1, 1)
        x_f32 = x.to(torch.float32) * scale
        batch_size = x_f32.shape[0]
        if self.full_dim_mode:
            quads = self._to_quads(x_f32)
            return self._from_quads(self.encoder(quads), batch_size).flatten(start_dim=1)
        return self.encoder(x_f32.reshape(batch_size, -1))

    def decode(self, z: torch.Tensor, group_idx: int | None = None) -> torch.Tensor:
        """Decode (N, latent_dim) vectors back into 3D cubes (N, depth, tile_h, tile_w)."""
        z_f32 = z.to(torch.float32)
        batch_size = z_f32.shape[0]
        inv_scale = 1.0 / self.get_weight_scale(group_idx).view(1, self.cfg.depth, 1, 1)
        if self.full_dim_mode:
            z_vol = z_f32.reshape(batch_size, self.cfg.depth, self.cfg.tile_h, self.cfg.tile_w)
            quads = self._to_quads(z_vol)
            # Odd quadratic de-compand (0 exp/LUT ops) + 4x4 float4 matmul -> 5.0 MACs/weight (or 4.0 linear)
            expanded = (quads + (quads * quads.abs()) * self.dec_c) if self.dec_c is not None else quads
            out_quads = self.dec_proj(expanded)
            return self._from_quads(out_quads, batch_size) * inv_scale
        return (
            self.decoder_fc(z_f32).reshape(batch_size, self.cfg.depth, self.cfg.tile_h, self.cfg.tile_w)
            * inv_scale
        )

    def decoder_macs_per_weight(self) -> float:
        """Return exact decoder MACs per reconstructed weight (5.0 with compander, 4.0 linear)."""
        if self.full_dim_mode:
            return 5.0 if self.dec_c is not None else 4.0
        return float(self.cfg.latent_dim)

    def forward(self, x: torch.Tensor, group_idx: int | None = None) -> torch.Tensor:
        return self.decode(self._quantize_latents_ste(self.encode(x, group_idx=group_idx)), group_idx=group_idx)


class PairedFoldAutoencoder3D(nn.Module):
    """Paired row-wise and column-wise `WeightAutoencoder3D` models with 1-bit per-layer fold selection."""

    def __init__(self, cfg: AE3DConfig) -> None:
        super().__init__()
        if not cfg.self_fold:
            raise ValueError("PairedFoldAutoencoder3D requires self_fold=True.")
        self.cfg = cfg
        self.num_layers = max(int(cfg.num_groups), 1)
        self.row_ae = WeightAutoencoder3D(replace(cfg, fold_axis="row"))
        self.col_ae = WeightAutoencoder3D(replace(cfg, fold_axis="col"))
        # 1 bit per layer stored inside the AE checkpoint: False (0) = "row", True (1) = "col"
        self.register_buffer("fold_dir_bits", torch.zeros(self.num_layers, dtype=torch.bool))

    def get_layer_fold_axis(self, layer_idx: int) -> str:
        """Return checkpointed `'row'` or `'col'` fold direction for `layer_idx`."""
        idx = min(max(int(layer_idx), 0), self.num_layers - 1)
        return "col" if bool(self.fold_dir_bits[idx].item()) else "row"

    def set_layer_fold_axis(self, layer_idx: int, fold_axis: str) -> None:
        """Store 1-bit `'row'` (0) or `'col'` (1) fold direction for `layer_idx`."""
        if fold_axis not in ("row", "col"):
            raise ValueError(f"fold_axis must be 'row' or 'col', got {fold_axis!r}")
        idx = min(max(int(layer_idx), 0), self.num_layers - 1)
        self.fold_dir_bits[idx] = (fold_axis == "col")

    def fold_direction_counts(self) -> tuple[int, int]:
        """Return `(row_count, col_count)` across all stored per-layer direction bits."""
        col_cnt = int(self.fold_dir_bits.sum().item())
        return self.num_layers - col_cnt, col_cnt

    def branch(self, fold_axis: str) -> WeightAutoencoder3D:
        """Return the `'row'` or `'col'` sub-autoencoder selected for a compressed layer."""
        if fold_axis == "row":
            return self.row_ae
        if fold_axis == "col":
            return self.col_ae
        raise ValueError(f"fold_axis must be 'row' or 'col', got {fold_axis!r}")

    def decoder_macs_per_weight(self) -> float:
        """Decode computes only the chosen `'row'` or `'col'` branch per layer."""
        return self.row_ae.decoder_macs_per_weight()
