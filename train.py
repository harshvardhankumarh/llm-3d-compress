"""Training file: iterate over model layers across multiple epochs to train WeightAutoencoder."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from autoencoder import AEConfig, WeightAutoencoder
from autoencoder_2d import AE2DConfig, WeightAutoencoder2D, reshape_weight_to_tiles_2d
from autoencoder_3d import (
    AE3DConfig,
    PairedFoldAutoencoder3D,
    WeightAutoencoder3D,
    find_projection_layer_groups,
    fold_weight_matrix_to_cubes,
    stack_layer_group_volumes,
    unfold_cubes_to_weight_matrix,
)


AnyAEConfig = AEConfig | AE2DConfig | AE3DConfig
AnyAutoencoder = WeightAutoencoder | WeightAutoencoder2D | WeightAutoencoder3D | PairedFoldAutoencoder3D


def build_autoencoder(cfg: AnyAEConfig) -> AnyAutoencoder:
    """Instantiate 1D, 2D, 3D, or paired 3D self-fold autoencoder matching `cfg`."""
    if isinstance(cfg, AE3DConfig):
        if cfg.self_fold and cfg.fold_axis == "auto":
            return PairedFoldAutoencoder3D(cfg)
        return WeightAutoencoder3D(cfg)
    if isinstance(cfg, AE2DConfig):
        return WeightAutoencoder2D(cfg)
    return WeightAutoencoder(cfg)


def load_ae_checkpoint(ckpt_path: str | Path, device: torch.device) -> AnyAutoencoder:
    """Load a saved 1D, 2D, or 3D autoencoder from `autoencoder.pt`."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "1d")
    raw_cfg = {k: v for k, v in ckpt["ae_config"].items() if k != "use_hadamard"}
    if arch in ("3d", "3d_fold"):
        cfg: AnyAEConfig = AE3DConfig(**raw_cfg)
    elif arch == "2d":
        cfg = AE2DConfig(**raw_cfg)
    else:
        cfg = AEConfig(**raw_cfg)
    ae = build_autoencoder(cfg)
    state_dict = dict(ckpt["state_dict"])
    if arch in ("3d", "3d_fold"):
        sub_aes = (
            [("row_ae.", ae.row_ae), ("col_ae.", ae.col_ae)]
            if isinstance(ae, PairedFoldAutoencoder3D)
            else [("", ae)]
        )
        for prefix, sub in sub_aes:
            key = f"{prefix}log_weight_scale"
            if hasattr(sub, "log_weight_scale"):
                if key not in state_dict:
                    state_dict[key] = sub.log_weight_scale.detach().clone()
                elif state_dict[key].shape != sub.log_weight_scale.shape:
                    state_dict[key] = torch.full_like(
                        sub.log_weight_scale, float(state_dict[key].mean().item())
                    )
        if isinstance(ae, PairedFoldAutoencoder3D):
            if "fold_dir_bits" not in state_dict:
                state_dict["fold_dir_bits"] = ae.fold_dir_bits.detach().clone()
            elif state_dict["fold_dir_bits"].shape != ae.fold_dir_bits.shape:
                saved_bits = state_dict["fold_dir_bits"].reshape(-1)
                aligned = torch.zeros_like(ae.fold_dir_bits)
                n_copy = min(aligned.numel(), saved_bits.numel())
                aligned[:n_copy] = saved_bits[:n_copy].to(torch.bool)
                state_dict["fold_dir_bits"] = aligned
    ae.load_state_dict(state_dict)
    ae.to(device)
    ae.eval()
    return ae


def reshape_weight_for_cfg(
    weight: torch.Tensor,
    cfg: AnyAEConfig,
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int] | int]:
    """Slice weight matrix into 1D blocks or 2D tiles according to `cfg`."""
    if isinstance(cfg, AE2DConfig):
        return reshape_weight_to_tiles_2d(weight, cfg.tile_h, cfg.tile_w)
    return reshape_weight_to_blocks(weight, cfg.block_size)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA, Apple MPS (M4 Air), or CPU."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def reshape_weight_to_blocks(
    weight: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, tuple[int, int], int]:
    """Pad along `in_features` and reshape (out, in) -> (num_blocks, block_size)."""
    out_features, in_features = weight.shape
    rem = in_features % block_size
    pad = (block_size - rem) if rem != 0 else 0
    w_padded = F.pad(weight, (0, pad)) if pad > 0 else weight
    padded_in = in_features + pad
    blocks = w_padded.reshape(-1, block_size)
    return blocks, (out_features, in_features), padded_in


def find_target_linear_layers(model: nn.Module, cfg: AnyAEConfig) -> list[tuple[str, nn.Linear]]:
    """Select eligible nn.Linear layers to train on and compress."""
    has_hf_names = any(
        any(t in name for t in cfg.target_modules)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear)
    )
    layers: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(skip in name for skip in cfg.skip_modules):
            continue
        if cfg.target_modules and has_hf_names and not any(t in name for t in cfg.target_modules):
            continue
        layers.append((name, mod))
    return layers


def model_slug(model_name_or_path: str) -> str:
    """Convert HF model ID or local path into a safe directory name."""
    cleaned = model_name_or_path.strip().rstrip("/")
    if Path(cleaned).exists():
        return Path(cleaned).name
    return cleaned.replace("/", "__")


def resolve_model_dir(
    model_name_or_path: str,
    artifacts_root: str | Path = "artifacts",
    artifact_dir: str | Path | None = None,
) -> Path:
    """Return per-model directory (<artifacts_root>/<model_slug> unless explicit artifact_dir)."""
    if artifact_dir is not None:
        return Path(artifact_dir)
    return Path(artifacts_root) / model_slug(model_name_or_path)


def load_hf_model(
    model_name_or_path: str,
    compressed_dir: str | Path | None = None,
    dtype: str = "float16",
) -> nn.Module:
    """Download HuggingFace LLM and optionally save config/tokenizer into compressed_dir."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch_dtype)
    model.eval()
    if compressed_dir is not None:
        out_dir = Path(compressed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        tokenizer.save_pretrained(out_dir / "hf_tokenizer")
        model.config.save_pretrained(out_dir / "hf_config")
    return model


def _collect_training_units(
    model: nn.Module,
    cfg: AnyAEConfig,
) -> list[tuple[str, Any]]:
    """Return trainable layers (1D/2D/3D self-fold) or cross-layer projection groups (3D)."""
    if isinstance(cfg, AE3DConfig) and not cfg.self_fold:
        groups = find_projection_layer_groups(
            model,
            group_size=cfg.depth,
            target_modules=cfg.target_modules,
            skip_modules=cfg.skip_modules,
        )
        print(
            f"3D projection groups (depth={cfg.depth}): {len(groups)} groups -> "
            f"{[gid for gid, _ in groups[:8]]}{'...' if len(groups) > 8 else ''}"
        )
        if not groups:
            raise ValueError(f"No {cfg.target_modules} layers found for 3D autoencoder.")
        return groups

    layers = find_target_linear_layers(model, cfg)
    if isinstance(cfg, AE3DConfig):
        print(
            f"3D self-fold layers (depth={cfg.depth}, axis={cfg.fold_axis}): "
            f"{len(layers)} layers"
        )
    else:
        print("linear layers to train on: ", [name for name, _ in layers])
    if not layers:
        raise ValueError("No eligible nn.Linear layers found for autoencoder training.")
    return layers


def _unit_to_blocks(unit: Any, cfg: AnyAEConfig) -> torch.Tensor:
    if isinstance(cfg, AE3DConfig):
        if cfg.self_fold:
            cubes, _ = fold_weight_matrix_to_cubes(
                unit.weight.detach().float().cpu(),
                depth=cfg.depth,
                tile_h=cfg.tile_h,
                tile_w=cfg.tile_w,
                fold_axis=cfg.fold_axis,
            )
            return cubes
        weights = [mod.weight.detach().float().cpu() for _, mod in unit]
        cubes, _ = stack_layer_group_volumes(
            weights,
            depth=cfg.depth,
            tile_h=cfg.tile_h,
            tile_w=cfg.tile_w,
        )
        return cubes
    blocks, _, _ = reshape_weight_for_cfg(unit.weight.detach().float().cpu(), cfg)
    return blocks


def _train_single_ae(
    units: list[tuple[str, Any]],
    cfg: AnyAEConfig,
    device: torch.device,
    verbose: bool = True,
    tag: str = "",
) -> AnyAutoencoder:
    """Train a single autoencoder across `units` over multiple epochs."""
    log_prefix = f"[AE Train:{tag}]" if tag else "[AE Train]"
    ae = build_autoencoder(cfg).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(ae.parameters(), lr=cfg.lr, weight_decay=1e-5)

    total_steps = 0
    for _, unit in units:
        if isinstance(cfg, AE3DConfig):
            n_blocks = _unit_to_blocks(unit, cfg).shape[0]
        elif isinstance(cfg, AE2DConfig):
            out_f, in_f = unit.weight.shape
            pad_h = ((out_f + cfg.tile_h - 1) // cfg.tile_h) * cfg.tile_h
            pad_w = ((in_f + cfg.tile_w - 1) // cfg.tile_w) * cfg.tile_w
            n_blocks = (pad_h // cfg.tile_h) * (pad_w // cfg.tile_w)
        else:
            out_f, in_f = unit.weight.shape
            padded_in = ((in_f + cfg.block_size - 1) // cfg.block_size) * cfg.block_size
            n_blocks = out_f * (padded_in // cfg.block_size)
        n_batches = math.ceil(n_blocks / cfg.batch_size)
        if cfg.max_batches_per_layer is not None:
            n_batches = min(n_batches, cfg.max_batches_per_layer)
        total_steps += n_batches
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps * max(cfg.epochs, 1), 1)
    )

    # Deterministic validation slice (<= 512 blocks/cubes per unit, evenly sampled) to track best checkpoint
    val_slices: list[tuple[torch.Tensor, float]] = []
    for _, unit in units:
        u_blocks = _unit_to_blocks(unit, cfg)
        u_var = max(float(u_blocks.pow(2).mean().item()), 1e-8)
        n_val = min(u_blocks.shape[0], cfg.batch_size, 512)
        stride = max(1, u_blocks.shape[0] // max(n_val, 1))
        val_slices.append((u_blocks[::stride][:n_val].contiguous(), u_var))

    @torch.no_grad()
    def _eval_val_nmse() -> float:
        was_training = ae.training
        ae.eval()
        tot = 0.0
        for u_idx, (vb, vvar) in enumerate(val_slices):
            vb_dev = vb.to(device)
            pred = ae(vb_dev, group_idx=u_idx) if isinstance(ae, WeightAutoencoder3D) else ae(vb_dev)
            tot += float(F.mse_loss(pred, vb_dev).item()) / vvar
        if was_training:
            ae.train()
        return tot / max(len(val_slices), 1)

    best_nmse = _eval_val_nmse()
    best_state = {k: v.detach().cpu().clone() for k, v in ae.state_dict().items()}
    if verbose:
        init_snr = -10.0 * math.log10(max(best_nmse, 1e-12))
        print(f"{log_prefix} Epoch 0/{cfg.epochs} (init) | val NMSE = {best_nmse:.3e} (val SNR = {init_snr:.2f} dB)")

    ae.train()
    for epoch in range(cfg.epochs):
        loss_sum = 0.0
        nmse_sum = 0.0
        step_count = 0
        unit_order = torch.randperm(len(units)).tolist()
        for unit_idx in unit_order:
            _, unit = units[unit_idx]
            blocks = _unit_to_blocks(unit, cfg)
            layer_var = max(float(blocks.pow(2).mean().item()), 1e-8)
            num_blocks = blocks.shape[0]
            perm = torch.randperm(num_blocks)
            batches_done = 0

            for start in range(0, num_blocks, cfg.batch_size):
                idx = perm[start : start + cfg.batch_size]
                batch = blocks[idx].to(device)
                recon = ae(batch, group_idx=unit_idx) if isinstance(ae, WeightAutoencoder3D) else ae(batch)
                mse = F.mse_loss(recon, batch)
                # Normalize by unit variance so high-magnitude layers (e.g. layer 0) don't drown out deeper layers
                loss = mse / layer_var

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ae.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                loss_sum += float(mse.item())
                nmse_sum += float(loss.item())
                step_count += 1
                batches_done += 1
                if cfg.max_batches_per_layer is not None and batches_done >= cfg.max_batches_per_layer:
                    break

        val_nmse = _eval_val_nmse()
        if val_nmse < best_nmse:
            best_nmse = val_nmse
            best_state = {k: v.detach().cpu().clone() for k, v in ae.state_dict().items()}

        if verbose:
            avg_mse = loss_sum / max(step_count, 1)
            avg_nmse = nmse_sum / max(step_count, 1)
            est_snr = -10.0 * math.log10(max(avg_nmse, 1e-12))
            val_snr = -10.0 * math.log10(max(val_nmse, 1e-12))
            print(
                f"{log_prefix} Epoch {epoch + 1}/{cfg.epochs} | mean MSE = {avg_mse:.3e} | "
                f"NMSE = {avg_nmse:.3e} (est SNR = {est_snr:.2f} dB, val SNR = {val_snr:.2f} dB)"
            )

    ae.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ae.eval()
    return ae


@torch.no_grad()
def _select_fold_directions(
    paired: PairedFoldAutoencoder3D,
    units: list[tuple[str, Any]],
    cfg: AE3DConfig,
    device: torch.device,
) -> None:
    """Evaluate row vs col reconstruction per layer and record 1 bit/layer in `paired.fold_dir_bits`."""
    paired.eval()
    eval_bs = max(int(cfg.batch_size), 512)
    for layer_idx, (_, linear) in enumerate(units):
        w_cpu = linear.weight.detach().float().cpu()
        best_axis = "row"
        best_mse = float("inf")
        for axis in ("row", "col"):
            sub_ae = paired.branch(axis)
            cubes, meta = fold_weight_matrix_to_cubes(
                w_cpu,
                depth=cfg.depth,
                tile_h=cfg.tile_h,
                tile_w=cfg.tile_w,
                fold_axis=axis,
            )
            recon_cubes = torch.empty_like(cubes)
            for s in range(0, cubes.shape[0], eval_bs):
                e = min(s + eval_bs, cubes.shape[0])
                recon_cubes[s:e] = sub_ae(cubes[s:e].to(device), group_idx=layer_idx).cpu()
            w_hat = unfold_cubes_to_weight_matrix(recon_cubes, meta)
            mse = float(F.mse_loss(w_hat, w_cpu).item())
            if mse < best_mse:
                best_mse = mse
                best_axis = axis
        paired.set_layer_fold_axis(layer_idx, best_axis)


def train_autoencoder(
    model: nn.Module,
    cfg: AnyAEConfig,
    device: torch.device,
    verbose: bool = True,
) -> AnyAutoencoder:
    """Train 1D/2D/3D (or paired row+col 3D self-fold) autoencoder across target units."""
    units = _collect_training_units(model, cfg)
    if isinstance(cfg, AE3DConfig) and cfg.num_groups <= 1 and len(units) > 1:
        cfg.num_groups = len(units)

    if isinstance(cfg, AE3DConfig) and cfg.self_fold and cfg.fold_axis == "auto":
        paired = PairedFoldAutoencoder3D(cfg)
        paired.row_ae = _train_single_ae(units, replace(cfg, fold_axis="row"), device, verbose, tag="row")  # type: ignore[assignment]
        paired.col_ae = _train_single_ae(units, replace(cfg, fold_axis="col"), device, verbose, tag="col")  # type: ignore[assignment]
        _select_fold_directions(paired, units, cfg, device)
        if verbose:
            r_cnt, c_cnt = paired.fold_direction_counts()
            print(
                f"[AE Train] Checkpoint fold directions (1 bit/layer): row={r_cnt} layers, col={c_cnt} layers",
                flush=True,
            )
        paired.eval()
        return paired
    return _train_single_ae(units, cfg, device, verbose)


def train_and_save_autoencoder(
    model_name_or_path: str,
    artifact_dir: str | Path,
    cfg: AnyAEConfig | None = None,
    dtype: str = "float16",
    device: str = "auto",
    model_override: nn.Module | None = None,
    verbose: bool = True,
) -> tuple[AnyAutoencoder, nn.Module]:
    """Download model (if needed), train 1D/2D/3D autoencoder across layers, and save into autoencoder_weights/."""
    cfg = cfg or AEConfig()
    dev = resolve_device(device)
    model_dir = Path(artifact_dir)
    ae_dir = model_dir / "autoencoder_weights"
    comp_dir = model_dir / "compressed_model_weights"
    ae_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    model = model_override if model_override is not None else load_hf_model(model_name_or_path, comp_dir, dtype=dtype)
    model.eval()

    ae = train_autoencoder(model, cfg, device=dev, verbose=verbose)
    if isinstance(cfg, AE3DConfig):
        arch = "3d_fold" if cfg.self_fold else "3d"
    elif isinstance(cfg, AE2DConfig):
        arch = "2d"
    else:
        arch = "1d"
    torch.save(
        {"arch": arch, "ae_config": cfg.__dict__, "state_dict": ae.cpu().state_dict()},
        ae_dir / "autoencoder.pt",
    )
    ae.to(dev)
    return ae, model
