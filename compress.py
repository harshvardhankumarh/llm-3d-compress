"""Compression file: pad weights in blocks/tiles/cubes, call `ae.encode`, store latents in place."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from autoencoder_2d import AE2DConfig, WeightAutoencoder2D, tiles_2d_to_weight
from autoencoder_3d import (
    AE3DConfig,
    PairedFoldAutoencoder3D,
    WeightAutoencoder3D,
    find_projection_layer_groups,
    fold_weight_matrix_to_cubes,
    stack_layer_group_volumes,
    unfold_cubes_to_weight_matrix,
    unstack_layer_group_volumes,
)
from train import (
    AnyAutoencoder,
    find_target_linear_layers,
    load_ae_checkpoint,
    load_hf_model,
    reshape_weight_for_cfg,
    resolve_device,
)


def _pack_int4_codes(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Pack signed int8 values in [-8, 7] into uint8 (2 values per byte)."""
    orig_shape = tuple(tensor.shape)
    flat = tensor.reshape(-1).to(torch.int16)
    if flat.numel() % 2 != 0:
        flat = F.pad(flat, (0, 1), value=0)
    shifted = torch.clamp(flat + 8, 0, 15)
    pairs = shifted.reshape(-1, 2)
    packed = (pairs[:, 0] | (pairs[:, 1] << 4)).to(torch.uint8)
    return packed, orig_shape


def _unpack_int4_codes(packed: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack uint8 tensor back into signed int8 values in [-8, 7]."""
    orig_device = packed.device
    if orig_device.type == "mps":
        packed = packed.cpu()
    numel = math.prod(orig_shape)
    low = (packed & 0x0F).to(torch.int8) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    unpacked = torch.stack((low, high), dim=-1).reshape(-1)
    return unpacked[:numel].reshape(orig_shape).to(orig_device)


def _pack_2bit_codes(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Pack unsigned 2-bit codes in [0, 3] into uint8 (4 values per byte)."""
    orig_shape = tuple(tensor.shape)
    flat = tensor.reshape(-1).to(torch.uint8)
    rem = flat.numel() % 4
    if rem != 0:
        flat = F.pad(flat, (0, 4 - rem), value=0)
    quads = torch.clamp(flat, 0, 3).reshape(-1, 4)
    packed = (quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)).to(torch.uint8)
    return packed, orig_shape


def _unpack_2bit_codes(packed: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack uint8 tensor back into unsigned 2-bit codes in [0, 3]."""
    orig_device = packed.device
    if orig_device.type == "mps":
        packed = packed.cpu()
    numel = math.prod(orig_shape)
    p0 = packed & 0x03
    p1 = (packed >> 2) & 0x03
    p2 = (packed >> 4) & 0x03
    p3 = (packed >> 6) & 0x03
    unpacked = torch.stack((p0, p1, p2, p3), dim=-1).reshape(-1)
    return unpacked[:numel].reshape(orig_shape).to(orig_device)


def _pack_3bit_codes(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Pack unsigned 3-bit codes in [0, 7] into uint8 (8 values per 3 bytes)."""
    orig_shape = tuple(tensor.shape)
    flat = torch.clamp(tensor.reshape(-1).to(torch.int32), 0, 7)
    rem = flat.numel() % 8
    if rem != 0:
        flat = F.pad(flat, (0, 8 - rem), value=0)
    octets = flat.reshape(-1, 8)
    b0 = octets[:, 0] | (octets[:, 1] << 3) | ((octets[:, 2] & 0x03) << 6)
    b1 = ((octets[:, 2] >> 2) & 0x01) | (octets[:, 3] << 1) | (octets[:, 4] << 4) | ((octets[:, 5] & 0x01) << 7)
    b2 = ((octets[:, 5] >> 1) & 0x03) | (octets[:, 6] << 2) | (octets[:, 7] << 5)
    packed = torch.stack((b0, b1, b2), dim=-1).reshape(-1).to(torch.uint8)
    return packed, orig_shape


def _unpack_3bit_codes(packed: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack uint8 tensor back into unsigned 3-bit codes in [0, 7]."""
    orig_device = packed.device
    if orig_device.type == "mps":
        packed = packed.cpu()
    numel = math.prod(orig_shape)
    triplets = packed.to(torch.int32).reshape(-1, 3)
    b0, b1, b2 = triplets[:, 0], triplets[:, 1], triplets[:, 2]
    p0 = b0 & 0x07
    p1 = (b0 >> 3) & 0x07
    p2 = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
    p3 = (b1 >> 1) & 0x07
    p4 = (b1 >> 4) & 0x07
    p5 = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
    p6 = (b2 >> 2) & 0x07
    p7 = (b2 >> 5) & 0x07
    unpacked = torch.stack((p0, p1, p2, p3, p4, p5, p6, p7), dim=-1).reshape(-1).to(torch.uint8)
    return unpacked[:numel].reshape(orig_shape).to(orig_device)


@dataclass
class LayerCompressionStats:
    """Compression metrics for one linear layer."""

    num_params: int
    original_bits: int
    compressed_bits: int
    effective_bpw: float
    mse: float
    snr_db: float
    fold_axis: str | None = None


def _unpack_latent_codes(payload: dict[str, Any], device: torch.device) -> torch.Tensor:
    latent_bits = int(payload.get("latent_bits", 4 if "codes_shape" in payload else 16))
    if "codes_shape" in payload:
        cshape = tuple(payload["codes_shape"])
        if latent_bits == 2:
            codes = _unpack_2bit_codes(payload["codes"], cshape).to(device=device, dtype=torch.float32) - 1.5
        elif latent_bits == 3:
            codes = _unpack_3bit_codes(payload["codes"], cshape).to(device=device, dtype=torch.float32) - 3.5
        else:
            codes = _unpack_int4_codes(payload["codes"], cshape).to(device=device, dtype=torch.float32)
    else:
        codes = payload["codes"].to(device=device, dtype=torch.float32)

    if payload.get("latent_scale") is not None:
        scale = payload["latent_scale"].to(device=device, dtype=torch.float32)
        if scale.dim() == 1:
            codes = codes * scale.unsqueeze(-1)
        else:
            n_blocks, latent_dim = codes.shape
            num_groups = scale.shape[-1]
            group_size = int(payload.get("scale_group_size", math.ceil(latent_dim / num_groups)))
            pad_lat = num_groups * group_size - latent_dim
            codes_g = F.pad(codes, (0, pad_lat)) if pad_lat > 0 else codes
            codes = (codes_g.reshape(n_blocks, num_groups, group_size) * scale.unsqueeze(-1)).reshape(
                n_blocks, -1
            )[:, :latent_dim]
    return codes


def _encode_blocks_to_payload(
    blocks: torch.Tensor,
    ae: AnyAutoencoder,
    batch_size: int,
    base_payload: dict[str, Any],
    group_idx: int | None = None,
) -> dict[str, Any]:
    cfg = ae.cfg
    device = next(ae.parameters()).device
    num_blocks = blocks.shape[0]
    latent_bits = int(getattr(cfg, "latent_bits", 16))
    payload = dict(base_payload)
    if hasattr(cfg, "latent_bits"):
        payload["latent_bits"] = latent_bits

    if latent_bits in (2, 3, 4, 8):
        raw_gs = getattr(cfg, "scale_group_size", None)
        group_size = min(max(int(raw_gs), 1), cfg.latent_dim) if raw_gs else cfg.latent_dim
        num_groups = math.ceil(cfg.latent_dim / group_size)
        pad_lat = num_groups * group_size - cfg.latent_dim

        q_dtype = torch.uint8 if latent_bits in (2, 3) else torch.int8
        q_codes = torch.empty((num_blocks, cfg.latent_dim), dtype=q_dtype)
        latent_scales = (
            torch.empty((num_blocks, num_groups), dtype=torch.float16)
            if num_groups > 1
            else torch.empty(num_blocks, dtype=torch.float16)
        )
        valid_mask = None
        if pad_lat > 0:
            valid_mask = torch.ones((1, num_groups, group_size), dtype=torch.bool, device=device)
            valid_mask[0, -1, group_size - pad_lat :] = False

        for s in range(0, num_blocks, batch_size):
            e = min(s + batch_size, num_blocks)
            bs = e - s
            enc_out = (
                ae.encode(blocks[s:e].to(device), group_idx=group_idx)
                if isinstance(ae, WeightAutoencoder3D)
                else ae.encode(blocks[s:e].to(device))
            )
            z = enc_out.float()
            z_pad = F.pad(z, (0, pad_lat)) if pad_lat > 0 else z
            z_g = z_pad.reshape(bs, num_groups, group_size)
            base_max = z_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

            if latent_bits in (2, 3):
                n_levels = 1 << latent_bits
                half_span = (n_levels - 1) / 2.0
                best_sc = (base_max / half_span).squeeze(-1)
                best_err = torch.full((bs, num_groups), float("inf"), device=device)
                for ratio in (1.0, 0.92, 0.84):
                    cand_sc = (base_max * ratio) / half_span
                    cand_q = torch.clamp(torch.round(z_g / cand_sc + half_span), 0, n_levels - 1)
                    diff_sq = ((cand_q - half_span) * cand_sc - z_g).pow(2)
                    if valid_mask is not None:
                        diff_sq = diff_sq * valid_mask
                    cand_err = diff_sq.mean(dim=-1)
                    better = cand_err < best_err
                    best_err = torch.where(better, cand_err, best_err)
                    best_sc = torch.where(better, cand_sc.squeeze(-1), best_sc)
                sc_fp16 = best_sc.to(dtype=torch.float16)
                denom = sc_fp16.float().clamp(min=1e-8).unsqueeze(-1)
                q = torch.clamp(
                    torch.round(z_g / denom + half_span),
                    0,
                    n_levels - 1,
                ).to(torch.uint8)
            else:
                qmax = (1 << (latent_bits - 1)) - 1
                qmin = -(1 << (latent_bits - 1))
                clip_grid = (1.0, 0.92, 0.84) if latent_bits == 4 else (1.0,)
                best_sc = (base_max / qmax).squeeze(-1)
                if len(clip_grid) > 1:
                    best_err = torch.full((bs, num_groups), float("inf"), device=device)
                    for ratio in clip_grid:
                        cand_sc = (base_max * ratio) / qmax
                        cand_q = torch.clamp(torch.round(z_g / cand_sc), qmin, qmax)
                        diff_sq = (cand_q * cand_sc - z_g).pow(2)
                        if valid_mask is not None:
                            diff_sq = diff_sq * valid_mask
                        cand_err = diff_sq.mean(dim=-1)
                        better = cand_err < best_err
                        best_err = torch.where(better, cand_err, best_err)
                        best_sc = torch.where(better, cand_sc.squeeze(-1), best_sc)
                sc_fp16 = best_sc.to(dtype=torch.float16)
                denom = sc_fp16.float().clamp(min=1e-8).unsqueeze(-1)
                q = torch.clamp(torch.round(z_g / denom), qmin, qmax).to(torch.int8)

            q_codes[s:e] = q.reshape(bs, -1)[:, : cfg.latent_dim].cpu()
            latent_scales[s:e] = (sc_fp16 if num_groups > 1 else sc_fp16.squeeze(-1)).cpu()

        payload["latent_scale"] = latent_scales
        if num_groups > 1:
            payload["scale_group_size"] = group_size
        if latent_bits == 2:
            packed, codes_shape = _pack_2bit_codes(q_codes)
            payload["codes"] = packed
            payload["codes_shape"] = list(codes_shape)
        elif latent_bits == 3:
            packed, codes_shape = _pack_3bit_codes(q_codes)
            payload["codes"] = packed
            payload["codes_shape"] = list(codes_shape)
        elif latent_bits == 4:
            packed, codes_shape = _pack_int4_codes(q_codes)
            payload["codes"] = packed
            payload["codes_shape"] = list(codes_shape)
        else:
            payload["codes"] = q_codes
    else:
        codes = torch.empty((num_blocks, cfg.latent_dim), dtype=torch.float16)
        for s in range(0, num_blocks, batch_size):
            e = min(s + batch_size, num_blocks)
            enc_out = (
                ae.encode(blocks[s:e].to(device), group_idx=group_idx)
                if isinstance(ae, WeightAutoencoder3D)
                else ae.encode(blocks[s:e].to(device))
            )
            codes[s:e] = enc_out.to(dtype=torch.float16).cpu()
        payload["codes"] = codes
    return payload


def _payload_bits(payload: dict[str, Any]) -> int:
    total_bits = payload["codes"].numel() * payload["codes"].element_size() * 8
    if payload.get("latent_scale") is not None:
        total_bits += payload["latent_scale"].numel() * payload["latent_scale"].element_size() * 8
    return total_bits


@torch.no_grad()
def decode_layer_payload(
    payload: dict[str, Any],
    ae: AnyAutoencoder,
    batch_size: int = 65536,
) -> torch.Tensor:
    """Pass latent blocks through `ae.decode`, store in place, and slice to original weight shape."""
    device = next(ae.parameters()).device
    codes = _unpack_latent_codes(payload, device)
    num_blocks = codes.shape[0]

    if isinstance(ae, WeightAutoencoder2D):
        blocks = torch.empty((num_blocks, ae.cfg.tile_h, ae.cfg.tile_w), dtype=torch.float32, device=device)
        for s in range(0, num_blocks, batch_size):
            e = min(s + batch_size, num_blocks)
            blocks[s:e] = ae.decode(codes[s:e])
        return tiles_2d_to_weight(
            blocks,
            tuple(payload["orig_shape"]),
            tuple(payload["padded_shape"]),
        )

    if isinstance(ae, (WeightAutoencoder3D, PairedFoldAutoencoder3D)):
        fold_axis = payload.get("fold_axis") or payload["pack_meta"]["fold_axis"]
        sub_ae = ae.branch(fold_axis) if isinstance(ae, PairedFoldAutoencoder3D) else ae
        group_idx = payload.get("group_idx")
        cubes = torch.empty(
            (num_blocks, sub_ae.cfg.depth, sub_ae.cfg.tile_h, sub_ae.cfg.tile_w),
            dtype=torch.float32,
            device=device,
        )
        for s in range(0, num_blocks, batch_size):
            e = min(s + batch_size, num_blocks)
            cubes[s:e] = sub_ae.decode(codes[s:e], group_idx=group_idx)
        return unfold_cubes_to_weight_matrix(cubes, payload["pack_meta"])

    blocks = torch.empty((num_blocks, ae.cfg.block_size), dtype=torch.float32, device=device)
    for s in range(0, num_blocks, batch_size):
        e = min(s + batch_size, num_blocks)
        blocks[s:e] = ae.decode(codes[s:e])

    out_features, in_features = payload["orig_shape"]
    padded_in = payload["padded_in"]
    return blocks.reshape(out_features, padded_in)[:, :in_features]


@torch.no_grad()
def decode_group_payload(
    group_payload: dict[str, Any],
    ae: WeightAutoencoder3D,
    batch_size: int = 8192,
) -> dict[str, torch.Tensor]:
    """Decode one 3D cross-layer projection group payload back into per-layer weights."""
    device = next(ae.parameters()).device
    codes = _unpack_latent_codes(group_payload, device)
    group_idx = group_payload.get("group_idx")
    num_cubes = codes.shape[0]
    cubes = torch.empty(
        (num_cubes, ae.cfg.depth, ae.cfg.tile_h, ae.cfg.tile_w),
        dtype=torch.float32,
        device=device,
    )
    for s in range(0, num_cubes, batch_size):
        e = min(s + batch_size, num_cubes)
        cubes[s:e] = ae.decode(codes[s:e], group_idx=group_idx)
    mats = unstack_layer_group_volumes(cubes, group_payload["pack_meta"])
    return {
        lname: mat
        for lname, mat in zip(group_payload["layer_names"], mats)
    }


def _compute_stats(
    w_orig: torch.Tensor,
    w_hat: torch.Tensor,
    total_bits: int,
    layer_name: str = "",
    verbose: bool = False,
    note: str = "",
    fold_axis: str | None = None,
) -> LayerCompressionStats:
    w_cpu = w_orig.detach().float().cpu()
    w_hat_cpu = w_hat.detach().float().cpu()
    diff = w_cpu - w_hat_cpu
    mse = float(torch.mean(diff * diff).item())
    sig_power = float(torch.mean(w_cpu * w_cpu).item())
    snr_db = 10.0 * math.log10(sig_power / max(mse, 1e-12)) if sig_power > 0 else 0.0

    if verbose:
        w_orig_fp16 = w_orig.detach().to(dtype=torch.float16).cpu()
        w_recon_fp16 = w_hat_cpu.to(dtype=torch.float16)
        abs_diff_fp16 = (w_orig_fp16 - w_recon_fp16).abs()
        mae_fp16 = float(abs_diff_fp16.float().mean().item())
        max_diff_fp16 = float(abs_diff_fp16.max().item())
        cols = w_orig_fp16.shape[1]
        peak_flat = int(w_orig_fp16.abs().argmax().item())
        err_flat = int(abs_diff_fp16.argmax().item())
        pr, pc = divmod(peak_flat, cols)
        er, ec = divmod(err_flat, cols)
        tag = layer_name or "layer"
        suffix = f" | {note}" if note else ""
        print(
            f"[Compress] {tag} | fp16 MAE={mae_fp16:.6f} | MaxDiff={max_diff_fp16:.6f} | SNR={snr_db:.2f} dB{suffix} | "
            f"peak_w@({pr},{pc}): {float(w_orig_fp16[pr, pc]):.6f} -> {float(w_recon_fp16[pr, pc]):.6f} | "
            f"max_err@({er},{ec}): {float(w_orig_fp16[er, ec]):.6f} -> {float(w_recon_fp16[er, ec]):.6f}",
            flush=True,
        )

    num_params = w_cpu.numel()
    return LayerCompressionStats(
        num_params=num_params,
        original_bits=num_params * 16,
        compressed_bits=total_bits,
        effective_bpw=total_bits / max(num_params, 1),
        mse=mse,
        snr_db=snr_db,
        fold_axis=fold_axis,
    )


@torch.no_grad()
def _encode_self_fold_branch(
    w_cpu: torch.Tensor,
    bias: torch.Tensor | None,
    sub_ae: WeightAutoencoder3D,
    fold_axis: str,
    batch_size: int,
    group_idx: int | None,
) -> tuple[dict[str, Any], torch.Tensor, float]:
    """Fold `w_cpu` along `fold_axis`, encode with `sub_ae`, decode, and return reconstruction MSE."""
    cfg = sub_ae.cfg
    blocks, pack_meta = fold_weight_matrix_to_cubes(
        w_cpu,
        depth=cfg.depth,
        tile_h=cfg.tile_h,
        tile_w=cfg.tile_w,
        fold_axis=fold_axis,
    )
    base: dict[str, Any] = {
        "orig_shape": list(w_cpu.shape),
        "bias": bias.detach().cpu().to(torch.float16) if bias is not None else None,
        "fold_axis": fold_axis,
        "pack_meta": pack_meta,
        "group_idx": group_idx,
    }
    payload = _encode_blocks_to_payload(
        blocks, sub_ae, batch_size=batch_size, base_payload=base, group_idx=group_idx
    )
    w_hat = decode_layer_payload(payload, sub_ae, batch_size=65536).cpu()
    mse = float(F.mse_loss(w_hat, w_cpu).item())
    return payload, w_hat, mse


@torch.no_grad()
def _compress_layer_core(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    ae: AnyAutoencoder,
    batch_size: int = 8192,
    layer_name: str = "",
    verbose: bool = False,
    group_idx: int | None = None,
) -> tuple[dict[str, Any], LayerCompressionStats, torch.Tensor]:
    """Pad/fold weights into 1D blocks, 2D tiles, or 3D self-fold cubes, call `ae.encode`, and verify decode."""
    cfg = ae.cfg
    w_cpu = weight.detach().float().cpu()
    if isinstance(ae, PairedFoldAutoencoder3D):
        if group_idx is not None:
            chosen_axis = ae.get_layer_fold_axis(group_idx)
            payload, w_hat, _ = _encode_self_fold_branch(
                w_cpu, bias, ae.branch(chosen_axis), chosen_axis, batch_size, group_idx
            )
        else:
            row_out = _encode_self_fold_branch(w_cpu, bias, ae.row_ae, "row", batch_size, group_idx)
            col_out = _encode_self_fold_branch(w_cpu, bias, ae.col_ae, "col", batch_size, group_idx)
            payload, w_hat, _ = row_out if row_out[2] <= col_out[2] else col_out
        stats = _compute_stats(
            weight,
            w_hat,
            _payload_bits(payload),
            layer_name=layer_name,
            verbose=verbose,
            note=f"fold={payload['fold_axis']}",
            fold_axis=str(payload["fold_axis"]),
        )
        return payload, stats, w_hat
    if isinstance(ae, WeightAutoencoder3D):
        payload, w_hat, _ = _encode_self_fold_branch(
            w_cpu, bias, ae, cfg.fold_axis, batch_size, group_idx
        )
        stats = _compute_stats(
            weight,
            w_hat,
            _payload_bits(payload),
            layer_name=layer_name,
            verbose=verbose,
            note=f"fold={payload['fold_axis']}",
            fold_axis=str(payload["fold_axis"]),
        )
        return payload, stats, w_hat

    blocks, orig_shape, padded_info = reshape_weight_for_cfg(w_cpu, cfg)
    base: dict[str, Any] = {
        "orig_shape": list(orig_shape),
        "bias": bias.detach().cpu().to(torch.float16) if bias is not None else None,
    }
    if isinstance(cfg, AE2DConfig):
        base["padded_shape"] = list(padded_info)  # type: ignore[arg-type]
    else:
        base["padded_in"] = int(padded_info)  # type: ignore[arg-type]

    payload = _encode_blocks_to_payload(
        blocks, ae, batch_size=batch_size, base_payload=base, group_idx=group_idx
    )
    w_hat = decode_layer_payload(payload, ae, batch_size=65536).cpu()
    stats = _compute_stats(weight, w_hat, _payload_bits(payload), layer_name=layer_name, verbose=verbose)
    return payload, stats, w_hat


@torch.no_grad()
def _compress_group_core(
    group_layers: list[tuple[str, nn.Linear]],
    ae: WeightAutoencoder3D,
    group_idx: int = 0,
    verbose: bool = False,
) -> tuple[dict[str, Any], dict[str, LayerCompressionStats], dict[str, torch.Tensor]]:
    """Stack consecutive layers of one projection type, encode with 3D AE, and compute stats."""
    cfg = ae.cfg
    weights = [mod.weight.detach().float().cpu() for _, mod in group_layers]
    cubes, pack_meta = stack_layer_group_volumes(
        weights, depth=cfg.depth, tile_h=cfg.tile_h, tile_w=cfg.tile_w
    )
    layer_names = [lname for lname, _ in group_layers]
    biases = {
        lname: (mod.bias.detach().cpu().to(torch.float16) if mod.bias is not None else None)
        for lname, mod in group_layers
    }
    payload = _encode_blocks_to_payload(
        cubes,
        ae,
        batch_size=cfg.batch_size,
        base_payload={
            "pack_meta": pack_meta,
            "biases": biases,
            "layer_names": layer_names,
            "group_idx": group_idx,
        },
        group_idx=group_idx,
    )
    recons = {k: v.cpu() for k, v in decode_group_payload(payload, ae).items()}
    group_bits = _payload_bits(payload)
    group_params = sum(mod.weight.numel() for _, mod in group_layers)

    stats_map: dict[str, LayerCompressionStats] = {}
    for lname, mod in group_layers:
        alloc_bits = round(group_bits * mod.weight.numel() / max(group_params, 1))
        stats_map[lname] = _compute_stats(mod.weight, recons[lname], alloc_bits, layer_name=lname, verbose=verbose)
    return payload, stats_map, recons


@torch.no_grad()
def compress_layer(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    ae: AnyAutoencoder,
    batch_size: int = 8192,
    layer_name: str = "",
    verbose: bool = False,
    group_idx: int | None = None,
) -> tuple[dict[str, Any], LayerCompressionStats]:
    """Pad/fold weights into 1D blocks, 2D tiles, or 3D self-fold cubes and call `ae.encode`."""
    payload, stats, _ = _compress_layer_core(
        weight, bias, ae, batch_size=batch_size, layer_name=layer_name, verbose=verbose, group_idx=group_idx
    )
    return payload, stats


@torch.no_grad()
def compress_and_dequant_inplace(
    model: nn.Module,
    ae: AnyAutoencoder,
    verbose: bool = False,
) -> dict[str, LayerCompressionStats]:
    """Compress each target unit and copy decoded weights back in-place without storing all payloads in RAM."""
    cfg = ae.cfg
    ae.eval()
    stats_by_layer: dict[str, LayerCompressionStats] = {}

    if isinstance(ae, WeightAutoencoder3D) and not cfg.self_fold:
        groups = find_projection_layer_groups(
            model, group_size=cfg.depth, target_modules=cfg.target_modules, skip_modules=cfg.skip_modules
        )
        for group_idx, (_, group_layers) in enumerate(groups):
            _, grp_stats, recons = _compress_group_core(group_layers, ae, group_idx=group_idx, verbose=verbose)
            for lname, lin in group_layers:
                lin.weight.data.copy_(recons[lname].to(dtype=lin.weight.dtype, device=lin.weight.device))
            stats_by_layer.update(grp_stats)
        return stats_by_layer

    for layer_idx, (name, linear) in enumerate(find_target_linear_layers(model, cfg)):
        _, stats, w_hat = _compress_layer_core(
            linear.weight,
            linear.bias,
            ae,
            batch_size=cfg.batch_size,
            layer_name=name,
            verbose=verbose,
            group_idx=layer_idx if isinstance(ae, (WeightAutoencoder3D, PairedFoldAutoencoder3D)) else None,
        )
        linear.weight.data.copy_(w_hat.to(dtype=linear.weight.dtype, device=linear.weight.device))
        stats_by_layer[name] = stats
    return stats_by_layer


def compress_model_weights(
    model_name_or_path: str,
    artifact_dir: str | Path,
    ae_path: str | Path | None = None,
    dtype: str = "float16",
    device: str = "auto",
    model_override: nn.Module | None = None,
    ae_override: AnyAutoencoder | None = None,
    verbose: bool = True,
) -> tuple[Path, dict[str, LayerCompressionStats]]:
    """Load trained autoencoder and compress a trained model via `ae.encode`."""
    dev = resolve_device(device)
    model_dir = Path(artifact_dir)
    ae_dir = model_dir / "autoencoder_weights"
    comp_dir = model_dir / "compressed_model_weights"
    ae_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    if ae_override is not None:
        ae = ae_override.to(dev)
        ae.eval()
    else:
        ckpt_path = Path(ae_path) if ae_path is not None else (ae_dir / "autoencoder.pt")
        ae = load_ae_checkpoint(ckpt_path, dev)
        target_ae = ae_dir / "autoencoder.pt"
        if ckpt_path.resolve() != target_ae.resolve():
            torch.save(torch.load(ckpt_path, map_location="cpu", weights_only=False), target_ae)

    model = model_override if model_override is not None else load_hf_model(model_name_or_path, comp_dir, dtype=dtype)
    model.eval()

    cfg = ae.cfg
    compressed_layers: dict[str, dict[str, Any]] = {}
    compressed_groups: dict[str, dict[str, Any]] = {}
    stats_by_layer: dict[str, LayerCompressionStats] = {}
    target_names: set[str] = set()

    if isinstance(ae, WeightAutoencoder3D) and not cfg.self_fold:
        groups = find_projection_layer_groups(
            model, group_size=cfg.depth, target_modules=cfg.target_modules, skip_modules=cfg.skip_modules
        )
        for group_idx, (group_id, group_layers) in enumerate(groups):
            payload, grp_stats, _ = _compress_group_core(group_layers, ae, group_idx=group_idx, verbose=verbose)
            compressed_groups[group_id] = payload
            stats_by_layer.update(grp_stats)
            for name, _ in group_layers:
                target_names.add(name)
    else:
        target_layers = find_target_linear_layers(model, cfg)
        target_names = {name for name, _ in target_layers}
        for layer_idx, (name, linear) in enumerate(target_layers):
            payload, stats = compress_layer(
                linear.weight,
                linear.bias,
                ae,
                batch_size=cfg.batch_size,
                layer_name=name,
                verbose=verbose,
                group_idx=layer_idx if isinstance(ae, (WeightAutoencoder3D, PairedFoldAutoencoder3D)) else None,
            )
            compressed_layers[name] = payload
            stats_by_layer[name] = stats

    non_linear_state: dict[str, torch.Tensor] = {}
    for key, tensor in model.state_dict().items():
        layer_prefix = key.rsplit(".", 1)[0] if "." in key else ""
        if layer_prefix not in target_names:
            non_linear_state[key] = tensor.detach().cpu()

    fold_directions = {
        name: str(payload["fold_axis"])
        for name, payload in compressed_layers.items()
        if "fold_axis" in payload
    }
    bundle: dict[str, Any] = {
        "model_name_or_path": model_name_or_path,
        "compressed_layers": compressed_layers,
        "non_linear_state": non_linear_state,
    }
    if fold_directions:
        bundle["fold_directions"] = fold_directions
    if compressed_groups:
        bundle["compressed_groups"] = compressed_groups
    torch.save(bundle, comp_dir / "compressed_weights.pt")

    total_params = sum(s.num_params for s in stats_by_layer.values())
    total_bits = sum(s.compressed_bits for s in stats_by_layer.values())
    summary: dict[str, Any] = {
        "model_name_or_path": model_name_or_path,
        "num_compressed_layers": len(stats_by_layer),
        "ae_params": sum(p.numel() for p in ae.parameters()),
        "avg_bpw": total_bits / max(total_params, 1),
        "mean_snr_db": sum(s.snr_db for s in stats_by_layer.values()) / max(len(stats_by_layer), 1),
    }
    if fold_directions:
        summary["fold_counts"] = {
            "row": sum(1 for v in fold_directions.values() if v == "row"),
            "col": sum(1 for v in fold_directions.values() if v == "col"),
        }
        summary["fold_directions"] = fold_directions
    (comp_dir / "compression_summary.json").write_text(json.dumps(summary, indent=2))
    return model_dir, stats_by_layer
