"""Existing quantization baselines (RTN, AWQ-style salience, GPTQ-style, ResidualVQ) for comparison."""

from __future__ import annotations

from collections.abc import Iterable
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from compress import (
    LayerCompressionStats,
    _pack_2bit_codes,
    _pack_3bit_codes,
    _unpack_2bit_codes,
    _unpack_3bit_codes,
)
from train import find_target_linear_layers
from autoencoder import AEConfig


def pack_int4(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Pack signed int8 tensor in [-8, 7] into uint8 (2 values per byte)."""
    orig_shape = tuple(tensor.shape)
    flat = tensor.reshape(-1).to(torch.int16)
    if flat.numel() % 2 != 0:
        flat = F.pad(flat, (0, 1), value=0)
    shifted = torch.clamp(flat + 8, 0, 15)
    pairs = shifted.reshape(-1, 2)
    packed = (pairs[:, 0] | (pairs[:, 1] << 4)).to(torch.uint8)
    return packed, orig_shape


def unpack_int4(packed: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack uint8 tensor back into signed int8 values in [-8, 7]."""
    orig_device = packed.device
    if orig_device.type == "mps":
        packed = packed.cpu()
    numel = math.prod(orig_shape)
    low = (packed & 0x0F).to(torch.int8) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    unpacked = torch.stack((low, high), dim=-1).reshape(-1)
    return unpacked[:numel].reshape(orig_shape).to(orig_device)


def _stats_from_reconstruction(
    w_orig: torch.Tensor,
    w_hat: torch.Tensor,
    compressed_bits: int,
) -> LayerCompressionStats:
    diff = w_orig - w_hat
    mse = float(torch.mean(diff * diff).item())
    sig_power = float(torch.mean(w_orig * w_orig).item())
    snr_db = 10.0 * math.log10(sig_power / max(mse, 1e-12)) if sig_power > 0 else 0.0
    n = w_orig.numel()
    return LayerCompressionStats(
        num_params=n,
        original_bits=n * 16,
        compressed_bits=compressed_bits,
        effective_bpw=compressed_bits / max(n, 1),
        mse=mse,
        snr_db=snr_db,
    )


@torch.no_grad()
def collect_calibration_stats(
    model: nn.Module,
    calib_batches: Iterable[torch.Tensor],
    need_hessians: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Collect per-channel activation E[x^2] and optional 2*E[X^T X] Hessians on CPU."""
    imp_acc: dict[str, torch.Tensor] = {}
    hess_acc: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    handles = []

    def make_hook(name: str):
        def hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], _out: Any) -> None:
            x = inputs[0].detach().float()
            x_flat = x.reshape(-1, x.shape[-1])
            n_tok = x_flat.shape[0]
            sq = x_flat.pow(2).sum(dim=0).cpu()
            imp_acc[name] = sq if name not in imp_acc else imp_acc[name] + sq
            counts[name] = n_tok if name not in counts else counts[name] + n_tok
            if need_hessians:
                gram = (x_flat.t() @ x_flat).cpu()
                hess_acc[name] = gram if name not in hess_acc else hess_acc[name] + gram
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        for batch in calib_batches:
            model(batch)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    importance = {k: v / max(counts[k], 1) for k, v in imp_acc.items()}
    hessians = {k: (2.0 * v) / max(counts[k], 1) for k, v in hess_acc.items()}
    return importance, hessians


def _quantize_groups(
    w: torch.Tensor,
    bits: int,
    group_size: int,
    clip_grid: tuple[float, ...] = (1.0,),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Group-wise symmetric quantization returning (dequant_w, packed_codes, scales_fp16, padded_in)."""
    out_f, in_f = w.shape
    rem = in_f % group_size
    pad = (group_size - rem) if rem != 0 else 0
    w_pad = F.pad(w, (0, pad)) if pad > 0 else w
    padded_in = in_f + pad
    blocks = w_pad.reshape(-1, group_size)

    if bits in (2, 3):
        n_levels = 1 << bits
        qmin, qmax, offset = 0, n_levels - 1, (n_levels - 1) / 2.0
        span = offset
    else:
        qmax = (1 << (bits - 1)) - 1
        qmin, offset, span = -(1 << (bits - 1)), 0.0, float(qmax)

    base_max = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

    best_scales = (base_max / span).squeeze(-1)
    best_err = torch.full((blocks.shape[0],), float("inf"), device=w.device)
    for ratio in clip_grid:
        scales = (base_max * ratio) / span
        q = torch.clamp(torch.round(blocks / scales + offset), qmin, qmax)
        err = ((q - offset) * scales - blocks).pow(2).mean(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scales = torch.where(better, scales.squeeze(-1), best_scales)

    scales_fp16 = best_scales.to(torch.float16)
    q = torch.clamp(torch.round(blocks / scales_fp16.float().clamp(min=1e-8).unsqueeze(-1) + offset), qmin, qmax)
    if bits == 2:
        codes, codes_shape = _pack_2bit_codes(q.to(torch.uint8))
        q_unpacked = _unpack_2bit_codes(codes, codes_shape).float() - offset
    elif bits == 3:
        codes, codes_shape = _pack_3bit_codes(q.to(torch.uint8))
        q_unpacked = _unpack_3bit_codes(codes, codes_shape).float() - offset
    elif bits == 4:
        codes, codes_shape = pack_int4(q.to(torch.int8))
        q_unpacked = unpack_int4(codes, codes_shape).float()
    else:
        codes = q.to(torch.int8)
        q_unpacked = codes.float()

    w_hat = (q_unpacked * scales_fp16.float().unsqueeze(-1)).reshape(out_f, padded_in)[:, :in_f]
    return w_hat, codes, scales_fp16, padded_in


@torch.no_grad()
def _quantize_gptq_layer(
    w: torch.Tensor,
    hessian: torch.Tensor | None,
    bits: int,
    group_size: int,
    damp_percent: float = 0.01,
    gptq_block_size: int = 64,
) -> tuple[torch.Tensor, int]:
    if hessian is None:
        w_hat, codes, scales, _ = _quantize_groups(
            w, bits=bits, group_size=group_size, clip_grid=(1.0, 0.95, 0.9, 0.85)
        )
        total_bits = (codes.numel() * codes.element_size() + scales.numel() * scales.element_size()) * 8
        return w_hat, total_bits

    device = w.device
    w_work = w.clone()
    h_cpu = hessian.detach().float().cpu().clone()
    in_f = w_work.shape[1]
    dead = torch.diag(h_cpu) == 0
    h_cpu[dead, dead] = 1.0
    w_work[:, dead.to(device)] = 0.0

    damp = damp_percent * torch.diag(h_cpu).mean().clamp(min=1e-8)
    idx = torch.arange(in_f)
    h_cpu[idx, idx] += damp
    h_inv_cpu = torch.cholesky_inverse(torch.linalg.cholesky(h_cpu))
    h_inv = torch.linalg.cholesky(h_inv_cpu, upper=True).to(device)

    _, _, scales_fp16, padded_in = _quantize_groups(
        w_work, bits=bits, group_size=group_size, clip_grid=(1.0, 0.95, 0.9, 0.85)
    )
    scales_mat = scales_fp16.float().reshape(w_work.shape[0], padded_in // group_size)
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    q_full = torch.zeros((w_work.shape[0], padded_in), dtype=torch.int8, device=device)

    for i1 in range(0, in_f, gptq_block_size):
        i2 = min(i1 + gptq_block_size, in_f)
        count = i2 - i1
        w_blk = w_work[:, i1:i2].clone()
        err_blk = torch.zeros_like(w_blk)
        h_inv_blk = h_inv[i1:i2, i1:i2]

        for j in range(count):
            col = w_blk[:, j]
            s_col = scales_mat[:, (i1 + j) // group_size]
            q_col = torch.clamp(torch.round(col / s_col), qmin, qmax)
            q_full[:, i1 + j] = q_col.to(torch.int8)
            err = (col - q_col * s_col) / h_inv_blk[j, j]
            err_blk[:, j] = err
            if j + 1 < count:
                w_blk[:, j + 1 :] -= err.unsqueeze(1) * h_inv_blk[j, j + 1 :].unsqueeze(0)

        if i2 < in_f:
            w_work[:, i2:] -= err_blk @ h_inv[i1:i2, i2:]

    q_blocks = q_full.reshape(-1, group_size)
    if bits == 4:
        codes, codes_shape = pack_int4(q_blocks)
        q_unpacked = unpack_int4(codes, codes_shape)
    else:
        codes, q_unpacked = q_blocks, q_blocks
    w_hat = (q_unpacked.float() * scales_fp16.float().unsqueeze(-1)).reshape(w_work.shape[0], padded_in)[:, :in_f]
    total_bits = (codes.numel() * codes.element_size() + scales_fp16.numel() * scales_fp16.element_size()) * 8
    return w_hat, total_bits


@torch.no_grad()
def _quantize_residual_vq(
    w: torch.Tensor,
    block_size: int = 8,
    num_stages: int = 2,
    codebook_size: int = 256,
    iters: int = 12,
) -> tuple[torch.Tensor, int]:
    """Multi-stage residual vector quantization baseline."""
    out_f, in_f = w.shape
    rem = in_f % block_size
    pad = (block_size - rem) if rem != 0 else 0
    w_pad = F.pad(w, (0, pad)) if pad > 0 else w
    padded_in = in_f + pad
    blocks = w_pad.reshape(-1, block_size)

    device = blocks.device
    residual = blocks.clone()
    recon_total = torch.zeros_like(blocks)
    codebook_bits = 0

    for _ in range(num_stages):
        n = residual.shape[0]
        sample_n = min(n, 16384)
        samples = residual[torch.randperm(n, device=device)[:sample_n]]
        k = min(codebook_size, samples.shape[0])
        centroids = samples[torch.randperm(samples.shape[0], device=device)[:k]].clone()
        for _ in range(iters):
            assign = torch.cdist(samples, centroids).argmin(dim=-1)
            new_c = torch.zeros_like(centroids)
            counts = torch.bincount(assign, minlength=k).clamp(min=1).unsqueeze(-1)
            new_c.index_add_(0, assign, samples)
            centroids = new_c / counts
        centroids_fp16 = centroids.to(torch.float16).float()
        codebook_bits += centroids.numel() * 16

        # Assign all blocks in chunks
        stage_idx = []
        for s in range(0, n, 8192):
            stage_idx.append(torch.cdist(residual[s : s + 8192], centroids_fp16).argmin(dim=-1))
        idx = torch.cat(stage_idx, dim=0)
        stage_hat = centroids_fp16[idx]
        recon_total += stage_hat
        residual = residual - stage_hat

    w_hat = recon_total.reshape(out_f, padded_in)[:, :in_f]
    index_bits = blocks.shape[0] * num_stages * 8
    return w_hat, index_bits + codebook_bits


_MXFP_SPECS: dict[str, tuple[int, int, int, int, float, int]] = {
    # fmt: (elem_bits, exp_bits, mant_bits, bias, max_norm, floor(log2(max_norm)))
    "e2m1": (4, 2, 1, 1, 6.0, 2),
    "e2m3": (6, 2, 3, 1, 7.5, 2),
    "e3m2": (6, 3, 2, 3, 28.0, 4),
    "e4m3": (8, 4, 3, 7, 448.0, 8),
    "e5m2": (8, 5, 2, 15, 57344.0, 15),
}


@torch.no_grad()
def _quantize_mxfp(
    w: torch.Tensor,
    fmt: str = "e2m1",
    group_size: int = 32,
) -> tuple[torch.Tensor, int]:
    """Simulate OCP Microscaling (MXFP4/MXFP6/MXFP8) with shared E8M0 power-of-2 block scales."""
    key = fmt.lower()
    if key not in _MXFP_SPECS:
        raise ValueError(f"Unsupported MXFP format '{fmt}'; choose from {list(_MXFP_SPECS)}")
    elem_bits, _exp_bits, mant_bits, bias, max_norm, max_exp_elem = _MXFP_SPECS[key]

    out_f, in_f = w.shape
    rem = in_f % group_size
    pad = (group_size - rem) if rem != 0 else 0
    w_pad = F.pad(w, (0, pad)) if pad > 0 else w
    padded_in = in_f + pad
    blocks = w_pad.reshape(-1, group_size)

    max_abs = blocks.abs().amax(dim=-1, keepdim=True)
    shared_exp = torch.clamp(
        torch.floor(torch.log2(max_abs.clamp(min=2.0 ** -127))) - max_exp_elem,
        -127.0,
        127.0,
    )
    scale = torch.pow(2.0, shared_exp)
    scaled = blocks / scale

    min_norm = 2.0 ** (1 - bias)
    sub_step = 2.0 ** (1 - bias - mant_bits)
    ax = scaled.abs().clamp(max=max_norm)
    q_sub = torch.round(ax / sub_step) * sub_step
    e_elem = torch.floor(torch.log2(ax.clamp(min=min_norm)))
    step_norm = torch.pow(2.0, e_elem - mant_bits)
    q_norm = torch.round(ax / step_norm) * step_norm
    q_mag = torch.where(ax < min_norm, q_sub, q_norm).clamp(max=max_norm)
    q_val = torch.where(scaled == 0, torch.zeros_like(q_mag), torch.copysign(q_mag, scaled))

    w_hat = (q_val * scale).reshape(out_f, padded_in)[:, :in_f]
    bits_used = blocks.numel() * elem_bits + blocks.shape[0] * 8
    return w_hat, bits_used


def _hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard matrix for power-of-two n (QuaRot/QuIP# style)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard transform requires power-of-two block_size, got {n}")
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


@torch.no_grad()
def _quantize_hadamard_rtn(
    w: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
) -> tuple[torch.Tensor, int]:
    """Incoherence-rotated group quantization (QuaRot/QuIP# weight-rotation baseline)."""
    out_f, in_f = w.shape
    rem = in_f % group_size
    pad = (group_size - rem) if rem != 0 else 0
    w_pad = F.pad(w, (0, pad)) if pad > 0 else w
    padded_in = in_f + pad
    blocks = w_pad.reshape(-1, group_size)

    h = _hadamard_matrix(group_size, blocks.device, blocks.dtype)
    blocks_rot = blocks @ h
    blocks_rot_hat, codes, scales, _ = _quantize_groups(
        blocks_rot.reshape(out_f, padded_in), bits=bits, group_size=group_size
    )
    w_hat = (blocks_rot_hat.reshape(-1, group_size) @ h).reshape(out_f, padded_in)[:, :in_f]
    bits_used = (codes.numel() * codes.element_size() + scales.numel() * scales.element_size()) * 8
    return w_hat, bits_used


@torch.no_grad()
def apply_baseline_quantization(
    model: nn.Module,
    method_cfg: dict[str, Any],
    act_importance: dict[str, torch.Tensor] | None = None,
    hessians: dict[str, torch.Tensor] | None = None,
) -> dict[str, LayerCompressionStats]:
    """Quantize target linear layers in-place using a named baseline method."""
    mtype = method_cfg["type"]
    target_mods = method_cfg.get("target_modules")
    cfg_for_layers = AEConfig(target_modules=tuple(target_mods)) if target_mods is not None else AEConfig()
    layers = find_target_linear_layers(model, cfg_for_layers)
    stats_by_layer: dict[str, LayerCompressionStats] = {}

    for name, linear in layers:
        orig_dtype = linear.weight.dtype
        w = linear.weight.detach().float()

        if mtype == "rtn":
            w_hat, codes, scales, _ = _quantize_groups(
                w, bits=method_cfg.get("bits", 4), group_size=method_cfg.get("group_size", 64)
            )
            bits_used = (codes.numel() * codes.element_size() + scales.numel() * scales.element_size()) * 8
        elif mtype == "hadamard_rtn":
            w_hat, bits_used = _quantize_hadamard_rtn(
                w, bits=method_cfg.get("bits", 4), group_size=method_cfg.get("group_size", 64)
            )
        elif mtype == "awq_style":
            bits = method_cfg.get("bits", 4)
            gs = method_cfg.get("group_size", 64)
            imp = act_importance.get(name) if act_importance else None
            if imp is None:
                w_hat, codes, scales, _ = _quantize_groups(w, bits=bits, group_size=gs)
                bits_used = (codes.numel() * codes.element_size() + scales.numel() * scales.element_size()) * 8
            else:
                imp_rms = imp.float().to(w.device).clamp(min=1e-8).sqrt()
                best_err = float("inf")
                best_w_hat = w
                best_bits = w.numel() * bits
                for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                    s = imp_rms.pow(alpha).clamp(min=1e-4)
                    s = s / s.mean().clamp(min=1e-6)
                    w_scaled_hat, codes, scales, _ = _quantize_groups(w * s.unsqueeze(0), bits=bits, group_size=gs)
                    cand_hat = w_scaled_hat / s.unsqueeze(0)
                    err = float(((w - cand_hat) * imp_rms.unsqueeze(0)).pow(2).mean().item())
                    if err < best_err:
                        best_err = err
                        best_w_hat = cand_hat
                        best_bits = (
                            codes.numel() * codes.element_size()
                            + scales.numel() * scales.element_size()
                            + s.numel() * 2
                        ) * 8
                w_hat, bits_used = best_w_hat, best_bits
        elif mtype == "gptq_style":
            hess = hessians.get(name) if hessians else None
            w_hat, bits_used = _quantize_gptq_layer(
                w, hessian=hess, bits=method_cfg.get("bits", 4), group_size=method_cfg.get("group_size", 64)
            )
        elif mtype == "vq_ae":
            w_hat, bits_used = _quantize_residual_vq(
                w,
                block_size=method_cfg.get("block_size", 8),
                num_stages=method_cfg.get("num_stages", 2),
                codebook_size=method_cfg.get("codebook_size", 256),
                iters=method_cfg.get("kmeans_iters", 12),
            )
        elif mtype in ("mxfp", "mxfp4", "mxfp6", "mxfp8"):
            default_fmt = {"mxfp4": "e2m1", "mxfp6": "e2m3", "mxfp8": "e4m3"}.get(mtype, "e2m1")
            w_hat, bits_used = _quantize_mxfp(
                w,
                fmt=method_cfg.get("fmt", default_fmt),
                group_size=method_cfg.get("group_size", 32),
            )
        else:
            raise ValueError(f"Unknown baseline type: {mtype}")

        stats_by_layer[name] = _stats_from_reconstruction(w, w_hat, bits_used)
        linear.weight.data.copy_(w_hat.to(dtype=orig_dtype))

    return stats_by_layer
