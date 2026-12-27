#!/usr/bin/env python3
"""Systems characterization study for llm-ae: fused ARM64 NEON GEMV vs MXFP4/MXFP6/GroupRTN/FP32.

Produces:
  1. Parity verification of all 4 fused NEON kernels vs PyTorch references
  2. Layer-level fused vs unfused latency, effective DRAM bandwidth, and batch-size crossover (B=1..32)
  3. End-to-end Qwen2.5-0.5B (all 168 linear layers) memory footprint & B=1 KV-cached decode throughput
  4. Analytical vs measured Roofline metrics saved to JSON, Markdown, and a publication-grade figure
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoencoder_3d import AE3DConfig, PairedFoldAutoencoder3D, fold_weight_matrix_to_cubes
from baselines import _quantize_groups, _quantize_mxfp, pack_int4
from compress import _encode_blocks_to_payload, decode_layer_payload
from kernels import FastDecodedLinear, load_native_kernels


# ---------------------------------------------------------------------------
# Bit-packing helpers for baseline fused NEON kernels (MXFP4 E2M1, MXFP6 E2M3)
# ---------------------------------------------------------------------------

_MXFP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def encode_grouprtn_int4(w: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pack row-major weight (out_f, in_f) into uint8 nibbles (out_f, padded_in//2) + fp16 scales."""
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    w_pad = F.pad(w.float(), (0, pad)) if pad > 0 else w.float()
    padded_in = in_f + pad
    blocks = w_pad.reshape(out_f, -1, group_size)
    max_abs = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales_f16 = (max_abs / 7.0).squeeze(-1).to(torch.float16)
    sc = scales_f16.float().clamp(min=1e-8).unsqueeze(-1)
    q = torch.clamp(torch.round(blocks / sc), -8, 7).to(torch.int16) + 8
    q_pairs = q.reshape(out_f, padded_in // 2, 2)
    packed = (q_pairs[..., 0] | (q_pairs[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, scales_f16.contiguous(), padded_in


def encode_mxfp4_e2m1(w: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Encode (out_f, in_f) into OCP MXFP4 (E2M1) packed uint8 nibbles + E8M0 uint8 scales."""
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    w_pad = F.pad(w.float(), (0, pad)) if pad > 0 else w.float()
    padded_in = in_f + pad
    blocks = w_pad.reshape(out_f, -1, group_size)

    max_abs = blocks.abs().amax(dim=-1, keepdim=True)
    shared_exp = torch.clamp(torch.floor(torch.log2(max_abs.clamp(min=2.0 ** -127))) - 2.0, -127.0, 127.0)
    e8m0 = (shared_exp + 127.0).squeeze(-1).to(torch.uint8).contiguous()
    scale = torch.pow(2.0, shared_exp)
    scaled = blocks / scale

    # Nearest E2M1 magnitude index (0..7)
    pos_vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    dists = (scaled.abs().unsqueeze(-1) - pos_vals).abs()
    mag_idx = dists.argmin(dim=-1).to(torch.uint8)
    sign_bit = (scaled < 0).to(torch.uint8) << 3
    code4 = (sign_bit | mag_idx).reshape(out_f, padded_in // 2, 2)
    packed = (code4[..., 0] | (code4[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, e8m0, padded_in


def encode_mxfp6_e2m3(w: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Encode (out_f, in_f) into OCP MXFP6 (E2M3) unaligned 6-bit stream (3 bytes per 4 elems) + E8M0."""
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    w_pad = F.pad(w.float(), (0, pad)) if pad > 0 else w.float()
    padded_in = in_f + pad
    blocks = w_pad.reshape(out_f, -1, group_size)

    max_abs = blocks.abs().amax(dim=-1, keepdim=True)
    shared_exp = torch.clamp(torch.floor(torch.log2(max_abs.clamp(min=2.0 ** -127))) - 2.0, -127.0, 127.0)
    e8m0 = (shared_exp + 127.0).squeeze(-1).to(torch.uint8).contiguous()
    scale = torch.pow(2.0, shared_exp)
    scaled = blocks / scale

    # Exact 32 positive E2M3 values (exp in 0..3, mant in 0..7)
    pos_vals = []
    for c in range(32):
        e = (c >> 3) & 3
        m = c & 7
        pos_vals.append(m * 0.125 if e == 0 else (1.0 + m * 0.125) * (1 << (e - 1)))
    pos_t = torch.tensor(pos_vals, dtype=torch.float32)
    mag_idx = (scaled.abs().unsqueeze(-1) - pos_t).abs().argmin(dim=-1).to(torch.uint8)
    sign_bit = (scaled < 0).to(torch.uint8) << 5
    code6 = (sign_bit | mag_idx).reshape(out_f, padded_in // 4, 4).to(torch.int32)

    q0, q1, q2, q3 = code6[..., 0], code6[..., 1], code6[..., 2], code6[..., 3]
    b0 = (q0 | ((q1 & 0x03) << 6)).to(torch.uint8)
    b1 = ((q1 >> 2) | ((q2 & 0x0F) << 4)).to(torch.uint8)
    b2 = ((q2 >> 4) | (q3 << 2)).to(torch.uint8)
    packed = torch.stack([b0, b1, b2], dim=-1).reshape(out_f, (padded_in // 4) * 3).contiguous()
    return packed, e8m0, padded_in


def _decode_mxfp4_ref(packed: torch.Tensor, e8m0: torch.Tensor, orig_w: int, group_size: int = 32) -> torch.Tensor:
    out_f = packed.shape[0]
    lo = (packed & 0x0F).to(torch.long)
    hi = ((packed >> 4) & 0x0F).to(torch.long)
    codes = torch.stack([lo, hi], dim=-1).reshape(out_f, -1, group_size)
    scales = torch.pow(2.0, e8m0.float() - 127.0).unsqueeze(-1)
    return (_MXFP4_LUT[codes] * scales).reshape(out_f, -1)[:, :orig_w]


def _decode_mxfp6_ref(packed: torch.Tensor, e8m0: torch.Tensor, orig_w: int, group_size: int = 32) -> torch.Tensor:
    out_f = packed.shape[0]
    trip = packed.reshape(out_f, -1, 3).to(torch.int32)
    b0, b1, b2 = trip[..., 0], trip[..., 1], trip[..., 2]
    q0 = b0 & 0x3F
    q1 = ((b0 >> 6) | (b1 << 2)) & 0x3F
    q2 = ((b1 >> 4) | (b2 << 4)) & 0x3F
    q3 = (b2 >> 2) & 0x3F
    codes = torch.stack([q0, q1, q2, q3], dim=-1).reshape(out_f, -1, group_size)
    pos_vals = [((c & 7) * 0.125 if ((c >> 3) & 3) == 0 else (1.0 + (c & 7) * 0.125) * (1 << (((c >> 3) & 3) - 1))) for c in range(32)]
    lut = torch.tensor(pos_vals + [-v for v in pos_vals], dtype=torch.float32)
    scales = torch.pow(2.0, e8m0.float() - 127.0).unsqueeze(-1)
    return (lut[codes.long()] * scales).reshape(out_f, -1)[:, :orig_w]


# ---------------------------------------------------------------------------
# Drop-in fused nn.Module wrappers for end-to-end LLM decode benchmarking
# ---------------------------------------------------------------------------

class Fused3DFoldLinear(nn.Module):
    def __init__(self, payload: dict, sub_ae, ext) -> None:
        super().__init__()
        self.ext = ext
        pm = payload["pack_meta"]
        self.fold_axis_int = 0 if str(pm["fold_axis"]) == "row" else 1
        self.depth = int(pm["depth"])
        self.orig_h, self.orig_w = int(pm["orig_shape"][0]), int(pm["orig_shape"][1])
        self.sub_h, self.sub_w = int(pm["sub_hw"][0]), int(pm["sub_hw"][1])
        self.padded_h, self.padded_w = int(pm["padded_hw"][0]), int(pm["padded_hw"][1])
        self.scale_group_size = int(payload.get("scale_group_size", sub_ae.cfg.scale_group_size))
        self.register_buffer("codes", payload["codes"].contiguous())
        self.register_buffer("latent_scale", payload["latent_scale"].contiguous())
        self.register_buffer("dec_w", sub_ae.dec_proj.weight.detach().float().contiguous())
        self.register_buffer("dec_b", sub_ae.dec_proj.bias.detach().float().contiguous())
        if getattr(sub_ae, "dec_c", None) is not None:
            self.register_buffer("dec_c", sub_ae.dec_c.detach().float().contiguous())
        else:
            self.dec_c = None
        self.register_buffer("inv_scale", (1.0 / sub_ae.get_weight_scale(payload.get("group_idx"))).float().contiguous())
        if payload.get("bias") is not None:
            self.register_buffer("bias", payload["bias"].detach().float().contiguous())
        else:
            self.bias = None

    def storage_bytes(self) -> int:
        b = self.codes.numel() * self.codes.element_size() + self.latent_scale.numel() * self.latent_scale.element_size()
        if self.bias is not None:
            b += self.bias.numel() * 2
        return b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        y2 = self.ext.fused_3d_fold_gemv_cpu(
            x2, self.codes, self.latent_scale, self.dec_c, self.dec_w, self.dec_b, self.inv_scale,
            self.depth, 8, 8, self.scale_group_size,
            self.orig_h, self.orig_w, self.sub_h, self.sub_w, self.padded_h, self.padded_w,
            self.fold_axis_int, self.bias,
        )
        return y2.reshape(*orig_shape[:-1], self.orig_h)


class FusedGroupRTNLinear(nn.Module):
    def __init__(self, packed: torch.Tensor, scales: torch.Tensor, orig_h: int, orig_w: int, padded_in: int, gs: int, bias, ext) -> None:
        super().__init__()
        self.ext = ext
        self.orig_h, self.orig_w, self.padded_in, self.gs = orig_h, orig_w, padded_in, gs
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", bias.detach().float().contiguous() if bias is not None else None)

    def storage_bytes(self) -> int:
        return self.packed.numel() + self.scales.numel() * 2 + (self.bias.numel() * 2 if self.bias is not None else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        y2 = self.ext.fused_grouprtn_int4_gemv_cpu(
            x.reshape(-1, orig_shape[-1]), self.packed, self.scales,
            self.orig_h, self.orig_w, self.padded_in, self.gs, self.bias,
        )
        return y2.reshape(*orig_shape[:-1], self.orig_h)


class FusedMXFP4Linear(nn.Module):
    def __init__(self, packed: torch.Tensor, e8m0: torch.Tensor, orig_h: int, orig_w: int, padded_in: int, gs: int, bias, ext) -> None:
        super().__init__()
        self.ext = ext
        self.orig_h, self.orig_w, self.padded_in, self.gs = orig_h, orig_w, padded_in, gs
        self.register_buffer("packed", packed)
        self.register_buffer("e8m0", e8m0)
        self.register_buffer("bias", bias.detach().float().contiguous() if bias is not None else None)

    def storage_bytes(self) -> int:
        return self.packed.numel() + self.e8m0.numel() + (self.bias.numel() * 2 if self.bias is not None else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        y2 = self.ext.fused_mxfp4_gemv_cpu(
            x.reshape(-1, orig_shape[-1]), self.packed, self.e8m0,
            self.orig_h, self.orig_w, self.padded_in, self.gs, self.bias,
        )
        return y2.reshape(*orig_shape[:-1], self.orig_h)


class FusedMXFP6Linear(nn.Module):
    def __init__(self, packed: torch.Tensor, e8m0: torch.Tensor, orig_h: int, orig_w: int, padded_in: int, gs: int, bias, ext) -> None:
        super().__init__()
        self.ext = ext
        self.orig_h, self.orig_w, self.padded_in, self.gs = orig_h, orig_w, padded_in, gs
        self.register_buffer("packed", packed)
        self.register_buffer("e8m0", e8m0)
        self.register_buffer("bias", bias.detach().float().contiguous() if bias is not None else None)

    def storage_bytes(self) -> int:
        return self.packed.numel() + self.e8m0.numel() + (self.bias.numel() * 2 if self.bias is not None else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        y2 = self.ext.fused_mxfp6_gemv_cpu(
            x.reshape(-1, orig_shape[-1]), self.packed, self.e8m0,
            self.orig_h, self.orig_w, self.padded_in, self.gs, self.bias,
        )
        return y2.reshape(*orig_shape[:-1], self.orig_h)


def _make_dummy_3d_ae(depth: int = 4) -> PairedFoldAutoencoder3D:
    cfg = AE3DConfig(
        depth=depth, tile_h=8, tile_w=8, latent_dim=depth * 64,
        latent_bits=4, scale_group_size=64, self_fold=True,
        fold_axis="auto", use_compander=True, num_groups=1,
    )
    ae = PairedFoldAutoencoder3D(cfg).eval()
    with torch.no_grad():
        for br in (ae.row_ae, ae.col_ae):
            br.dec_c.fill_(0.12)
            br.dec_proj.weight.copy_(torch.eye(4) * 0.9 + 0.05)
            br.dec_proj.bias.uniform_(-0.01, 0.01)
    return ae


def verify_parity(ext) -> dict[str, float]:
    torch.manual_seed(42)
    errs: dict[str, float] = {}
    ae = _make_dummy_3d_ae(depth=4)
    for axis in ("row", "col"):
        w = torch.randn(35, 29) * 0.05
        b = torch.randn(35) * 0.02
        x = torch.randn(5, 29)
        sub_ae = ae.branch(axis)
        cubes, pm = fold_weight_matrix_to_cubes(w, depth=4, tile_h=8, tile_w=8, fold_axis=axis)
        payload = _encode_blocks_to_payload(
            cubes, sub_ae, batch_size=256,
            base_payload={"orig_shape": [35, 29], "pack_meta": pm, "fold_axis": axis, "group_idx": 0},
            group_idx=0,
        )
        payload["bias"] = b
        ref_w = decode_layer_payload(payload, ae)
        ref_y = F.linear(x, ref_w, b)
        mod = Fused3DFoldLinear(payload, sub_ae, ext)
        got_y = mod(x)
        errs[f"3d_fold_int4_{axis}"] = float((ref_y - got_y).abs().max().item())

    w = torch.randn(37, 70) * 0.05
    b = torch.randn(37) * 0.02
    x = torch.randn(3, 70)

    p_rtn, s_rtn, pad_rtn = encode_grouprtn_int4(w, 64)
    ref_rtn_w = (torch.stack([(p_rtn & 0x0F).to(torch.int8) - 8, ((p_rtn >> 4) & 0x0F).to(torch.int8) - 8], dim=-1)
                 .reshape(37, -1, 64).float() * s_rtn.float().unsqueeze(-1)).reshape(37, -1)[:, :70]
    errs["grouprtn_int4_g64"] = float((F.linear(x, ref_rtn_w, b) - FusedGroupRTNLinear(p_rtn, s_rtn, 37, 70, pad_rtn, 64, b, ext)(x)).abs().max().item())

    p_mx4, s_mx4, pad_mx4 = encode_mxfp4_e2m1(w, 32)
    ref_mx4_w = _decode_mxfp4_ref(p_mx4, s_mx4, 70, 32)
    errs["mxfp4_e2m1_g32"] = float((F.linear(x, ref_mx4_w, b) - FusedMXFP4Linear(p_mx4, s_mx4, 37, 70, pad_mx4, 32, b, ext)(x)).abs().max().item())

    p_mx6, s_mx6, pad_mx6 = encode_mxfp6_e2m3(w, 32)
    ref_mx6_w = _decode_mxfp6_ref(p_mx6, s_mx6, 70, 32)
    errs["mxfp6_e2m3_g32"] = float((F.linear(x, ref_mx6_w, b) - FusedMXFP6Linear(p_mx6, s_mx6, 37, 70, pad_mx6, 32, b, ext)(x)).abs().max().item())

    for k, v in errs.items():
        assert v < 1e-4, f"Parity failure for {k}: max_err={v}"
    print("[Parity] ALL PASSED:", {k: f"{v:.2e}" for k, v in errs.items()})
    return errs


def _bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


@torch.no_grad()
def bench_layer_crossover(ext) -> list[dict]:
    shapes = [
        (896, 896),
        (4864, 896),
        (2048, 2048),
        (11008, 2048),
        (3072, 3072),
    ]
    batches = [1, 4, 8, 16, 32]
    ae = _make_dummy_3d_ae(depth=4)
    rows: list[dict] = []

    for out_f, in_f in shapes:
        iters = 20 if out_f * in_f <= 4_500_000 else 8
        w = torch.randn(out_f, in_f, dtype=torch.float32) * 0.04
        w_f16 = w.half()
        b = None
        sub_ae = ae.branch("row")
        cubes, pm = fold_weight_matrix_to_cubes(w, depth=4, tile_h=8, tile_w=8, fold_axis="row")
        payload = _encode_blocks_to_payload(
            cubes, sub_ae, batch_size=8192,
            base_payload={"orig_shape": [out_f, in_f], "pack_meta": pm, "fold_axis": "row", "group_idx": 0},
            group_idx=0,
        )
        payload["bias"] = b

        unfused_3d = FastDecodedLinear(payload, ae).eval()
        fused_3d = Fused3DFoldLinear(payload, sub_ae, ext).eval()

        p_rtn, s_rtn, pad_rtn = encode_grouprtn_int4(w, 64)
        fused_rtn = FusedGroupRTNLinear(p_rtn, s_rtn, out_f, in_f, pad_rtn, 64, b, ext).eval()

        p_mx4, s_mx4, pad_mx4 = encode_mxfp4_e2m1(w, 32)
        fused_mx4 = FusedMXFP4Linear(p_mx4, s_mx4, out_f, in_f, pad_mx4, 32, b, ext).eval()

        p_mx6, s_mx6, pad_mx6 = encode_mxfp6_e2m3(w, 32)
        fused_mx6 = FusedMXFP6Linear(p_mx6, s_mx6, out_f, in_f, pad_mx6, 32, b, ext).eval()

        bytes_map = {
            "FP32-Dense": out_f * in_f * 4,
            "FP16-Dense": out_f * in_f * 2,
            "3D-Fold-Unfused": fused_3d.storage_bytes(),
            "3D-Fold-Fused": fused_3d.storage_bytes(),
            "GroupRTN-INT4-Fused": fused_rtn.storage_bytes(),
            "MXFP4-E2M1-Fused": fused_mx4.storage_bytes(),
            "MXFP6-E2M3-Fused": fused_mx6.storage_bytes(),
        }

        print(f"\n[Layer {out_f}x{in_f}] weight bytes FP16={bytes_map['FP16-Dense']/1e6:.2f}MB | 3D-Fold={bytes_map['3D-Fold-Fused']/1e6:.2f}MB | MXFP6={bytes_map['MXFP6-E2M3-Fused']/1e6:.2f}MB")
        for B in batches:
            x = torch.randn(B, in_f, dtype=torch.float32)
            # Only measure full batch sweep on representative shapes to keep runtime crisp
            if (out_f, in_f) not in ((4864, 896), (2048, 2048)) and B not in (1, 8, 32):
                continue
            runners = [
                ("FP32-Dense", lambda: F.linear(x, w)),
                ("3D-Fold-Unfused", lambda: unfused_3d(x)),
                ("3D-Fold-Fused", lambda: fused_3d(x)),
                ("GroupRTN-INT4-Fused", lambda: fused_rtn(x)),
                ("MXFP4-E2M1-Fused", lambda: fused_mx4(x)),
                ("MXFP6-E2M3-Fused", lambda: fused_mx6(x)),
            ]
            res_b = {}
            for name, fn in runners:
                ms = _bench_ms(fn, warmup=3, iters=iters)
                w_bytes = bytes_map[name]
                eff_gbps = (w_bytes / (ms / 1000.0)) / 1e9
                flops = 2.0 * B * out_f * in_f
                ai = flops / max(w_bytes + B * (in_f + out_f) * 4, 1)
                gflops = (flops / (ms / 1000.0)) / 1e9
                rec = {
                    "shape": f"{out_f}x{in_f}",
                    "out_f": out_f,
                    "in_f": in_f,
                    "batch": B,
                    "method": name,
                    "latency_ms": ms,
                    "weight_bytes": w_bytes,
                    "eff_bw_gbps": eff_gbps,
                    "gflops": gflops,
                    "arith_intensity": ai,
                }
                rows.append(rec)
                res_b[name] = ms
            print(
                f"  B={B:2d} | FP32={res_b['FP32-Dense']:6.3f}ms | "
                f"Unf3D={res_b['3D-Fold-Unfused']:6.3f} | Fus3D={res_b['3D-Fold-Fused']:6.3f} | "
                f"RTN4={res_b['GroupRTN-INT4-Fused']:6.3f} | MX4={res_b['MXFP4-E2M1-Fused']:6.3f} | MX6={res_b['MXFP6-E2M3-Fused']:6.3f}"
            )
    return rows


@torch.no_grad()
def bench_e2e_qwen05b(ext) -> list[dict]:
    """End-to-end B=1 KV-cached autoregressive decode throughput on real Qwen2.5-0.5B (all 168 linear layers)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModelForCausalLM

    print("\n[E2E] Loading Qwen/Qwen2.5-0.5B (CPU, float32)...")
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32).eval()
    target_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    def _replace_layers(model, mode: str):
        ae = _make_dummy_3d_ae(depth=4)
        sub_ae = ae.branch("row")
        total_bytes = 0
        count = 0
        for name, mod in list(model.named_modules()):
            if not isinstance(mod, nn.Linear) or not name.endswith(target_suffixes):
                continue
            parent_name, attr = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            w = mod.weight.detach().float()
            b = mod.bias.detach().float() if mod.bias is not None else None
            out_f, in_f = w.shape
            if mode == "FP32-Dense":
                total_bytes += out_f * in_f * 4 + (out_f * 4 if b is not None else 0)
            elif mode == "FP16-Storage-Ref":
                total_bytes += out_f * in_f * 2 + (out_f * 2 if b is not None else 0)
            elif mode in ("3D-Fold-Unfused", "3D-Fold-Fused"):
                cubes, pm = fold_weight_matrix_to_cubes(w, depth=4, tile_h=8, tile_w=8, fold_axis="row")
                payload = _encode_blocks_to_payload(
                    cubes, sub_ae, batch_size=8192,
                    base_payload={"orig_shape": [out_f, in_f], "pack_meta": pm, "fold_axis": "row", "group_idx": 0},
                    group_idx=0,
                )
                payload["bias"] = b
                rep = FastDecodedLinear(payload, ae) if mode == "3D-Fold-Unfused" else Fused3DFoldLinear(payload, sub_ae, ext)
                total_bytes += (
                    payload["codes"].numel()
                    + payload["latent_scale"].numel() * 2
                    + (out_f * 2 if b is not None else 0)
                )
                setattr(parent, attr, rep)
            elif mode == "GroupRTN-INT4-Fused":
                p, s, pad = encode_grouprtn_int4(w, 64)
                rep = FusedGroupRTNLinear(p, s, out_f, in_f, pad, 64, b, ext)
                total_bytes += rep.storage_bytes()
                setattr(parent, attr, rep)
            elif mode == "MXFP4-E2M1-Fused":
                p, s, pad = encode_mxfp4_e2m1(w, 32)
                rep = FusedMXFP4Linear(p, s, out_f, in_f, pad, 32, b, ext)
                total_bytes += rep.storage_bytes()
                setattr(parent, attr, rep)
            elif mode == "MXFP6-E2M3-Fused":
                p, s, pad = encode_mxfp6_e2m3(w, 32)
                rep = FusedMXFP6Linear(p, s, out_f, in_f, pad, 32, b, ext)
                total_bytes += rep.storage_bytes()
                setattr(parent, attr, rep)
            count += 1
        return total_bytes, count

    def _measure_decode(model, prompt_len: int = 32, gen_tokens: int = 16, warmup: int = 2) -> tuple[float, float]:
        prompt = torch.randint(10, 1000, (1, prompt_len), dtype=torch.long)
        # Warmup
        for _ in range(warmup):
            out = model(input_ids=prompt, use_cache=True)
            pkv = out.past_key_values
            nxt = torch.tensor([[100]], dtype=torch.long)
            out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)

        # Prefill timing (3 reps)
        t0 = time.perf_counter()
        for _ in range(3):
            out = model(input_ids=prompt, use_cache=True)
        prefill_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

        # B=1 KV-cached autoregressive decode timing
        out = model(input_ids=prompt, use_cache=True)
        pkv = out.past_key_values
        cur = out.logits[:, -1:, :].argmax(dim=-1)
        t0 = time.perf_counter()
        for _ in range(gen_tokens):
            out = model(input_ids=cur, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            cur = out.logits[:, -1:, :].argmax(dim=-1)
        decode_ms_tok = (time.perf_counter() - t0) * 1000.0 / gen_tokens
        return prefill_ms, decode_ms_tok

    modes = [
        "FP32-Dense",
        "GroupRTN-INT4-Fused",
        "MXFP4-E2M1-Fused",
        "MXFP6-E2M3-Fused",
        "3D-Fold-Fused",
        "3D-Fold-Unfused",
    ]
    results = []
    for mode in modes:
        m = copy.deepcopy(base)
        nbytes, nlayers = _replace_layers(m, mode)
        n_gen = 8 if mode == "3D-Fold-Unfused" else 16
        prefill_ms, dec_ms = _measure_decode(m, prompt_len=32, gen_tokens=n_gen, warmup=1)
        tok_s = 1000.0 / max(dec_ms, 1e-6)
        bw_gbps = (nbytes / (dec_ms / 1000.0)) / 1e9
        rec = {
            "mode": mode,
            "n_replaced": nlayers,
            "linear_bytes_mb": nbytes / (1024 ** 2),
            "bpw_linear": (nbytes * 8.0) / 357_892_096,  # exact linear param count updated below
            "prefill_32_ms": prefill_ms,
            "decode_ms_per_tok": dec_ms,
            "decode_tok_per_s": tok_s,
            "effective_linear_bw_gbps": bw_gbps,
        }
        results.append(rec)
        print(
            f"  {mode:22s} | {rec['linear_bytes_mb']:6.1f} MB | "
            f"prefill32={prefill_ms:7.1f} ms | decode={dec_ms:6.2f} ms/tok ({tok_s:5.2f} tok/s) | effBW={bw_gbps:5.2f} GB/s"
        )
        del m
        gc.collect()

    # Exact linear parameter count for accurate BPW reporting
    exact_params = sum(
        mod.weight.numel() for name, mod in base.named_modules()
        if isinstance(mod, nn.Linear) and name.endswith(target_suffixes)
    )
    for r in results:
        r["bpw_linear"] = (r["linear_bytes_mb"] * (1024 ** 2) * 8.0) / exact_params
        r["exact_linear_params"] = exact_params
    return results


def make_figure(layer_rows: list[dict], e2e_rows: list[dict], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6))

    # Panel A: Batch-size crossover on 4864x896 (Qwen2.5-0.5B gate/up_proj)
    ax = axes[0]
    palette = {
        "FP32-Dense": ("#333333", "-", "o"),
        "3D-Fold-Unfused": ("#c44e52", "--", "x"),
        "3D-Fold-Fused": ("#1f77b4", "-", "s"),
        "GroupRTN-INT4-Fused": ("#2ca02c", "-.", "^"),
        "MXFP4-E2M1-Fused": ("#ff7f0e", ":", "d"),
        "MXFP6-E2M3-Fused": ("#9467bd", "--", "v"),
    }
    sub = [r for r in layer_rows if r["shape"] == "4864x896"]
    for m, (col, ls, mk) in palette.items():
        pts = sorted([(r["batch"], r["latency_ms"]) for r in sub if r["method"] == m])
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=m.replace("-Fused", "").replace("-Unfused", " (unfused)"), color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6)
    ax.set_title("(a) Batch Crossover (4864×896 FFN)")
    ax.set_xlabel("Batch Size B")
    ax.set_ylabel("Latency (ms) ↓")
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 8, 16, 32])
    ax.legend(fontsize=6.8, loc="upper left", frameon=True)

    # Panel B: Effective DRAM weight bandwidth across B=1 layers
    ax = axes[1]
    b1_shapes = ["896x896", "4864x896", "2048x2048", "11008x2048", "3072x3072"]
    methods_b = ["3D-Fold-Unfused", "3D-Fold-Fused", "GroupRTN-INT4-Fused", "MXFP4-E2M1-Fused", "MXFP6-E2M3-Fused"]
    labels_b = ["3D-Fold\n(unfused)", "3D-Fold\n(fused)", "GroupRTN\nINT4", "MXFP4\n(E2M1)", "MXFP6\n(E2M3)"]
    means_bw = []
    cols_b = ["#c44e52", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    for m in methods_b:
        vals = [r["eff_bw_gbps"] for r in layer_rows if r["batch"] == 1 and r["method"] == m and r["shape"] in b1_shapes]
        means_bw.append(float(np.mean(vals)) if vals else 0.0)
    bars = ax.bar(labels_b, means_bw, color=cols_b, width=0.65)
    for bar, val in zip(bars, means_bw):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("(b) Mean Effective Weight BW (B=1)")
    ax.set_ylabel("Compressed Bytes / Latency (GB/s) ↑")
    ax.set_ylim(0, max(means_bw) * 1.25 if means_bw else 10)

    # Panel C: End-to-End Qwen2.5-0.5B decode throughput (tok/s) & linear storage
    ax = axes[2]
    order = ["FP32-Dense", "3D-Fold-Unfused", "3D-Fold-Fused", "MXFP6-E2M3-Fused", "MXFP4-E2M1-Fused", "GroupRTN-INT4-Fused"]
    by_mode = {r["mode"]: r for r in e2e_rows}
    xs, ys, lbs, cs = [], [], [], []
    cmap = {
        "FP32-Dense": "#333333", "3D-Fold-Unfused": "#c44e52", "3D-Fold-Fused": "#1f77b4",
        "MXFP6-E2M3-Fused": "#9467bd", "MXFP4-E2M1-Fused": "#ff7f0e", "GroupRTN-INT4-Fused": "#2ca02c",
    }
    short = {
        "FP32-Dense": "FP32", "3D-Fold-Unfused": "3D-Fold\n(unfused)", "3D-Fold-Fused": "3D-Fold\n(fused)",
        "MXFP6-E2M3-Fused": "MXFP6\n(fused)", "MXFP4-E2M1-Fused": "MXFP4\n(fused)", "GroupRTN-INT4-Fused": "GRTN4\n(fused)",
    }
    for m in order:
        if m in by_mode:
            xs.append(short[m])
            ys.append(by_mode[m]["decode_tok_per_s"])
            lbs.append(f"{by_mode[m]['decode_tok_per_s']:.1f}\n({by_mode[m]['linear_bytes_mb']:.0f}MB)")
            cs.append(cmap[m])
    bars = ax.bar(xs, ys, color=cs, width=0.65)
    for bar, txt in zip(bars, lbs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, txt, ha="center", va="bottom", fontsize=6.6)
    ax.set_title("(c) E2E Qwen2.5-0.5B Decode (B=1)")
    ax.set_ylabel("Tokens / Second (tok/s) ↑")
    ax.set_ylim(0, max(ys) * 1.28 if ys else 10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Saved {out_path}")


def main() -> int:
    out_dir = ROOT / "experiments" / "systems_study"
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = load_native_kernels()
    assert ext is not None, "Failed to load llm_ae_kernels"
    print(f"Platform: {platform.system()} {platform.machine()} | threads={torch.get_num_threads()} | NEON={ext.has_neon()}")

    parity = verify_parity(ext)
    layer_rows = bench_layer_crossover(ext)
    e2e_rows = bench_e2e_qwen05b(ext)

    fig_path = ROOT / "paper" / "figures" / "systems_roofline_and_e2e.png"
    make_figure(layer_rows, e2e_rows, fig_path)

    payload = {
        "platform": f"{platform.system()} {platform.machine()}",
        "torch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "has_neon": bool(ext.has_neon()),
        "parity_max_err": parity,
        "layer_benchmarks": layer_rows,
        "e2e_qwen05b": e2e_rows,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))

    # Concise Markdown summary
    lines = [
        "# Systems Performance Study: Fused ARM64 NEON Kernels & E2E Decode",
        "",
        f"- **Platform:** `{payload['platform']}` | **torch:** `{torch.__version__}` | **threads:** `{torch.get_num_threads()}` | **NEON:** `{payload['has_neon']}`",
        "",
        "## End-to-End `Qwen/Qwen2.5-0.5B` (168 Linear Layers, `B=1` KV-Cached Decode)",
        "",
        "| Mode | Linear Size (MB) | BPW | Prefill-32 (ms) | Decode (ms/tok) | Throughput (tok/s) | Eff. Weight BW (GB/s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in e2e_rows:
        lines.append(
            f"| `{r['mode']}` | {r['linear_bytes_mb']:.1f} | {r['bpw_linear']:.2f} | {r['prefill_32_ms']:.1f} | "
            f"{r['decode_ms_per_tok']:.2f} | {r['decode_tok_per_s']:.2f} | {r['effective_linear_bw_gbps']:.2f} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"\nSaved {out_dir / 'report.md'} and {out_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
