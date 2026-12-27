"""Microbenchmark NEON (Apple M4 / Raspberry Pi) and CUDA (Kaggle GPU) decode kernels vs eager PyTorch."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoencoder_3d import AE3DConfig, PairedFoldAutoencoder3D, fold_weight_matrix_to_cubes
from compress import _encode_blocks_to_payload, decode_layer_payload
from infer import OnTheFlyDecodedLinear
from kernels import FastDecodedLinear, decode_layer_payload_fast, kernel_capabilities


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def benchmark_shape(
    shape: tuple[int, int],
    depth: int,
    latent_bits: int,
    device: torch.device,
    iters: int,
    warmup: int,
) -> None:
    out_f, in_f = shape
    cfg = AE3DConfig(
        depth=depth,
        tile_h=8,
        tile_w=8,
        latent_dim=depth * 64,
        latent_bits=latent_bits,
        scale_group_size=64,
        self_fold=True,
        fold_axis="auto",
        use_compander=True,
        num_groups=1,
    )
    ae = PairedFoldAutoencoder3D(cfg).to(device).eval()
    with torch.no_grad():
        ae.row_ae.dec_c.fill_(0.12)
        ae.row_ae.dec_proj.weight.copy_(torch.eye(4, device=device) * 0.9 + 0.05)

    w = torch.randn((out_f, in_f), dtype=torch.float16, device=device) * 0.04
    cubes, pack_meta = fold_weight_matrix_to_cubes(w.float(), depth=depth, tile_h=8, tile_w=8, fold_axis="row")
    payload = _encode_blocks_to_payload(
        cubes.cpu(),
        ae.row_ae,
        batch_size=8192,
        base_payload={"orig_shape": [out_f, in_f], "pack_meta": pack_meta, "fold_axis": "row", "group_idx": 0},
        group_idx=0,
    )
    payload["codes"] = payload["codes"].to(device)
    payload["latent_scale"] = payload["latent_scale"].to(device)
    payload["bias"] = None

    ref_w = decode_layer_payload(payload, ae)
    fast_w = decode_layer_payload_fast(payload, ae, out_dtype=torch.float32)
    max_diff = float((ref_w - fast_w).abs().max().item())

    eager_lin = OnTheFlyDecodedLinear(payload, ae).to(device).eval()
    fast_lin = FastDecodedLinear(payload, ae).to(device).eval()
    x_dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
    x1 = torch.randn((1, in_f), dtype=x_dtype, device=device)

    for _ in range(warmup):
        _ = decode_layer_payload(payload, ae)
        _ = decode_layer_payload_fast(payload, ae, out_dtype=x_dtype)
        _ = eager_lin(x1)
        _ = fast_lin(x1)
    _sync(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = decode_layer_payload(payload, ae)
    _sync(device)
    eager_decode_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = decode_layer_payload_fast(payload, ae, out_dtype=x_dtype)
    _sync(device)
    fast_decode_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = eager_lin(x1)
    _sync(device)
    eager_fwd_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fast_lin(x1)
    _sync(device)
    fast_fwd_ms = (time.perf_counter() - t0) * 1000.0 / iters

    out_bytes = out_f * in_f * (2 if x_dtype == torch.float16 else 4)
    fast_gbps = (out_bytes / (fast_decode_ms / 1000.0)) / 1e9
    speedup_decode = eager_decode_ms / max(fast_decode_ms, 1e-9)
    speedup_fwd = eager_fwd_ms / max(fast_fwd_ms, 1e-9)
    print(
        f"({out_f:4d}x{in_f:4d}, d={depth}, b={latent_bits}) | max_err={max_diff:.2e} | "
        f"decode: eager={eager_decode_ms:.3f}ms vs kernel={fast_decode_ms:.3f}ms ({speedup_decode:.2f}x, {fast_gbps:.2f} GB/s) | "
        f"B=1 fwd: eager={eager_fwd_ms:.3f}ms vs kernel={fast_fwd_ms:.3f}ms ({speedup_fwd:.2f}x)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 3D-AE / 3D-Fold NEON and CUDA kernels.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device)
    caps = kernel_capabilities()
    print(f"Platform: {platform.system()} {platform.machine()} | Device: {device} | Kernels: {caps}")
    shapes = [
        (896, 896),    # Qwen2.5-0.5B q/o_proj
        (4864, 896),   # Qwen2.5-0.5B gate/up_proj
        (2048, 2048),  # Qwen2.5-3B q/o_proj
        (11008, 2048), # Qwen2.5-3B gate/up_proj
        (3072, 3072),  # Phi-3.5-mini / 7B attention scale
    ]
    with torch.no_grad():
        for shp in shapes:
            benchmark_shape(shp, depth=args.depth, latent_bits=args.bits, device=device, iters=args.iters, warmup=args.warmup)


if __name__ == "__main__":
    main()
