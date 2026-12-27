#!/usr/bin/env python3
"""Benchmark Overlapping NEON SIMD Dequantization || Apple AMX Matrix Compute.

Tests three levels of SIMD+AMX decoupling on Apple Silicon (arm64):
  1. Direct2DDecodedLinear   : Direct C++ NEON decode straight to 2D matrix (eliminates Python unfold)
  2. Pipelined3DFoldLinear   : Intra-layer Ping-Pong (K-split/M-split: NEON decodes chunk k+1 || AMX computes chunk k)
  3. LookaheadCoordinator    : Model-wide Ping-Pong (2x17MB buffers: NEON decodes Layer L+1 || AMX + SDPA/RMSNorm/SiLU on Layer L)
"""

from __future__ import annotations

import copy
import gc
import json
import os
from pathlib import Path
import platform
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoencoder_3d import AE3DConfig, PairedFoldAutoencoder3D, fold_weight_matrix_to_cubes
from compress import _encode_blocks_to_payload, decode_layer_payload
from kernels import (
    Direct2DDecodedLinear,
    FastDecodedLinear,
    Lookahead3DFoldLinear,
    LookaheadCoordinator,
    Pipelined3DFoldLinear,
    load_native_kernels,
)
from scripts.run_systems_study import Fused3DFoldLinear, _make_dummy_3d_ae


def verify_parity(ext) -> dict[str, float]:
    torch.manual_seed(123)
    ae = _make_dummy_3d_ae(depth=4)
    errs: dict[str, float] = {}

    for axis in ("row", "col"):
        w = torch.randn(35, 29) * 0.05
        b = torch.randn(35) * 0.02
        x = torch.randn(17, 29)
        sub_ae = ae.branch(axis)
        cubes, pm = fold_weight_matrix_to_cubes(w, depth=4, tile_h=8, tile_w=8, fold_axis=axis)
        payload = _encode_blocks_to_payload(
            cubes, sub_ae, batch_size=256,
            base_payload={"orig_shape": [35, 29], "pack_meta": pm, "fold_axis": axis, "group_idx": 0},
            group_idx=0,
        )
        payload["bias"] = b
        ref_y = F.linear(x, decode_layer_payload(payload, ae), b)

        d2 = Direct2DDecodedLinear(payload, sub_ae, ext)
        errs[f"direct2d_{axis}"] = float((ref_y - d2(x)).abs().max().item())

        for nc in (2, 4):
            pipe = Pipelined3DFoldLinear(payload, sub_ae, num_chunks=nc, num_workers=4, ext=ext)
            errs[f"pipelined_c{nc}_{axis}"] = float((ref_y - pipe(x)).abs().max().item())

    # 3-layer mixed LookaheadCoordinator parity check (row -> col -> row) for FP32 & FP16 staging
    p0_w, p1_w, p2_w = torch.randn(35, 29) * 0.05, torch.randn(41, 35) * 0.05, torch.randn(23, 41) * 0.05
    specs = [("row", p0_w), ("col", p1_w), ("row", p2_w)]
    for fp16_stg, tag, tol in [(False, "fp32", 1e-4), (True, "fp16", 3e-3)]:
        coord = LookaheadCoordinator(max_weight_elems=41 * 35, num_workers=4, use_fp16_staging=fp16_stg, ext=ext)
        refs, mods = [], []
        for axis, w in specs:
            sub_ae = ae.branch(axis)
            cubes, pm = fold_weight_matrix_to_cubes(w, depth=4, tile_h=8, tile_w=8, fold_axis=axis)
            pl = _encode_blocks_to_payload(
                cubes, sub_ae, batch_size=256,
                base_payload={"orig_shape": list(w.shape), "pack_meta": pm, "fold_axis": axis, "group_idx": 0},
                group_idx=0,
            )
            pl["bias"] = torch.randn(w.shape[0]) * 0.02
            refs.append((decode_layer_payload(pl, ae), pl["bias"]))
            mods.append(Lookahead3DFoldLinear(pl, sub_ae, coord))

        x_in = torch.randn(9, 29)
        y_ref = x_in
        for rw, rb in refs:
            y_ref = F.linear(y_ref, rw, rb)

        for step in range(3):
            y_got = x_in
            for m in mods:
                y_got = m(y_got)
            err = float((y_ref - y_got).abs().max().item())
            assert err < tol, f"Lookahead parity failed {tag} step{step}: {err}"
            errs[f"lookahead_{tag}_step{step}"] = err
        coord.reset_pass()

    for k, v in errs.items():
        if "fp16" not in k:
            assert v < 1e-4, f"Parity failed {k}: {v}"
    print("[Parity] ALL PASSED:", {k: f"{v:.2e}" for k, v in errs.items()})
    return errs


def _bench_ms(fn, warmup: int = 4, iters: int = 15) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


@torch.no_grad()
def bench_layer_overlap(ext) -> list[dict]:
    ae = _make_dummy_3d_ae(depth=4)
    sub_ae = ae.branch("row")
    shapes = [(4864, 896), (2048, 2048), (11008, 2048)]
    batches = [1, 8, 32, 128]
    rows: list[dict] = []

    for out_f, in_f in shapes:
        iters = 15 if out_f * in_f <= 4_500_000 else 6
        w = torch.randn(out_f, in_f) * 0.04
        cubes, pm = fold_weight_matrix_to_cubes(w, depth=4, tile_h=8, tile_w=8, fold_axis="row")
        pl = _encode_blocks_to_payload(
            cubes, sub_ae, batch_size=8192,
            base_payload={"orig_shape": [out_f, in_f], "pack_meta": pm, "fold_axis": "row", "group_idx": 0},
            group_idx=0,
        )
        pl["bias"] = None

        old_unf = FastDecodedLinear(pl, ae).eval()
        dir2d = Direct2DDecodedLinear(pl, sub_ae, ext).eval()
        pipe_w2 = Pipelined3DFoldLinear(pl, sub_ae, num_chunks=2, num_workers=4, ext=ext).eval()
        pipe_w4 = Pipelined3DFoldLinear(pl, sub_ae, num_chunks=4, num_workers=4, ext=ext).eval()
        fused = Fused3DFoldLinear(pl, sub_ae, ext).eval()

        print(f"\n[Layer {out_f}x{in_f} row-fold]")
        for B in batches:
            x = torch.randn(B, in_f)
            res = {}
            for name, fn in [
                ("FP32-AMX", lambda: F.linear(x, w)),
                ("Direct2D-Serial", lambda: dir2d(x)),
                ("Pipe-2c-4w", lambda: pipe_w2(x)),
                ("Pipe-4c-4w", lambda: pipe_w4(x)),
            ]:
                ms = _bench_ms(fn, warmup=2, iters=iters)
                res[name] = ms
                rows.append({"shape": f"{out_f}x{in_f}", "batch": B, "method": name, "latency_ms": ms})
            print(
                f"  B={B:3d} | FP32={res['FP32-AMX']:6.3f}ms | Dir2D={res['Direct2D-Serial']:6.3f} | "
                f"Pipe2c={res['Pipe-2c-4w']:6.3f} | Pipe4c={res['Pipe-4c-4w']:6.3f}"
            )
    return rows


@torch.no_grad()
def bench_e2e_lookahead(ext, model_name: str = "Qwen/Qwen2.5-0.5B") -> list[dict]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModelForCausalLM

    print(f"\n[E2E Lookahead vs FP32] Loading {model_name}...")
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).eval()
    target_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    max_elems = max(
        mod.weight.numel() for name, mod in base.named_modules()
        if isinstance(mod, nn.Linear) and name.endswith(target_suffixes)
    )
    ae = _make_dummy_3d_ae(depth=4)
    sub_ae = ae.branch("row")

    # Pre-encode payloads once so we can wrap cleanly into each execution mode
    encoded: dict[str, dict] = {}
    for name, mod in base.named_modules():
        if isinstance(mod, nn.Linear) and name.endswith(target_suffixes):
            w = mod.weight.detach().float()
            out_f, in_f = w.shape
            cubes, pm = fold_weight_matrix_to_cubes(w, depth=4, tile_h=8, tile_w=8, fold_axis="row")
            pl = _encode_blocks_to_payload(
                cubes, sub_ae, batch_size=8192,
                base_payload={"orig_shape": [out_f, in_f], "pack_meta": pm, "fold_axis": "row", "group_idx": 0},
                group_idx=0,
            )
            pl["bias"] = mod.bias.detach().float() if mod.bias is not None else None
            encoded[name] = pl

    def _build_wrapped(mode: str, num_workers: int = 8, use_fp16_staging: bool = False):
        if mode == "FP32-Dense":
            return base, None
        m = copy.deepcopy(base)
        coord = (
            LookaheadCoordinator(max_weight_elems=max_elems, num_workers=num_workers, use_fp16_staging=use_fp16_staging, ext=ext)
            if mode.startswith("Lookahead")
            else None
        )
        for name, pl in encoded.items():
            parent_name, attr = name.rsplit(".", 1)
            parent = m.get_submodule(parent_name)
            if mode == "Direct2D-Serial":
                rep: nn.Module = Direct2DDecodedLinear(pl, sub_ae, ext)
            elif mode.startswith("Lookahead"):
                rep = Lookahead3DFoldLinear(pl, sub_ae, coord)
            else:
                raise ValueError(mode)
            setattr(parent, attr, rep)
        return m, coord

    def _measure(model, coord):
        p32 = torch.randint(10, 1000, (1, 32), dtype=torch.long)
        p128 = torch.randint(10, 1000, (1, 128), dtype=torch.long)
        for _ in range(2):
            _ = model(input_ids=p32, use_cache=False)

        t0 = time.perf_counter()
        for _ in range(3):
            _ = model(input_ids=p32, use_cache=False)
        prefill32_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

        t0 = time.perf_counter()
        for _ in range(2):
            _ = model(input_ids=p128, use_cache=False)
        prefill128_ms = (time.perf_counter() - t0) * 1000.0 / 2.0

        if coord is not None:
            coord.reset_pass(enable_recording=True)
        out = model(input_ids=p32, use_cache=True)
        pkv = out.past_key_values
        cur = out.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(2):
            out = model(input_ids=cur, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            cur = out.logits[:, -1:, :].argmax(dim=-1)

        t0 = time.perf_counter()
        for _ in range(10):
            out = model(input_ids=cur, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            cur = out.logits[:, -1:, :].argmax(dim=-1)
        dec_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        if coord is not None:
            coord.reset_pass(enable_recording=False)
        return prefill32_ms, prefill128_ms, dec_ms

    modes = [
        ("FP32-Dense", 0, False),
        ("Direct2D-Serial", 0, False),
        ("Lookahead-6w-FP32", 6, False),
        ("Lookahead-8w-FP32", 8, False),
        ("Lookahead-6w-FP16Stg", 6, True),
        ("Lookahead-8w-FP16Stg", 8, True),
    ]
    out_rows = []
    for mode, nw, fp16_stg in modes:
        m, coord = _build_wrapped(mode, num_workers=max(nw, 1), use_fp16_staging=fp16_stg)
        p32_ms, p128_ms, dec_ms = _measure(m, coord)
        tok_s = 1000.0 / max(dec_ms, 1e-6)
        rec = {
            "model": model_name,
            "mode": mode,
            "workers": nw,
            "staging": "fp16" if fp16_stg else "fp32",
            "prefill32_ms": p32_ms,
            "prefill128_ms": p128_ms,
            "decode_ms_tok": dec_ms,
            "decode_tok_s": tok_s,
        }
        out_rows.append(rec)
        print(
            f"  {mode:21s} | prefill32={p32_ms:6.1f} ms | prefill128={p128_ms:6.1f} ms | "
            f"decode={dec_ms:6.2f} ms/tok ({tok_s:5.2f} tok/s)"
        )
        if m is not base:
            del m
        gc.collect()
    return out_rows


def main() -> int:
    ext = load_native_kernels()
    assert ext is not None
    print(f"Platform: {platform.system()} {platform.machine()} | torch_threads={torch.get_num_threads()}")
    parity = verify_parity(ext)
    layer_rows = bench_layer_overlap(ext)
    e2e_05b = bench_e2e_lookahead(ext, "Qwen/Qwen2.5-0.5B")
    e2e_15b = bench_e2e_lookahead(ext, "Qwen/Qwen2.5-1.5B")
    e2e_rows = e2e_05b + e2e_15b

    out_dir = ROOT / "experiments" / "systems_study"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pipelined_results.json").write_text(
        json.dumps({"parity": parity, "layer_rows": layer_rows, "e2e_rows": e2e_rows}, indent=2)
    )
    print(f"\nSaved {out_dir / 'pipelined_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
