"""PyTorch C++ / ARM NEON / CUDA kernels for 3D-AE and 3D-Fold online weight decoding."""

from __future__ import annotations

import os
from pathlib import Path
import platform
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from autoencoder_3d import PairedFoldAutoencoder3D, WeightAutoencoder3D, unfold_cubes_to_weight_matrix
from compress import decode_layer_payload

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_EXT_CACHE: Any = None
_EXT_TRIED = False
_METAL_LIB: Any = None
_METAL_TRIED = False
_ZERO_C4_MPS: torch.Tensor | None = None


def _extra_compile_args(with_cuda: bool) -> dict[str, list[str]]:
    mach = platform.machine().lower()
    cxx_flags = ["-O3", "-std=c++17"]
    if mach in ("aarch64", "arm64"):
        # Enable ARM64 SIMD on Apple Silicon and Raspberry Pi without -march=native portability issues on macOS clang.
        if platform.system() == "Darwin":
            cxx_flags.append("-mcpu=apple-m1")
        else:
            cxx_flags.append("-march=armv8-a")
    if with_cuda:
        cxx_flags.append("-DWITH_CUDA=1")
    args: dict[str, list[str]] = {"cxx": cxx_flags}
    if with_cuda:
        args["nvcc"] = ["-O3", "--use_fast_math", "-DWITH_CUDA=1"]
    return args


def load_native_kernels(verbose: bool = False) -> Any | None:
    """Load prebuilt `llm_ae_kernels` or JIT-compile via `torch.utils.cpp_extension.load`."""
    global _EXT_CACHE, _EXT_TRIED
    if _EXT_CACHE is not None:
        return _EXT_CACHE
    if _EXT_TRIED:
        return None
    _EXT_TRIED = True

    try:
        import llm_ae_kernels  # type: ignore[import-not-found]

        _EXT_CACHE = llm_ae_kernels
        return _EXT_CACHE
    except ImportError:
        pass

    build_dir = Path(__file__).resolve().parent / "build"
    prebuilt = sorted(build_dir.glob("llm_ae_kernels*.so"))
    csrc_mtime = max(p.stat().st_mtime for p in _CSRC_DIR.iterdir() if p.is_file())
    if prebuilt and prebuilt[0].stat().st_mtime >= csrc_mtime:
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("llm_ae_kernels", prebuilt[0])
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _EXT_CACHE = mod
                return _EXT_CACHE
        except Exception:
            pass

    try:
        from torch.utils.cpp_extension import load

        with_cuda = torch.cuda.is_available() and (os.environ.get("LLM_AE_FORCE_CPU", "0") != "1")
        sources = [
            str(_CSRC_DIR / "bindings.cpp"),
            str(_CSRC_DIR / "decode_3d_cpu_neon.cpp"),
            str(_CSRC_DIR / "fused_gemv_cpu_neon.cpp"),
            str(_CSRC_DIR / "pipelined_3d_neon_amx.cpp"),
        ]
        if with_cuda:
            sources.append(str(_CSRC_DIR / "decode_3d_cuda.cu"))
        build_dir = Path(__file__).resolve().parent / "build"
        build_dir.mkdir(parents=True, exist_ok=True)
        _EXT_CACHE = load(
            name="llm_ae_kernels",
            sources=sources,
            extra_cflags=_extra_compile_args(with_cuda)["cxx"],
            extra_cuda_cflags=_extra_compile_args(with_cuda).get("nvcc"),
            build_directory=str(build_dir),
            verbose=verbose,
        )
        return _EXT_CACHE
    except Exception:
        return None


def load_metal_library() -> Any | None:
    """Compile and cache the Apple Metal (`.metal`) compute shaders via PyTorch MPS."""
    global _METAL_LIB, _METAL_TRIED
    if _METAL_LIB is not None:
        return _METAL_LIB
    if _METAL_TRIED:
        return None
    _METAL_TRIED = True

    metal_path = _CSRC_DIR / "decode_3d_metal.metal"
    if not (metal_path.exists() and hasattr(torch, "mps") and torch.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        return None
    try:
        _METAL_LIB = torch.mps.compile_shader(metal_path.read_text())
        return _METAL_LIB
    except Exception:
        return None


def kernel_capabilities() -> dict[str, bool]:
    ext = load_native_kernels()
    metal_avail = bool(hasattr(torch, "mps") and torch.mps.is_available() and load_metal_library() is not None)
    return {
        "loaded": ext is not None,
        "neon": bool(ext.has_neon()) if ext is not None else False,
        "cuda": bool(ext.has_cuda()) if ext is not None else False,
        "metal": metal_avail,
    }


def can_use_fast_kernel(payload: dict[str, Any], ae: Any) -> bool:
    sub = ae.branch(payload.get("fold_axis") or payload["pack_meta"]["fold_axis"]) if isinstance(ae, PairedFoldAutoencoder3D) else ae
    if not isinstance(sub, WeightAutoencoder3D):
        return False
    latent_bits = int(payload.get("latent_bits", getattr(sub.cfg, "latent_bits", 16)))
    return bool(
        sub.full_dim_mode
        and sub.paired_quad_layout
        and latent_bits in (4, 8)
        and payload.get("latent_scale") is not None
        and "codes_shape" in payload
    )


@torch.no_grad()
def _decode_3d_cubes_metal(
    payload: dict[str, Any],
    sub_ae: WeightAutoencoder3D,
    group_idx: int | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    global _ZERO_C4_MPS
    lib = load_metal_library()
    codes = payload["codes"]
    if lib is None or codes.device.type != "mps":
        raise RuntimeError("Metal shader library unavailable")

    cshape = tuple(int(v) for v in payload["codes_shape"])
    num_cubes = cshape[0]
    cfg = sub_ae.cfg
    depth = int(cfg.depth)
    tile_h = int(cfg.tile_h)
    tile_w = int(cfg.tile_w)
    latent_bits = int(payload.get("latent_bits", cfg.latent_bits))
    scale_group_size = int(payload.get("scale_group_size", cfg.scale_group_size or cfg.latent_dim))

    scales_f16 = payload["latent_scale"].to(device="mps", dtype=torch.float16).contiguous()
    num_scale_groups = 1 if scales_f16.dim() == 1 else int(scales_f16.size(1))
    inv_scale = (1.0 / sub_ae.get_weight_scale(group_idx)).to(device="mps", dtype=torch.float32).contiguous()
    has_compander = 1 if (getattr(sub_ae, "dec_c", None) is not None) else 0
    if has_compander:
        c4 = sub_ae.dec_c.detach().to(device="mps", dtype=torch.float32).contiguous()
    else:
        if _ZERO_C4_MPS is None:
            _ZERO_C4_MPS = torch.zeros(4, dtype=torch.float32, device="mps")
        c4 = _ZERO_C4_MPS
    dec_w = sub_ae.dec_proj.weight.detach().to(device="mps", dtype=torch.float32).contiguous()
    dec_b = sub_ae.dec_proj.bias.detach().to(device="mps", dtype=torch.float32).contiguous()

    target_dtype = torch.float16 if out_dtype == torch.float16 else torch.float32
    out = torch.empty((num_cubes, depth, tile_h, tile_w), dtype=target_dtype, device="mps")
    total_quads = num_cubes * (depth // 2) * tile_h * (tile_w // 2)

    fn_name = f"decode_3d_int{latent_bits}_{'fp16' if target_dtype == torch.float16 else 'fp32'}"
    kernel_fn = getattr(lib, fn_name)
    kernel_fn(
        codes.contiguous(),
        scales_f16,
        c4,
        dec_w,
        dec_b,
        inv_scale,
        out,
        int(total_quads),
        int(num_cubes),
        depth,
        tile_h,
        tile_w,
        num_scale_groups,
        scale_group_size,
        has_compander,
        threads=int(total_quads),
    )
    return out if out_dtype == target_dtype else out.to(dtype=out_dtype)


@torch.no_grad()
def decode_3d_cubes_fast(
    payload: dict[str, Any],
    sub_ae: WeightAutoencoder3D,
    group_idx: int | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode compressed `(N, depth, tile_h, tile_w)` cubes using NEON, Apple Metal, or CUDA kernels."""
    codes = payload["codes"]
    if not can_use_fast_kernel(payload, sub_ae):
        raise RuntimeError("Unsupported 3D configuration for native kernel")
    if codes.device.type == "mps":
        return _decode_3d_cubes_metal(payload, sub_ae, group_idx=group_idx, out_dtype=out_dtype)

    ext = load_native_kernels()
    if ext is None or codes.device.type not in ("cpu", "cuda"):
        raise RuntimeError("Native kernel unavailable or unsupported device")

    cshape = tuple(int(v) for v in payload["codes_shape"])
    num_cubes = cshape[0]
    cfg = sub_ae.cfg
    latent_bits = int(payload.get("latent_bits", cfg.latent_bits))
    scale_group_size = int(payload.get("scale_group_size", cfg.scale_group_size or cfg.latent_dim))
    inv_scale = (1.0 / sub_ae.get_weight_scale(group_idx)).contiguous()
    dec_c = sub_ae.dec_c.detach() if getattr(sub_ae, "dec_c", None) is not None else None
    dec_w = sub_ae.dec_proj.weight.detach()
    dec_b = sub_ae.dec_proj.bias.detach()
    scales = payload["latent_scale"].to(device=codes.device).contiguous()

    return ext.decode_3d_cubes(
        codes.contiguous(),
        scales,
        dec_c,
        dec_w,
        dec_b,
        inv_scale,
        num_cubes,
        int(cfg.depth),
        int(cfg.tile_h),
        int(cfg.tile_w),
        latent_bits,
        scale_group_size,
        out_dtype,
    )


@torch.no_grad()
def decode_layer_payload_fast(
    payload: dict[str, Any],
    ae: WeightAutoencoder3D | PairedFoldAutoencoder3D,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Drop-in fast replacement for `compress.decode_layer_payload` using NEON/CUDA kernels when supported."""
    if not can_use_fast_kernel(payload, ae):
        return decode_layer_payload(payload, ae).to(dtype=out_dtype)
    codes = payload["codes"]
    if codes.device.type == "mps":
        if load_metal_library() is None:
            return decode_layer_payload(payload, ae).to(dtype=out_dtype)
    else:
        ext = load_native_kernels()
        if ext is None or codes.device.type not in ("cpu", "cuda"):
            return decode_layer_payload(payload, ae).to(dtype=out_dtype)

    fold_axis = payload.get("fold_axis") or payload["pack_meta"]["fold_axis"]
    sub_ae = ae.branch(fold_axis) if isinstance(ae, PairedFoldAutoencoder3D) else ae
    cubes = decode_3d_cubes_fast(
        payload,
        sub_ae,
        group_idx=payload.get("group_idx"),
        out_dtype=out_dtype,
    )
    return unfold_cubes_to_weight_matrix(cubes, payload["pack_meta"])


class FastDecodedLinear(nn.Module):
    """Online weight-decoding Linear layer accelerated by NEON (Apple M4/RPi) or CUDA (Kaggle GPU)."""

    def __init__(
        self,
        payload: dict[str, Any],
        shared_ae: WeightAutoencoder3D | PairedFoldAutoencoder3D,
        compute_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_shared_ae", shared_ae)
        self.compute_dtype = compute_dtype
        self.orig_shape = tuple(int(v) for v in payload["orig_shape"])
        self.codes_shape = tuple(int(v) for v in payload["codes_shape"]) if "codes_shape" in payload else None
        self.latent_bits = int(payload["latent_bits"]) if "latent_bits" in payload else None
        self.scale_group_size = int(payload["scale_group_size"]) if "scale_group_size" in payload else None
        self.fold_axis = payload.get("fold_axis")
        self.pack_meta = payload.get("pack_meta")
        self.group_idx = payload.get("group_idx")
        self.register_buffer("codes", payload["codes"])
        if payload.get("latent_scale") is not None:
            self.register_buffer("latent_scale", payload["latent_scale"])
        else:
            self.latent_scale = None
        if payload.get("bias") is not None:
            self.bias = nn.Parameter(payload["bias"].detach().clone(), requires_grad=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ae = object.__getattribute__(self, "_shared_ae")
        payload: dict[str, Any] = {"codes": self.codes, "orig_shape": self.orig_shape}
        if self.codes_shape is not None:
            payload["codes_shape"] = self.codes_shape
        if self.latent_bits is not None:
            payload["latent_bits"] = self.latent_bits
        if self.scale_group_size is not None:
            payload["scale_group_size"] = self.scale_group_size
        if self.fold_axis is not None:
            payload["fold_axis"] = self.fold_axis
        if self.pack_meta is not None:
            payload["pack_meta"] = self.pack_meta
        if self.group_idx is not None:
            payload["group_idx"] = self.group_idx
        if self.latent_scale is not None:
            payload["latent_scale"] = self.latent_scale
        w = decode_layer_payload_fast(payload, ae, out_dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype, device=x.device) if self.bias is not None else None
        return F.linear(x, w, bias)


def _extract_3d_fold_params(payload: dict[str, Any], sub_ae: WeightAutoencoder3D) -> dict[str, Any]:
    pm = payload["pack_meta"]
    fold_axis_int = 0 if str(pm["fold_axis"]) == "row" else 1
    orig_h, orig_w = int(pm["orig_shape"][0]), int(pm["orig_shape"][1])
    sub_h, sub_w = int(pm["sub_hw"][0]), int(pm["sub_hw"][1])
    padded_h, padded_w = int(pm["padded_hw"][0]), int(pm["padded_hw"][1])
    return {
        "fold_axis_int": fold_axis_int,
        "depth": int(pm["depth"]),
        "orig_h": orig_h,
        "orig_w": orig_w,
        "sub_h": sub_h,
        "sub_w": sub_w,
        "padded_h": padded_h,
        "padded_w": padded_w,
        "gh": padded_h // 8,
        "gw": padded_w // 8,
        "scale_group_size": int(payload.get("scale_group_size", sub_ae.cfg.scale_group_size)),
        "codes": payload["codes"].contiguous(),
        "scales_f16": payload["latent_scale"].contiguous().to(torch.float16),
        "dec_c": sub_ae.dec_c.detach().float().contiguous() if getattr(sub_ae, "dec_c", None) is not None else None,
        "dec_w": sub_ae.dec_proj.weight.detach().float().contiguous(),
        "dec_b": sub_ae.dec_proj.bias.detach().float().contiguous(),
        "inv_scale": (1.0 / sub_ae.get_weight_scale(payload.get("group_idx"))).float().contiguous(),
        "bias": payload["bias"].detach().float().contiguous() if payload.get("bias") is not None else None,
    }


class Direct2DDecodedLinear(nn.Module):
    """Synchronous Direct-2D NEON decode (eliminates intermediate cube tensor & Python unfold) + AMX F.linear."""

    def __init__(self, payload: dict[str, Any], sub_ae: WeightAutoencoder3D, ext: Any | None = None) -> None:
        super().__init__()
        self.ext = ext or load_native_kernels()
        p = _extract_3d_fold_params(payload, sub_ae)
        for k in ("fold_axis_int", "depth", "orig_h", "orig_w", "sub_h", "sub_w", "padded_h", "padded_w", "gh", "gw", "scale_group_size"):
            setattr(self, k, p[k])
        for k in ("codes", "scales_f16", "dec_w", "dec_b", "inv_scale"):
            self.register_buffer(k, p[k])
        if p["dec_c"] is not None:
            self.register_buffer("dec_c", p["dec_c"])
        else:
            self.dec_c = None
        if p["bias"] is not None:
            self.register_buffer("bias", p["bias"])
        else:
            self.bias = None
        self._w_buf = torch.empty((self.orig_h, self.orig_w), dtype=torch.float32)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.ext.decode_3d_fold_direct_2d_cpu(
            self.codes, self.scales_f16, self.dec_c, self.dec_w, self.dec_b, self.inv_scale,
            self._w_buf, self.depth, self.scale_group_size,
            self.orig_h, self.orig_w, self.sub_h, self.sub_w, self.padded_h, self.padded_w,
            self.fold_axis_int, 0, self.gh, 0, self.gw, 0, 0,
        )
        return F.linear(x.float(), self._w_buf, self.bias).to(dtype=x.dtype)


class Pipelined3DFoldLinear(nn.Module):
    """Intra-layer Ping-Pong SIMD+AMX pipeline: NEON workers decode chunk k+1 while AMX computes chunk k."""

    def __init__(
        self,
        payload: dict[str, Any],
        sub_ae: WeightAutoencoder3D,
        num_chunks: int = 2,
        num_workers: int = 4,
        ext: Any | None = None,
    ) -> None:
        super().__init__()
        self.ext = ext or load_native_kernels()
        self.num_workers = int(num_workers)
        p = _extract_3d_fold_params(payload, sub_ae)
        for k in ("fold_axis_int", "depth", "orig_h", "orig_w", "sub_h", "sub_w", "padded_h", "padded_w", "gh", "gw", "scale_group_size"):
            setattr(self, k, p[k])
        for k in ("codes", "scales_f16", "dec_w", "dec_b", "inv_scale"):
            self.register_buffer(k, p[k])
        if p["dec_c"] is not None:
            self.register_buffer("dec_c", p["dec_c"])
        else:
            self.dec_c = None
        if p["bias"] is not None:
            self.register_buffer("bias", p["bias"])
        else:
            self.bias = None

        self.slices: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
        max_elems = 1
        if self.fold_axis_int == 0:
            # Row-fold: K-split along bw so each chunk is contiguous (orig_h, chunk_w)
            nc = max(1, min(int(num_chunks), self.gw))
            for c in range(nc):
                bw0 = (c * self.gw) // nc
                bw1 = ((c + 1) * self.gw) // nc
                if bw1 <= bw0:
                    continue
                c0 = bw0 * 8
                c1 = min(bw1 * 8, self.orig_w)
                if c1 <= c0:
                    continue
                cw = c1 - c0
                self.slices.append((0, self.gh, bw0, bw1, c0, 0, self.orig_h, cw, c0, c1))
                max_elems = max(max_elems, self.orig_h * cw)
        else:
            # Col-fold: M-split along bh so each chunk is contiguous (chunk_h, orig_w)
            nc = max(1, min(int(num_chunks), self.gh))
            for c in range(nc):
                bh0 = (c * self.gh) // nc
                bh1 = ((c + 1) * self.gh) // nc
                if bh1 <= bh0:
                    continue
                r0 = bh0 * 8
                r1 = min(bh1 * 8, self.orig_h)
                if r1 <= r0:
                    continue
                ch = r1 - r0
                self.slices.append((bh0, bh1, 0, self.gw, 0, r0, ch, self.orig_w, r0, r1))
                max_elems = max(max_elems, ch * self.orig_w)

        self._ping = [torch.empty(max_elems, dtype=torch.float32), torch.empty(max_elems, dtype=torch.float32)]

    def _submit(self, idx: int, slot: int) -> tuple[int, torch.Tensor, int, int]:
        bh0, bh1, bw0, bw1, col_off, row_off, mat_h, mat_w, s0, s1 = self.slices[idx]
        w_view = self._ping[slot][: mat_h * mat_w].view(mat_h, mat_w)
        jid = self.ext.async_decode_3d_fold_2d_submit(
            self.num_workers,
            self.codes, self.scales_f16, self.dec_c, self.dec_w, self.dec_b, self.inv_scale,
            w_view, self.depth, self.scale_group_size,
            self.orig_h, self.orig_w, self.sub_h, self.sub_w, self.padded_h, self.padded_w,
            self.fold_axis_int, bh0, bh1, bw0, bw1, col_off, row_off,
        )
        return jid, w_view, s0, s1

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        xf = x.float().reshape(-1, self.orig_w)
        n_slices = len(self.slices)
        cur_job = self._submit(0, 0)
        y: torch.Tensor | None = None

        if self.fold_axis_int == 0:
            y = torch.empty((xf.shape[0], self.orig_h), dtype=torch.float32)
            for idx in range(n_slices):
                jid, w_view, c0, c1 = cur_job
                self.ext.async_decode_3d_fold_2d_wait(jid)
                if idx + 1 < n_slices:
                    cur_job = self._submit(idx + 1, (idx + 1) & 1)
                if idx == 0:
                    if self.bias is not None:
                        y.copy_(self.bias.unsqueeze(0))
                        y.addmm_(xf[:, c0:c1], w_view.t(), beta=1.0, alpha=1.0)
                    else:
                        torch.mm(xf[:, c0:c1], w_view.t(), out=y)
                else:
                    y.addmm_(xf[:, c0:c1], w_view.t(), beta=1.0, alpha=1.0)
        else:
            y = torch.empty((xf.shape[0], self.orig_h), dtype=torch.float32)
            for idx in range(n_slices):
                jid, w_view, r0, r1 = cur_job
                self.ext.async_decode_3d_fold_2d_wait(jid)
                if idx + 1 < n_slices:
                    cur_job = self._submit(idx + 1, (idx + 1) & 1)
                torch.mm(xf, w_view.t(), out=y[:, r0:r1])
                if self.bias is not None:
                    y[:, r0:r1].add_(self.bias[r0:r1])

        return y.reshape(*orig_shape[:-1], self.orig_h).to(dtype=x.dtype)


class LookaheadCoordinator:
    """Zero-alloc C++ Ping-Pong scheduler: NEON decodes Layer L+1 while AMX + SDPA/RMSNorm/SiLU run Layer L."""

    def __init__(
        self,
        max_weight_elems: int,
        num_workers: int = 6,
        use_fp16_staging: bool = False,
        ext: Any | None = None,
    ) -> None:
        self.ext = ext or load_native_kernels()
        self.pipe_id = int(
            self.ext.create_lookahead_pipeline_cpu(int(num_workers), int(max_weight_elems), bool(use_fp16_staging))
        )

    def register_layer(self, p: dict[str, Any]) -> int:
        return int(
            self.ext.register_lookahead_layer_cpu(
                self.pipe_id,
                p["codes"], p["scales_f16"], p["dec_c"], p["dec_w"], p["dec_b"], p["inv_scale"], p["bias"],
                p["depth"], p["scale_group_size"],
                p["orig_h"], p["orig_w"], p["sub_h"], p["sub_w"], p["padded_h"], p["padded_w"], p["fold_axis_int"],
            )
        )

    def reset_pass(self, enable_recording: bool = False) -> None:
        self.ext.reset_lookahead_pipeline_cpu(self.pipe_id, bool(enable_recording))

    def __del__(self) -> None:
        try:
            self.ext.destroy_lookahead_pipeline_cpu(self.pipe_id)
        except Exception:
            pass


class Lookahead3DFoldLinear(nn.Module):
    """Cross-layer pipelined linear wrapper backed by zero-alloc C++ LookaheadCoordinator."""

    def __init__(self, payload: dict[str, Any], sub_ae: WeightAutoencoder3D, coord: LookaheadCoordinator) -> None:
        super().__init__()
        object.__setattr__(self, "_coord", coord)
        p = _extract_3d_fold_params(payload, sub_ae)
        self.pipe_id = coord.pipe_id
        self.ext = coord.ext
        self.layer_slot = coord.register_layer(p)
        # Keep tensors alive on module as buffers
        for k in ("codes", "scales_f16", "dec_w", "dec_b", "inv_scale"):
            self.register_buffer(k, p[k])
        if p["dec_c"] is not None:
            self.register_buffer("dec_c", p["dec_c"])
        if p["bias"] is not None:
            self.register_buffer("bias", p["bias"])

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ext.lookahead_forward_layer_cpu(self.pipe_id, self.layer_slot, x)
