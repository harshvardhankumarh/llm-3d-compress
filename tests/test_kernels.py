"""Unit tests for NEON / C++ / CUDA 3D-AE & 3D-Fold decode kernels."""

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoencoder_3d import AE3DConfig, PairedFoldAutoencoder3D, WeightAutoencoder3D, fold_weight_matrix_to_cubes
from compress import _encode_blocks_to_payload, decode_layer_payload
from infer import OnTheFlyDecodedLinear
from kernels import FastDecodedLinear, decode_layer_payload_fast, kernel_capabilities


@pytest.mark.parametrize("depth", [2, 4])
@pytest.mark.parametrize("latent_bits", [4, 8])
@pytest.mark.parametrize("scale_group_size", [64, 128])
@pytest.mark.parametrize("use_compander", [True, False])
@pytest.mark.parametrize("fold_axis", ["row", "col"])
def test_neon_kernel_matches_pytorch_decode(
    depth: int,
    latent_bits: int,
    scale_group_size: int,
    use_compander: bool,
    fold_axis: str,
) -> None:
    caps = kernel_capabilities()
    assert caps["loaded"], "Native CPU/NEON extension failed to compile/load"

    torch.manual_seed(0)
    cfg = AE3DConfig(
        depth=depth,
        tile_h=8,
        tile_w=8,
        latent_dim=depth * 64,
        latent_bits=latent_bits,
        scale_group_size=scale_group_size,
        self_fold=True,
        fold_axis="auto",
        use_compander=use_compander,
        num_groups=2,
    )
    ae = PairedFoldAutoencoder3D(cfg).eval()
    for branch in (ae.row_ae, ae.col_ae):
        with torch.no_grad():
            branch.log_weight_scale.uniform_(-0.3, 0.3)
            if branch.dec_c is not None:
                branch.dec_c.uniform_(-0.25, 0.25)
            branch.dec_proj.weight.normal_(std=0.4)
            branch.dec_proj.bias.uniform_(-0.05, 0.05)

    # Unaligned dimensions test boundary padding & unfold parity.
    orig_shape = (35, 29)
    w = torch.randn(orig_shape, dtype=torch.float32) * 0.05
    sub_ae = ae.branch(fold_axis)
    cubes, pack_meta = fold_weight_matrix_to_cubes(w, depth=depth, tile_h=8, tile_w=8, fold_axis=fold_axis)
    payload = _encode_blocks_to_payload(
        cubes,
        sub_ae,
        batch_size=256,
        base_payload={"orig_shape": list(orig_shape), "pack_meta": pack_meta, "fold_axis": fold_axis, "group_idx": 1},
        group_idx=1,
    )
    payload["bias"] = torch.randn(orig_shape[0], dtype=torch.float32)

    ref_w = decode_layer_payload(payload, ae)
    fast_w = decode_layer_payload_fast(payload, ae, out_dtype=torch.float32)
    assert fast_w.shape == ref_w.shape
    assert torch.allclose(ref_w, fast_w, atol=1e-5, rtol=1e-5)

    fast_w_f16 = decode_layer_payload_fast(payload, ae, out_dtype=torch.float16)
    assert fast_w_f16.dtype == torch.float16
    assert torch.allclose(ref_w.half(), fast_w_f16, atol=2e-3, rtol=2e-3)

    x = torch.randn((3, orig_shape[1]), dtype=torch.float32)
    eager_lin = OnTheFlyDecodedLinear(payload, ae)
    fast_lin = FastDecodedLinear(payload, ae)
    assert torch.allclose(eager_lin(x), fast_lin(x), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available locally")
def test_cuda_kernel_matches_pytorch_decode() -> None:
    caps = kernel_capabilities()
    assert caps["cuda"], "CUDA SIMT kernel was not compiled"

    device = torch.device("cuda")
    cfg = AE3DConfig(
        depth=4,
        tile_h=8,
        tile_w=8,
        latent_dim=256,
        latent_bits=4,
        scale_group_size=64,
        self_fold=False,
        use_compander=True,
        num_groups=1,
    )
    ae = WeightAutoencoder3D(cfg).to(device).eval()
    with torch.no_grad():
        ae.dec_c.fill_(0.15)
        ae.dec_proj.weight.normal_(std=0.35)
        ae.dec_proj.bias.uniform_(-0.02, 0.02)

    w = torch.randn((64, 64), dtype=torch.float32) * 0.05
    cubes, pack_meta = fold_weight_matrix_to_cubes(w, depth=4, tile_h=8, tile_w=8, fold_axis="row")
    payload = _encode_blocks_to_payload(
        cubes,
        ae,
        batch_size=256,
        base_payload={"orig_shape": [64, 64], "pack_meta": pack_meta, "fold_axis": "row", "group_idx": 0},
        group_idx=0,
    )
    payload["codes"] = payload["codes"].to(device)
    payload["latent_scale"] = payload["latent_scale"].to(device)

    ref_w = decode_layer_payload(payload, ae)
    fast_w = decode_layer_payload_fast(payload, ae, out_dtype=torch.float32)
    assert torch.allclose(ref_w, fast_w, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not (hasattr(torch, "mps") and torch.mps.is_available()),
    reason="Apple Metal (MPS) device not available",
)
@pytest.mark.parametrize("depth", [2, 4])
@pytest.mark.parametrize("latent_bits", [4, 8])
@pytest.mark.parametrize("use_compander", [True, False])
def test_metal_kernel_matches_pytorch_decode(
    depth: int,
    latent_bits: int,
    use_compander: bool,
) -> None:
    caps = kernel_capabilities()
    assert caps["metal"], "Apple Metal compute shader failed to compile"

    torch.manual_seed(0)
    device = torch.device("mps")
    cfg = AE3DConfig(
        depth=depth,
        tile_h=8,
        tile_w=8,
        latent_dim=depth * 64,
        latent_bits=latent_bits,
        scale_group_size=64,
        self_fold=True,
        fold_axis="auto",
        use_compander=use_compander,
        num_groups=1,
    )
    ae = PairedFoldAutoencoder3D(cfg).to(device).eval()
    with torch.no_grad():
        ae.row_ae.log_weight_scale.uniform_(-0.2, 0.2)
        if ae.row_ae.dec_c is not None:
            ae.row_ae.dec_c.uniform_(-0.2, 0.2)
        ae.row_ae.dec_proj.weight.normal_(std=0.35)
        ae.row_ae.dec_proj.bias.uniform_(-0.02, 0.02)

    orig_shape = (35, 29)
    w = torch.randn(orig_shape, dtype=torch.float32, device=device) * 0.05
    cubes, pack_meta = fold_weight_matrix_to_cubes(w, depth=depth, tile_h=8, tile_w=8, fold_axis="row")
    payload = _encode_blocks_to_payload(
        cubes.cpu(),
        ae.row_ae,
        batch_size=256,
        base_payload={"orig_shape": list(orig_shape), "pack_meta": pack_meta, "fold_axis": "row", "group_idx": 0},
        group_idx=0,
    )
    payload["codes"] = payload["codes"].to(device)
    payload["latent_scale"] = payload["latent_scale"].to(device)
    payload["bias"] = torch.randn(orig_shape[0], dtype=torch.float16, device=device)

    ref_w = decode_layer_payload(payload, ae)
    fast_w = decode_layer_payload_fast(payload, ae, out_dtype=torch.float32)
    assert torch.allclose(ref_w, fast_w, atol=1e-5, rtol=1e-5)

    fast_w_f16 = decode_layer_payload_fast(payload, ae, out_dtype=torch.float16)
    assert torch.allclose(ref_w.half(), fast_w_f16, atol=2e-3, rtol=2e-3)

    x = torch.randn((2, orig_shape[1]), dtype=torch.float16, device=device)
    fast_lin = FastDecodedLinear(payload, ae).to(device)
    ref_out = torch.nn.functional.linear(x, ref_w.half(), payload["bias"])
    assert torch.allclose(ref_out, fast_lin(x), atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("fold_axis", ["row", "col"])
@pytest.mark.parametrize("use_compander", [True, False])
@pytest.mark.parametrize("batch_size", [1, 5, 70])
def test_fused_3d_fold_gemv_cpu_parity(fold_axis: str, use_compander: bool, batch_size: int) -> None:
    from scripts.run_systems_study import Fused3DFoldLinear
    from kernels import load_native_kernels

    ext = load_native_kernels()
    assert ext is not None
    torch.manual_seed(7)
    cfg = AE3DConfig(
        depth=4,
        tile_h=8,
        tile_w=8,
        latent_dim=256,
        latent_bits=4,
        scale_group_size=64,
        self_fold=True,
        fold_axis="auto",
        use_compander=use_compander,
        num_groups=1,
    )
    ae = PairedFoldAutoencoder3D(cfg).eval()
    sub_ae = ae.branch(fold_axis)
    with torch.no_grad():
        if sub_ae.dec_c is not None:
            sub_ae.dec_c.fill_(0.12)
        sub_ae.dec_proj.weight.normal_(std=0.3)
        sub_ae.dec_proj.bias.uniform_(-0.02, 0.02)

    w = torch.randn((35, 29), dtype=torch.float32) * 0.05
    b = torch.randn(35, dtype=torch.float32) * 0.02
    x = torch.randn((batch_size, 29), dtype=torch.float32)
    cubes, pack_meta = fold_weight_matrix_to_cubes(w, depth=4, tile_h=8, tile_w=8, fold_axis=fold_axis)
    payload = _encode_blocks_to_payload(
        cubes,
        sub_ae,
        batch_size=256,
        base_payload={"orig_shape": [35, 29], "pack_meta": pack_meta, "fold_axis": fold_axis, "group_idx": 0},
        group_idx=0,
    )
    payload["bias"] = b

    ref_w = decode_layer_payload(payload, ae)
    ref_y = torch.nn.functional.linear(x, ref_w, b)
    fused_lin = Fused3DFoldLinear(payload, sub_ae, ext)
    got_y = fused_lin(x)
    assert torch.allclose(ref_y, got_y, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("batch_size", [1, 70])
def test_fused_baseline_mxfp_and_rtn_gemv_cpu_parity(batch_size: int) -> None:
    from scripts.run_systems_study import (
        FusedGroupRTNLinear,
        FusedMXFP4Linear,
        FusedMXFP6Linear,
        _decode_mxfp4_ref,
        _decode_mxfp6_ref,
        encode_grouprtn_int4,
        encode_mxfp4_e2m1,
        encode_mxfp6_e2m3,
    )
    from kernels import load_native_kernels

    ext = load_native_kernels()
    assert ext is not None
    torch.manual_seed(11)
    w = torch.randn((37, 70), dtype=torch.float32) * 0.05
    b = torch.randn(37, dtype=torch.float32) * 0.02
    x = torch.randn((batch_size, 70), dtype=torch.float32)

    p_rtn, s_rtn, pad_rtn = encode_grouprtn_int4(w, 64)
    ref_rtn_w = (
        torch.stack([(p_rtn & 0x0F).to(torch.int8) - 8, ((p_rtn >> 4) & 0x0F).to(torch.int8) - 8], dim=-1)
        .reshape(37, -1, 64)
        .float()
        * s_rtn.float().unsqueeze(-1)
    ).reshape(37, -1)[:, :70]
    assert torch.allclose(
        torch.nn.functional.linear(x, ref_rtn_w, b),
        FusedGroupRTNLinear(p_rtn, s_rtn, 37, 70, pad_rtn, 64, b, ext)(x),
        atol=1e-4,
        rtol=1e-4,
    )

    p_mx4, s_mx4, pad_mx4 = encode_mxfp4_e2m1(w, 32)
    ref_mx4_w = _decode_mxfp4_ref(p_mx4, s_mx4, 70, 32)
    assert torch.allclose(
        torch.nn.functional.linear(x, ref_mx4_w, b),
        FusedMXFP4Linear(p_mx4, s_mx4, 37, 70, pad_mx4, 32, b, ext)(x),
        atol=1e-4,
        rtol=1e-4,
    )

    p_mx6, s_mx6, pad_mx6 = encode_mxfp6_e2m3(w, 32)
    ref_mx6_w = _decode_mxfp6_ref(p_mx6, s_mx6, 70, 32)
    assert torch.allclose(
        torch.nn.functional.linear(x, ref_mx6_w, b),
        FusedMXFP6Linear(p_mx6, s_mx6, 37, 70, pad_mx6, 32, b, ext)(x),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize("fold_axis", ["row", "col"])
@pytest.mark.parametrize("use_compander", [True, False])
def test_pipelined_direct2d_and_lookahead_parity(fold_axis: str, use_compander: bool) -> None:
    from kernels import Direct2DDecodedLinear, Lookahead3DFoldLinear, LookaheadCoordinator, Pipelined3DFoldLinear, load_native_kernels

    ext = load_native_kernels()
    assert ext is not None
    torch.manual_seed(23)
    cfg = AE3DConfig(
        depth=4, tile_h=8, tile_w=8, latent_dim=256, latent_bits=4,
        scale_group_size=64, self_fold=True, fold_axis="auto", use_compander=use_compander, num_groups=1,
    )
    ae = PairedFoldAutoencoder3D(cfg).eval()
    sub_ae = ae.branch(fold_axis)
    with torch.no_grad():
        if sub_ae.dec_c is not None:
            sub_ae.dec_c.fill_(0.14)
        sub_ae.dec_proj.weight.normal_(std=0.3)
        sub_ae.dec_proj.bias.uniform_(-0.02, 0.02)

    w = torch.randn((35, 29), dtype=torch.float32) * 0.05
    b = torch.randn(35, dtype=torch.float32) * 0.02
    x = torch.randn((11, 29), dtype=torch.float32)
    cubes, pm = fold_weight_matrix_to_cubes(w, depth=4, tile_h=8, tile_w=8, fold_axis=fold_axis)
    pl = _encode_blocks_to_payload(
        cubes, sub_ae, batch_size=256,
        base_payload={"orig_shape": [35, 29], "pack_meta": pm, "fold_axis": fold_axis, "group_idx": 0},
        group_idx=0,
    )
    pl["bias"] = b
    ref_y = torch.nn.functional.linear(x, decode_layer_payload(pl, ae), b)

    assert torch.allclose(ref_y, Direct2DDecodedLinear(pl, sub_ae, ext)(x), atol=1e-4, rtol=1e-4)
    assert torch.allclose(ref_y, Pipelined3DFoldLinear(pl, sub_ae, num_chunks=2, num_workers=2, ext=ext)(x), atol=1e-4, rtol=1e-4)
    assert torch.allclose(ref_y, Pipelined3DFoldLinear(pl, sub_ae, num_chunks=4, num_workers=4, ext=ext)(x), atol=1e-4, rtol=1e-4)

    for use_fp16, tol in [(False, 1e-4), (True, 2e-3)]:
        coord = LookaheadCoordinator(max_weight_elems=35 * 29, num_workers=2, use_fp16_staging=use_fp16, ext=ext)
        m0 = Lookahead3DFoldLinear(pl, sub_ae, coord)
        for _ in range(2):
            got = m0(x)
            assert torch.allclose(ref_y, got, atol=tol, rtol=tol)
        coord.reset_pass()

