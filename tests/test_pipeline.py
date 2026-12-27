"""Offline unit and end-to-end pipeline tests for llm-ae."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn as nn

# Ensure project root is importable when running `pytest` from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autoencoder import AEConfig, WeightAutoencoder
from autoencoder_2d import (
    AE2DConfig,
    WeightAutoencoder2D,
    reshape_weight_to_tiles_2d,
    tiles_2d_to_weight,
)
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
from baselines import pack_int4, unpack_int4
from compress import (
    _pack_2bit_codes,
    _pack_3bit_codes,
    _unpack_2bit_codes,
    _unpack_3bit_codes,
    compress_model_weights,
)
from infer import OnTheFlyDecodedLinear, decode_and_place_weights
from main import _DummyCausalLM, run_eval
from train import resolve_model_dir, train_and_save_autoencoder


def test_autoencoder_encode_decode_shapes() -> None:
    cfg = AEConfig()
    ae = WeightAutoencoder(cfg)
    x = torch.randn(10, cfg.block_size) * 0.05
    z = ae.encode(x)
    x_hat = ae.decode(z)
    assert z.shape == (10, cfg.latent_dim)
    assert x_hat.shape == (10, cfg.block_size)
    assert torch.allclose(ae(x), x_hat)


def test_train_encode_decode_128_with_padding(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(150, 64))
    cfg = AEConfig(block_size=128, epochs=2, batch_size=32, target_modules=(), skip_modules=())

    model_dir = tmp_path / "m128"
    ae, _ = train_and_save_autoencoder(
        model_name_or_path="dummy128",
        artifact_dir=model_dir,
        cfg=cfg,
        device="cpu",
        model_override=model,
        verbose=False,
    )
    _, stats = compress_model_weights(
        model_name_or_path="dummy128",
        artifact_dir=model_dir,
        device="cpu",
        model_override=model,
        ae_override=ae,
    )
    assert "0" in stats
    bundle = torch.load(model_dir / "compressed_model_weights" / "compressed_weights.pt", weights_only=False)
    layer_payload = bundle["compressed_layers"]["0"]
    assert set(layer_payload.keys()) == {"codes", "orig_shape", "padded_in", "bias"}
    assert layer_payload["codes"].shape == (64 * 2, cfg.latent_dim)

    fresh = nn.Sequential(nn.Linear(150, 64))
    decode_and_place_weights(fresh, model_dir, device="cpu", lazy_dequant=False)
    assert fresh(torch.randn(2, 150)).shape == (2, 64)


def test_2d_tile_autoencoder_end_to_end(tmp_path: Path) -> None:
    torch.manual_seed(13)
    w = torch.randn(53, 70)
    tiles, orig_shape, padded_shape = reshape_weight_to_tiles_2d(w, tile_h=8, tile_w=8)
    assert tiles.shape == (7 * 9, 8, 8)
    w_rt = tiles_2d_to_weight(tiles, orig_shape, padded_shape)
    assert torch.equal(w, w_rt)

    cfg = AE2DConfig(tile_h=8, tile_w=8, latent_dim=16, channels=16, epochs=2, batch_size=32, target_modules=(), skip_modules=())
    model = nn.Sequential(nn.Linear(70, 53))
    model_dir = tmp_path / "m2d"
    ae, _ = train_and_save_autoencoder(
        model_name_or_path="dummy2d",
        artifact_dir=model_dir,
        cfg=cfg,
        device="cpu",
        model_override=model,
        verbose=False,
    )
    assert isinstance(ae, WeightAutoencoder2D)
    _, stats = compress_model_weights(
        model_name_or_path="dummy2d",
        artifact_dir=model_dir,
        device="cpu",
        model_override=model,
        ae_override=ae,
        verbose=False,
    )
    assert "0" in stats

    eager = nn.Sequential(nn.Linear(70, 53))
    decode_and_place_weights(eager, model_dir, device="cpu", lazy_dequant=False)
    lazy = nn.Sequential(nn.Linear(70, 53))
    decode_and_place_weights(lazy, model_dir, device="cpu", lazy_dequant=True)
    x = torch.randn(2, 70)
    assert torch.allclose(eager(x), lazy(x), atol=1e-4)

    default_2d = WeightAutoencoder2D(AE2DConfig())
    assert default_2d.decoder_macs_per_weight() <= 8.0
    compact_2d = WeightAutoencoder2D(AE2DConfig(tile_h=8, tile_w=8, latent_dim=24, latent_bits=16))
    assert compact_2d.decoder_macs_per_weight() <= 6.0


def test_2d_transform_coding_int8_and_int4(tmp_path: Path) -> None:
    torch.manual_seed(21)
    for bits, min_snr, max_bpw in [(8, 30.0, 8.5), (4, 14.0, 4.5)]:
        model = nn.Sequential(nn.Linear(64, 64))
        with torch.no_grad():
            model[0].weight.mul_(0.02)
        cfg = AE2DConfig(
            tile_h=8,
            tile_w=8,
            latent_dim=64,
            latent_bits=bits,
            epochs=2,
            batch_size=32,
            target_modules=(),
            skip_modules=(),
        )
        art_dir = tmp_path / f"tc_{bits}"
        ae, _ = train_and_save_autoencoder(
            model_name_or_path=f"dummy_tc_{bits}",
            artifact_dir=art_dir,
            cfg=cfg,
            device="cpu",
            model_override=model,
            verbose=False,
        )
        _, stats = compress_model_weights(
            model_name_or_path=f"dummy_tc_{bits}",
            artifact_dir=art_dir,
            device="cpu",
            model_override=model,
            ae_override=ae,
            verbose=False,
        )
        assert stats["0"].snr_db > min_snr
        assert stats["0"].effective_bpw <= max_bpw

        eager = nn.Sequential(nn.Linear(64, 64))
        decode_and_place_weights(eager, art_dir, device="cpu", lazy_dequant=False)
        lazy = nn.Sequential(nn.Linear(64, 64))
        decode_and_place_weights(lazy, art_dir, device="cpu", lazy_dequant=True)
        x = torch.randn(2, 64)
        assert torch.allclose(eager(x), lazy(x), atol=1e-4)


def test_3d_cross_layer_autoencoder_and_heatmaps(tmp_path: Path) -> None:
    torch.manual_seed(31)
    # Verify 2-layer pairing & trailing partial-group stacking round-trip accurately
    w2 = [torch.randn(32, 40) for _ in range(2)]
    cubes_2, meta_2 = stack_layer_group_volumes(w2, depth=2, tile_h=8, tile_w=8)
    assert cubes_2.shape == (20, 2, 8, 8)
    rt_2 = unstack_layer_group_volumes(cubes_2, meta_2)
    assert all(torch.allclose(orig_w, rec_w, atol=1e-6) for orig_w, rec_w in zip(w2, rt_2))

    w1 = [torch.randn(16, 40)]
    cubes_1, meta_1 = stack_layer_group_volumes(w1, depth=2, tile_h=8, tile_w=8)
    assert cubes_1.shape == (10, 2, 8, 8)
    rt_1 = unstack_layer_group_volumes(cubes_1, meta_1)
    assert len(rt_1) == 1 and torch.allclose(w1[0], rt_1[0], atol=1e-6)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(32, 32)
            self.self_attn.k_proj = nn.Linear(32, 16)
            self.self_attn.v_proj = nn.Linear(32, 16)
            self.self_attn.o_proj = nn.Linear(32, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.self_attn.q_proj(x)
            k = self.self_attn.k_proj(x)
            v = self.self_attn.v_proj(x)
            return self.self_attn.o_proj(q + k.repeat(1, 2) + v.repeat(1, 2))

    class _MiniModel(nn.Module):
        def __init__(self, n_layers: int = 4) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block() for _ in range(n_layers)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    orig = _MiniModel(n_layers=3)
    # 3 layers per projection with group_size=2 -> 2 groups (layers 0-1 + trailing 2-2) across 4 projections = 8 groups
    groups = find_projection_layer_groups(orig, group_size=2)
    assert len(groups) == 8
    assert groups[0][0] == "q_proj:layers_0-1" and len(groups[0][1]) == 2
    assert groups[1][0] == "q_proj:layers_2-2" and len(groups[1][1]) == 1

    art_dir = tmp_path / "m3d"
    cfg = AE3DConfig(depth=2, tile_h=8, tile_w=8, latent_dim=128, latent_bits=4, channels=8, epochs=2, batch_size=32)
    ae, _ = train_and_save_autoencoder(
        model_name_or_path="dummy3d",
        artifact_dir=art_dir,
        cfg=cfg,
        device="cpu",
        model_override=orig,
        verbose=False,
    )
    assert isinstance(ae, WeightAutoencoder3D)
    assert ae.log_weight_scale.shape == (8, 2)
    _, stats = compress_model_weights(
        model_name_or_path="dummy3d",
        artifact_dir=art_dir,
        device="cpu",
        model_override=orig,
        ae_override=ae,
        verbose=False,
    )
    assert len(stats) == 12
    for lname, s in stats.items():
        if ".2." not in lname:
            assert s.effective_bpw <= 4.3

    eager = _MiniModel(n_layers=3)
    decode_and_place_weights(eager, art_dir, device="cpu", lazy_dequant=False)
    lazy = _MiniModel(n_layers=3)
    decode_and_place_weights(lazy, art_dir, device="cpu", lazy_dequant=True)
    inp = torch.randn(2, 32)
    assert torch.allclose(eager(inp), lazy(inp), atol=1e-4)

    from scripts.dump_qkvo_heatmaps import dump_heatmaps, resolve_suite_models

    hm_dir = dump_heatmaps(orig, model_name="dummy3d", out_dir=tmp_path / "hm")
    assert (hm_dir / "layer_00_qkvo_full.png").exists()
    assert (hm_dir / "layer_02_qkvo_full.png").exists()
    assert (hm_dir / "all_layers_qkvo_grid.png").exists()
    assert (hm_dir / "layer_magnitude_profile.png").exists()
    assert (hm_dir / "qkvo_layer_stats.json").exists()
    assert len(resolve_suite_models("all")) >= 7

    default_3d = WeightAutoencoder3D(AE3DConfig())
    assert sum(p.numel() for p in default_3d.parameters()) < 2_000
    assert default_3d.decoder_macs_per_weight() == 5.0
    assert default_3d.log_weight_scale.requires_grad and default_3d.log_weight_scale.shape == (1, 2)
    dx = torch.randn(2, 2, 8, 8) * 0.02
    loss_3d = nn.functional.mse_loss(default_3d(dx), dx)
    loss_3d.backward()
    assert default_3d.log_weight_scale.grad is not None and float(default_3d.log_weight_scale.grad.abs().sum()) > 0.0
    dz = default_3d.encode(dx)
    assert dz.shape == (2, 128)
    assert default_3d.decode(dz).shape == (2, 2, 8, 8)

    big_3d = WeightAutoencoder3D(AE3DConfig(depth=2, tile_h=256, tile_w=256, latent_dim=131072, latent_bits=4))
    assert sum(p.numel() for p in big_3d.parameters()) < 2_000

    no_comp = WeightAutoencoder3D(AE3DConfig(use_compander=False))
    assert no_comp.dec_c is None and no_comp.decoder_macs_per_weight() == 4.0

    d1_ae = WeightAutoencoder3D(AE3DConfig(depth=1, tile_h=8, tile_w=16, latent_dim=128, latent_bits=4))
    d1_x = torch.randn(2, 1, 8, 16)
    d1_z = d1_ae.encode(d1_x)
    assert d1_z.shape == (2, 128) and d1_ae.decode(d1_z).shape == (2, 1, 8, 16)
    big_x = torch.randn(1, 2, 256, 256)
    big_z = big_3d.encode(big_x)
    assert big_z.shape == (1, 131072)
    assert big_3d.decode(big_z).shape == (1, 2, 256, 256)


def test_3d_bitwidth_reduction_modes(tmp_path: Path) -> None:
    torch.manual_seed(37)
    x2 = torch.randint(0, 4, (5, 13), dtype=torch.uint8)
    p2, s2 = _pack_2bit_codes(x2)
    assert torch.equal(_unpack_2bit_codes(p2, s2), x2)

    x3 = torch.randint(0, 8, (5, 13), dtype=torch.uint8)
    p3, s3 = _pack_3bit_codes(x3)
    assert torch.equal(_unpack_3bit_codes(p3, s3), x3)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(64, 64, bias=False)
            self.self_attn.k_proj = nn.Linear(64, 32, bias=False)
            self.self_attn.v_proj = nn.Linear(64, 32, bias=False)
            self.self_attn.o_proj = nn.Linear(64, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.self_attn.q_proj(x)
            k = self.self_attn.k_proj(x)
            v = self.self_attn.v_proj(x)
            return self.self_attn.o_proj(q + k.repeat(1, 2) + v.repeat(1, 2))

    class _TinyLLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block() for _ in range(2)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    for bits, max_bpw in [(8, 8.3), (4, 4.3), (3, 3.3), (2, 2.3)]:
        model = _TinyLLM()
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(0.02)
        cfg = AE3DConfig(
            depth=2,
            tile_h=8,
            tile_w=8,
            latent_dim=128,
            latent_bits=bits,
            scale_group_size=128,
            epochs=8,
            batch_size=8,
        )
        art_dir = tmp_path / f"ae3d_{bits}b"
        ae, _ = train_and_save_autoencoder(
            model_name_or_path=f"dummy3d_{bits}b",
            artifact_dir=art_dir,
            cfg=cfg,
            device="cpu",
            model_override=model,
            verbose=False,
        )
        _, stats = compress_model_weights(
            model_name_or_path=f"dummy3d_{bits}b",
            artifact_dir=art_dir,
            device="cpu",
            model_override=model,
            ae_override=ae,
            verbose=False,
        )
        assert len(stats) == 8
        assert ae.log_weight_scale.shape == (4, 2)
        for s in stats.values():
            assert s.effective_bpw <= max_bpw
            assert s.snr_db > 1.0

    # Verify baselines.py packs 2-bit and 3-bit RTN to accurate BPW
    from baselines import apply_baseline_quantization

    for b_bits, b_max_bpw in [(3, 3.3), (2, 2.3)]:
        b_model = _TinyLLM()
        b_stats = apply_baseline_quantization(
            b_model,
            {"type": "rtn", "bits": b_bits, "group_size": 64, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        )
        assert len(b_stats) == 8 and all(s.effective_bpw <= b_max_bpw for s in b_stats.values())

    for mx_type, mx_bpw, mx_min_snr in [("mxfp8", 8.25, 25.0), ("mxfp6", 6.25, 18.0), ("mxfp4", 4.25, 8.0)]:
        mx_model = _TinyLLM()
        mx_stats = apply_baseline_quantization(
            mx_model,
            {"type": mx_type, "group_size": 32, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        )
        assert len(mx_stats) == 8
        assert all(abs(s.effective_bpw - mx_bpw) < 1e-6 and s.snr_db > mx_min_snr for s in mx_stats.values())

        eager = _TinyLLM()
        decode_and_place_weights(eager, art_dir, device="cpu", lazy_dequant=False)
        lazy = _TinyLLM()
        decode_and_place_weights(lazy, art_dir, device="cpu", lazy_dequant=True)
        inp = torch.randn(2, 64)
        assert torch.allclose(eager(inp), lazy(inp), atol=1e-4)


def test_int4_pack_unpack_roundtrip() -> None:
    x = torch.randint(-8, 8, (15, 11), dtype=torch.int8)
    packed, shape = pack_int4(x)
    unpacked = unpack_int4(packed, shape)
    assert torch.equal(x, unpacked)


def test_train_compress_decode_eager_and_lazy(tmp_path: Path) -> None:
    torch.manual_seed(42)
    orig = _DummyCausalLM(vocab_size=64, hidden_dim=32)
    cfg = AEConfig(
        block_size=16,
        latent_dim=8,
        hidden_dim=16,
        epochs=3,
        batch_size=64,
        target_modules=(),
        skip_modules=("lm_head",),
    )
    model_dir = resolve_model_dir("org/dummy-llm", artifacts_root=tmp_path / "artifacts")
    assert model_dir.name == "org__dummy-llm"

    ae, _ = train_and_save_autoencoder(
        model_name_or_path="org/dummy-llm",
        artifact_dir=model_dir,
        cfg=cfg,
        device="cpu",
        model_override=orig,
        verbose=False,
    )
    art_dir, stats = compress_model_weights(
        model_name_or_path="org/dummy-llm",
        artifact_dir=model_dir,
        device="cpu",
        model_override=orig,
        ae_override=ae,
    )
    assert len(stats) == 4
    assert (art_dir / "autoencoder_weights" / "autoencoder.pt").exists()
    assert (art_dir / "compressed_model_weights" / "compressed_weights.pt").exists()
    assert (art_dir / "compressed_model_weights" / "compression_summary.json").exists()

    eager_model = _DummyCausalLM(vocab_size=64, hidden_dim=32)
    decode_and_place_weights(eager_model, art_dir, device="cpu", lazy_dequant=False)
    ids = torch.randint(0, 64, (1, 10))
    assert eager_model(ids).shape == (1, 10, 64)

    lazy_model = _DummyCausalLM(vocab_size=64, hidden_dim=32)
    decode_and_place_weights(lazy_model, art_dir, device="cpu", lazy_dequant=True)
    assert isinstance(lazy_model.layers[0][0], OnTheFlyDecodedLinear)
    assert torch.allclose(eager_model(ids), lazy_model(ids), atol=1e-4)


def test_full_eval_and_plots_dummy(tmp_path: Path) -> None:
    cfg = {
        "model": {"name_or_path": "dummy", "dtype": "float32", "device": "cpu"},
        "eval": {"ppl_max_length": 64, "ppl_stride": 32, "decode_bench_steps": 4},
        "methods": [
            {"name": "GroupRTN-INT4", "type": "rtn", "bits": 4, "group_size": 16},
            {"name": "GPTQStyle-INT4", "type": "gptq_style", "bits": 4, "group_size": 16},
            {"name": "HadamardRTN-INT4", "type": "hadamard_rtn", "bits": 4, "group_size": 16},
            {
                "name": "My-WeightAutoencoder",
                "type": "autoencoder",
                "block_size": 16,
                "latent_dim": 8,
                "hidden_dim": 16,
                "epochs": 2,
                "batch_size": 128,
            },
        ],
        "output_dir": str(tmp_path / "run"),
    }
    report_path = run_eval(cfg, dummy=True)
    assert report_path.exists()
    assert (tmp_path / "run" / "table.tex").exists()
    assert (tmp_path / "run" / "metrics.csv").exists()
    metrics_text = (tmp_path / "run" / "metrics.csv").read_text()
    assert "compress_time_s" in metrics_text
    assert (tmp_path / "run" / "metrics.json").exists()
    assert (tmp_path / "run" / "eval_checkpoint.json").exists()
    plots = list((tmp_path / "run" / "plots").glob("*.png"))
    assert len(plots) == 4


def test_eval_resume_dummy(tmp_path: Path) -> None:
    import json

    out_dir = tmp_path / "resume_run"
    cfg = {
        "model": {"name_or_path": "dummy", "dtype": "float32", "device": "cpu"},
        "eval": {"ppl_max_length": 64, "ppl_stride": 32, "decode_bench_steps": 4},
        "methods": [
            {"name": "GroupRTN-INT4", "type": "rtn", "bits": 4, "group_size": 16},
        ],
        "output_dir": str(out_dir),
    }
    run_eval(cfg, dummy=True)
    first_rows = json.loads((out_dir / "metrics.json").read_text())
    assert [r["name"] for r in first_rows] == ["FP16-Reference", "GroupRTN-INT4"]

    cfg["methods"].append({"name": "GroupRTN-INT2", "type": "rtn", "bits": 2, "group_size": 16})
    run_eval(cfg, dummy=True, resume=True)
    resumed_rows = json.loads((out_dir / "metrics.json").read_text())
    assert [r["name"] for r in resumed_rows] == ["FP16-Reference", "GroupRTN-INT4", "GroupRTN-INT2"]
    assert resumed_rows[1]["ppl"] == first_rows[1]["ppl"]

    # Calling resume when all methods are already done should still succeed cleanly.
    run_eval(cfg, dummy=True, resume=True)


def test_non_ae_baseline_cache_dummy(tmp_path: Path) -> None:
    import json

    out_dir = tmp_path / "bcache_run"
    cfg = {
        "model": {"name_or_path": "dummy", "dtype": "float32", "device": "cpu"},
        "eval": {"ppl_max_length": 64, "ppl_stride": 32, "decode_bench_steps": 4},
        "methods": [
            {"name": "MXFP4-E2M1", "type": "mxfp", "fmt": "e2m1", "group_size": 32},
            {
                "name": "AE-Method",
                "type": "autoencoder",
                "block_size": 16,
                "latent_dim": 8,
                "hidden_dim": 16,
                "epochs": 1,
                "batch_size": 128,
            },
        ],
        "output_dir": str(out_dir),
    }
    run_eval(cfg, dummy=True, resume=False)
    cache_path = out_dir / "baseline_cache.json"
    assert cache_path.exists()
    cache = json.loads(cache_path.read_text())
    assert cache["fp16"] is not None
    assert "MXFP4-E2M1" in cache["methods"]
    assert "AE-Method" not in cache["methods"]

    # Stamp sentinel values into cached baselines; a fresh run_eval (resume=False) should
    # reuse cached FP16 & MXFP4-E2M1 and recompute ONLY AE-Method.
    cache["fp16"]["result"]["ppl"] = 999.25
    cache["methods"]["MXFP4-E2M1"]["result"]["compress_time_s"] = 123.45
    cache_path.write_text(json.dumps(cache))

    run_eval(cfg, dummy=True, resume=False)
    rows = json.loads((out_dir / "metrics.json").read_text())
    by_name = {r["name"]: r for r in rows}
    assert by_name["FP16-Reference"]["ppl"] == 999.25
    assert by_name["MXFP4-E2M1"]["compress_time_s"] == 123.45
    assert by_name["AE-Method"]["compress_time_s"] != 123.45


def test_3d_self_fold_roundtrip_and_pipeline(tmp_path: Path) -> None:
    import json
    import pytest

    torch.manual_seed(7)
    raw = torch.randn(29, 37)
    for axis in ("row", "col"):
        for depth in (2, 4, 6):
            cubes, meta = fold_weight_matrix_to_cubes(raw, depth=depth, tile_h=4, tile_w=4, fold_axis=axis)
            assert cubes.shape[1:] == (depth, 4, 4)
            assert meta["fold_axis"] == axis
            restored = unfold_cubes_to_weight_matrix(cubes, meta)
            assert restored.shape == raw.shape
            assert torch.equal(restored, raw)
    with pytest.raises(ValueError):
        fold_weight_matrix_to_cubes(raw, depth=4, tile_h=4, tile_w=4, fold_axis="2d")

    cfg = AE3DConfig(
        depth=4,
        tile_h=4,
        tile_w=4,
        latent_dim=64,
        latent_bits=4,
        scale_group_size=16,
        self_fold=True,
        fold_axis="auto",
        epochs=2,
        batch_size=32,
        lr=3e-3,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    )
    art_dir = tmp_path / "fold_art"
    model_train = _DummyCausalLM()
    ae, _ = train_and_save_autoencoder("dummy", art_dir, cfg=cfg, device="cpu", model_override=model_train, verbose=False)
    assert isinstance(ae, PairedFoldAutoencoder3D)
    ckpt = torch.load(art_dir / "autoencoder_weights" / "autoencoder.pt", map_location="cpu", weights_only=False)
    assert ckpt["arch"] == "3d_fold"
    assert "fold_dir_bits" in ckpt["state_dict"]
    assert ckpt["state_dict"]["fold_dir_bits"].dtype == torch.bool
    assert ckpt["state_dict"]["fold_dir_bits"].tolist() == ae.fold_dir_bits.tolist()

    model_src = _DummyCausalLM()
    model_src.load_state_dict(model_train.state_dict())
    _, stats = compress_model_weights("dummy", art_dir, device="cpu", model_override=model_src, verbose=False)
    assert len(stats) >= 4
    assert ae.fold_dir_bits.shape == (len(stats),)
    assert ae.row_ae.log_weight_scale.shape == (len(stats), 4)
    assert ae.col_ae.log_weight_scale.shape == (len(stats), 4)
    bundle = torch.load(art_dir / "compressed_model_weights" / "compressed_weights.pt", map_location="cpu", weights_only=False)
    assert "compressed_groups" not in bundle
    assert len(bundle["compressed_layers"]) == len(stats)
    assert bundle["fold_directions"] == {k: p["fold_axis"] for k, p in bundle["compressed_layers"].items()}
    summary = json.loads((art_dir / "compressed_model_weights" / "compression_summary.json").read_text())
    assert summary["fold_directions"] == bundle["fold_directions"]
    for idx, (lname, payload) in enumerate(bundle["compressed_layers"].items()):
        assert payload["fold_axis"] == ae.get_layer_fold_axis(idx)
        assert payload["fold_axis"] in ("row", "col")
        assert payload["pack_meta"]["fold_axis"] == payload["fold_axis"]
        assert stats[lname].fold_axis == payload["fold_axis"]

    x = torch.randint(0, 64, (2, 12))
    m_eager = decode_and_place_weights(_DummyCausalLM(), art_dir, device="cpu", lazy_dequant=False)
    m_lazy = decode_and_place_weights(_DummyCausalLM(), art_dir, device="cpu", lazy_dequant=True)
    with torch.no_grad():
        logits_eager = m_eager(x)
        logits_lazy = m_lazy(x)
    assert torch.isfinite(logits_eager).all()
    assert torch.allclose(logits_eager, logits_lazy, atol=1e-4)

    eval_out = tmp_path / "fold_eval"
    eval_cfg = {
        "model": {"name_or_path": "dummy", "dtype": "float32", "device": "cpu"},
        "eval": {"ppl_max_length": 64, "ppl_stride": 32, "decode_bench_steps": 4},
        "methods": [
            {
                "name": "3D-Fold-d4-auto-INT4",
                "type": "autoencoder",
                "arch": "3d_fold",
                "depth": 4,
                "fold_axis": "auto",
                "tile_h": 4,
                "tile_w": 4,
                "latent_dim_3d": 64,
                "latent_bits": 4,
                "scale_group_size": 64,
                "epochs": 2,
                "batch_size": 32,
                "lazy_dequant": True,
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            }
        ],
        "output_dir": str(eval_out),
    }
    run_eval(eval_cfg, dummy=True)
    rows = json.loads((eval_out / "metrics.json").read_text())
    assert [r["name"] for r in rows] == ["FP16-Reference", "3D-Fold-d4-auto-INT4"]
    assert rows[1]["effective_bpw"] < 5.0
    eval_folds = json.loads((eval_out / "fold_directions.json").read_text())
    assert set(eval_folds["3D-Fold-d4-auto-INT4"].values()) <= {"row", "col"}
    assert len(eval_folds["3D-Fold-d4-auto-INT4"]) == len(stats)

    # Even depth (d=6) end-to-end check in PairedFoldAutoencoder3D
    cfg_d6 = AE3DConfig(
        depth=6,
        tile_h=4,
        tile_w=4,
        latent_dim=96,
        latent_bits=4,
        scale_group_size=16,
        self_fold=True,
        fold_axis="auto",
        epochs=1,
        batch_size=32,
        lr=3e-3,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    )
    art_d6 = tmp_path / "fold_d6"
    ae_d6, _ = train_and_save_autoencoder("dummy", art_d6, cfg=cfg_d6, device="cpu", model_override=_DummyCausalLM(), verbose=False)
    assert isinstance(ae_d6, PairedFoldAutoencoder3D)
    assert ae_d6.row_ae.paired_quad_layout and ae_d6.col_ae.paired_quad_layout
    compress_model_weights("dummy", art_d6, device="cpu", model_override=_DummyCausalLM(), ae_override=ae_d6, verbose=False)
    m_d6 = decode_and_place_weights(_DummyCausalLM(), art_d6, device="cpu", lazy_dequant=True)
    assert torch.isfinite(m_d6(x)).all()
