#!/usr/bin/env python3
"""Memory-safe 7B study on mistralai/Mistral-7B-v0.1 (224 linear layers, 7.24B params) for 24 GB Apple Silicon:
Evaluates FP16, MXFP4, GroupRTN-INT4-g64, Hadamard-INT4-g64, Zero-Shot Transfer 3D-AE & 3D-Fold-d4
(from Qwen2.5-0.5B, 14.5x scale jump, 0 epochs training), and natively trained 3D-AE & 3D-Fold-d4.
Reloads FP16 weights from local HF cache between variants to keep peak unified RAM <= 16 GB (zero swap).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoencoder_3d import AE3DConfig, PairedFoldAutoencoder3D, WeightAutoencoder3D, find_projection_layer_groups
from baselines import apply_baseline_quantization
from compress import compress_and_dequant_inplace
from evaluate import aggregate_stats, cache_reference_logits, evaluate_logit_fidelity, evaluate_perplexity
from scripts.run_tmlr_upgrade_study import (
    SRC_3DAE_CKPT,
    SRC_FOLD4_CKPT,
    _build_transfer_ae,
    _codec_diagnostics,
    _load_c4_docs_cached,
)
from train import resolve_device, train_autoencoder

MODEL_ID = "mistralai/Mistral-7B-v0.1"
TARGET_MODS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
OUT_DIR = ROOT / "experiments" / "tmlr_upgrade"
OUT_JSON = OUT_DIR / "mistral7b_results.json"
REF_LOGITS_PATH = OUT_DIR / "mistral7b_ref_logits.pt"


def _seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_fresh_mistral(device: torch.device) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    model.eval()
    return model


def _free_model(model: torch.nn.Module | None, device: torch.device) -> None:
    if model is not None:
        del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def _load_eval_tokens(tokenizer: Any, max_tokens: int = 32768) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    from datasets import load_dataset
    train_ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    test_ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")

    calib_batches: list[torch.Tensor] = []
    for row in train_ds:
        text = row["text"].strip()
        if len(text) < 50:
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
        if ids.shape[1] >= 32:
            calib_batches.append(ids)
        if len(calib_batches) >= 16:
            break

    test_text = "\n\n".join(t for t in test_ds["text"] if t.strip())
    test_ids = tokenizer(test_text, return_tensors="pt")["input_ids"][:, :max_tokens]

    c4_docs = _load_c4_docs_cached(32)
    c4_ids = tokenizer("\n\n".join(c4_docs), return_tensors="pt")["input_ids"][:, :max_tokens]
    return calib_batches, test_ids, c4_ids


def _eval_variant(
    model: torch.nn.Module,
    test_ids: torch.Tensor,
    c4_ids: torch.Tensor,
    calib_batches: list[torch.Tensor],
    ref_logits: list[torch.Tensor] | None,
    device: torch.device,
    label: str,
) -> dict[str, Any]:
    wiki2 = evaluate_perplexity(model, test_ids, max_length=1024, stride=512, device=device, label=f"{label}-W2")
    c4 = evaluate_perplexity(model, c4_ids, max_length=1024, stride=512, device=device, label=f"{label}-C4")
    kl, top1 = (None, None)
    if ref_logits is not None:
        kl_v, top1_v = evaluate_logit_fidelity(None, model, calib_batches, device=device, ref_logits_cache=ref_logits)
        kl, top1 = float(kl_v), float(top1_v * 100.0)
    return {"wiki2_ppl": float(wiki2), "c4_ppl": float(c4), "mean_kl": kl, "top1_pct": top1}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-batches", type=int, default=16)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    results: dict[str, Any] = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    calib_batches, test_ids, c4_ids = _load_eval_tokens(tokenizer, max_tokens=32768)

    # 1. FP16-Reference + cache ref_logits
    if "FP16-Reference" not in results or not REF_LOGITS_PATH.exists():
        print("[Mistral-7B] Running FP16-Reference...", flush=True)
        model = _load_fresh_mistral(device)
        ref_logits = cache_reference_logits(model, calib_batches, device=device)
        torch.save(ref_logits, REF_LOGITS_PATH)
        m = _eval_variant(model, test_ids, c4_ids, calib_batches, None, device, "FP16")
        m.update({"bpw": 16.0, "mean_snr_db": float("inf")})
        results["FP16-Reference"] = m
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"  FP16-Reference | Wiki2={m['wiki2_ppl']:.3f} | C4={m['c4_ppl']:.3f}", flush=True)
        _free_model(model, device)
    else:
        ref_logits = torch.load(REF_LOGITS_PATH, map_location="cpu", weights_only=False)

    # 2. Training-free 4.25 BPW Baselines
    baselines = [
        ("MXFP4-E2M1-g32", {"type": "mxfp", "fmt": "e2m1", "group_size": 32, "target_modules": list(TARGET_MODS)}),
        ("GroupRTN-INT4-g64", {"type": "rtn", "bits": 4, "group_size": 64, "target_modules": list(TARGET_MODS)}),
        ("Hadamard-INT4-g64", {"type": "hadamard_rtn", "bits": 4, "group_size": 64, "target_modules": list(TARGET_MODS)}),
    ]
    for name, mcfg in baselines:
        if name in results:
            print(f"[Skip] {name}", flush=True)
            continue
        print(f"[Mistral-7B] Running {name}...", flush=True)
        model = _load_fresh_mistral(device)
        t0 = time.perf_counter()
        stats = apply_baseline_quantization(model, mcfg)
        dt = time.perf_counter() - t0
        bpw, snr = aggregate_stats(stats)
        m = _eval_variant(model, test_ids, c4_ids, calib_batches, ref_logits, device, name)
        m.update({"bpw": float(bpw), "mean_snr_db": float(snr), "compress_time_s": round(dt, 1)})
        results[name] = m
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"  {name:26s} | SNR={snr:.2f} dB | Wiki2={m['wiki2_ppl']:.3f} | C4={m['c4_ppl']:.3f} | KL={m['mean_kl']:.4f} | Top1={m['top1_pct']:.2f}% | {dt:.1f}s", flush=True)
        _free_model(model, device)

    # 3. Zero-Shot Cross-Model Transfer from Qwen2.5-0.5B -> Mistral-7B (14.5x scale jump, 0 epochs!)
    transfers = [
        ("Transfer-3D-AE-INT4-g64", SRC_3DAE_CKPT),
        ("Transfer-3D-Fold-d4-INT4-g64", SRC_FOLD4_CKPT),
    ]
    for name, ckpt in transfers:
        if name in results:
            print(f"[Skip] {name}", flush=True)
            continue
        print(f"[Mistral-7B] Running {name} (zero-shot transfer from Qwen2.5-0.5B)...", flush=True)
        model = _load_fresh_mistral(device)
        t0 = time.perf_counter()
        ae_x = _build_transfer_ae(ckpt, model, TARGET_MODS, device)
        extra: dict[str, Any] = {}
        if isinstance(ae_x, PairedFoldAutoencoder3D):
            rc, cc = ae_x.fold_direction_counts()
            extra["row_count"], extra["col_count"] = int(rc), int(cc)
        stats = compress_and_dequant_inplace(model, ae_x, verbose=False)
        dt = time.perf_counter() - t0
        bpw, snr = aggregate_stats(stats)
        m = _eval_variant(model, test_ids, c4_ids, calib_batches, ref_logits, device, name)
        m.update({"bpw": float(bpw), "mean_snr_db": float(snr), "compress_time_s": round(dt, 1), **extra})
        results[name] = m
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"  {name:26s} | SNR={snr:.2f} dB | Wiki2={m['wiki2_ppl']:.3f} | C4={m['c4_ppl']:.3f} | KL={m['mean_kl']:.4f} | Top1={m['top1_pct']:.2f}% | {dt:.1f}s", flush=True)
        del ae_x
        _free_model(model, device)

    # 4. Natively Trained 3D-AE-INT4-g64 and 3D-Fold-d4-auto-INT4-g64 on Mistral-7B
    trained = [
        (
            "3D-AE-INT4-g64",
            AE3DConfig(
                depth=2, tile_h=8, tile_w=8, latent_dim=128, latent_bits=4, scale_group_size=64,
                self_fold=False, use_compander=True, epochs=args.epochs, batch_size=512,
                lr=2e-3, max_batches_per_layer=args.max_batches, target_modules=TARGET_MODS,
            ),
        ),
        (
            "3D-Fold-d4-auto-INT4-g64",
            AE3DConfig(
                depth=4, tile_h=8, tile_w=8, latent_dim=256, latent_bits=4, scale_group_size=64,
                self_fold=True, fold_axis="auto", use_compander=True, epochs=args.epochs, batch_size=512,
                lr=2e-3, max_batches_per_layer=args.max_batches, target_modules=TARGET_MODS,
            ),
        ),
    ]
    for name, cfg in trained:
        if name in results:
            print(f"[Skip] {name}", flush=True)
            continue
        print(f"[Mistral-7B] Training {name} (epochs={args.epochs}, max_batches={args.max_batches})...", flush=True)
        _seed(42)
        model = _load_fresh_mistral(device)
        t0 = time.perf_counter()
        ae = train_autoencoder(model, replace(cfg), device=device, verbose=True)
        train_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        stats = compress_and_dequant_inplace(model, ae, verbose=False)
        comp_s = time.perf_counter() - t1
        bpw, snr = aggregate_stats(stats)
        extra = {"train_time_s": round(train_s, 1), "compress_time_s": round(comp_s, 1), "diagnostics": _codec_diagnostics(ae)}
        if isinstance(ae, PairedFoldAutoencoder3D):
            rc, cc = ae.fold_direction_counts()
            extra["row_count"], extra["col_count"] = int(rc), int(cc)
        m = _eval_variant(model, test_ids, c4_ids, calib_batches, ref_logits, device, name)
        m.update({"bpw": float(bpw), "mean_snr_db": float(snr), **extra})
        results[name] = m
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"  {name:26s} | SNR={snr:.2f} dB | Wiki2={m['wiki2_ppl']:.3f} | C4={m['c4_ppl']:.3f} | KL={m['mean_kl']:.4f} | Top1={m['top1_pct']:.2f}% | train={train_s:.1f}s", flush=True)
        del ae
        _free_model(model, device)

    print("\n=== Mistral-7B Study Complete ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
