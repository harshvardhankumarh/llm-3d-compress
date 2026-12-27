#!/usr/bin/env python3
"""Run the missing experiments needed for a strong TMLR / JMLR submission:
  1. Full 6-model data-free & rotation baselines (GroupRTN-INT4-g64, Hadamard-INT4-g64)
     with WikiText-2 PPL, C4 PPL, Mean KL, Top-1%, and 6-task Zero-Shot (N=200/task).
  2. Cross-model zero-shot codec transfer: apply the frozen 1,304-param 3D-AE and
     2,608-param 3D-Fold-d4 codecs trained ONLY on Qwen2.5-0.5B directly onto the
     5 unseen LLMs (0 training steps, 0 calibration data).
  3. Multi-seed stability (seeds 42, 123, 777) on Qwen2.5-0.5B for 3D-AE-INT4-g64
     and 3D-Fold-d4-auto-INT4-g64 (SNR, Wiki2, C4, KL, Top-1, 6-task ZS N=300/task,
     plus learned companding c and W_dec orthogonality).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoencoder_3d import AE3DConfig, PairedFoldAutoencoder3D, WeightAutoencoder3D, find_projection_layer_groups
from baselines import apply_baseline_quantization
from compress import compress_and_dequant_inplace
from evaluate import aggregate_stats, cache_reference_logits, evaluate_logit_fidelity, evaluate_perplexity
from main import _load_hf_eval_data
from scripts.run_zeroshot_and_ppl_study import _prepare_task_records, score_prepared_task
from train import _select_fold_directions, find_target_linear_layers, resolve_device, train_autoencoder

TASKS = ("arc_easy", "arc_challenge", "piqa", "winogrande", "boolq", "hellaswag")


MODEL_CONFIGS = [
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", ROOT / "configs" / "arxiv_tinyllama_1.1b.json"),
    ("Qwen/Qwen2.5-1.5B", ROOT / "configs" / "arxiv_qwen1.5b.json"),
    ("HuggingFaceTB/SmolLM2-1.7B", ROOT / "configs" / "arxiv_smollm2_1.7b.json"),
    ("Qwen/Qwen2.5-3B", ROOT / "configs" / "arxiv_qwen3b.json"),
    ("microsoft/Phi-3.5-mini-instruct", ROOT / "configs" / "arxiv_phi3.5_mini.json"),
]

SRC_3DAE_CKPT = ROOT / "experiments" / "arxiv_qwen0.5b" / "3D-AE-INT4-g64_artifacts" / "autoencoder_weights" / "autoencoder.pt"
SRC_FOLD4_CKPT = ROOT / "experiments" / "self_fold_qwen0.5b" / "3D-Fold-d4-auto-INT4-g64_artifacts" / "autoencoder_weights" / "autoencoder.pt"

OUT_DIR = ROOT / "experiments" / "tmlr_upgrade"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _snapshot_target_weights(model: nn.Module, target_modules: tuple[str, ...]) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in target_modules and "lm_head" not in name:
            snap[name] = mod.weight.detach().cpu().clone()
    return snap


def _restore_target_weights(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    for name, mod in model.named_modules():
        if name in snap and isinstance(mod, nn.Linear):
            mod.weight.data.copy_(snap[name].to(device=mod.weight.device, dtype=mod.weight.dtype))


def _load_json(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def _build_transfer_ae(
    ckpt_path: Path,
    model: nn.Module,
    target_modules: tuple[str, ...],
    device: torch.device,
) -> WeightAutoencoder3D | PairedFoldAutoencoder3D:
    """Instantiate target-sized 3D-AE / 3D-Fold copying ONLY shared encoder/decoder weights (zero training)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ck["arch"]
    raw_cfg = {k: v for k, v in ck["ae_config"].items() if k != "use_hadamard"}
    cfg = AE3DConfig(**raw_cfg)
    cfg = replace(cfg, target_modules=tuple(target_modules))

    if arch == "3d_fold":
        layers = find_target_linear_layers(model, cfg)
        cfg = replace(cfg, num_groups=len(layers))
        ae: WeightAutoencoder3D | PairedFoldAutoencoder3D = PairedFoldAutoencoder3D(cfg)
        src_sd = ck["state_dict"]
        dst_sd = ae.state_dict()
        for k, v in src_sd.items():
            if "log_weight_scale" in k or "fold_dir_bits" in k:
                continue
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k] = v.clone()
        # Unit gain (log_weight_scale = 0.0 -> exp(0) = 1.0): zero per-model scale fitting
        dst_sd["row_ae.log_weight_scale"].zero_()
        dst_sd["col_ae.log_weight_scale"].zero_()
        ae.load_state_dict(dst_sd, strict=True)
        ae.to(device).eval()
        # Forward-only 1-bit/layer row vs col selection (no gradient updates)
        _select_fold_directions(ae, layers, cfg, device)
        return ae

    groups = find_projection_layer_groups(
        model, group_size=cfg.depth, target_modules=cfg.target_modules, skip_modules=cfg.skip_modules
    )
    cfg = replace(cfg, num_groups=len(groups))
    ae = WeightAutoencoder3D(cfg)
    src_sd = ck["state_dict"]
    dst_sd = ae.state_dict()
    for k, v in src_sd.items():
        if "log_weight_scale" in k:
            continue
        if k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k] = v.clone()
    dst_sd["log_weight_scale"].zero_()
    ae.load_state_dict(dst_sd, strict=True)
    ae.to(device).eval()
    return ae


def _eval_model_metrics(
    model: nn.Module,
    tokenizer: Any,
    test_ids: torch.Tensor,
    c4_ids: torch.Tensor | None,
    calib_batches: list[torch.Tensor],
    ref_logits: list[torch.Tensor],
    eval_cfg: dict[str, Any],
    device: torch.device,
    zs_datasets: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    wiki2 = evaluate_perplexity(
        model,
        test_ids,
        max_length=int(eval_cfg.get("ppl_max_length", 1024)),
        stride=int(eval_cfg.get("ppl_stride", 512)),
        device=device,
    )
    c4 = (
        evaluate_perplexity(
            model,
            c4_ids,
            max_length=int(eval_cfg.get("ppl_max_length", 1024)),
            stride=int(eval_cfg.get("ppl_stride", 512)),
            device=device,
        )
        if c4_ids is not None
        else None
    )
    kl, top1 = evaluate_logit_fidelity(None, model, calib_batches, device=device, ref_logits_cache=ref_logits)
    out: dict[str, Any] = {
        "wiki2_ppl": float(wiki2),
        "c4_ppl": float(c4) if c4 is not None else None,
        "mean_kl": float(kl),
        "top1_pct": float(top1 * 100.0),
    }
    if zs_datasets is not None:
        zs_tasks: dict[str, Any] = {}
        primaries: list[float] = []
        gold_ppls: list[float] = []
        for tname in TASKS:
            res = score_prepared_task(model, zs_datasets[tname], tokenizer, device=device)
            zs_tasks[tname] = res
            primaries.append(float(res["primary"]))
            gold_ppls.append(float(res["gold_ppl"]))
        out["zeroshot_tasks"] = zs_tasks
        out["zeroshot_avg_pct"] = float(sum(primaries) / len(primaries))
        out["gold_ppl"] = float(math.exp(sum(math.log(max(p, 1e-8)) for p in gold_ppls) / len(gold_ppls)))
    return out


def _codec_diagnostics(ae: WeightAutoencoder3D | PairedFoldAutoencoder3D) -> dict[str, Any]:
    sd = ae.state_dict()
    diag: dict[str, Any] = {}
    for pref in ("", "row_ae.", "col_ae."):
        if f"{pref}dec_c" in sd:
            c = sd[f"{pref}dec_c"].detach().float().cpu()
            W = sd[f"{pref}dec_proj.weight"].detach().float().cpu()
            sv = torch.linalg.svdvals(W)
            off = float((W - torch.diag(torch.diag(W))).norm().item() / (W.norm().item() + 1e-12))
            cond = float((sv[0] / sv[-1].clamp(min=1e-8)).item())
            key = pref.rstrip(".") or "ae"
            diag[key] = {
                "dec_c": [round(float(x), 4) for x in c.tolist()],
                "sv": [round(float(x), 4) for x in sv.tolist()],
                "off_diag_ratio": round(off, 4),
                "cond_num": round(cond, 4),
            }
    return diag


def _load_c4_docs_cached(num_docs: int = 32) -> list[str]:
    cache_path = OUT_DIR / f"c4_docs_{num_docs}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    from datasets import load_dataset
    print(f"[Data] Fetching {num_docs} C4 validation docs once (single shard) and caching locally...", flush=True)
    c4_ds = load_dataset(
        "allenai/c4",
        data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
        split="validation",
        streaming=True,
    )
    docs: list[str] = []
    for row in c4_ds:
        txt = row["text"].strip()
        if txt:
            docs.append(txt)
        if len(docs) >= num_docs:
            break
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(docs))
    return docs


def _load_model_and_data_fast(cfg: dict[str, Any], device: torch.device, c4_docs: list[str]):
    """Load HF model, WikiText-2 train/test, and cached C4 without re-streaming C4 per model."""
    cfg_no_c4 = json.loads(json.dumps(cfg))
    cfg_no_c4["eval"]["c4_eval"] = False
    model, tokenizer, calib_batches, test_ids, _, _ = _load_hf_eval_data(cfg_no_c4, device)
    c4_ids = None
    if cfg.get("eval", {}).get("c4_eval", False) and c4_docs:
        c4_ids = tokenizer("\n\n".join(c4_docs), return_tensors="pt")["input_ids"]
        max_toks = cfg.get("eval", {}).get("ppl_max_tokens")
        if max_toks is not None and c4_ids.shape[1] > int(max_toks):
            c4_ids = c4_ids[:, : int(max_toks)]
    return model, tokenizer, calib_batches, test_ids, c4_ids


def run_baselines_and_transfer(device: torch.device, zs_limit: int = 200) -> None:
    out_path = OUT_DIR / "baselines_and_transfer_6models.json"
    results = _load_json(out_path)
    c4_docs = _load_c4_docs_cached(32)

    for model_name, cfg_path in MODEL_CONFIGS:
        cfg = json.loads(cfg_path.read_text())
        target_modules = tuple(cfg["methods"][0]["target_modules"])
        eval_cfg = cfg["eval"]

        model_entry = results.setdefault(model_name, {})
        needed = [
            "GroupRTN-INT4-g64",
            "Hadamard-INT4-g64",
            "Transfer-3D-AE-INT4-g64",
            "Transfer-3D-Fold-d4-INT4-g64",
        ]
        if all(k in model_entry for k in needed):
            print(f"[Skip] {model_name}: all 4 runs already cached.", flush=True)
            continue

        print(f"\n==================== {model_name} ====================", flush=True)
        model, tokenizer, calib_batches, test_ids, c4_ids = _load_model_and_data_fast(cfg, device, c4_docs)
        zs_datasets = {t: _prepare_task_records(t, tokenizer, limit=zs_limit) for t in TASKS}
        ref_logits = cache_reference_logits(model, calib_batches, device=device)
        fp16_snap = _snapshot_target_weights(model, target_modules)

        # 1. GroupRTN-INT4-g64 (PPL + C4 + KL/Top-1 + ZS)
        if "GroupRTN-INT4-g64" not in model_entry:
            _restore_target_weights(model, fp16_snap)
            t0 = time.perf_counter()
            stats = apply_baseline_quantization(
                model,
                {"type": "rtn", "bits": 4, "group_size": 64, "target_modules": list(target_modules)},
            )
            dt = time.perf_counter() - t0
            bpw, snr = aggregate_stats(stats)
            metrics = _eval_model_metrics(
                model, tokenizer, test_ids, c4_ids, calib_batches, ref_logits, eval_cfg, device, zs_datasets
            )
            metrics.update({"bpw": float(bpw), "mean_snr_db": float(snr), "compress_time_s": round(dt, 2)})
            model_entry["GroupRTN-INT4-g64"] = metrics
            _save_json(out_path, results)
            print(
                f"  GroupRTN-INT4-g64 | SNR={snr:.2f} dB | Wiki2={metrics['wiki2_ppl']:.3f} | "
                f"C4={metrics['c4_ppl']:.3f} | ZS={metrics['zeroshot_avg_pct']:.2f}% | {dt:.1f}s",
                flush=True,
            )

        # 2. Hadamard-INT4-g64 (PPL + C4 + KL/Top-1 + ZS)
        if "Hadamard-INT4-g64" not in model_entry:
            _restore_target_weights(model, fp16_snap)
            t0 = time.perf_counter()
            stats = apply_baseline_quantization(
                model,
                {"type": "hadamard_rtn", "bits": 4, "group_size": 64, "target_modules": list(target_modules)},
            )
            dt = time.perf_counter() - t0
            bpw, snr = aggregate_stats(stats)
            metrics = _eval_model_metrics(
                model, tokenizer, test_ids, c4_ids, calib_batches, ref_logits, eval_cfg, device, zs_datasets
            )
            metrics.update({"bpw": float(bpw), "mean_snr_db": float(snr), "compress_time_s": round(dt, 2)})
            model_entry["Hadamard-INT4-g64"] = metrics
            _save_json(out_path, results)
            print(
                f"  Hadamard-INT4-g64 | SNR={snr:.2f} dB | Wiki2={metrics['wiki2_ppl']:.3f} | "
                f"C4={metrics['c4_ppl']:.3f} | ZS={metrics['zeroshot_avg_pct']:.2f}% | {dt:.1f}s",
                flush=True,
            )

        # 3. Zero-Shot Transfer 3D-AE-INT4-g64 (from Qwen2.5-0.5B, 0 epochs training!)
        if "Transfer-3D-AE-INT4-g64" not in model_entry:
            _restore_target_weights(model, fp16_snap)
            t0 = time.perf_counter()
            ae_xfer = _build_transfer_ae(SRC_3DAE_CKPT, model, target_modules, device)
            stats = compress_and_dequant_inplace(model, ae_xfer, verbose=False)
            dt = time.perf_counter() - t0
            bpw, snr = aggregate_stats(stats)
            metrics = _eval_model_metrics(
                model, tokenizer, test_ids, c4_ids, calib_batches, ref_logits, eval_cfg, device, zs_datasets=None
            )
            metrics.update({"bpw": float(bpw), "mean_snr_db": float(snr), "compress_time_s": round(dt, 2)})
            model_entry["Transfer-3D-AE-INT4-g64"] = metrics
            _save_json(out_path, results)
            print(
                f"  Transfer-3D-AE    | SNR={snr:.2f} dB | Wiki2={metrics['wiki2_ppl']:.3f} | "
                f"C4={metrics['c4_ppl']:.3f} | KL={metrics['mean_kl']:.4f} | Top1={metrics['top1_pct']:.2f}% | {dt:.1f}s",
                flush=True,
            )
            del ae_xfer

        # 4. Zero-Shot Transfer 3D-Fold-d4-INT4-g64 (from Qwen2.5-0.5B, 0 epochs training!)
        if "Transfer-3D-Fold-d4-INT4-g64" not in model_entry:
            _restore_target_weights(model, fp16_snap)
            t0 = time.perf_counter()
            ae_xfer = _build_transfer_ae(SRC_FOLD4_CKPT, model, target_modules, device)
            r_cnt, c_cnt = ae_xfer.fold_direction_counts()
            stats = compress_and_dequant_inplace(model, ae_xfer, verbose=False)
            dt = time.perf_counter() - t0
            bpw, snr = aggregate_stats(stats)
            metrics = _eval_model_metrics(
                model, tokenizer, test_ids, c4_ids, calib_batches, ref_logits, eval_cfg, device, zs_datasets=None
            )
            metrics.update({
                "bpw": float(bpw),
                "mean_snr_db": float(snr),
                "compress_time_s": round(dt, 2),
                "row_count": int(r_cnt),
                "col_count": int(c_cnt),
            })
            model_entry["Transfer-3D-Fold-d4-INT4-g64"] = metrics
            _save_json(out_path, results)
            print(
                f"  Transfer-3D-Fold4 | SNR={snr:.2f} dB | Wiki2={metrics['wiki2_ppl']:.3f} | "
                f"C4={metrics['c4_ppl']:.3f} | KL={metrics['mean_kl']:.4f} | Top1={metrics['top1_pct']:.2f}% | "
                f"row/col={r_cnt}/{c_cnt} | {dt:.1f}s",
                flush=True,
            )
            del ae_xfer

        del model, fp16_snap, ref_logits, calib_batches, test_ids, c4_ids
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()


def run_multiseed_qwen05b(device: torch.device, seeds: list[int], zs_limit: int = 300) -> None:
    out_path = OUT_DIR / "multiseed_qwen05b.json"
    results = _load_json(out_path)

    cfg = json.loads((ROOT / "configs" / "arxiv_qwen0.5b.json").read_text())
    target_modules = tuple(cfg["methods"][0]["target_modules"])
    eval_cfg = cfg["eval"]

    print(f"\n==================== Multi-Seed Stability on Qwen2.5-0.5B (seeds={seeds}) ====================", flush=True)
    c4_docs = _load_c4_docs_cached(32)
    model, tokenizer, calib_batches, test_ids, c4_ids = _load_model_and_data_fast(cfg, device, c4_docs)
    zs_datasets = {t: _prepare_task_records(t, tokenizer, limit=zs_limit) for t in TASKS}
    ref_logits = cache_reference_logits(model, calib_batches, device=device)
    fp16_snap = _snapshot_target_weights(model, target_modules)

    variants = [
        (
            "3D-AE-INT4-g64",
            AE3DConfig(
                depth=2,
                tile_h=8,
                tile_w=8,
                latent_dim=128,
                latent_bits=4,
                scale_group_size=64,
                self_fold=False,
                use_compander=True,
                epochs=20,
                batch_size=512,
                lr=2e-3,
                max_batches_per_layer=32,
                target_modules=target_modules,
            ),
        ),
        (
            "3D-Fold-d4-auto-INT4-g64",
            AE3DConfig(
                depth=4,
                tile_h=8,
                tile_w=8,
                latent_dim=256,
                latent_bits=4,
                scale_group_size=64,
                self_fold=True,
                fold_axis="auto",
                use_compander=True,
                epochs=20,
                batch_size=512,
                lr=2e-3,
                max_batches_per_layer=32,
                target_modules=target_modules,
            ),
        ),
    ]

    for vname, base_cfg in variants:
        v_dict = results.setdefault(vname, {})
        for seed in seeds:
            skey = f"seed_{seed}"
            if skey in v_dict:
                print(f"[Skip] {vname} {skey} already done.", flush=True)
                continue
            _restore_target_weights(model, fp16_snap)
            _seed_everything(seed)
            t0 = time.perf_counter()
            ae = train_autoencoder(model, replace(base_cfg), device=device, verbose=False)
            train_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            stats = compress_and_dequant_inplace(model, ae, verbose=False)
            comp_s = time.perf_counter() - t1
            bpw, snr = aggregate_stats(stats)
            metrics = _eval_model_metrics(
                model, tokenizer, test_ids, c4_ids, calib_batches, ref_logits, eval_cfg, device, zs_datasets
            )
            metrics.update({
                "seed": seed,
                "bpw": float(bpw),
                "mean_snr_db": float(snr),
                "train_time_s": round(train_s, 1),
                "compress_time_s": round(comp_s, 2),
                "diagnostics": _codec_diagnostics(ae),
            })
            if isinstance(ae, PairedFoldAutoencoder3D):
                r_cnt, c_cnt = ae.fold_direction_counts()
                metrics["row_count"] = int(r_cnt)
                metrics["col_count"] = int(c_cnt)
            v_dict[skey] = metrics
            _save_json(out_path, results)
            print(
                f"  {vname} seed={seed} | SNR={snr:.2f} dB | Wiki2={metrics['wiki2_ppl']:.3f} | "
                f"C4={metrics['c4_ppl']:.3f} | ZS={metrics['zeroshot_avg_pct']:.2f}% | "
                f"train={train_s:.1f}s",
                flush=True,
            )
            del ae
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

    # Summarize mean +/- std
    summary: dict[str, Any] = {}
    for vname, _ in variants:
        runs = [results[vname][f"seed_{s}"] for s in seeds if f"seed_{s}" in results[vname]]
        if not runs:
            continue
        summary[vname] = {}
        for k in ("mean_snr_db", "wiki2_ppl", "c4_ppl", "mean_kl", "top1_pct", "zeroshot_avg_pct", "gold_ppl"):
            vals = [float(r[k]) for r in runs if r.get(k) is not None]
            summary[vname][k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "values": vals,
            }
    results["_summary"] = summary
    _save_json(out_path, results)
    print("\n=== Multi-Seed Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "baselines_transfer", "multiseed"], default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", default="42,123,777")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"[Upgrade Study] Using device={device}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.part in ("all", "baselines_transfer"):
        run_baselines_and_transfer(device=device, zs_limit=200)
    if args.part in ("all", "multiseed"):
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        run_multiseed_qwen05b(device=device, seeds=seeds, zs_limit=300)


if __name__ == "__main__":
    main()
