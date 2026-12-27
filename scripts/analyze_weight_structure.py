#!/usr/bin/env python3
"""Deep weight-matrix structural & failure analysis across all 6 LLMs (+ Mistral-7B):
  - Cross-layer correlation rho(W_{2k}, W_{2k+1}) and inter-layer RMS ratio
  - Layer-wise excess kurtosis kappa_4 and outlier crest factor ||W||_inf / RMS(W)
  - Row vs. Column channel variance anisotropy (CV_row / CV_col)
  - Exact failure & routing-flip diagnosis for:
      (a) Phi-3.5-mini-instruct (3D-AE failure -> 3D-Fold-d4 recovery; 89/39 d=2 -> 67/61 d=4)
      (b) Qwen2.5-3B (dramatic routing flip 32/220 d=2 -> 218/34 d=4)
  Outputs JSON summary + publication-grade figure weight_structure_analysis.{pdf,png}.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoencoder_3d import find_projection_layer_groups, fold_weight_matrix_to_cubes
from train import AE3DConfig, find_target_linear_layers

OUT_DIR = ROOT / "experiments" / "tmlr_upgrade"
FIG_DIRS = [
    ROOT / "paper" / "tmlr" / "figures",
    ROOT / "paper" / "jmlr" / "figures",
    ROOT / "paper" / "ieee_tnnls" / "figures",
    ROOT / "paper" / "arxiv_v3" / "figures",
]

MODELS = [
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B", "configs/arxiv_qwen0.5b.json",
     "experiments/self_fold_qwen0.5b/3D-Fold-d2-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt",
     "experiments/self_fold_qwen0.5b/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
    ("TinyLlama-1.1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "configs/arxiv_tinyllama_1.1b.json",
     "experiments/self_fold_tinyllama_1.1b/3D-Fold-d2-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt",
     "experiments/self_fold_tinyllama_1.1b/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
    ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B", "configs/arxiv_qwen1.5b.json",
     "experiments/self_fold_qwen1.5b/3D-Fold-d2-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt",
     "experiments/self_fold_qwen1.5b/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B", "configs/arxiv_smollm2_1.7b.json",
     "experiments/self_fold_smollm2_1.7b/3D-Fold-d2-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt",
     "experiments/self_fold_smollm2_1.7b/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
    ("Qwen2.5-3B", "Qwen/Qwen2.5-3B", "configs/arxiv_qwen3b.json",
     "experiments/self_fold_qwen3b/3D-Fold-d2-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt",
     "experiments/self_fold_qwen3b/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
    ("Phi-3.5-mini", "microsoft/Phi-3.5-mini-instruct", "configs/arxiv_phi3.5_mini.json",
     "experiments/self_fold_phi3.5_mini/3D-Fold-d2-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt",
     "experiments/self_fold_phi3.5_mini/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
    ("Mistral-7B", "mistralai/Mistral-7B-v0.1", "configs/arxiv_mistral_7b.json", None, None),
]


def _layer_stats(w: torch.Tensor) -> dict[str, float]:
    wf = w.detach().float()
    h, in_f = wf.shape
    mean = wf.mean()
    centered = wf - mean
    var = (centered * centered).mean().clamp(min=1e-12)
    rms = wf.pow(2).mean().sqrt().clamp(min=1e-12)
    # Excess kurtosis
    kurt = float((centered.pow(4).mean() / (var * var)).item() - 3.0)
    crest = float((wf.abs().max() / rms).item())
    # Row & column channel RMS coefficient of variation (std / mean)
    row_rms = wf.pow(2).mean(dim=1).sqrt()
    col_rms = wf.pow(2).mean(dim=0).sqrt()
    cv_row = float((row_rms.std() / row_rms.mean().clamp(min=1e-12)).item())
    cv_col = float((col_rms.std() / col_rms.mean().clamp(min=1e-12)).item())

    # Inter-slice RMS heterogeneity & slice-level max/RMS under row-fold vs col-fold at d=2 and d=4
    slice_stats: dict[str, float] = {}
    for d in (2, 4):
        # Row-fold into d slices of height ceil(h/d)
        r_chunks = torch.tensor_split(wf, d, dim=0)
        r_rms = torch.tensor([c.pow(2).mean().sqrt().item() for c in r_chunks])
        r_ratio = float((r_rms.max() / r_rms.min().clamp(min=1e-12)).item())
        # Within-slice cross-slice correlation (mean abs cosine between paired folds (0,1) and (2,3))
        min_r = min(c.shape[0] for c in r_chunks)
        r_corrs = []
        for p in range(0, d, 2):
            a = r_chunks[p][:min_r].reshape(-1)
            b = r_chunks[p + 1][:min_r].reshape(-1)
            r_corrs.append(float((a.abs() @ b.abs()) / (a.norm() * b.norm() + 1e-12)))
        # Col-fold into d slices of width ceil(in_f/d)
        c_chunks = torch.tensor_split(wf, d, dim=1)
        c_rms = torch.tensor([c.pow(2).mean().sqrt().item() for c in c_chunks])
        c_ratio = float((c_rms.max() / c_rms.min().clamp(min=1e-12)).item())
        min_c = min(c.shape[1] for c in c_chunks)
        c_corrs = []
        for p in range(0, d, 2):
            a = c_chunks[p][:, :min_c].reshape(-1)
            b = c_chunks[p + 1][:, :min_c].reshape(-1)
            c_corrs.append(float((a.abs() @ b.abs()) / (a.norm() * b.norm() + 1e-12)))

        # Padding waste ratio for tile 8x8
        sh_r = math.ceil(h / d)
        pad_r = (math.ceil(sh_r / 8) * 8 * d * math.ceil(in_f / 8) * 8) / float(h * in_f) - 1.0
        sw_c = math.ceil(in_f / d)
        pad_c = (math.ceil(h / 8) * 8 * math.ceil(sw_c / 8) * 8 * d) / float(h * in_f) - 1.0

        # Blockwise 8x8 max-scale ratio between paired folds (measures intra-quad scale mismatch!)
        # Lower mismatch => smaller quantization dynamic-range waste inside the paired 4-tuple
        slice_stats[f"row_rms_ratio_d{d}"] = r_ratio
        slice_stats[f"col_rms_ratio_d{d}"] = c_ratio
        slice_stats[f"row_abscos_d{d}"] = float(np.mean(r_corrs))
        slice_stats[f"col_abscos_d{d}"] = float(np.mean(c_corrs))
        slice_stats[f"row_pad_d{d}"] = float(pad_r)
        slice_stats[f"col_pad_d{d}"] = float(pad_c)

    out = {
        "H": int(h),
        "W": int(in_f),
        "aspect_H_over_W": float(h / in_f),
        "rms": float(rms.item()),
        "kurtosis": kurt,
        "crest": crest,
        "cv_row": cv_row,
        "cv_col": cv_col,
        "aniso_row_over_col": float(cv_row / max(cv_col, 1e-8)),
    }
    out.update(slice_stats)
    return out


def _read_fold_bits(ckpt_rel: str | None) -> list[str] | None:
    if not ckpt_rel:
        return None
    p = ROOT / ckpt_rel
    if not p.exists():
        return None
    sd = torch.load(p, map_location="cpu", weights_only=False)["state_dict"]
    bits = sd["fold_dir_bits"].bool().tolist()
    return ["col" if b else "row" for b in bits]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_data: dict[str, Any] = {}

    for short_name, hf_id, cfg_rel, d2_ckpt, d4_ckpt in MODELS:
        print(f"[Analyze] Loading {short_name} ({hf_id}) on CPU...", flush=True)
        cfg_json = json.loads((ROOT / cfg_rel).read_text())
        target_mods = tuple(cfg_json["methods"][0]["target_modules"])
        model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.float16, low_cpu_mem_usage=True)
        model.eval()

        ae_cfg = AE3DConfig(target_modules=target_mods)
        layers = find_target_linear_layers(model, ae_cfg)
        groups = find_projection_layer_groups(model, group_size=2, target_modules=target_mods)

        d2_bits = _read_fold_bits(d2_ckpt)
        d4_bits = _read_fold_bits(d4_ckpt)

        per_layer: list[dict[str, Any]] = []
        for idx, (lname, mod) in enumerate(layers):
            leaf = lname.rsplit(".", 1)[-1]
            st = _layer_stats(mod.weight)
            st["name"] = lname
            st["proj"] = leaf
            if d2_bits and idx < len(d2_bits):
                st["fold_d2"] = d2_bits[idx]
            if d4_bits and idx < len(d4_bits):
                st["fold_d4"] = d4_bits[idx]
            per_layer.append(st)

        # Cross-layer pair statistics (3D-AE pairing: W_{2k} vs W_{2k+1})
        pair_stats: list[dict[str, Any]] = []
        for gid, glayers in groups:
            if len(glayers) < 2:
                continue
            w0 = glayers[0][1].weight.detach().float()
            w1 = glayers[1][1].weight.detach().float()
            rms0 = float(w0.pow(2).mean().sqrt().item())
            rms1 = float(w1.pow(2).mean().sqrt().item())
            rms_ratio = max(rms0, rms1) / max(min(rms0, rms1), 1e-12)
            # Signed Pearson & magnitude (|W0|, |W1|) spatial cosine similarity
            a, b = w0.reshape(-1), w1.reshape(-1)
            signed_cos = float((a @ b) / (a.norm() * b.norm() + 1e-12))
            abs_cos = float((a.abs() @ b.abs()) / (a.norm() * b.norm() + 1e-12))
            # Row-profile & col-profile similarity across consecutive layers
            r0, r1 = w0.pow(2).mean(dim=1).sqrt(), w1.pow(2).mean(dim=1).sqrt()
            c0, c1 = w0.pow(2).mean(dim=0).sqrt(), w1.pow(2).mean(dim=0).sqrt()
            row_prof_corr = float(torch.corrcoef(torch.stack([r0, r1]))[0, 1].item())
            col_prof_corr = float(torch.corrcoef(torch.stack([c0, c1]))[0, 1].item())
            # 8x8 tile local max mismatch between paired layers
            h, in_f = w0.shape
            h8, w8 = (h // 8) * 8, (in_f // 8) * 8
            t0 = w0[:h8, :w8].abs().reshape(h8 // 8, 8, w8 // 8, 8).amax(dim=(1, 3))
            t1 = w1[:h8, :w8].abs().reshape(h8 // 8, 8, w8 // 8, 8).amax(dim=(1, 3))
            tile_log_ratio_std = float((torch.log(t0.clamp(min=1e-6) / t1.clamp(min=1e-6))).std().item())
            pair_stats.append({
                "group": gid,
                "proj": gid.split(":")[0],
                "rms_ratio": rms_ratio,
                "signed_cos": signed_cos,
                "abs_cos": abs_cos,
                "row_prof_corr": row_prof_corr if not math.isnan(row_prof_corr) else 0.0,
                "col_prof_corr": col_prof_corr if not math.isnan(col_prof_corr) else 0.0,
                "tile_log_ratio_std": tile_log_ratio_std,
            })

        # Model-level aggregates
        kurts = [x["kurtosis"] for x in per_layer]
        crests = [x["crest"] for x in per_layer]
        cv_rows = [x["cv_row"] for x in per_layer]
        cv_cols = [x["cv_col"] for x in per_layer]
        by_proj: dict[str, Any] = {}
        for proj in sorted(set(x["proj"] for x in per_layer)):
            sub = [x for x in per_layer if x["proj"] == proj]
            d2_r = sum(1 for x in sub if x.get("fold_d2") == "row")
            d2_c = sum(1 for x in sub if x.get("fold_d2") == "col")
            d4_r = sum(1 for x in sub if x.get("fold_d4") == "row")
            d4_c = sum(1 for x in sub if x.get("fold_d4") == "col")
            by_proj[proj] = {
                "count": len(sub),
                "shape": f"{sub[0]['H']}x{sub[0]['W']}",
                "mean_kurt": round(float(np.mean([x["kurtosis"] for x in sub])), 2),
                "max_kurt": round(float(np.max([x["kurtosis"] for x in sub])), 2),
                "mean_crest": round(float(np.mean([x["crest"] for x in sub])), 2),
                "mean_cv_row": round(float(np.mean([x["cv_row"] for x in sub])), 3),
                "mean_cv_col": round(float(np.mean([x["cv_col"] for x in sub])), 3),
                "row_rms_ratio_d2": round(float(np.mean([x["row_rms_ratio_d2"] for x in sub])), 3),
                "col_rms_ratio_d2": round(float(np.mean([x["col_rms_ratio_d2"] for x in sub])), 3),
                "row_rms_ratio_d4": round(float(np.mean([x["row_rms_ratio_d4"] for x in sub])), 3),
                "col_rms_ratio_d4": round(float(np.mean([x["col_rms_ratio_d4"] for x in sub])), 3),
                "d2_row_col": f"{d2_r}/{d2_c}",
                "d4_row_col": f"{d4_r}/{d4_c}",
            }

        summary = {
            "num_layers": len(per_layer),
            "mean_kurtosis": round(float(np.mean(kurts)), 2),
            "median_kurtosis": round(float(np.median(kurts)), 2),
            "p95_kurtosis": round(float(np.percentile(kurts, 95)), 2),
            "max_kurtosis": round(float(np.max(kurts)), 2),
            "mean_crest": round(float(np.mean(crests)), 2),
            "max_crest": round(float(np.max(crests)), 2),
            "mean_cv_row": round(float(np.mean(cv_rows)), 3),
            "mean_cv_col": round(float(np.mean(cv_cols)), 3),
            "mean_pair_rms_ratio": round(float(np.mean([p["rms_ratio"] for p in pair_stats])), 3),
            "max_pair_rms_ratio": round(float(np.max([p["rms_ratio"] for p in pair_stats])), 3),
            "mean_pair_abs_cos": round(float(np.mean([p["abs_cos"] for p in pair_stats])), 4),
            "mean_pair_row_prof_corr": round(float(np.mean([p["row_prof_corr"] for p in pair_stats])), 4),
            "mean_pair_col_prof_corr": round(float(np.mean([p["col_prof_corr"] for p in pair_stats])), 4),
            "mean_tile_log_ratio_std": round(float(np.mean([p["tile_log_ratio_std"] for p in pair_stats])), 4),
            "by_proj": by_proj,
        }
        all_data[short_name] = {
            "summary": summary,
            "layers": per_layer,
            "pairs": pair_stats,
        }
        print(
            f"  {short_name:15s} | med_kurt={summary['median_kurtosis']:6.2f} p95_kurt={summary['p95_kurtosis']:7.1f} "
            f"max_kurt={summary['max_kurtosis']:8.1f} | cv_r={summary['mean_cv_row']:.3f} cv_c={summary['mean_cv_col']:.3f} | "
            f"pair_rms={summary['mean_pair_rms_ratio']:.3f} (max={summary['max_pair_rms_ratio']:.2f}) | "
            f"row_corr={summary['mean_pair_row_prof_corr']:.3f} col_corr={summary['mean_pair_col_prof_corr']:.3f} | "
            f"tile_std={summary['mean_tile_log_ratio_std']:.3f}",
            flush=True,
        )
        del model
        gc.collect()

    (OUT_DIR / "weight_structure_analysis.json").write_text(json.dumps(all_data, indent=2))

    # Print detailed projection breakdown for Qwen2.5-3B and Phi-3.5-mini
    for focus in ("Qwen2.5-3B", "Phi-3.5-mini", "SmolLM2-1.7B", "Mistral-7B"):
        print(f"\n=== Projection Breakdown: {focus} ===")
        for proj, info in all_data[focus]["summary"]["by_proj"].items():
            print(f"  {proj:14s} {info['shape']:11s} | kurt={info['mean_kurt']:6.1f} (max {info['max_kurt']:7.1f}) | "
                  f"cv_r={info['mean_cv_row']:.3f} cv_c={info['mean_cv_col']:.3f} | "
                  f"r/c_rms d2=({info['row_rms_ratio_d2']:.2f},{info['col_rms_ratio_d2']:.2f}) "
                  f"d4=({info['row_rms_ratio_d4']:.2f},{info['col_rms_ratio_d4']:.2f}) | "
                  f"d2={info['d2_row_col']:6s} d4={info['d4_row_col']:6s}")

    # Generate 3-panel Weight Structure & Failure Analysis Figure
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.4,
    })
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.65))

    # Panel (a): Cross-layer tile scale mismatch & max kurtosis across models vs 3D-Fold gain over 3D-AE
    ax = axes[0]
    mnames = ["Qwen2.5-0.5B", "TinyLlama-1.1B", "Qwen2.5-1.5B", "SmolLM2-1.7B", "Qwen2.5-3B", "Phi-3.5-mini", "Mistral-7B"]
    short_lbls = ["Qwen\n0.5B", "TinyL\n1.1B", "Qwen\n1.5B", "Smol\n1.7B", "Qwen\n3B", "Phi-3.5\nmini", "Mistral\n7B"]
    p95_k = [all_data[m]["summary"]["p95_kurtosis"] for m in mnames]
    max_r = [all_data[m]["summary"]["max_pair_rms_ratio"] for m in mnames]
    x = np.arange(len(mnames))
    bars = ax.bar(x, np.log10(np.maximum(p95_k, 1.0)), width=0.52, color=["#3B82F6", "#3B82F6", "#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"], alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, fontsize=7.2)
    ax.set_ylabel(r"$\log_{10}(\mathrm{P95\ Excess\ Kurtosis})$")
    ax.set_title("(a) Heavy-Tail Kurtosis & Pair RMS Jump", fontsize=8.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, ls=":")
    ax2 = ax.twinx()
    ax2.plot(x, max_r, "ko--", ms=4.5, lw=1.3, label="Max Pair RMS Ratio")
    ax2.set_ylabel(r"Max Pair $\sigma_{2k}/\sigma_{2k+1}$", color="#111827")
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True)

    # Panel (b): Phi-3.5-mini Layer-wise Excess Kurtosis & Row/Col Variance by Projection
    ax = axes[1]
    phi_layers = all_data["Phi-3.5-mini"]["layers"]
    projs = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
    pcols = {"qkv_proj": "#EF4444", "o_proj": "#F59E0B", "gate_up_proj": "#2563EB", "down_proj": "#10B981"}
    for p in projs:
        sub = [l for l in phi_layers if l["proj"] == p]
        ys = [l["cv_row"] / max(l["cv_col"], 1e-6) for l in sub]
        xs = np.arange(len(sub))
        ax.plot(xs, ys, lw=1.4, color=pcols[p], label=f"{p} (med κ₄={np.median([l['kurtosis'] for l in sub]):.1f})")
    ax.axhline(1.0, color="#64748B", ls="--", lw=1.0)
    ax.set_xlabel("Transformer Layer Index (Phi-3.5-mini, 32L)")
    ax.set_ylabel(r"Channel Variance Ratio $\mathrm{CV}_{\mathrm{row}} / \mathrm{CV}_{\mathrm{col}}$")
    ax.set_title("(b) Phi-3.5-mini Fused-Block Anisotropy", fontsize=8.8, fontweight="bold")
    ax.grid(True, alpha=0.25, ls=":")
    ax.legend(fontsize=6.6, loc="upper right", frameon=True)

    # Panel (c): Qwen2.5-3B vs Phi-3.5-mini Routing Flip Breakdown (d=2 vs d=4 row fraction by projection)
    ax = axes[2]
    q3_bp = all_data["Qwen2.5-3B"]["summary"]["by_proj"]
    q3_projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    d2_frac = []
    d4_frac = []
    for p in q3_projs:
        r2, c2 = map(int, q3_bp[p]["d2_row_col"].split("/"))
        r4, c4 = map(int, q3_bp[p]["d4_row_col"].split("/"))
        d2_frac.append(100.0 * r2 / max(r2 + c2, 1))
        d4_frac.append(100.0 * r4 / max(r4 + c4, 1))
    xp = np.arange(len(q3_projs))
    wb = 0.36
    ax.bar(xp - wb / 2, d2_frac, width=wb, color="#6366F1", alpha=0.88, label="Qwen2.5-3B d=2 (32/220)")
    ax.bar(xp + wb / 2, d4_frac, width=wb, color="#059669", alpha=0.88, label="Qwen2.5-3B d=4 (218/34)")
    ax.set_xticks(xp)
    ax.set_xticklabels([p.replace("_proj", "") for p in q3_projs], fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Row-Fold Selection Rate (%)")
    ax.set_title("(c) Qwen2.5-3B Routing Flip (d=2 → d=4)", fontsize=8.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, ls=":")
    ax.legend(fontsize=6.8, loc="upper right", frameon=True)

    fig.tight_layout()
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "weight_structure_analysis.pdf", bbox_inches="tight", dpi=300)
        fig.savefig(d / "weight_structure_analysis.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("\nSaved weight_structure_analysis.{pdf,png}")


if __name__ == "__main__":
    main()
