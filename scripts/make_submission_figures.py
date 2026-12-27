#!/usr/bin/env python3
"""Generate publication-grade Architecture Overview (Fig 1) and Learned Codec Mechanism (Fig 2) figures."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIRS = [
    ROOT / "paper" / "tmlr" / "figures",
    ROOT / "paper" / "jmlr" / "figures",
    ROOT / "paper" / "arxiv_v3" / "figures",
]


def _save_all(fig: plt.Figure, stem: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", dpi=300)
        fig.savefig(d / f"{stem}.png", bbox_inches="tight", dpi=300)


def make_architecture_figure() -> None:
    """Clean, crisp 3-stage vector schematic of 3D-AE / 3D-Fold and 5.0-MAC decode."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
    })
    fig, ax = plt.subplots(figsize=(12.2, 4.2))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F4F6FA", ec="#2B4C7E", lw=1.2, fontsize=8.0, bold=False, tc="#111827"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal", color=tc, zorder=3, linespacing=1.28
        )
        return p

    def arrow(x1, y1, x2, y2, color="#374151", lw=1.3, rad=0.0):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=lw, zorder=4
        )
        ax.add_patch(a)

    # Outer Stage Containers
    stage1 = FancyBboxPatch((0.12, 0.16), 3.18, 3.82, boxstyle="round,pad=0.04,rounding_size=0.12",
                            facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0, ls="--", zorder=0)
    stage2 = FancyBboxPatch((3.58, 0.16), 3.55, 3.82, boxstyle="round,pad=0.04,rounding_size=0.12",
                            facecolor="#FFFBEB", edgecolor="#F59E0B", lw=1.0, ls="--", zorder=0)
    stage3 = FancyBboxPatch((7.85, 0.16), 4.22, 3.82, boxstyle="round,pad=0.04,rounding_size=0.12",
                            facecolor="#ECFDF5", edgecolor="#10B981", lw=1.0, ls="--", zorder=0)
    for s in (stage1, stage2, stage3):
        ax.add_patch(s)

    ax.text(1.71, 3.76, "1. 3D Weight Cube Packing", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1E3A5F")
    ax.text(5.35, 3.76, "2. Offline Asymmetric Encoder (Once)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#92400E")
    ax.text(9.96, 3.76, "3. Online SIMD/SIMT Decoder (5.0 MACs/w)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#065F46")

    # Stage 1 boxes
    box(0.28, 2.26, 2.86, 1.18,
        "3D-AE (Cross-Layer Pairing)\n"
        r"Stack pairs $(W_{2k}, W_{2k+1})$ of same" + "\n"
        r"family $\to (N, 2, 8, 8)$ cubes" + "\n"
        "Exploits inter-layer texture regularity",
        fc="#E0ECFF", ec="#2563EB", fontsize=7.6)
    box(0.28, 0.38, 2.86, 1.38,
        "3D-Fold (Intra-Layer Self-Folding)\n"
        r"Fold matrix $W$ along rows ($d{\times}1$)" + "\n"
        r"or cols ($1{\times}d$) $\to (N, d, 8, 8)$ cubes" + "\n"
        "1-bit/layer router (row vs. col MSE)\n"
        "Decouples fused / outlier layers",
        fc="#E0E7FF", ec="#4F46E5", fontsize=7.5)
    ax.text(1.71, 2.00, "OR", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#475569")

    # Stage 2 boxes
    box(3.76, 2.60, 3.19, 0.84,
        r"Local 4-Tuples $x_q \in \mathbb{R}^4$" + "\n"
        r"($2$ paired slices $\times$ $2$ adjacent cols)" + "\n"
        r"$\times$ learnable layer gain $s_{g,d}$",
        fc="#FEF3C7", ec="#D97706", fontsize=7.7)
    box(3.76, 1.48, 3.19, 0.86,
        "Bias-Free Shared MLP Encoder\n"
        r"$4 \to 32\ (\mathrm{SiLU}) \to 32\ (\mathrm{SiLU}) \to 4$" + "\n"
        "1,280 params (weight-only NMSE)",
        fc="#FDE68A", ec="#B45309", fontsize=7.7)
    box(3.76, 0.38, 3.19, 0.84,
        r"Per-Slice $g{=}64$ INT4 Quantizer" + "\n"
        r"FP16 scale $s_c$ + 3-pt clip $\{1.0, 0.92, 0.84\}$" + "\n"
        "Byte-aligned nibbles (4.25 BPW)",
        fc="#FED7AA", ec="#C2410C", fontsize=7.6)

    # Stage 3 boxes
    box(8.05, 2.72, 3.82, 0.72,
        "Byte-Aligned Nibble Unpack\n"
        r"Low/high 4-bit nibbles $\to \mathrm{int4} \times \mathrm{FP16}\ s_c$" + "\n"
        "(Zero cross-byte shifts, 0 LUTs)",
        fc="#D1FAE5", ec="#059669", fontsize=7.7)
    box(8.05, 1.70, 3.82, 0.78,
        "Odd Quadratic De-Compander (1.0 MAC/w)\n"
        r"$\tilde{z}_k = \mathrm{fma}(c_k,\ \hat{z}_k|\hat{z}_k|,\ \hat{z}_k)$" + "\n"
        r"Emergent NF4-like tail expansion ($c_k > 0$)",
        fc="#A7F3D0", ec="#047857", fontsize=7.7)
    box(8.05, 0.38, 3.82, 1.04,
        r"$4{\times}4$ SIMD Projection + Inv. Gain (4.0 MAC/w)" + "\n"
        r"$\hat{x}_q = (W_{\mathrm{dec}}\tilde{z}_q + b_{\mathrm{dec}}) / s_{g,d}$" + "\n"
        r"Emergent Hadamard micro-rotation ($\kappa \approx 1.05$)" + "\n"
        "Only 24 shared decoder params / branch",
        fc="#6EE7B7", ec="#065F46", fontsize=7.6)

    # Connecting arrows
    arrow(3.20, 2.86, 3.72, 3.00)
    arrow(3.20, 1.08, 3.72, 2.88, rad=-0.10)
    arrow(5.35, 2.56, 5.35, 2.38)
    arrow(5.35, 1.44, 5.35, 1.26)
    # Clean bitstream arrow between Stage 2 and Stage 3
    arrow(7.00, 0.80, 8.00, 3.08, color="#047857", lw=1.7, rad=-0.18)
    ax.text(
        7.49, 1.94, "4.25 BPW\nBitstream", ha="center", va="center", fontsize=7.4,
        fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#10B981", lw=0.9),
        zorder=5
    )
    arrow(9.96, 2.68, 9.96, 2.52)
    arrow(9.96, 1.66, 9.96, 1.46)

    _save_all(fig, "arch_overview")
    plt.close(fig)
    print("Saved arch_overview.{pdf,png}")


def make_mechanism_figure() -> None:
    """3-panel empirical mechanistic analysis across all 6 trained LLMs."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
    })

    ckpts = [
        ("Qwen2.5-0.5B", "experiments/arxiv_qwen0.5b/3D-AE-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
        ("TinyLlama-1.1B", "experiments/arxiv_tinyllama_1.1b/3D-AE-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
        ("Qwen2.5-1.5B", "experiments/arxiv_qwen1.5b/3D-AE-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
        ("SmolLM2-1.7B", "experiments/arxiv_smollm2_1.7b/3D-AE-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
        ("Qwen2.5-3B", "experiments/arxiv_qwen3b/3D-AE-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
        ("Phi-3.5-mini", "experiments/arxiv_phi3.5_mini/3D-AE-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
    ]
    fold_ckpts = [
        ("Qwen2.5-0.5B", "experiments/self_fold_qwen0.5b/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
        ("TinyLlama-1.1B", "experiments/self_fold_tinyllama_1.1b/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
        ("Qwen2.5-1.5B", "experiments/self_fold_qwen1.5b/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
        ("SmolLM2-1.7B", "experiments/self_fold_smollm2_1.7b/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
        ("Qwen2.5-3B", "experiments/self_fold_qwen3b/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
        ("Phi-3.5-mini", "experiments/self_fold_phi3.5_mini/3D-Fold-d4-auto-INT4-g64_artifacts/autoencoder_weights/autoencoder.pt"),
    ]

    ae_stats = []
    for name, relp in ckpts:
        sd = torch.load(ROOT / relp, map_location="cpu", weights_only=False)["state_dict"]
        c = sd["dec_c"].float().numpy()
        W = sd["dec_proj.weight"].float()
        sv = torch.linalg.svdvals(W).numpy()
        off = float((W - torch.diag(torch.diag(W))).norm().item() / W.norm().item())
        cond = float(sv[0] / sv[-1])
        ae_stats.append((name, c, W.numpy() / sv[0], off, cond))

    fold_stats = []
    for name, relp in fold_ckpts:
        sd = torch.load(ROOT / relp, map_location="cpu", weights_only=False)["state_dict"]
        c = 0.5 * (sd["row_ae.dec_c"].float().numpy() + sd["col_ae.dec_c"].float().numpy())
        offs, conds = [], []
        for pref in ("row_ae.", "col_ae."):
            W = sd[f"{pref}dec_proj.weight"].float()
            sv = torch.linalg.svdvals(W).numpy()
            offs.append(float((W - torch.diag(torch.diag(W))).norm().item() / W.norm().item()))
            conds.append(float(sv[0] / sv[-1]))
        fold_stats.append((name, c, np.mean(offs), np.mean(conds)))

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.45), gridspec_kw={"width_ratios": [1.15, 0.95, 1.15]})

    # Panel (a): Learned Odd Quadratic Companding Curve vs NF4 / Uniform INT4
    ax = axes[0]
    z = np.linspace(-1.0, 1.0, 200)
    ax.plot(z, z, ls="--", color="#64748B", lw=1.3, label="Uniform Linear INT4 (c=0)")
    # Standard QLoRA NF4 16 quantile levels mapped linearly from index [-1,1]
    nf4_vals = np.array([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                         0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])
    nf4_grid = np.linspace(-1.0, 1.0, 16)
    ax.plot(nf4_grid, nf4_vals, "o-", color="#111827", ms=3.0, lw=1.4, label="NF4 Gaussian LUT (QLoRA)")

    colors = plt.cm.tab10(np.linspace(0, 0.65, len(ae_stats)))
    for (name, c, _, _, _), col in zip(ae_stats, colors):
        cm = float(np.mean(c))
        y = (z + cm * z * np.abs(z)) / (1.0 + cm)
        ax.plot(z, y, lw=1.5, color=col, label=f"{name} (c={cm:.2f})")

    ax.set_title(r"(a) Emergent Super-Linear Companding (All $c_k > 0$)", fontsize=8.8, fontweight="bold")
    ax.set_xlabel(r"Normalized Quantized Latent $z$")
    ax.set_ylabel(r"Normalized De-Companded Output $\tilde{z}(z)$")
    ax.grid(True, alpha=0.25, ls=":")
    ax.legend(fontsize=6.5, loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Heatmap of Spontaneously Emerged 4x4 Hadamard-like Decoder Matrix (SmolLM2-1.7B)
    ax = axes[1]
    W_smol = ae_stats[3][2]  # SmolLM2-1.7B normalized W_dec / sigma_max
    im = ax.imshow(W_smol, cmap="RdBu_r", vmin=-0.65, vmax=0.65)
    for i in range(4):
        for j in range(4):
            val = W_smol[i, j]
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center",
                    fontsize=8.2, fontweight="bold",
                    color="white" if abs(val) > 0.38 else "#111827")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels([f"$z_{j}$" for j in range(4)])
    ax.set_yticklabels([f"$w_{i}$" for i in range(4)])
    ax.set_title(r"(b) Learned $W_{\mathrm{dec}} / \sigma_{\max}$ (SmolLM2-1.7B)" + "\n" + r"Emergent $\pm 0.5$ Hadamard Rotation ($\kappa=1.02$)", fontsize=8.4, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=7)

    # Panel (c): Off-Diagonal Mixing Ratio (vs sqrt(3/4)=0.866) & Condition Number across all 6 LLMs
    ax = axes[2]
    x = np.arange(len(ae_stats))
    w_bar = 0.34
    ae_off = [s[3] for s in ae_stats]
    f4_off = [s[2] for s in fold_stats]
    ae_cond = [s[4] for s in ae_stats]
    f4_cond = [s[3] for s in fold_stats]

    ax.bar(x - w_bar / 2, ae_off, width=w_bar, color="#2563EB", alpha=0.88, label="3D-AE Off-Diag")
    ax.bar(x + w_bar / 2, f4_off, width=w_bar, color="#10B981", alpha=0.88, label="3D-Fold-d4 Off-Diag")
    ax.axhline(math.sqrt(3.0 / 4.0), color="#DC2626", ls="--", lw=1.4, label=r"Exact $H_4$ ($\sqrt{3/4}{=}0.866$)")
    ax.set_ylim(0.70, 0.99)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0].replace("-mini", "\nmini").replace("TinyLlama-1.1B", "TinyL\n1.1B").replace("Qwen2.5-", "Qwen\n").replace("SmolLM2-", "Smol\n") for s in ae_stats], fontsize=7.2)
    ax.set_ylabel(r"$\|W_{\mathrm{dec}} - \mathrm{diag}(W_{\mathrm{dec}})\|_F / \|W_{\mathrm{dec}}\|_F$")
    ax.grid(True, axis="y", alpha=0.25, ls=":")

    # Secondary axis for condition number kappa
    ax2 = ax.twinx()
    ax2.plot(x - w_bar / 2, ae_cond, "D-", color="#1E3A8A", ms=4.2, lw=1.2, label=r"3D-AE $\kappa(W_{\mathrm{dec}})$")
    ax2.plot(x + w_bar / 2, f4_cond, "s--", color="#065F46", ms=4.2, lw=1.2, label=r"3D-Fold $\kappa(W_{\mathrm{dec}})$")
    ax2.set_ylabel(r"Condition Number $\kappa(W_{\mathrm{dec}})$", color="#1E3A8A")
    ax2.set_ylim(0.95, 1.80)
    ax2.tick_params(axis="y", colors="#1E3A8A", labelsize=7.5)
    ax.set_title("(c) Micro-Incoherence Across All 6 LLMs", fontsize=8.8, fontweight="bold")

    # Combined legend cleanly placed in open top region
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.1, loc="upper left", ncol=2, frameon=True, framealpha=0.94)

    fig.tight_layout()
    _save_all(fig, "codec_mechanism")
    plt.close(fig)
    print("Saved codec_mechanism.{pdf,png}")


if __name__ == "__main__":
    make_architecture_figure()
    make_mechanism_figure()
