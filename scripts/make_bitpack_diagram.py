#!/usr/bin/env python3
"""Generate publication-grade Bit-Packing Memory Layout & SIMD SoA Lane Mapping diagram."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIRS = [
    ROOT / "paper" / "tmlr" / "figures",
    ROOT / "paper" / "jmlr" / "figures",
    ROOT / "paper" / "ieee_tnnls" / "figures",
    ROOT / "paper" / "arxiv_v3" / "figures",
]


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.2,
    })
    fig, ax = plt.subplots(figsize=(12.6, 4.0))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    def rbox(x, y, w, h, txt, fc, ec="#1E293B", lw=1.0, fs=7.4, bold=False, tc="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.06",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=tc, zorder=3, linespacing=1.24)

    # Panel A: Byte-Aligned INT4 Cube Memory Layout (4.25 BPW)
    ax.add_patch(FancyBboxPatch((0.10, 0.16), 5.95, 3.68, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.0, ls="--", zorder=0))
    ax.text(3.07, 3.64, "(a) Byte-Aligned INT4 Cube Storage Layout (g=64, 4.25 BPW)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0F172A")

    # Byte array header
    ax.text(0.28, 3.30, r"Packed Byte Stream $C[b, d, r, c_p]$ (uint8, 32 B per $8{\times}8$ slice):",
            ha="left", va="center", fontsize=7.5, fontweight="bold", color="#1E3A8A")
    # Draw 4 bytes = 8 weights across 1 row of slice d0
    bx0, by0, bw, bh = 0.28, 2.48, 1.34, 0.44
    for cp in range(4):
        x = bx0 + cp * (bw + 0.08)
        ax.add_patch(Rectangle((x, by0), bw / 2, bh, fc="#DBEAFE", ec="#2563EB", lw=0.9, zorder=2))
        ax.add_patch(Rectangle((x + bw / 2, by0), bw / 2, bh, fc="#BFDBFE", ec="#2563EB", lw=0.9, zorder=2))
        ax.text(x + bw / 4, by0 + bh / 2, f"lo\n$z_{{0,{2*cp}}}$", ha="center", va="center", fontsize=6.6, zorder=3)
        ax.text(x + 3 * bw / 4, by0 + bh / 2, f"hi\n$z_{{0,{2*cp+1}}}$", ha="center", va="center", fontsize=6.6, zorder=3)
        ax.text(x + bw / 2, by0 - 0.14, f"Byte $c_p={cp}$ ($d_0$)", ha="center", va="center", fontsize=6.4, color="#334155")

    # Paired slice d1 row directly below
    by1 = 1.66
    for cp in range(4):
        x = bx0 + cp * (bw + 0.08)
        ax.add_patch(Rectangle((x, by1), bw / 2, bh, fc="#DCFCE7", ec="#059669", lw=0.9, zorder=2))
        ax.add_patch(Rectangle((x + bw / 2, by1), bw / 2, bh, fc="#BBF7D0", ec="#059669", lw=0.9, zorder=2))
        ax.text(x + bw / 4, by1 + bh / 2, f"lo\n$z_{{1,{2*cp}}}$", ha="center", va="center", fontsize=6.6, zorder=3)
        ax.text(x + 3 * bw / 4, by1 + bh / 2, f"hi\n$z_{{1,{2*cp+1}}}$", ha="center", va="center", fontsize=6.6, zorder=3)
        ax.text(x + bw / 2, by1 - 0.14, f"Byte $c_p={cp}$ ($d_1$)", ha="center", va="center", fontsize=6.4, color="#334155")

    # Highlight quad 0 vertical coupling cleanly
    ax.add_patch(FancyBboxPatch((bx0 - 0.05, by1 - 0.04), bw + 0.10, (by0 + bh) - by1 + 0.08,
                                boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc="none", ec="#DC2626", lw=1.4, ls=":", zorder=4))
    ax.text(bx0 + bw / 2, by0 + bh + 0.14, "Quad $c_p{=}0$ (4-tuple)", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color="#DC2626")

    # Metadata strip at bottom of Panel A
    rbox(0.28, 0.34, 2.72, 0.96,
         "Per-Slice FP16 Scales $S[b, d]$\n"
         "1 FP16 (16 b) per 64 weights ($8{\\times}8$)\n"
         "Overhead: $16/64 = +0.25$ BPW",
         fc="#FEF3C7", ec="#D97706", fs=7.1)
    rbox(3.16, 0.34, 2.72, 0.96,
         "Shared Header + Routing Bits\n"
         "Decoder: $(c, W_{\\mathrm{dec}}, b_{\\mathrm{dec}}) = 24$ FP32\n"
         "3D-Fold router: 1 bit/layer ($<10^{-6}$ BPW)",
         fc="#EDE9FE", ec="#7C3AED", fs=7.0)

    # Panel B: Structure-of-Arrays (SoA) ARM NEON 128-bit Vectorization (4 Quads = 16 Weights / Iteration)
    ax.add_patch(FancyBboxPatch((6.30, 0.16), 6.20, 3.68, boxstyle="round,pad=0.04,rounding_size=0.10",
                                facecolor="#F0FDF4", edgecolor="#10B981", lw=1.0, ls="--", zorder=0))
    ax.text(9.40, 3.64, "(b) Branch-Free SoA ARM NEON Lane Mapping (4 Quads = 16 Weights)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#065F46")

    # 4 NEON float32x4_t registers
    reg_y = [2.86, 2.40, 1.94, 1.48]
    reg_lbls = [
        r"z0 ($d_0$, even cols): $[z_{0,0},\ z_{0,2},\ z_{0,4},\ z_{0,6}]$",
        r"z1 ($d_0$, odd cols):  $[z_{0,1},\ z_{0,3},\ z_{0,5},\ z_{0,7}]$",
        r"z2 ($d_1$, even cols): $[z_{1,0},\ z_{1,2},\ z_{1,4},\ z_{1,6}]$",
        r"z3 ($d_1$, odd cols):  $[z_{1,1},\ z_{1,3},\ z_{1,5},\ z_{1,7}]$",
    ]
    reg_fc = ["#DBEAFE", "#BFDBFE", "#DCFCE7", "#BBF7D0"]
    for y, lbl, fc in zip(reg_y, reg_lbls, reg_fc):
        rbox(6.50, y, 3.30, 0.36, lbl, fc=fc, ec="#047857", fs=7.0)

    # SIMD operations box on right
    rbox(10.06, 1.48, 2.26, 1.74,
         "In-Register FMA Pipeline\n"
         "1. vabsq_f32 + vfmaq_n_f32\n"
         "   (4 FMAs / 16 w = 1.0 MAC/w)\n"
         "2. Broadcast $W_{\\mathrm{dec}}[i,j]$\n"
         "   16 vfmaq_n_f32 (4.0 MAC/w)\n"
         "   Zero horizontal reductions!",
         fc="#A7F3D0", ec="#065F46", fs=6.9)

    for y in reg_y:
        ax.add_patch(FancyArrowPatch((9.83, y + 0.18), (10.03, y + 0.18),
                                     arrowstyle="-|>,head_length=4,head_width=2.5", color="#065F46", lw=1.0))

    # Coalesced vst2q_f32 store at bottom
    rbox(6.50, 0.34, 5.82, 0.88,
         "Coalesced Interleaved Stores (vst2q_f32):\n"
         r"Interleave (o0, o1) $\to$ 8 contiguous FP32 outputs for slice $d_0$, row $r$" + "\n"
         r"Interleave (o2, o3) $\to$ 8 contiguous FP32 outputs for slice $d_1$, row $r$" + "\n"
         "(Apple Metal GPU equivalent: 1 float4 thread per 4-element quad)",
         fc="#6EE7B7", ec="#065F46", fs=7.0)

    ax.add_patch(FancyArrowPatch((11.19, 1.44), (11.19, 1.25),
                                 arrowstyle="-|>,head_length=4.5,head_width=2.8", color="#065F46", lw=1.3))

    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "bitpack_layout.pdf", bbox_inches="tight", dpi=300)
        fig.savefig(d / "bitpack_layout.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved bitpack_layout.{pdf,png}")


if __name__ == "__main__":
    main()
