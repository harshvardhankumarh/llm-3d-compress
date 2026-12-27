#!/usr/bin/env python3
"""Plot Pipelined SIMD+AMX (Direct2D / Pipe4c / Lookahead) strictly vs FP32-Dense."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "experiments" / "systems_study" / "pipelined_results.json").read_text())
    layer_rows = data["layer_rows"]
    e2e_rows = data["e2e_rows"]

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.65))

    # Panel A: Intra-layer Pipe4c vs Direct2D vs FP32-AMX across batch sizes on 2048x2048
    ax = axes[0]
    sub = [r for r in layer_rows if r["shape"] == "2048x2048"]
    styles = [
        ("FP32-AMX", "FP32-Dense (AMX)", "#222222", "-", "o"),
        ("Direct2D-Serial", "3D-Fold Direct2D (Serial)", "#c44e52", "--", "x"),
        ("Pipe-2c-4w", "3D-Fold Pipelined (2-chunk)", "#ff7f0e", "-.", "^"),
        ("Pipe-4c-4w", "3D-Fold Pipelined (4-chunk)", "#1f77b4", "-", "s"),
    ]
    for key, lbl, col, ls, mk in styles:
        pts = sorted([(r["batch"], r["latency_ms"]) for r in sub if r["method"] == key])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], label=lbl, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.7)
    ax.set_title("(a) Intra-Layer SIMD||AMX (2048×2048)")
    ax.set_xlabel("Batch Size B")
    ax.set_ylabel("Latency (ms) ↓")
    ax.set_xticks([1, 8, 32, 128])
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 8, 32, 128])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(fontsize=6.8, loc="upper left", frameon=True)

    # Panel B: Prefill-128 Latency vs FP32-Dense on Qwen2.5-0.5B & 1.5B
    ax = axes[1]
    models = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"]
    m_labels = ["Qwen2.5-0.5B\n(Prefill L=128)", "Qwen2.5-1.5B\n(Prefill L=128)"]
    modes_b = [
        ("FP32-Dense", "FP32-Dense", "#222222"),
        ("Direct2D-Serial", "3D-Fold Serial", "#c44e52"),
        ("Lookahead-6w-FP32", "Lookahead (6w)", "#4c72b0"),
        ("Lookahead-8w-FP32", "Lookahead (8w)", "#1f77b4"),
    ]
    x_pos = np.arange(len(models))
    width = 0.19
    for idx, (mkey, mlbl, col) in enumerate(modes_b):
        vals = []
        for mod in models:
            match = [r["prefill128_ms"] for r in e2e_rows if r["model"] == mod and r["mode"] == mkey]
            vals.append(match[0] if match else 0.0)
        bars = ax.bar(x_pos + (idx - 1.5) * width, vals, width, label=mlbl, color=col)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 12, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_title("(b) E2E Prefill-128 vs. FP32 (ms)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(m_labels, fontsize=8)
    ax.set_ylabel("Latency (ms) ↓")
    ax.set_ylim(0, max(r["prefill128_ms"] for r in e2e_rows if r["mode"] in [m[0] for m in modes_b]) * 1.18)
    ax.legend(fontsize=6.8, loc="upper left", frameon=True)

    # Panel C: E2E B=1 Decode Slowdown Ratio vs FP32-Dense (lower is closer to FP32)
    ax = axes[2]
    modes_c = [
        ("FP32-Dense", "FP32-Dense", "#222222"),
        ("Direct2D-Serial", "Direct2D Serial", "#c44e52"),
        ("Lookahead-6w-FP32", "Lookahead FP32", "#4c72b0"),
        ("Lookahead-6w-FP16Stg", "Lookahead FP16Stg", "#1f77b4"),
    ]
    for idx, (mkey, mlbl, col) in enumerate(modes_c):
        vals = []
        for mod in models:
            fp32_ts = [r["decode_tok_s"] for r in e2e_rows if r["model"] == mod and r["mode"] == "FP32-Dense"][0]
            cur_ts = [r["decode_tok_s"] for r in e2e_rows if r["model"] == mod and r["mode"] == mkey][0]
            vals.append(cur_ts)
        bars = ax.bar(x_pos + (idx - 1.5) * width, vals, width, label=mlbl, color=col)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_title("(c) E2E B=1 Decode Rate vs. FP32")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Qwen2.5-0.5B\n(181 vs 1365 MB)", "Qwen2.5-1.5B\n(0.75 vs 5.5 GB)"], fontsize=8)
    ax.set_ylabel("Tokens / Second (tok/s) ↑")
    ax.set_ylim(0, max(r["decode_tok_s"] for r in e2e_rows) * 1.2)
    ax.legend(fontsize=6.8, loc="upper right", frameon=True)

    fig.tight_layout()
    out_p = root / "paper" / "figures" / "systems_pipelined_neon_amx.png"
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
