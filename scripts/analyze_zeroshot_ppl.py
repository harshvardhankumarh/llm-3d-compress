#!/usr/bin/env python3
"""Analyze Zero-Shot benchmark results and Wiki2/Task-PPL correlation, generating tables & plots."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent


def _pearson(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return float("nan")
    ax, ay = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if ax.std() == 0 or ay.std() == 0:
        return float("nan")
    return float(np.corrcoef(ax, ay)[0, 1])


def _spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return float("nan")
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
    return _pearson(rx.tolist(), ry.tolist())


def main() -> None:
    res_p = ROOT / "experiments" / "zeroshot_ppl_study" / "results.json"
    six_p = ROOT / "experiments" / "zeroshot_ppl_study" / "six_models.json"
    sweep_rows = json.loads(res_p.read_text()) if res_p.exists() else []
    six_rows = json.loads(six_p.read_text()) if six_p.exists() else []

    out_dir = ROOT / "experiments" / "zeroshot_ppl_study"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# Zero-Shot & PPL Impact Study\n"]

    if sweep_rows:
        fp16_s = next((r for r in sweep_rows if r["method"] == "FP16-Reference"), None)
        fp16_acc = fp16_s["zs_avg"] if fp16_s else 100.0
        lines.append("## 1. Qwen2.5-0.5B PPL-vs-Accuracy Sweep (N=300/task, 1,800 queries/method)\n")
        lines.append("| Method | BPW | SNR (dB) | Wiki2 PPL | Gold PPL | ZS-Avg (%) | Retention (%) | ARC-E | ARC-C | PIQA | WG | BoolQ | HS |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        xs_lw2, xs_lgp, ys_acc = [], [], []
        for r in sorted(sweep_rows, key=lambda z: float(z.get("wiki2_ppl") or 1e9)):
            t = r["tasks"]
            ret = 100.0 * r["zs_avg"] / max(fp16_acc, 1e-6)
            snr_s = f"{r['snr_db']:.2f}" if r.get("snr_db") is not None else "inf"
            lines.append(
                f"| {r['method']} | {r['bpw']:.2f} | {snr_s} | {r['wiki2_ppl']:.3f} | "
                f"{r['zs_gold_ppl_geomean']:.2f} | {r['zs_avg']:.2f}% | {ret:.1f}% | "
                f"{t['arc_easy']['primary']:.1f} | {t['arc_challenge']['primary']:.1f} | "
                f"{t['piqa']['primary']:.1f} | {t['winogrande']['primary']:.1f} | "
                f"{t['boolq']['primary']:.1f} | {t['hellaswag']['primary']:.1f} |"
            )
            xs_lw2.append(math.log(max(float(r["wiki2_ppl"]), 1e-6)))
            xs_lgp.append(math.log(max(float(r["zs_gold_ppl_geomean"]), 1e-6)))
            ys_acc.append(float(r["zs_avg"]))

        # Correlations on both full sweep (including INT3) and 4-bit band only
        four_bit = [r for r in sweep_rows if 4.0 <= float(r["bpw"]) <= 4.5]
        lines.append("")
        lines.append(
            f"- **Full sweep correlations (N={len(sweep_rows)}, 3.12–16.00 BPW):** "
            f"`log(Wiki2 PPL)` vs `ZS-Avg`: Pearson `r = {_pearson(xs_lw2, ys_acc):.4f}`, Spearman `rho = {_spearman(xs_lw2, ys_acc):.4f}`; "
            f"`log(Gold PPL)` vs `ZS-Avg`: Pearson `r = {_pearson(xs_lgp, ys_acc):.4f}`, Spearman `rho = {_spearman(xs_lgp, ys_acc):.4f}`."
        )
        if len(four_bit) >= 3:
            f_w2 = [math.log(r["wiki2_ppl"]) for r in four_bit]
            f_gp = [math.log(r["zs_gold_ppl_geomean"]) for r in four_bit]
            f_ac = [r["zs_avg"] for r in four_bit]
            lines.append(
                f"- **4-bit regime correlations (N={len(four_bit)}, 4.12–4.25 BPW):** "
                f"`log(Wiki2 PPL)` vs `ZS-Avg`: Pearson `r = {_pearson(f_w2, f_ac):.4f}`, Spearman `rho = {_spearman(f_w2, f_ac):.4f}`; "
                f"`log(Gold PPL)` vs `ZS-Avg`: Pearson `r = {_pearson(f_gp, f_ac):.4f}`, Spearman `rho = {_spearman(f_gp, f_ac):.4f}`."
            )

    if six_rows:
        lines.append("\n## 2. Six-Model Zero-Shot & PPL Comparison (N=200/task, 1,200 queries/method)\n")
        lines.append("| Model | Method | BPW | SNR (dB) | Wiki2 PPL | dWiki2 | Gold PPL | ZS-Avg (%) | Ret (%) | ARC-E | ARC-C | PIQA | WG | BoolQ | HS |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        by_model: dict[str, dict[str, dict[str, Any]]] = {}
        for r in six_rows:
            by_model.setdefault(r["model_key"], {})[r["method"]] = r

        model_order = ["qwen0.5b", "tinyllama", "qwen1.5b", "smollm2", "qwen3b", "phi3.5"]
        method_order = [
            "FP16-Reference",
            "MXFP4-E2M1-g32",
            "3D-AE-INT4-g64",
            "3D-Fold-d2-auto-INT4-g64",
            "3D-Fold-d4-auto-INT4-g64",
        ]
        d_lppl, d_acc, d_ret = [], [], []
        for mk in model_order:
            md = by_model.get(mk, {})
            fp = md.get("FP16-Reference")
            for m in method_order:
                if m not in md:
                    continue
                r = md[m]
                t = r["tasks"]
                snr_s = f"{r['snr_db']:.2f}" if r.get("snr_db") is not None else "inf"
                ret = 100.0 * r["zs_avg"] / fp["zs_avg"] if fp else 100.0
                dw2 = (r["wiki2_ppl"] - fp["wiki2_ppl"]) if (fp and r.get("wiki2_ppl") and fp.get("wiki2_ppl")) else 0.0
                lines.append(
                    f"| {r['model']} | {m} | {r['bpw']:.2f} | {snr_s} | {r['wiki2_ppl']:.3f} | {dw2:+.3f} | "
                    f"{r['zs_gold_ppl_geomean']:.2f} | {r['zs_avg']:.2f}% | {ret:.1f}% | "
                    f"{t['arc_easy']['primary']:.1f} | {t['arc_challenge']['primary']:.1f} | "
                    f"{t['piqa']['primary']:.1f} | {t['winogrande']['primary']:.1f} | "
                    f"{t['boolq']['primary']:.1f} | {t['hellaswag']['primary']:.1f} |"
                )
                if m != "FP16-Reference" and fp and r.get("wiki2_ppl") and fp.get("wiki2_ppl"):
                    d_lppl.append(math.log(r["wiki2_ppl"] / fp["wiki2_ppl"]))
                    d_acc.append(r["zs_avg"] - fp["zs_avg"])
                    d_ret.append(ret)

        if len(d_lppl) >= 3:
            lines.append("")
            lines.append(
                f"- **Cross-model 4-bit PPL-shift correlations (N={len(d_lppl)} compressed evaluations across 6 LLMs):** "
                f"`log(Wiki2/FP16)` vs `Delta ZS-Avg`: Pearson `r = {_pearson(d_lppl, d_acc):.4f}`, Spearman `rho = {_spearman(d_lppl, d_acc):.4f}`; "
                f"`log(Wiki2/FP16)` vs `Retention (%)`: Pearson `r = {_pearson(d_lppl, d_ret):.4f}`, Spearman `rho = {_spearman(d_lppl, d_ret):.4f}`."
            )

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Plot 3-panel summary figure
    if sweep_rows and six_rows:
        plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.3})
        fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85))

        # Panel (a): Qwen2.5-0.5B Wiki2 PPL (log) vs ZS-Avg with clean non-overlapping offsets
        ax = axes[0]
        label_offsets = {
            "FP16-Reference": (-4, 8, "center"),
            "3D-AE-INT8-g64": (10, 5, "left"),
            "3D-AE-INT4-g64": (14, 0, "left"),
            "MXFP4-E2M1-g32": (14, -4, "left"),
            "Hadamard-INT4-g64": (14, -7, "left"),
            "3D-Fold-d4-auto-INT4-g64": (14, 1, "left"),
            "3D-Fold-d2-auto-INT4-g64": (14, -2, "left"),
            "3D-AE-INT3-g64": (-6, 8, "center"),
            "GroupRTN-INT3-g128": (-8, 8, "right"),
        }
        for r in sweep_rows:
            m = r["method"]
            col = (
                "#222222" if m == "FP16-Reference"
                else ("#2ca02c" if "3D-AE" in m else ("#1f77b4" if "3D-Fold" in m else ("#ff7f0e" if "MXFP4" in m else "#c44e52")))
            )
            mk_sym = "D" if "FP16" in m else ("o" if "3D-AE" in m else ("s" if "3D-Fold" in m else ("^" if "MXFP4" in m else "x")))
            ax.scatter(r["wiki2_ppl"], r["zs_avg"], color=col, marker=mk_sym, s=44, zorder=4)
            if m in label_offsets:
                short = (
                    m.replace("-auto-INT4-g64", "")
                     .replace("-g64", "")
                     .replace("-g128", "")
                     .replace("-E2M1-g32", "")
                     .replace("FP16-Reference", "FP16")
                     .replace("GroupRTN", "GRTN")
                     .replace("Hadamard", "Had")
                )
                ox, oy, ha = label_offsets[m]
                ax.annotate(
                    short,
                    xy=(r["wiki2_ppl"], r["zs_avg"]),
                    xytext=(ox, oy),
                    textcoords="offset points",
                    ha=ha,
                    fontsize=6.5,
                )
        ax.set_xscale("log")
        ax.set_xlim(9, 1000)
        ax.set_ylim(38.5, 57.5)
        ax.set_title("(a) WikiText-2 PPL vs. Zero-Shot (Qwen2.5-0.5B)")
        ax.set_xlabel("WikiText-2 PPL (log scale) ↓")
        ax.set_ylabel("Zero-Shot 6-Task Avg (%) ↑")

        # Panel (b): Cross-model log(Wiki2/FP16) vs Accuracy Retention (%)
        ax = axes[1]
        by_model = {}
        for r in six_rows:
            by_model.setdefault(r["model_key"], {})[r["method"]] = r
        m_specs = [
            ("MXFP4-E2M1-g32", "MXFP4", "#ff7f0e", "^"),
            ("3D-AE-INT4-g64", "3D-AE-INT4", "#2ca02c", "o"),
            ("3D-Fold-d2-auto-INT4-g64", "3D-Fold-d2", "#6baed6", "s"),
            ("3D-Fold-d4-auto-INT4-g64", "3D-Fold-d4", "#1f77b4", "D"),
        ]
        for mkey, lbl, col, mk_sym in m_specs:
            xs, ys = [], []
            for mk_id, md in by_model.items():
                if mkey in md and "FP16-Reference" in md:
                    fp = md["FP16-Reference"]
                    r = md[mkey]
                    xs.append(r["wiki2_ppl"] / fp["wiki2_ppl"])
                    ys.append(100.0 * r["zs_avg"] / fp["zs_avg"])
            if xs:
                ax.scatter(xs, ys, label=lbl, color=col, marker=mk_sym, s=44, alpha=0.9)
        ax.axhline(100.0, color="#222222", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_title("(b) PPL Ratio vs. Retention (6 LLMs, r=-0.80)")
        ax.set_xlabel("Compressed / FP16 Wiki2 PPL Ratio ↓")
        ax.set_ylabel("Zero-Shot Retention (% of FP16) ↑")
        ax.legend(fontsize=7, loc="upper right", frameon=True)

        # Panel (c): Six-model Zero-Shot Average grouped bars
        ax = axes[2]
        m_order = ["qwen0.5b", "tinyllama", "qwen1.5b", "smollm2", "qwen3b", "phi3.5"]
        m_lbls = ["Qwen\n0.5B", "TinyLlama\n1.1B", "Qwen\n1.5B", "SmolLM2\n1.7B", "Qwen\n3B", "Phi-3.5\nmini"]
        bar_specs = [
            ("FP16-Reference", "FP16", "#222222"),
            ("MXFP4-E2M1-g32", "MXFP4", "#ff7f0e"),
            ("3D-AE-INT4-g64", "3D-AE", "#2ca02c"),
            ("3D-Fold-d2-auto-INT4-g64", "3D-Fold-d2", "#6baed6"),
            ("3D-Fold-d4-auto-INT4-g64", "3D-Fold-d4", "#1f77b4"),
        ]
        xp = np.arange(len(m_order))
        w = 0.16
        for idx, (mkey, lbl, col) in enumerate(bar_specs):
            vals = [by_model.get(mk, {}).get(mkey, {}).get("zs_avg", 0.0) for mk in m_order]
            ax.bar(xp + (idx - 2.0) * w, vals, w, label=lbl, color=col)
        ax.set_title("(c) 6-Task Zero-Shot Avg Across 6 LLMs")
        ax.set_xticks(xp)
        ax.set_xticklabels(m_lbls, fontsize=7.5)
        ax.set_ylabel("Zero-Shot 6-Task Avg (%) ↑")
        ax.set_ylim(45, 82)
        ax.legend(fontsize=6.5, loc="upper left", ncol=2)

        fig.tight_layout()
        fig_p = ROOT / "paper" / "figures" / "zeroshot_and_ppl_impact.png"
        fig_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_p, dpi=200, bbox_inches="tight")
        sys_fig = ROOT / "paper" / "systems_ready" / "figures" / "zeroshot_and_ppl_impact.png"
        sys_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(sys_fig, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved figure to {fig_p} and {sys_fig}")


if __name__ == "__main__":
    main()
