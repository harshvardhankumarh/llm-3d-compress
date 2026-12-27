"""Run the arXiv evaluation suite (INT4 & INT2 vs. FP16 across multiple LLMs) and populate LaTeX tables."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import run_eval


MAC_CONFIGS = [
    ROOT / "configs" / "arxiv_qwen0.5b.json",
    ROOT / "configs" / "arxiv_qwen1.5b.json",
    ROOT / "configs" / "arxiv_tinyllama_1.1b.json",
    ROOT / "configs" / "arxiv_smollm2_1.7b.json",
    ROOT / "configs" / "arxiv_qwen3b.json",
    ROOT / "configs" / "arxiv_phi3.5_mini.json",
]

PAPER_CONFIGS = [
    ROOT / "configs" / "arxiv_mistral_7b.json",
    ROOT / "configs" / "arxiv_llama2_7b.json",
    ROOT / "configs" / "arxiv_llama3_8b.json",
]

SELF_FOLD_CONFIGS = [
    ROOT / "configs" / "self_fold_qwen0.5b.json",
    ROOT / "configs" / "self_fold_qwen1.5b.json",
    ROOT / "configs" / "self_fold_tinyllama_1.1b.json",
    ROOT / "configs" / "self_fold_smollm2_1.7b.json",
    ROOT / "configs" / "self_fold_qwen3b.json",
    ROOT / "configs" / "self_fold_phi3.5_mini.json",
]

SUITE_MAP = {
    "mac24": MAC_CONFIGS,
    "mac": MAC_CONFIGS + [ROOT / "configs" / "arxiv_mistral_7b.json"],
    "papers": PAPER_CONFIGS,
    "self_fold": SELF_FOLD_CONFIGS,
    "all": MAC_CONFIGS + PAPER_CONFIGS,
}
ALL_TABLE_CONFIGS = [ROOT / "configs" / "reviewer_qwen0.5b.json"] + SUITE_MAP["all"]


def _fmt_num(val: float | None, decimals: int = 2) -> str:
    if val is None or math.isinf(val):
        return "--"
    return f"{val:.{decimals}f}"


def _fmt_ppl(val: float | None, latex: bool = False) -> str:
    if val is None or math.isinf(val):
        return "--"
    if val >= 1000.0:
        exp = math.floor(math.log10(val))
        mant = round(val / (10.0**exp), 2)
        if mant >= 10.0:
            mant /= 10.0
            exp += 1
        return rf"${mant:.2f}\times 10^{{{exp}}}$" if latex else f"{mant:.2f}x10^{exp}"
    return f"{val:.3f}"


def _fmt_kl(val: float | None) -> str:
    if val is None:
        return "--"
    if val < 1e-3:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _resolve_output_dir(cfg_path: Path, cfg_dict: dict, results_dir: Path | None = None) -> Path:
    if results_dir is not None:
        base = results_dir if results_dir.is_absolute() else (ROOT / results_dir)
        return base / cfg_path.stem
    return ROOT / cfg_dict["output_dir"]


def _filter_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if "2D-TCAE" not in str(r.get("name", ""))]


def _merged_rows_for_config(cfg_path: Path, metrics_path: Path, results_dir: Path | None = None) -> list[dict]:
    """Load `metrics.json` and append top-2 `3D-Fold` rows from companion `self_fold_*` if present."""
    rows = _filter_rows(json.loads(metrics_path.read_text()))
    seen_names = {str(r.get("name", "")) for r in rows}
    extra_metrics_path = _self_fold_companion_metrics(cfg_path, results_dir)
    if extra_metrics_path is not None and extra_metrics_path.exists():
        for r in _filter_rows(json.loads(extra_metrics_path.read_text())):
            rname = str(r.get("name", ""))
            # For Qwen-0.5B depth sweep, merge only the selected top-2 depths (d=2, d=4) into main model table.
            if rname.startswith("3D-Fold-") and rname != "3D-Fold-d6-auto-INT4-g64" and rname not in seen_names:
                rows.append(r)
                seen_names.add(rname)
    return rows


def collect_suite_results(config_paths: list[Path], results_dir: Path | None = None) -> list[dict]:
    """Load completed `metrics.json` entries (and track pending configs) for the suite."""
    entries: list[dict] = []
    for cfg_path in config_paths:
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        model_name = cfg["model"]["name_or_path"]
        out_dir = _resolve_output_dir(cfg_path, cfg, results_dir)
        metrics_path = out_dir / "metrics.json"
        if metrics_path.exists():
            rows = _merged_rows_for_config(cfg_path, metrics_path, results_dir)
            entries.append(
                {
                    "model": model_name,
                    "config": cfg_path.name,
                    "status": "done",
                    "metrics_path": str(metrics_path),
                    "rows": rows,
                }
            )
        else:
            entries.append(
                {
                    "model": model_name,
                    "config": cfg_path.name,
                    "status": "pending",
                    "metrics_path": str(metrics_path),
                    "rows": [],
                }
            )
    return entries


def format_results_summary(entries: list[dict]) -> str:
    """Format collected suite metrics into a readable Markdown summary table."""
    lines = [
        "# arXiv Suite Results",
        "",
        "| Model | Method | BPW | SNR (dB) | Wiki2 PPL | C4 PPL | Mean KL | Top-1 (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    completed = 0
    pending: list[str] = []
    for entry in entries:
        if entry["status"] != "done" or not entry["rows"]:
            pending.append(f"{entry['model']} ({entry['config']})")
            continue
        completed += 1
        for idx, r in enumerate(entry["rows"]):
            model_col = entry["model"] if idx == 0 else ""
            bpw = _fmt_num(r.get("effective_bpw"), 2)
            snr_val = r.get("mean_snr_db")
            snr = "inf" if (snr_val is None or math.isinf(snr_val)) else _fmt_num(snr_val, 2)
            ppl = _fmt_ppl(r.get("ppl"), latex=False)
            c4 = _fmt_ppl(r.get("c4_ppl"), latex=False)
            kl = _fmt_kl(r.get("mean_kl"))
            top1 = _fmt_num(r["top1_agreement"] * 100.0, 2) if r.get("top1_agreement") is not None else "--"
            lines.append(
                f"| {model_col} | {r['name']} | {bpw} | {snr} | {ppl} | {c4} | {kl} | {top1} |"
            )
    if completed == 0:
        lines.append("| (none) | No completed metrics.json found yet | -- | -- | -- | -- | -- | -- |")
    if pending:
        lines.extend(["", "Pending configs:", *[f"- {p}" for p in pending]])
    return "\n".join(lines)


def write_results_summary(entries: list[dict], summary_dir: Path) -> tuple[Path, Path]:
    """Write consolidated JSON and Markdown results summaries."""
    summary_dir.mkdir(parents=True, exist_ok=True)
    md_path = summary_dir / "arxiv_suite_results.md"
    json_path = summary_dir / "arxiv_suite_results.json"
    md_path.write_text(format_results_summary(entries) + "\n")
    json_path.write_text(json.dumps(entries, indent=2))
    return md_path, json_path


def _self_fold_companion_dir(cfg_path: Path, results_dir: Path | None = None) -> Path | None:
    """Return matching `experiments/self_fold_<model>` dir for an `arxiv_<model>.json` config."""
    if not cfg_path.name.startswith("arxiv_"):
        return None
    sf_cfg = cfg_path.with_name(cfg_path.name.replace("arxiv_", "self_fold_", 1))
    if not sf_cfg.exists():
        return None
    sf_dict = json.loads(sf_cfg.read_text())
    return _resolve_output_dir(sf_cfg, sf_dict, results_dir)


def _self_fold_companion_metrics(cfg_path: Path, results_dir: Path | None = None) -> Path | None:
    """Return matching `self_fold_<model>/metrics.json` for an `arxiv_<model>.json` config."""
    sf_dir = _self_fold_companion_dir(cfg_path, results_dir)
    if sf_dir is None:
        return None
    sf_metrics = sf_dir / "metrics.json"
    return sf_metrics if sf_metrics.exists() else None


def build_latex_table_for_model(
    model_label: str,
    metrics_path: Path,
    caption_tag: str,
    extra_metrics_path: Path | None = None,
) -> str:
    """Render one booktabs LaTeX table from an experiment `metrics.json` (plus optional top-2 3D-Fold rows)."""
    rows = _filter_rows(json.loads(metrics_path.read_text()))
    seen_names = {str(r.get("name", "")) for r in rows}
    if extra_metrics_path is not None and extra_metrics_path.exists():
        for r in _filter_rows(json.loads(extra_metrics_path.read_text())):
            rname = str(r.get("name", ""))
            # For Qwen-0.5B depth sweep, merge only the selected top-2 depths (d=2, d=4) into main model table.
            if rname.startswith("3D-Fold-") and rname != "3D-Fold-d6-auto-INT4-g64" and rname not in seen_names:
                rows.append(r)
                seen_names.add(rname)
    has_zs = any(r.get("zeroshot_scores") and "avg" in r["zeroshot_scores"] for r in rows)
    col_spec = "lccccccc" if has_zs else "lcccccc"
    header = (
        r"Method & BPW $\downarrow$ & SNR (dB) $\uparrow$ & Wiki2 PPL $\downarrow$ & "
        r"C4 PPL $\downarrow$ & Mean KL $\downarrow$ & Top-1 (\%) $\uparrow$"
        + (r" & ZS Avg (\%) $\uparrow$" if has_zs else "")
        + r" \\"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Full-model quantization comparison on \texttt{{{model_label}}} (all 7 attention/MLP linear modules).}}",
        rf"\label{{tab:{caption_tag}}}",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for r in rows:
        name = str(r["name"]).replace("_", r"\_")
        bpw = _fmt_num(r.get("effective_bpw"), 2)
        snr_val = r.get("mean_snr_db")
        snr = r"$\infty$" if (snr_val is None or math.isinf(snr_val)) else _fmt_num(snr_val, 2)
        ppl = _fmt_ppl(r.get("ppl"), latex=True)
        c4 = _fmt_ppl(r.get("c4_ppl"), latex=True)
        kl = _fmt_kl(r.get("mean_kl"))
        top1 = _fmt_num(r["top1_agreement"] * 100.0, 2) if r.get("top1_agreement") is not None else "--"
        zs_avg = (
            _fmt_num(r["zeroshot_scores"]["avg"], 2)
            if (r.get("zeroshot_scores") and "avg" in r["zeroshot_scores"])
            else "--"
        )
        if "3D-AE" in name or "3D-Fold" in name:
            name = rf"\textbf{{{name}}}"
        row_cells = [name, bpw, snr, ppl, c4, kl, top1]
        if has_zs:
            row_cells.append(zs_avg)
        lines.append(" & ".join(row_cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines)


def build_latex_layer_plot_for_model(model_label: str, tag: str) -> str:
    """Render LaTeX figure block for a model's layer-wise SNR sensitivity plot."""
    safe_model = model_label.replace("_", r"\_")
    fig_rel = f"figures/{tag}_layerwise_snr_profile.png"
    return "\n".join(
        [
            rf"\IfFileExists{{{fig_rel}}}{{%",
            r"\begin{figure}[htbp]",
            r"\centering",
            rf"\includegraphics[width=\linewidth]{{{fig_rel}}}",
            rf"\caption{{Layer-wise weight reconstruction SNR across all quantized linear layers of \texttt{{{safe_model}}}.}}",
            rf"\label{{fig:{tag}_layerwise_snr}}",
            r"\end{figure}",
            r"}{}",
        ]
    )


def build_latex_self_fold_depth_section(paper_dir: Path, figures_dir: Path) -> str:
    """Render LaTeX table and figure for the Qwen2.5-0.5B even-depth (d=2,4,6) self-fold sweep."""
    sf_dir = ROOT / "experiments" / "self_fold_qwen0.5b"
    sf_metrics = sf_dir / "metrics.json"
    if not sf_metrics.exists():
        return "% Pending results for Qwen/Qwen2.5-0.5B self-fold depth sweep."

    sf_rows = json.loads(sf_metrics.read_text())
    fold_counts: dict[str, str] = {}
    fd_path = sf_dir / "fold_directions.json"
    if fd_path.exists():
        fd_map = json.loads(fd_path.read_text())
        for mname, lmap in fd_map.items():
            rc = sum(1 for v in lmap.values() if v == "row")
            cc = sum(1 for v in lmap.values() if v == "col")
            fold_counts[mname] = f"{rc} / {cc}"

    # Include cross-layer 3D-AE-INT4-g64 baseline row from arxiv_qwen0.5b if available.
    cross_row = None
    ax_metrics = ROOT / "experiments" / "arxiv_qwen0.5b" / "metrics.json"
    if ax_metrics.exists():
        for r in json.loads(ax_metrics.read_text()):
            if r.get("name") == "3D-AE-INT4-g64":
                cross_row = r
                break

    display_rows = []
    for r in sf_rows:
        display_rows.append(r)
        if r.get("name") == "MXFP4-E2M1-g32" and cross_row is not None:
            display_rows.append(cross_row)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Intra-layer paired row/col self-folding even-depth sweep ($d \in \{2, 4, 6\}$, 1 bit/layer \texttt{fold\_dir\_bits} stored in checkpoint) on \texttt{Qwen/Qwen2.5-0.5B} ($168$ linear layers). Top-2 depths ($d{=}2, 4$) are selected for multi-model evaluation.}",
        r"\label{tab:self_fold_depth_qwen0_5b}",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & Row / Col & BPW $\downarrow$ & SNR (dB) $\uparrow$ & Wiki2 PPL $\downarrow$ & C4 PPL $\downarrow$ & Mean KL $\downarrow$ & Top-1 (\%) $\uparrow$ \\",
        r"\midrule",
    ]
    for r in display_rows:
        raw_name = str(r["name"])
        name = raw_name.replace("_", r"\_")
        rc_str = fold_counts.get(raw_name, "--")
        bpw = _fmt_num(r.get("effective_bpw"), 3 if raw_name.startswith("3D-Fold") else 2)
        snr_val = r.get("mean_snr_db")
        snr = r"$\infty$" if (snr_val is None or math.isinf(snr_val)) else _fmt_num(snr_val, 2)
        ppl = _fmt_ppl(r.get("ppl"), latex=True)
        c4 = _fmt_ppl(r.get("c4_ppl"), latex=True)
        kl = _fmt_kl(r.get("mean_kl"))
        top1 = _fmt_num(r["top1_agreement"] * 100.0, 2) if r.get("top1_agreement") is not None else "--"
        if "3D-Fold" in raw_name or "3D-AE" in raw_name:
            name = rf"\textbf{{{name}}}"
        lines.append(" & ".join([name, rc_str, bpw, snr, ppl, c4, kl, top1]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])

    # Cross-model summary table for selected top-2 self-fold depths (d=2, d=4) vs MXFP4 and 3D-AE.
    sf_configs = [
        ("Qwen2.5-0.5B", "arxiv_qwen0.5b", "self_fold_qwen0.5b"),
        ("Qwen2.5-1.5B", "arxiv_qwen1.5b", "self_fold_qwen1.5b"),
        ("TinyLlama-1.1B", "arxiv_tinyllama_1.1b", "self_fold_tinyllama_1.1b"),
        ("SmolLM2-1.7B", "arxiv_smollm2_1.7b", "self_fold_smollm2_1.7b"),
        ("Qwen2.5-3B", "arxiv_qwen3b", "self_fold_qwen3b"),
        ("Phi-3.5-mini", "arxiv_phi3.5_mini", "self_fold_phi3.5_mini"),
    ]
    cm_lines = [
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-model \texttt{4.25 BPW} evaluation using top-2 self-folding depths ($d \in \{2, 4\}$) compared to \texttt{MXFP4} and cross-layer \texttt{3D-AE}, with checkpointed per-layer \texttt{Row/Col} 1-bit routing counts.}",
        r"\label{tab:self_fold_cross_model}",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Model & Method & Row / Col & SNR (dB) $\uparrow$ & Wiki2 PPL $\downarrow$ & C4 PPL $\downarrow$ & Mean KL $\downarrow$ & Top-1 (\%) $\uparrow$ \\",
        r"\midrule",
    ]
    has_cm_rows = False
    for mlabel, ax_stem, sf_stem in sf_configs:
        sf_m = ROOT / "experiments" / sf_stem / "metrics.json"
        ax_m = ROOT / "experiments" / ax_stem / "metrics.json"
        if not (sf_m.exists() and ax_m.exists()):
            continue
        has_cm_rows = True
        ax_by_name = {r["name"]: r for r in json.loads(ax_m.read_text())}
        sf_by_name = {r["name"]: r for r in json.loads(sf_m.read_text())}
        fd_file = ROOT / "experiments" / sf_stem / "fold_directions.json"
        fd_data = json.loads(fd_file.read_text()) if fd_file.exists() else {}
        picked = [
            ("MXFP4-E2M1-g32", ax_by_name.get("MXFP4-E2M1-g32")),
            ("3D-AE-INT4-g64", ax_by_name.get("3D-AE-INT4-g64")),
            ("3D-Fold-d2-auto-INT4-g64", sf_by_name.get("3D-Fold-d2-auto-INT4-g64")),
            ("3D-Fold-d4-auto-INT4-g64", sf_by_name.get("3D-Fold-d4-auto-INT4-g64")),
        ]
        for idx, (mname, row) in enumerate(picked):
            if row is None:
                continue
            mcol = mlabel if idx == 0 else ""
            lmap = fd_data.get(mname, {})
            rc_str = (
                f"{sum(1 for v in lmap.values() if v == 'row')} / {sum(1 for v in lmap.values() if v == 'col')}"
                if lmap
                else "--"
            )
            snr = _fmt_num(row.get("mean_snr_db"), 2)
            ppl = _fmt_ppl(row.get("ppl"), latex=True)
            c4 = _fmt_ppl(row.get("c4_ppl"), latex=True)
            kl = _fmt_kl(row.get("mean_kl"))
            top1 = _fmt_num(row["top1_agreement"] * 100.0, 2) if row.get("top1_agreement") is not None else "--"
            disp_name = mname.replace("_", r"\_")
            if "3D-" in mname:
                disp_name = rf"\textbf{{{disp_name}}}"
            cm_lines.append(" & ".join([mcol, disp_name, rc_str, snr, ppl, c4, kl, top1]) + r" \\")
        cm_lines.append(r"\midrule")
    if has_cm_rows:
        if cm_lines[-1] == r"\midrule":
            cm_lines.pop()
        cm_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
        lines.extend(cm_lines)

    snr_plot = sf_dir / "plots" / "layerwise_snr_profile.png"
    if snr_plot.exists():
        shutil.copy2(snr_plot, figures_dir / "self_fold_qwen0_5b_layerwise_snr_profile.png")
        lines.extend(
            [
                "",
                r"\IfFileExists{figures/self_fold_qwen0_5b_layerwise_snr_profile.png}{%",
                r"\begin{figure}[htbp]",
                r"\centering",
                r"\includegraphics[width=\linewidth]{figures/self_fold_qwen0_5b_layerwise_snr_profile.png}",
                r"\caption{Layer-wise weight reconstruction SNR across all $168$ linear layers of \texttt{Qwen/Qwen2.5-0.5B} for intra-layer self-folding at even depths $d \in \{2, 4, 6\}$ compared to \texttt{MXFP4-E2M1-g32}.}",
                r"\label{fig:self_fold_depth_layerwise_snr}",
                r"\end{figure}",
                r"}{}",
            ]
        )

    for sf_stem in ("self_fold_qwen3b", "self_fold_phi3.5_mini"):
        p = ROOT / "experiments" / sf_stem / "plots" / "layerwise_snr_profile.png"
        if p.exists():
            shutil.copy2(p, figures_dir / f"{sf_stem.replace('.', '_')}_layerwise_snr_profile.png")
    if (figures_dir / "self_fold_qwen3b_layerwise_snr_profile.png").exists() and (
        figures_dir / "self_fold_phi3_5_mini_layerwise_snr_profile.png"
    ).exists():
        lines.extend(
            [
                "",
                r"\begin{figure}[htbp]",
                r"\centering",
                r"\begin{minipage}[t]{0.49\linewidth}",
                r"\centering",
                r"\includegraphics[width=\linewidth]{figures/self_fold_qwen3b_layerwise_snr_profile.png}",
                r"\par\smallskip\small\texttt{Qwen/Qwen2.5-3B} ($252$ layers)",
                r"\end{minipage}\hfill",
                r"\begin{minipage}[t]{0.49\linewidth}",
                r"\centering",
                r"\includegraphics[width=\linewidth]{figures/self_fold_phi3_5_mini_layerwise_snr_profile.png}",
                r"\par\smallskip\small\texttt{microsoft/Phi-3.5-mini-instruct} ($128$ layers)",
                r"\end{minipage}",
                r"\caption{Layer-wise SNR under top-2 intra-layer self-folding ($d \in \{2, 4\}$) compared to \texttt{MXFP4} on \texttt{Qwen2.5-3B} and fused-projection \texttt{Phi-3.5-mini-instruct}.}",
                r"\label{fig:self_fold_hard_models_snr}",
                r"\end{figure}",
            ]
        )
    return "\n".join(lines)


def _render_merged_layerwise_snr_plot(
    model_label: str,
    out_dir: Path,
    sf_dir: Path | None,
    dest_png: Path,
) -> bool:
    """Render per-layer SNR profile combining base methods and top-2 `3D-Fold` depths from checkpoints."""
    ckpt_path = out_dir / "eval_checkpoint.json"
    if not ckpt_path.exists():
        return False
    layer_snrs: dict[str, dict[str, float]] = dict(json.loads(ckpt_path.read_text()).get("layer_snrs", {}))
    layer_snrs = {k: v for k, v in layer_snrs.items() if "2D-TCAE" not in k and v}
    if not layer_snrs:
        return False

    base_order = list(next(iter(layer_snrs.values())).keys())
    if sf_dir is not None:
        sf_ckpt = sf_dir / "eval_checkpoint.json"
        if sf_ckpt.exists():
            sf_snrs = json.loads(sf_ckpt.read_text()).get("layer_snrs", {})
            for fold_name in ("3D-Fold-d2-auto-INT4-g64", "3D-Fold-d4-auto-INT4-g64"):
                if fold_name in sf_snrs and fold_name not in layer_snrs:
                    fmap = sf_snrs[fold_name]
                    if all(k in fmap for k in base_order):
                        layer_snrs[fold_name] = {k: fmap[k] for k in base_order}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = min(4, max(1, (len(layer_snrs) + 1) // 2))
    n_rows = math.ceil(len(layer_snrs) / n_cols)
    fig, ax = plt.subplots(figsize=(10, 4.3 + 0.25 * n_rows), dpi=150)
    for mname, snr_map in layer_snrs.items():
        ys = [snr_map[k] for k in base_order if k in snr_map]
        style = "--" if mname.startswith("3D-Fold-") else "-"
        marker = "^" if mname.startswith("3D-Fold-") else "o"
        ax.plot(range(len(ys)), ys, linestyle=style, marker=marker, linewidth=1.4, markersize=3.2, alpha=0.9, label=mname)
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Reconstruction SNR (dB)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=n_cols,
        frameon=True,
    )
    fig.suptitle(f"Layer-wise Weight Reconstruction Sensitivity ({model_label})", y=0.99, fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(dest_png)
    plt.close(fig)
    return True


def write_results_tables(
    config_paths: list[Path],
    paper_dir: Path,
    results_dir: Path | None = None,
) -> Path:
    """Generate `paper/results_tables.tex` (tables), `paper/results_figures.tex` (SNR plots), and copy assets."""
    figures_dir = paper_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    table_sections: list[str] = ["% Auto-generated by scripts/run_arxiv_suite.py\n"]
    figure_sections: list[str] = ["% Auto-generated by scripts/run_arxiv_suite.py\n"]

    for cfg_path in config_paths:
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        model_name = cfg["model"]["name_or_path"]
        out_dir = _resolve_output_dir(cfg_path, cfg, results_dir)
        metrics_path = out_dir / "metrics.json"
        sf_dir = _self_fold_companion_dir(cfg_path, results_dir)
        extra_sf_metrics = (sf_dir / "metrics.json") if (sf_dir is not None and (sf_dir / "metrics.json").exists()) else None
        tag = cfg_path.stem.replace(".", "_")
        if metrics_path.exists():
            table_sections.append(
                build_latex_table_for_model(model_name, metrics_path, tag, extra_metrics_path=extra_sf_metrics)
            )
            table_sections.append("")
            dest_png = figures_dir / f"{tag}_layerwise_snr_profile.png"
            snr_plot = out_dir / "plots" / "layerwise_snr_profile.png"
            if _render_merged_layerwise_snr_plot(model_name, out_dir, sf_dir, dest_png):
                figure_sections.append(build_latex_layer_plot_for_model(model_name, tag))
                figure_sections.append("")
            elif snr_plot.exists():
                shutil.copy2(snr_plot, dest_png)
                figure_sections.append(build_latex_layer_plot_for_model(model_name, tag))
                figure_sections.append("")
        else:
            table_sections.append(f"% Pending results for {model_name}: run {cfg_path.name} when ready.")

    out_tex = paper_dir / "results_tables.tex"
    out_tex.write_text("\n".join(table_sections))
    fig_tex = paper_dir / "results_figures.tex"
    fig_tex.write_text("\n".join(figure_sections))
    sf_tex = paper_dir / "self_fold_table.tex"
    sf_tex.write_text(build_latex_self_fold_depth_section(paper_dir, figures_dir) + "\n")

    fp16_snr_plot = ROOT / "experiments" / "fp16_compare_qwen0.5b" / "plots" / "layerwise_snr_profile.png"
    if fp16_snr_plot.exists():
        shutil.copy2(fp16_snr_plot, figures_dir / "fp16_compare_layerwise_snr_profile.png")

    heatmaps_root = ROOT / "experiments" / "heatmaps"
    if heatmaps_root.exists():
        from PIL import Image

        for grid_png in heatmaps_root.glob("*/all_layers_qkvo_grid.png"):
            slug = grid_png.parent.name
            dest_jpg = figures_dir / f"heatmap_{slug}.jpg"
            legacy_png = figures_dir / f"heatmap_{slug}.png"
            if legacy_png.exists():
                legacy_png.unlink()
            with Image.open(grid_png) as img:
                rgb = img.convert("RGB")
                rgb.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
                rgb.save(dest_jpg, format="JPEG", quality=85, optimize=True)

    return out_tex


def _is_config_complete(cfg_dict: dict, out_dir: Path) -> bool:
    """Return True only if FP16-Reference and all configured methods are already evaluated."""
    expected = {"FP16-Reference", *(m["name"] for m in cfg_dict.get("methods", []))}
    ckpt_path = out_dir / "eval_checkpoint.json"
    metrics_path = out_dir / "metrics.json"
    rows: list[dict] = []
    if metrics_path.exists():
        rows = json.loads(metrics_path.read_text())
    elif ckpt_path.exists():
        rows = json.loads(ckpt_path.read_text()).get("results", [])
    done_names = {str(r.get("name")) for r in rows if r.get("source", "replicated") == "replicated"}
    return expected.issubset(done_names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run arXiv multi-model eval suite & build LaTeX tables.")
    parser.add_argument("--suite", choices=["mac", "mac24", "papers", "self_fold", "all"], default=None)
    parser.add_argument("--configs", nargs="*", type=Path, default=None, help="Explicit list of config JSON files.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed models/methods and resume mid-model from eval_checkpoint.json.",
    )
    parser.add_argument("--skip-eval", action="store_true", help="Only regenerate LaTeX tables from existing metrics.json.")
    parser.add_argument(
        "--results",
        "--result",
        dest="results",
        action="store_true",
        help="Show consolidated suite results (Markdown table + JSON/MD summary + LaTeX tables) without running eval.",
    )
    parser.add_argument(
        "--results-dir",
        "--result-dir",
        dest="results_dir",
        type=Path,
        default=None,
        help="Directory for suite outputs and consolidated summary files (defaults to each config's output_dir).",
    )
    parser.add_argument(
        "--refresh-baselines",
        action="store_true",
        help="Recompute FP16-Reference and non-autoencoder baselines instead of reusing cached baseline results.",
    )
    parser.add_argument("--dummy", action="store_true", help="Run fast offline dummy smoke test.")
    args = parser.parse_args()

    results_only = args.results or args.skip_eval
    suite_name = args.suite if args.suite is not None else ("all" if results_only else "mac24")
    if args.configs is not None:
        selected = args.configs
        summary_configs = args.configs
    else:
        selected = SUITE_MAP[suite_name]
        summary_configs = ALL_TABLE_CONFIGS if (results_only and args.suite is None) else selected

    if not results_only:
        for cfg_path in selected:
            cfg_dict = json.loads(cfg_path.read_text())
            out_dir = _resolve_output_dir(cfg_path, cfg_dict, args.results_dir)
            cfg_dict["output_dir"] = str(out_dir)
            metrics_path = out_dir / "metrics.json"
            if args.resume and _is_config_complete(cfg_dict, out_dir):
                print(f"[Skip] Already completed: {cfg_path.name} -> {metrics_path}", flush=True)
                continue
            print(f"\n=== Running suite config: {cfg_path} ===", flush=True)
            try:
                run_eval(cfg_dict, dummy=args.dummy, resume=args.resume, refresh_baselines=args.refresh_baselines)
                write_results_tables(ALL_TABLE_CONFIGS, ROOT / "paper", results_dir=args.results_dir)
            except Exception as exc:
                print(f"[Warn] Skipping {cfg_path.name} after error: {exc}", flush=True)
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()

    table_configs = args.configs if args.configs is not None else ALL_TABLE_CONFIGS
    out_tex = write_results_tables(table_configs, ROOT / "paper", results_dir=args.results_dir)
    entries = collect_suite_results(summary_configs, results_dir=args.results_dir)
    summary_dir = (
        (args.results_dir if args.results_dir.is_absolute() else (ROOT / args.results_dir))
        if args.results_dir is not None
        else (ROOT / "experiments")
    )
    md_path, json_path = write_results_summary(entries, summary_dir)

    print(f"\n{format_results_summary(entries)}", flush=True)
    print(f"\nUpdated LaTeX tables -> {out_tex}", flush=True)
    print(f"Saved consolidated results -> {md_path} and {json_path}", flush=True)


if __name__ == "__main__":
    main()
