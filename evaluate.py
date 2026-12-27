"""Evaluation suite: perplexity, logit KL, side-by-side outputs, latency/BPW, CSV/Markdown & plots."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from compress import LayerCompressionStats


@dataclass
class BenchmarkResult:
    """Aggregated quality and hardware metrics for one evaluated model variant."""

    name: str
    effective_bpw: float
    mean_snr_db: float
    ppl: float | None
    mean_kl: float | None
    top1_agreement: float | None
    prefill_ms: float
    decode_tok_s: float
    peak_mem_mb: float
    c4_ppl: float | None = None
    ptb_ppl: float | None = None
    zeroshot_scores: dict[str, float] | None = None
    fewshot_scores: dict[str, float] | None = None
    compress_time_s: float | None = None
    source: str = "replicated"  # "replicated" or "cited"


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    raise TypeError(f"Unsupported model output type: {type(output)}")


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_length: int = 1024,
    stride: int = 512,
    device: torch.device | str = "cpu",
    label: str | None = None,
) -> float:
    """Compute strided sliding-window perplexity."""
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    seq_len = input_ids.shape[1]
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    prev_end = 0
    est_windows = max(1, math.ceil(max(seq_len - max_length, 0) / stride) + 1)

    for win_idx, begin in enumerate(range(0, seq_len, stride), start=1):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        inp = input_ids[:, begin:end].to(device)
        logits = _extract_logits(model(inp)).float()
        shift_logits = logits[:, :-1, :]
        shift_labels = inp[:, 1:]
        num_scored = min(trg_len, shift_labels.shape[1])
        if num_scored <= 0:
            break
        nll = F.cross_entropy(
            shift_logits[:, -num_scored:, :].reshape(-1, shift_logits.shape[-1]),
            shift_labels[:, -num_scored:].reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_tokens += num_scored
        prev_end = end
        if label and (win_idx == 1 or win_idx % 25 == 0 or end == seq_len):
            print(f"[PPL {label}] window {win_idx}/{est_windows} ({end}/{seq_len} tokens)", flush=True)
        if end == seq_len:
            break

    return math.exp(min(total_nll / max(total_tokens, 1), 100.0))


@torch.no_grad()
def cache_reference_logits(
    ref_model: nn.Module,
    batches: Sequence[torch.Tensor],
    device: torch.device | str = "cpu",
) -> list[torch.Tensor]:
    """Run reference model once on calibration batches and cache FP16 logits on CPU."""
    ref_model.eval()
    cached: list[torch.Tensor] = []
    for batch in batches:
        logits = _extract_logits(ref_model(batch.to(device))).to(dtype=torch.float16).cpu()
        cached.append(logits)
    return cached


@torch.no_grad()
def evaluate_logit_fidelity(
    ref_model: nn.Module | None,
    comp_model: nn.Module,
    batches: Sequence[torch.Tensor],
    device: torch.device | str = "cpu",
    ref_logits_cache: Sequence[torch.Tensor] | None = None,
) -> tuple[float, float]:
    """Compute mean KL(P_ref || P_comp) and Top-1 token agreement."""
    if ref_model is not None:
        ref_model.eval()
    comp_model.eval()
    total_kl = 0.0
    total_top1 = 0
    total_pos = 0

    for idx, batch in enumerate(batches):
        inp = batch.to(device)
        if ref_logits_cache is not None:
            ref_logits = ref_logits_cache[idx].to(device).float()
        else:
            assert ref_model is not None
            ref_logits = _extract_logits(ref_model(inp)).float()
        comp_logits = _extract_logits(comp_model(inp)).float()

        p_ref = F.softmax(ref_logits, dim=-1)
        log_p_ref = F.log_softmax(ref_logits, dim=-1)
        log_p_comp = F.log_softmax(comp_logits, dim=-1)

        total_kl += float(((p_ref * (log_p_ref - log_p_comp)).sum(dim=-1)).sum().item())
        total_top1 += int((ref_logits.argmax(dim=-1) == comp_logits.argmax(dim=-1)).sum().item())
        total_pos += ref_logits.shape[0] * ref_logits.shape[1]

    denom = max(total_pos, 1)
    return total_kl / denom, total_top1 / denom


def repetition_ratio(text: str, ngram_size: int = 4) -> float:
    """Detect degenerate repetition loops in generated text."""
    tokens = text.split()
    if len(tokens) < ngram_size:
        return 0.0
    ngrams = [tuple(tokens[i : i + ngram_size]) for i in range(len(tokens) - ngram_size + 1)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


@torch.no_grad()
def cache_reference_generations(
    ref_model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[dict[str, str]],
    max_new_tokens: int = 96,
    device: torch.device | str = "cpu",
) -> list[str]:
    """Generate FP16 reference replies once so `ref_model` can be freed from memory."""
    ref_model.eval()
    texts: list[str] = []
    for item in prompts:
        enc = tokenizer(item["prompt"], return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
        if "attention_mask" in enc:
            gen_kwargs["attention_mask"] = enc["attention_mask"].to(device)
        if getattr(tokenizer, "pad_token_id", None) is not None:
            gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
        elif getattr(tokenizer, "eos_token_id", None) is not None:
            gen_kwargs["pad_token_id"] = tokenizer.eos_token_id
        p_len = input_ids.shape[1]
        ref_txt = tokenizer.decode(ref_model.generate(**gen_kwargs)[0][p_len:], skip_special_tokens=True).strip()
        texts.append(ref_txt)
    return texts


@torch.no_grad()
def compare_generations(
    ref_model: nn.Module | None,
    comp_model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[dict[str, str]],
    max_new_tokens: int = 96,
    device: torch.device | str = "cpu",
    ref_texts_cache: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Run greedy side-by-side generation comparisons on curated prompts."""
    if ref_model is not None:
        ref_model.eval()
    comp_model.eval()
    rows: list[dict[str, Any]] = []

    for idx, item in enumerate(prompts):
        enc = tokenizer(item["prompt"], return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
        if "attention_mask" in enc:
            gen_kwargs["attention_mask"] = enc["attention_mask"].to(device)
        if getattr(tokenizer, "pad_token_id", None) is not None:
            gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
        elif getattr(tokenizer, "eos_token_id", None) is not None:
            gen_kwargs["pad_token_id"] = tokenizer.eos_token_id

        p_len = input_ids.shape[1]
        if ref_texts_cache is not None:
            ref_txt = ref_texts_cache[idx]
        else:
            assert ref_model is not None
            ref_txt = tokenizer.decode(ref_model.generate(**gen_kwargs)[0][p_len:], skip_special_tokens=True).strip()
        comp_txt = tokenizer.decode(comp_model.generate(**gen_kwargs)[0][p_len:], skip_special_tokens=True).strip()
        rows.append(
            {
                "id": item.get("id", "prompt"),
                "category": item.get("category", "general"),
                "prompt": item["prompt"],
                "reference": ref_txt,
                "compressed": comp_txt,
                "exact_match": ref_txt == comp_txt,
                "ref_rep": repetition_ratio(ref_txt),
                "comp_rep": repetition_ratio(comp_txt),
            }
        )
    return rows


def _sync_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    decode_steps: int = 16,
    device: torch.device | str = "cpu",
    compressed_bytes_override: int | None = None,
) -> tuple[float, float, float]:
    """Measure prefill latency (ms), decode throughput (tok/s), and model/peak memory (MB)."""
    dev = torch.device(device)
    model.eval()
    inp = prompt_ids.to(dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync_device(dev)

    t0 = time.perf_counter()
    out = model(inp)
    _sync_device(dev)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    logits = _extract_logits(out)
    cur_ids = torch.cat([inp, logits[:, -1:, :].argmax(dim=-1)], dim=1)
    t1 = time.perf_counter()
    for _ in range(decode_steps):
        step_logits = _extract_logits(model(cur_ids))
        cur_ids = torch.cat([cur_ids, step_logits[:, -1:, :].argmax(dim=-1)], dim=1)
    _sync_device(dev)
    decode_tok_s = decode_steps / max(time.perf_counter() - t1, 1e-6)

    if compressed_bytes_override is not None:
        mem_mb = compressed_bytes_override / (1024 ** 2)
    elif dev.type == "cuda":
        mem_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
    else:
        total_bytes = sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
            b.numel() * b.element_size() for b in model.buffers()
        )
        mem_mb = total_bytes / (1024 ** 2)

    return prefill_ms, decode_tok_s, mem_mb


def aggregate_stats(
    stats_by_layer: dict[str, LayerCompressionStats] | None,
    extra_bits: int = 0,
) -> tuple[float, float]:
    if not stats_by_layer:
        return 16.0, float("inf")
    total_params = sum(s.num_params for s in stats_by_layer.values())
    total_bits = sum(s.compressed_bits for s in stats_by_layer.values()) + extra_bits
    mean_snr = sum(s.snr_db for s in stats_by_layer.values()) / len(stats_by_layer)
    return total_bits / max(total_params, 1), mean_snr


def evaluate_lm_eval(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[str],
    num_fewshot: int = 0,
    batch_size: int = 8,
    device: torch.device | str = "cpu",
    limit: int | None = None,
) -> dict[str, float]:
    """Run EleutherAI lm-evaluation-harness tasks (0-shot or few-shot) if `lm_eval` is installed."""
    if not tasks:
        return {}
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError:
        print("[Info] `lm-eval` not installed; skipping lm-eval tasks. Install with `pip install lm-eval`.")
        return {}

    lm_obj = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size, device=str(device))
    eval_out = lm_eval.simple_evaluate(
        model=lm_obj,
        tasks=list(tasks),
        num_fewshot=num_fewshot,
        limit=limit,
    )
    scores: dict[str, float] = {}
    for task_name, metrics in eval_out.get("results", {}).items():
        val = (
            metrics.get("exact_match,strict-match")
            or metrics.get("exact_match,flexible-extract")
            or metrics.get("acc_norm,none")
            or metrics.get("acc,none")
            or metrics.get("acc")
        )
        if val is not None:
            scores[task_name] = float(val) * 100.0
    if scores:
        scores["avg"] = sum(scores.values()) / len(scores)
    return scores


def evaluate_zeroshot_lm_eval(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[str],
    batch_size: int = 8,
    device: torch.device | str = "cpu",
    limit: int | None = None,
) -> dict[str, float]:
    """Backward-compatible wrapper for 0-shot lm-evaluation-harness benchmarks."""
    return evaluate_lm_eval(
        model=model,
        tokenizer=tokenizer,
        tasks=tasks,
        num_fewshot=0,
        batch_size=batch_size,
        device=device,
        limit=limit,
    )


def render_latex_table(
    results: list[BenchmarkResult],
    caption: str = "Comparison of Weight Compression Methods",
    label: str = "tab:quant_comparison",
) -> str:
    """Generate a publication-ready LaTeX table (booktabs) from BenchmarkResult entries."""
    zs_cols: list[str] = []
    fs_cols: list[str] = []
    for r in results:
        for k in (r.zeroshot_scores or {}):
            if k not in zs_cols and k != "avg":
                zs_cols.append(k)
        for k in (r.fewshot_scores or {}):
            if k not in fs_cols and k != "avg":
                fs_cols.append(k)
    has_c4 = any(r.c4_ppl is not None for r in results)
    has_ptb = any(r.ptb_ppl is not None for r in results)
    has_zs = len(zs_cols) > 0
    has_fs = len(fs_cols) > 0
    has_time = any(r.compress_time_s is not None for r in results)

    col_spec = "l l r r"
    if has_c4:
        col_spec += " r"
    if has_ptb:
        col_spec += " r"
    if has_zs:
        col_spec += " " + " ".join(["r"] * (len(zs_cols) + 1))
    if has_fs:
        col_spec += " " + " ".join(["r"] * len(fs_cols))
    if has_time:
        col_spec += " r"

    headers = ["Method", "Source", "BPW", "Wiki2$\\downarrow$"]
    if has_c4:
        headers.append("C4$\\downarrow$")
    if has_ptb:
        headers.append("PTB$\\downarrow$")
    if has_zs:
        headers.extend([t.replace("_", "\\_") for t in zs_cols] + ["ZS-Avg$\\uparrow$"])
    if has_fs:
        headers.extend([t.replace("_", "\\_") for t in fs_cols])
    if has_time:
        headers.append("Time(s)")

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for r in results:
        row = [
            r.name.replace("_", "\\_"),
            r.source,
            f"{r.effective_bpw:.2f}",
            f"{r.ppl:.2f}" if r.ppl is not None else "--",
        ]
        if has_c4:
            row.append(f"{r.c4_ppl:.2f}" if r.c4_ppl is not None else "--")
        if has_ptb:
            row.append(f"{r.ptb_ppl:.2f}" if r.ptb_ppl is not None else "--")
        if has_zs:
            zs = r.zeroshot_scores or {}
            for t in zs_cols:
                row.append(f"{zs[t]:.1f}" if t in zs else "--")
            row.append(f"{zs['avg']:.1f}" if "avg" in zs else "--")
        if has_fs:
            fs = r.fewshot_scores or {}
            for t in fs_cols:
                row.append(f"{fs[t]:.1f}" if t in fs else "--")
        if has_time:
            row.append(f"{r.compress_time_s:.1f}" if r.compress_time_s is not None else "--")
        lines.append(" & ".join(row) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def save_reports_and_plots(
    results: list[BenchmarkResult],
    layer_stats_by_method: dict[str, dict[str, LayerCompressionStats]],
    generations: dict[str, list[dict[str, Any]]],
    out_dir: Path,
) -> Path:
    """Write Markdown report, CSV, JSON, and 4 comparison PNG graphs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Markdown report
    has_c4 = any(r.c4_ppl is not None for r in results)
    has_ptb = any(r.ptb_ppl is not None for r in results)
    has_zs = any(r.zeroshot_scores for r in results)
    has_fs = any(r.fewshot_scores for r in results)
    has_time = any(r.compress_time_s is not None for r in results)

    header = "| Method | Source | Eff. BPW | Mean SNR (dB) | Wiki2 PPL | "
    sep = "|---|---|---:|---:|---:|"
    if has_c4:
        header += "C4 PPL | "
        sep += "---:|"
    if has_ptb:
        header += "PTB PPL | "
        sep += "---:|"
    if has_zs:
        header += "Zero-Shot Avg (%) | "
        sep += "---:|"
    if has_fs:
        header += "Few-Shot Avg (%) | "
        sep += "---:|"
    header += "Mean KL | Top-1 Agree | "
    sep += "---:|---:|"
    if has_time:
        header += "Train/Quant (s) | "
        sep += "---:|"
    header += "Prefill (ms) | Decode (tok/s) | Mem (MB) |"
    sep += "---:|---:|---:|"

    lines = ["# LLM Autoencoder Weight Compression Report", "", header, sep]
    for r in results:
        snr = f"{r.mean_snr_db:.2f}" if r.mean_snr_db != float("inf") else "inf"
        ppl = f"{r.ppl:.3f}" if r.ppl is not None else "-"
        kl = f"{r.mean_kl:.4f}" if r.mean_kl is not None else "-"
        top1 = f"{r.top1_agreement * 100:.1f}%" if r.top1_agreement is not None else "-"
        parts = [r.name, r.source, f"{r.effective_bpw:.2f}", snr, ppl]
        if has_c4:
            parts.append(f"{r.c4_ppl:.3f}" if r.c4_ppl is not None else "-")
        if has_ptb:
            parts.append(f"{r.ptb_ppl:.3f}" if r.ptb_ppl is not None else "-")
        if has_zs:
            avg_zs = (r.zeroshot_scores or {}).get("avg")
            parts.append(f"{avg_zs:.2f}" if avg_zs is not None else "-")
        if has_fs:
            avg_fs = (r.fewshot_scores or {}).get("avg")
            parts.append(f"{avg_fs:.2f}" if avg_fs is not None else "-")
        parts.extend([kl, top1])
        if has_time:
            parts.append(f"{r.compress_time_s:.2f}" if r.compress_time_s is not None else "-")
        parts.extend([f"{r.prefill_ms:.1f}", f"{r.decode_tok_s:.2f}", f"{r.peak_mem_mb:.1f}"])
        lines.append("| " + " | ".join(parts) + " |")

    if generations:
        lines.extend(["", "## Qualitative Output Comparisons", ""])
        for mname, items in generations.items():
            lines.append(f"### {mname}")
            for g in items:
                lines.extend([
                    f"- **[{g['id']} | {g['category']}]** `{g['prompt']}`",
                    f"  - Reference: {g['reference']}",
                    f"  - Compressed: {g['compressed']}",
                    f"  - Exact match: `{g['exact_match']}` | Rep (ref/comp): `{g['ref_rep']:.2f}` / `{g['comp_rep']:.2f}`",
                ])
            lines.append("")

    refs = [r for r in results if r.effective_bpw >= 15.9]
    if refs:
        ref = refs[0]
        lines.extend(["", "## Delta vs. FP16 Baseline", ""])
        for r in results:
            if r is ref:
                continue
            dppl = f"{r.ppl - ref.ppl:+.3f}" if (r.ppl is not None and ref.ppl is not None) else "-"
            dc4 = f"{r.c4_ppl - ref.c4_ppl:+.3f}" if (r.c4_ppl is not None and ref.c4_ppl is not None) else "-"
            comp_ratio = f"{ref.effective_bpw / max(r.effective_bpw, 1e-6):.2f}x"
            speedup = f"{r.decode_tok_s / max(ref.decode_tok_s, 1e-6):.2f}x" if ref.decode_tok_s > 0 else "-"
            lines.append(
                f"- **{r.name}**: Compression `{comp_ratio}` (`{r.effective_bpw:.2f}` BPW) | "
                f"ΔWiki2 PPL `{dppl}` | ΔC4 PPL `{dc4}` | Decode Speedup `{speedup}`"
            )
        lines.append("")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines))
    (out_dir / "table.tex").write_text(render_latex_table(results))

    # JSON + CSV
    import json

    (out_dir / "metrics.json").write_text(json.dumps([asdict(r) for r in results], indent=2))
    rows = [asdict(r) for r in results]
    with (out_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 1. Pareto: BPW vs Perplexity
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    refs = [r for r in results if r.effective_bpw >= 15.9 and r.ppl is not None]
    comps = [r for r in results if r.effective_bpw < 15.9 and r.ppl is not None]
    if refs:
        ax.axhline(refs[0].ppl, linestyle="--", color="#555555", label=f"{refs[0].name} ({refs[0].ppl:.2f})")
    for idx, r in enumerate(comps):
        is_ae = "autoencoder" in r.name.lower() or "ae" in r.name.lower()
        ax.scatter(r.effective_bpw, r.ppl, s=160 if is_ae else 90, marker="*" if is_ae else "o", label=r.name)
        dy = 6 if idx % 2 == 0 else -11
        ax.annotate(r.name, (r.effective_bpw, r.ppl), textcoords="offset points", xytext=(6, dy), fontsize=8)
    ppls = [r.ppl for r in results if r.ppl is not None and r.ppl > 0]
    use_log = len(ppls) >= 2 and (max(ppls) / min(ppls)) > 10.0
    if use_log:
        ax.set_yscale("log")
    ax.set_xlabel("Effective Bits Per Weight (BPW)")
    ax.set_ylabel("Perplexity (log scale, lower is better)" if use_log else "Perplexity (lower is better)")
    ax.set_title("Rate-Distortion Trade-Off: BPW vs. Perplexity")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(plots_dir / "pareto_ppl_vs_bpw.png")
    plt.close(fig)

    # 2. Fidelity: KL & Top-1
    comp_fid = [r for r in results if r.mean_kl is not None and r.top1_agreement is not None]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    axes[0].barh([r.name for r in comp_fid], [r.mean_kl for r in comp_fid], color="#4C72B0")
    axes[0].set_xlabel("Mean KL(P_FP16 || P_comp) (lower is better)")
    axes[0].set_title("Logit Distribution Shift vs. FP16")
    axes[0].grid(True, axis="x", linestyle=":", alpha=0.5)

    axes[1].barh([r.name for r in comp_fid], [r.top1_agreement * 100.0 for r in comp_fid], color="#55A868")  # type: ignore[operator]
    axes[1].set_xlabel("Top-1 Agreement (%) (higher is better)")
    axes[1].set_xlim(0, 105)
    axes[1].set_title("Greedy Token Agreement vs. FP16")
    axes[1].grid(True, axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "fidelity_kl_top1.png")
    plt.close(fig)

    # 3. SNR & Memory vs Throughput
    comp_snr = [r for r in results if r.mean_snr_db != float("inf")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    axes[0].barh([r.name for r in comp_snr], [r.mean_snr_db for r in comp_snr], color="#C44E52")
    axes[0].set_xlabel("Mean Weight SNR (dB)")
    axes[0].set_title("Weight Reconstruction Fidelity")
    axes[0].grid(True, axis="x", linestyle=":", alpha=0.5)

    for idx, r in enumerate(results):
        axes[1].scatter(r.peak_mem_mb, r.decode_tok_s, s=90, label=r.name)
        dy = 5 if idx % 2 == 0 else -10
        axes[1].annotate(r.name, (r.peak_mem_mb, r.decode_tok_s), textcoords="offset points", xytext=(5, dy), fontsize=8)
    axes[1].set_xlabel("Model Footprint / Peak Memory (MB)")
    axes[1].set_ylabel("Decode Throughput (tok/s)")
    axes[1].set_title("Memory Footprint vs. Decode Speed")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "snr_and_memory_vs_throughput.png")
    plt.close(fig)

    # 4. Layer-wise SNR profile
    if any(layer_stats_by_method.values()):
        fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
        for mname, stats_map in layer_stats_by_method.items():
            if not stats_map:
                continue
            snrs = [s.snr_db for s in stats_map.values()]
            ax.plot(range(len(snrs)), snrs, marker="o", linewidth=1.6, markersize=4, label=mname)
        ax.set_xlabel("Layer Index")
        ax.set_ylabel("Reconstruction SNR (dB)")
        ax.set_title("Layer-wise Weight Reconstruction Sensitivity")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(plots_dir / "layerwise_snr_profile.png")
        plt.close(fig)

    # 5. Zero-shot task accuracy (when lm-eval ran)
    zs_methods = [r for r in results if r.zeroshot_scores and "avg" in r.zeroshot_scores]
    if zs_methods:
        fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
        ax.barh([r.name for r in zs_methods], [r.zeroshot_scores["avg"] for r in zs_methods], color="#8172B3")  # type: ignore[index]
        ax.set_xlabel("Zero-Shot Mean Accuracy (%) (higher is better)")
        ax.set_xlim(0, 100)
        ax.set_title("Downstream Zero-Shot Benchmark Comparison")
        ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(plots_dir / "zeroshot_accuracy.png")
        plt.close(fig)

    return report_path
