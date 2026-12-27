"""Dump heatmaps and summary statistics of attention q, k, v, and o projections."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train import model_slug


_LAYER_IDX_RE = re.compile(r"\.(\d+)\.")
_PROJ_KEYS = ("q_proj", "k_proj", "v_proj", "o_proj")

_SUITE_CONFIG_FILES: dict[str, list[str]] = {
    "mac24": [
        "arxiv_qwen0.5b.json",
        "arxiv_qwen1.5b.json",
        "arxiv_tinyllama_1.1b.json",
        "arxiv_smollm2_1.7b.json",
        "arxiv_qwen3b.json",
        "arxiv_phi3.5_mini.json",
        "arxiv_mistral_7b.json",
    ],
    "mac": [
        "arxiv_qwen0.5b.json",
        "arxiv_qwen1.5b.json",
        "arxiv_tinyllama_1.1b.json",
        "arxiv_smollm2_1.7b.json",
        "arxiv_qwen3b.json",
        "arxiv_phi3.5_mini.json",
        "arxiv_mistral_7b.json",
    ],
    "papers": [
        "arxiv_mistral_7b.json",
        "arxiv_llama2_7b.json",
        "arxiv_llama3_8b.json",
    ],
}
_SUITE_CONFIG_FILES["all"] = list(
    dict.fromkeys(_SUITE_CONFIG_FILES["mac24"] + _SUITE_CONFIG_FILES["papers"])
)


def resolve_suite_models(suite: str) -> list[str]:
    """Read HF model names from the arXiv suite config JSONs."""
    models: list[str] = []
    for fname in _SUITE_CONFIG_FILES[suite]:
        cfg_path = ROOT / "configs" / fname
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        name = cfg.get("model", {}).get("name_or_path")
        if name and name not in models:
            models.append(name)
    return models


def find_qkvo_groups(model: nn.Module) -> list[tuple[int, str, dict[str, nn.Linear]]]:
    """Discover per-layer separate (q_proj, k_proj, v_proj, o_proj) nn.Linear groups."""
    groups: dict[str, dict[str, nn.Linear]] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or "." not in name:
            continue
        prefix, leaf = name.rsplit(".", 1)
        if leaf in _PROJ_KEYS:
            groups.setdefault(prefix, {})[leaf] = mod

    complete: list[tuple[int, str, dict[str, nn.Linear]]] = []
    for idx_fallback, (prefix, proj_map) in enumerate(groups.items()):
        if set(proj_map.keys()) == set(_PROJ_KEYS):
            m = _LAYER_IDX_RE.search(prefix + ".")
            layer_idx = int(m.group(1)) if m else idx_fallback
            complete.append((layer_idx, prefix, proj_map))
    complete.sort(key=lambda item: item[0])
    return complete


def _split_fused_qkv(
    qkv_weight: torch.Tensor,
    model: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Split fused `qkv_proj` weight (e.g. Phi-3.5) into (q, k, v) weight matrices."""
    out_dim = qkv_weight.shape[0]
    cfg = getattr(model, "config", None)
    if cfg is not None:
        n_heads = getattr(cfg, "num_attention_heads", None)
        n_kv = getattr(cfg, "num_key_value_heads", None) or n_heads
        hidden = getattr(cfg, "hidden_size", qkv_weight.shape[1])
        head_dim = getattr(cfg, "head_dim", None) or ((hidden // n_heads) if (hidden and n_heads) else None)
        if n_heads and n_kv and head_dim:
            q_dim = int(n_heads) * int(head_dim)
            kv_dim = int(n_kv) * int(head_dim)
            if q_dim + 2 * kv_dim == out_dim:
                q_w, k_w, v_w = torch.split(qkv_weight, [q_dim, kv_dim, kv_dim], dim=0)
                return q_w, k_w, v_w
    if out_dim % 3 == 0:
        chunk = out_dim // 3
        q_w, k_w, v_w = torch.split(qkv_weight, [chunk, chunk, chunk], dim=0)
        return q_w, k_w, v_w
    return None


def extract_qkvo_weight_groups(
    model: nn.Module,
) -> list[tuple[int, str, dict[str, torch.Tensor]]]:
    """Extract per-layer (q_proj, k_proj, v_proj, o_proj) CPU float32 weights.

    Supports both standard separate projections (Qwen/Llama/Mistral/SmolLM) and
    fused `qkv_proj + o_proj` blocks (e.g., Phi-3.5).
    """
    separate = find_qkvo_groups(model)
    if separate:
        return [
            (
                layer_idx,
                prefix,
                {k: proj_map[k].weight.detach().float().cpu() for k in _PROJ_KEYS},
            )
            for layer_idx, prefix, proj_map in separate
        ]

    fused_groups: dict[str, dict[str, nn.Linear]] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or "." not in name:
            continue
        prefix, leaf = name.rsplit(".", 1)
        if leaf in ("qkv_proj", "o_proj"):
            fused_groups.setdefault(prefix, {})[leaf] = mod

    complete: list[tuple[int, str, dict[str, torch.Tensor]]] = []
    for idx_fallback, (prefix, proj_map) in enumerate(fused_groups.items()):
        if "qkv_proj" not in proj_map or "o_proj" not in proj_map:
            continue
        qkv_w = proj_map["qkv_proj"].weight.detach().float().cpu()
        split = _split_fused_qkv(qkv_w, model)
        if split is None:
            continue
        q_w, k_w, v_w = split
        o_w = proj_map["o_proj"].weight.detach().float().cpu()
        m = _LAYER_IDX_RE.search(prefix + ".")
        layer_idx = int(m.group(1)) if m else idx_fallback
        complete.append(
            (
                layer_idx,
                prefix,
                {"q_proj": q_w, "k_proj": k_w, "v_proj": v_w, "o_proj": o_w},
            )
        )
    complete.sort(key=lambda item: item[0])
    return complete


def _signed_max_pool_2d(w: torch.Tensor, max_side: int = 128) -> np.ndarray:
    """Downsample (H, W) preserving outlier signs/peaks so large weight matrices plot crisply."""
    h, w_dim = w.shape
    kh = max(1, (h + max_side - 1) // max_side)
    kw = max(1, (w_dim + max_side - 1) // max_side)
    if kh == 1 and kw == 1:
        return w.numpy()

    gh = h // kh
    gw = w_dim // kw
    cropped = w[: gh * kh, : gw * kw].reshape(gh, kh, gw, kw).permute(0, 2, 1, 3).reshape(gh, gw, kh * kw)
    idx = cropped.abs().argmax(dim=-1, keepdim=True)
    pooled = cropped.gather(-1, idx).squeeze(-1)
    return pooled.numpy()


def _save_four_panel_heatmap(
    mats: dict[str, np.ndarray],
    titles: dict[str, str],
    suptitle: str,
    out_path: Path,
    vlims: dict[str, float] | float,
) -> None:
    is_shared = isinstance(vlims, (int, float))
    fig, axes = plt.subplots(1, 4, figsize=(20 if not is_shared else 18, 4.5), dpi=160)
    shared_im = None
    for ax, key in zip(axes, _PROJ_KEYS):
        arr = mats[key]
        vlim = float(vlims) if is_shared else float(vlims[key])
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto", interpolation="nearest")
        shared_im = im
        ax.set_title(titles[key], fontsize=9)
        ax.set_xlabel("in_features")
        if key == "q_proj":
            ax.set_ylabel("out_features")
        if not is_shared:
            fig.colorbar(im, ax=ax, shrink=0.82, pad=0.03)
    fig.suptitle(suptitle, fontsize=11, y=1.02)
    if is_shared and shared_im is not None:
        fig.colorbar(shared_im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02, label="Weight value")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_all_layers_grid(
    layer_panels: list[tuple[int, dict[str, np.ndarray], dict[str, float]]],
    model_name: str,
    out_path: Path,
    shared_scale: bool,
) -> None:
    """Render one contact-sheet figure showing every layer's Q/K/V/O heatmaps."""
    if not layer_panels:
        return
    nrows = len(layer_panels)
    fig, axes = plt.subplots(
        nrows,
        4,
        figsize=(16, max(2.6, 1.35 * nrows)),
        dpi=130,
        squeeze=False,
    )
    for r, (layer_idx, mats, p99_map) in enumerate(layer_panels):
        shared_vlim = max(max(p99_map.values()), 1e-4)
        for c, key in enumerate(_PROJ_KEYS):
            ax = axes[r, c]
            vlim = shared_vlim if shared_scale else max(p99_map[key], 1e-4)
            ax.imshow(mats[key], cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto", interpolation="nearest")
            if r == 0:
                ax.set_title(key, fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"L{layer_idx}", fontsize=8, rotation=0, labelpad=18, va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(
                0.02,
                0.04,
                f"±{vlim:.3f}",
                transform=ax.transAxes,
                fontsize=6.5,
                color="black",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none"),
            )
    scale_note = "shared Q/K/V/O scale per layer" if shared_scale else "independent per-panel ±p99 scale"
    fig.suptitle(f"{model_name} | All {nrows} Layers Q/K/V/O ({scale_note})", fontsize=12, y=1.002)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_layer_magnitude_profile(
    all_stats: list[dict[str, object]],
    model_name: str,
    out_path: Path,
) -> None:
    """Plot per-layer std, p99, and max(|w|) across Q, K, V, and O projections."""
    if not all_stats:
        return
    layers = [int(item["layer_idx"]) for item in all_stats]  # type: ignore[arg-type]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), dpi=150)
    metrics = [("std", "Weight Std"), ("p99_abs", "99th Percentile |w|"), ("max_abs", "Max |w|")]
    colors = {"q_proj": "#1f77b4", "k_proj": "#d62728", "v_proj": "#2ca02c", "o_proj": "#9467bd"}
    for ax, (metric_key, ylabel) in zip(axes, metrics):
        for proj_key in _PROJ_KEYS:
            vals = [float(item["projections"][proj_key][metric_key]) for item in all_stats]  # type: ignore[index]
            ax.plot(layers, vals, marker="o", markersize=3, linewidth=1.6, label=proj_key, color=colors[proj_key])
        ax.set_title(ylabel, fontsize=10)
        ax.set_xlabel("Layer index")
        ax.set_ylabel(metric_key)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{model_name} | Per-Layer Q/K/V/O Weight Scale Profile", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def dump_heatmaps(
    model: nn.Module,
    model_name: str,
    out_dir: Path,
    layer_indices: list[int] | None = None,
    max_side: int = 128,
    zoom_size: int = 64,
    shared_scale: bool = False,
    save_zoom: bool = True,
) -> Path:
    """Generate per-layer & whole-model Q/K/V/O heatmaps plus JSON summary stats.

    Args:
        layer_indices: ``None`` or ``[-1]`` plots all layers; ``[-2]`` plots first/mid/last
            3 layers; an explicit list of ints plots only those layers.
        shared_scale: When ``False`` (default), each projection (q, k, v, o) uses its own
            ``±p99`` color scale so smaller V/O weights do not wash out to white.
    """
    groups = extract_qkvo_weight_groups(model)
    if not groups:
        raise ValueError("No complete (q_proj, k_proj, v_proj, o_proj) or (qkv_proj, o_proj) groups found in model.")

    out_dir.mkdir(parents=True, exist_ok=True)
    all_stats: list[dict[str, object]] = []
    grid_panels: list[tuple[int, dict[str, np.ndarray], dict[str, float]]] = []

    if layer_indices is None or layer_indices == [-1]:
        chosen = [g[0] for g in groups]
    elif layer_indices == [-2]:
        n = len(groups)
        chosen = sorted({groups[0][0], groups[n // 2][0], groups[-1][0]})
    else:
        chosen = layer_indices

    chosen_set = set(chosen)
    for layer_idx, prefix, weight_map in groups:
        layer_stat: dict[str, object] = {"layer_idx": layer_idx, "prefix": prefix, "projections": {}}
        mats_full: dict[str, np.ndarray] = {}
        mats_zoom: dict[str, np.ndarray] = {}
        titles_full: dict[str, str] = {}
        titles_zoom: dict[str, str] = {}
        p99_map: dict[str, float] = {}

        for key in _PROJ_KEYS:
            w = weight_map[key]
            abs_w = w.abs()
            p99 = (
                float(torch.quantile(abs_w.reshape(-1), 0.99).item())
                if w.numel() <= 4_000_000
                else float(w.std().item() * 2.58)
            )
            vlim_k = max(p99, 1e-4)
            p99_map[key] = vlim_k
            stat = {
                "shape": list(w.shape),
                "mean": float(w.mean().item()),
                "std": float(w.std().item()),
                "max_abs": float(abs_w.max().item()),
                "p99_abs": p99,
            }
            layer_stat["projections"][key] = stat  # type: ignore[index]

            if layer_idx in chosen_set:
                mats_full[key] = _signed_max_pool_2d(w, max_side=max_side)
                if save_zoom:
                    zh = min(zoom_size, w.shape[0])
                    zw = min(zoom_size, w.shape[1])
                    mats_zoom[key] = w[:zh, :zw].numpy()
                    titles_zoom[key] = f"{key} [:{zh}, :{zw}]\nstd={stat['std']:.4f}, clip±{vlim_k:.3f}"
                titles_full[key] = (
                    f"{key} {tuple(w.shape)}\n"
                    f"std={stat['std']:.4f}, p99={p99:.3f}, max={stat['max_abs']:.3f}"
                )

        all_stats.append(layer_stat)
        if layer_idx in chosen_set:
            grid_panels.append((layer_idx, mats_full, p99_map))
            vlims: dict[str, float] | float = max(max(p99_map.values()), 1e-4) if shared_scale else p99_map
            scale_desc = f"shared clip ±{vlims:.3f}" if isinstance(vlims, float) else "per-panel ±p99 clip"
            _save_four_panel_heatmap(
                mats_full,
                titles_full,
                suptitle=f"{model_name} | Layer {layer_idx} Q/K/V/O (signed peak-pooled, {scale_desc})",
                out_path=out_dir / f"layer_{layer_idx:02d}_qkvo_full.png",
                vlims=vlims,
            )
            if save_zoom:
                _save_four_panel_heatmap(
                    mats_zoom,
                    titles_zoom,
                    suptitle=f"{model_name} | Layer {layer_idx} Q/K/V/O Raw Top-Left Patch ({scale_desc})",
                    out_path=out_dir / f"layer_{layer_idx:02d}_qkvo_zoom{zoom_size}.png",
                    vlims=vlims,
                )

    _save_all_layers_grid(
        grid_panels,
        model_name=model_name,
        out_path=out_dir / "all_layers_qkvo_grid.png",
        shared_scale=shared_scale,
    )
    _save_layer_magnitude_profile(
        all_stats,
        model_name=model_name,
        out_path=out_dir / "layer_magnitude_profile.png",
    )
    (out_dir / "qkvo_layer_stats.json").write_text(json.dumps(all_stats, indent=2))
    print(f"Saved Q/K/V/O heatmaps ({len(chosen_set)}/{len(groups)} layers) -> {out_dir}")
    return out_dir


def _parse_layer_indices(layers_arg: str) -> list[int] | None:
    val = layers_arg.strip().lower()
    if val == "all":
        return None
    if val == "auto":
        return [-2]
    return [int(x.strip()) for x in layers_arg.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump Q/K/V/O projection heatmaps for one or all LLMs.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B", help="Single HF model ID or local path.")
    parser.add_argument("--models", nargs="+", default=None, help="Explicit list of HF model IDs.")
    parser.add_argument(
        "--suite",
        choices=["mac", "mac24", "papers", "all"],
        default=None,
        help="Dump heatmaps for all LLM models in an evaluation suite.",
    )
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument(
        "--layers",
        type=str,
        default="all",
        help="'all' (every layer, default), 'auto' (first/mid/last 3 layers), or comma-separated ints like '0,11,23'",
    )
    parser.add_argument("--max-side", type=int, default=128, help="Max pooled grid size for full-matrix heatmap.")
    parser.add_argument("--zoom-size", type=int, default=64, help="Top-left raw crop size for zoomed heatmap.")
    parser.add_argument("--no-zoom", action="store_true", help="Skip saving per-layer zoomed patch PNGs.")
    parser.add_argument(
        "--shared-scale",
        action="store_true",
        help="Use one shared ±p99 color scale across Q/K/V/O (default: independent scale per projection).",
    )
    parser.add_argument("--resume", action="store_true", help="Skip models whose heatmap directory already has outputs.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dummy", action="store_true", help="Run offline on a synthetic 2-layer model.")
    args = parser.parse_args()

    layer_indices = _parse_layer_indices(args.layers)

    if args.dummy:
        class _MiniAttn(nn.Module):
            def __init__(self, d: int = 64, d_kv: int = 32) -> None:
                super().__init__()
                self.q_proj = nn.Linear(d, d, bias=False)
                self.k_proj = nn.Linear(d, d_kv, bias=False)
                self.v_proj = nn.Linear(d, d_kv, bias=False)
                self.o_proj = nn.Linear(d, d, bias=False)

        model = nn.Module()
        model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        model.layers[0].self_attn = _MiniAttn()
        model.layers[1].self_attn = _MiniAttn()
        out_dir = args.out_dir or (ROOT / "experiments" / "heatmaps" / "dummy_qkvo")
        dump_heatmaps(
            model,
            model_name="dummy",
            out_dir=out_dir,
            layer_indices=layer_indices,
            max_side=args.max_side,
            zoom_size=args.zoom_size,
            shared_scale=args.shared_scale,
            save_zoom=not args.no_zoom,
        )
        return

    from transformers import AutoModelForCausalLM

    if args.suite is not None:
        model_list = resolve_suite_models(args.suite)
    elif args.models is not None:
        model_list = args.models
    else:
        model_list = [args.model]

    torch_dtype = getattr(torch, args.dtype)
    base_out = args.out_dir if (args.out_dir is not None and len(model_list) == 1) else None

    for idx, model_id in enumerate(model_list, start=1):
        out_dir = base_out or ((args.out_dir or (ROOT / "experiments" / "heatmaps")) / model_slug(model_id))
        if args.resume and (out_dir / "all_layers_qkvo_grid.png").exists() and (out_dir / "qkvo_layer_stats.json").exists():
            print(f"[Skip {idx}/{len(model_list)}] Already dumped: {model_id} -> {out_dir}")
            continue

        print(f"\n[{idx}/{len(model_list)}] Loading {model_id} ({args.dtype})...", flush=True)
        model = None
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch_dtype,
                low_cpu_mem_usage=True,
            )
            model.eval()
            dump_heatmaps(
                model,
                model_name=model_id,
                out_dir=out_dir,
                layer_indices=layer_indices,
                max_side=args.max_side,
                zoom_size=args.zoom_size,
                shared_scale=args.shared_scale,
                save_zoom=not args.no_zoom,
            )
        except Exception as exc:
            print(f"[Warn] Failed on {model_id}: {exc}", flush=True)
        finally:
            if model is not None:
                del model
            gc.collect()


if __name__ == "__main__":
    main()
