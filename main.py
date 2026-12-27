"""Single entrypoint for training, compression, inference, baseline evaluation, and graphs."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from autoencoder import AEConfig
from autoencoder_2d import AE2DConfig
from autoencoder_3d import AE3DConfig
from baselines import apply_baseline_quantization, collect_calibration_stats
from compress import compress_and_dequant_inplace, compress_model_weights
from evaluate import (
    BenchmarkResult,
    aggregate_stats,
    benchmark_inference,
    cache_reference_generations,
    cache_reference_logits,
    compare_generations,
    evaluate_logit_fidelity,
    evaluate_lm_eval,
    evaluate_perplexity,
    save_reports_and_plots,
)
from infer import decode_and_place_weights, generate_response, load_model_for_inference
from train import load_hf_model, model_slug, resolve_device, resolve_model_dir, train_and_save_autoencoder


class _DummyCausalLM(nn.Module):
    """Tiny offline causal LM for smoke testing without HuggingFace downloads."""

    def __init__(self, vocab_size: int = 256, hidden_dim: int = 128) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 2),
                    nn.GELU(),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                )
                for _ in range(2)
            ]
        )
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for block in self.layers:
            h = h + block(h)
        return self.lm_head(h)


def _load_hf_eval_data(cfg: dict[str, Any], device: torch.device):
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = cfg["model"]["name_or_path"]
    torch_dtype = getattr(torch, cfg["model"].get("dtype", "float16"))
    print(f"[Eval] Loading reference model {model_name} onto {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype).to(device)
    model.eval()

    cal = cfg["calibration"]
    print(f"[Eval] Loading calibration & test dataset ({cal['dataset']}/{cal['dataset_config']})...", flush=True)
    train_ds = load_dataset(cal["dataset"], cal["dataset_config"], split="train")
    test_ds = load_dataset(cal["dataset"], cal["dataset_config"], split="test")

    calib_batches: list[torch.Tensor] = []
    for row in train_ds:
        text = row["text"].strip()
        if len(text) < 50:
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=cal["seq_len"])["input_ids"]
        if ids.shape[1] >= 32:
            calib_batches.append(ids.to(device))
        if len(calib_batches) >= cal["num_samples"]:
            break

    test_text = "\n\n".join(t for t in test_ds["text"] if t.strip())
    test_ids = tokenizer(test_text, return_tensors="pt")["input_ids"]
    max_toks = cfg.get("eval", {}).get("ppl_max_tokens")
    if max_toks is not None and test_ids.shape[1] > int(max_toks):
        test_ids = test_ids[:, : int(max_toks)]

    c4_ids = None
    if cfg.get("eval", {}).get("c4_eval", False):
        print("[Eval] Streaming C4 validation split...", flush=True)
        c4_ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        c4_docs: list[str] = []
        max_docs = cfg["eval"].get("c4_num_docs", 128)
        for row in c4_ds:
            txt = row["text"].strip()
            if txt:
                c4_docs.append(txt)
            if len(c4_docs) >= max_docs:
                break
        if c4_docs:
            c4_ids = tokenizer("\n\n".join(c4_docs), return_tensors="pt")["input_ids"]
            if max_toks is not None and c4_ids.shape[1] > int(max_toks):
                c4_ids = c4_ids[:, : int(max_toks)]

    ptb_ids = None
    if cfg.get("eval", {}).get("ptb_eval", False):
        try:
            ptb_ds = load_dataset("ptb_text_only", "penn_treebank", split="test")
            ptb_text = "\n\n".join(t for t in ptb_ds["sentence"] if t.strip())
            if ptb_text:
                ptb_ids = tokenizer(ptb_text, return_tensors="pt")["input_ids"]
        except Exception as exc:
            print(f"[Warn] Skipping PTB perplexity (dataset unavailable): {exc}")

    return model, tokenizer, calib_batches, test_ids, c4_ids, ptb_ids


def _run_fewshot_tasks(
    model: nn.Module,
    tokenizer: Any,
    fewshot_cfg: list[dict[str, Any] | str],
    batch_size: int,
    device: torch.device,
    limit: int | None,
) -> dict[str, float] | None:
    if tokenizer is None or not fewshot_cfg:
        return None
    combined: dict[str, float] = {}
    for entry in fewshot_cfg:
        if isinstance(entry, str):
            task_name, n_shot = entry, 5
        else:
            task_name, n_shot = entry["task"], int(entry.get("num_fewshot", 5))
        res = evaluate_lm_eval(
            model, tokenizer, [task_name], num_fewshot=n_shot, batch_size=batch_size, device=device, limit=limit
        )
        for k, v in res.items():
            if k != "avg":
                combined[f"{k}({n_shot}s)"] = v
    if combined:
        combined["avg"] = sum(combined.values()) / len(combined)
    return combined or None


def _load_cited_results(cfg: dict[str, Any]) -> list[BenchmarkResult]:
    """Load optional paper-cited baselines matching the evaluated model."""
    cited_file = cfg.get("cited_results_file")
    if not cited_file:
        return []
    path = Path(cited_file)
    if not path.exists():
        return []
    model_name = cfg["model"]["name_or_path"]
    entries = json.loads(path.read_text())
    cited: list[BenchmarkResult] = []
    for entry in entries:
        if not entry.get("enabled", False):
            continue
        if entry.get("model") != model_name:
            continue
        cited.append(
            BenchmarkResult(
                name=entry["name"],
                effective_bpw=float(entry["bpw"]),
                mean_snr_db=float("inf"),
                ppl=entry.get("wikitext2_ppl"),
                mean_kl=None,
                top1_agreement=None,
                prefill_ms=0.0,
                decode_tok_s=0.0,
                peak_mem_mb=0.0,
                c4_ppl=entry.get("c4_ppl"),
                ptb_ppl=entry.get("ptb_ppl"),
                zeroshot_scores=entry.get("zeroshot_scores"),
                fewshot_scores=entry.get("fewshot_scores"),
                source=f"cited ({entry.get('citation', 'paper')})",
            )
        )
    return cited


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _reload_model_copy(
    cfg: dict[str, Any],
    dummy: bool,
    dummy_state: dict[str, torch.Tensor] | None,
    device: torch.device,
) -> nn.Module:
    if dummy:
        model = _DummyCausalLM().to(device)
        if dummy_state is not None:
            model.load_state_dict(dummy_state)
        return model

    from transformers import AutoModelForCausalLM

    dtype_name = cfg["model"].get("dtype", "float16")
    torch_dtype = getattr(torch, dtype_name)
    model_id = cfg["model"]["name_or_path"]
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype, local_files_only=True)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
    model.eval()
    return model.to(device)


def _save_eval_checkpoint(
    ckpt_path: Path,
    results: list[BenchmarkResult],
    generations: dict[str, list[dict[str, Any]]],
    layer_stats_by_method: dict[str, dict[str, Any]],
) -> None:
    fold_dirs: dict[str, dict[str, str]] = {}
    for mname, smap in layer_stats_by_method.items():
        mdir = {
            lname: str(s.fold_axis)
            for lname, s in smap.items()
            if getattr(s, "fold_axis", None) is not None
        }
        if mdir:
            fold_dirs[mname] = mdir

    payload: dict[str, Any] = {
        "results": [asdict(r) for r in results],
        "generations": generations,
        "layer_snrs": {
            mname: {lname: float(s.snr_db) for lname, s in smap.items()}
            for mname, smap in layer_stats_by_method.items()
        },
    }
    if fold_dirs:
        payload["layer_fold_directions"] = fold_dirs
        (ckpt_path.parent / "fold_directions.json").write_text(json.dumps(fold_dirs, indent=2))
    tmp_path = ckpt_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2))
    tmp_path.replace(ckpt_path)


def _load_eval_checkpoint(
    out_dir: Path,
) -> tuple[dict[str, BenchmarkResult], dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    ckpt_path = out_dir / "eval_checkpoint.json"
    metrics_path = out_dir / "metrics.json"
    generations: dict[str, list[dict[str, Any]]] = {}
    layer_stats: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    if ckpt_path.exists():
        data = json.loads(ckpt_path.read_text())
        rows = data.get("results", [])
        generations = data.get("generations", {})
        fold_dirs = data.get("layer_fold_directions", {})
        for mname, snr_map in data.get("layer_snrs", {}).items():
            mfolds = fold_dirs.get(mname, {})
            layer_stats[mname] = {
                lname: SimpleNamespace(snr_db=float(v), fold_axis=mfolds.get(lname))
                for lname, v in snr_map.items()
            }
    elif metrics_path.exists():
        rows = json.loads(metrics_path.read_text())

    by_name: dict[str, BenchmarkResult] = {}
    for row in rows:
        if row.get("source", "replicated") != "replicated":
            continue
        name = str(row["name"])
        by_name[name] = BenchmarkResult(**row)
    return by_name, generations, layer_stats


def _baseline_cache_path(cfg: dict[str, Any], out_dir: Path, dummy: bool) -> Path:
    if dummy:
        return out_dir / "baseline_cache.json"
    ev = cfg.get("eval", {})
    sig_obj = {
        "model": cfg["model"]["name_or_path"],
        "dtype": cfg["model"].get("dtype", "float16"),
        "calibration": cfg.get("calibration", {}),
        "eval": {
            "ppl_max_length": ev.get("ppl_max_length"),
            "ppl_stride": ev.get("ppl_stride"),
            "ppl_max_tokens": ev.get("ppl_max_tokens"),
            "c4_eval": ev.get("c4_eval", False),
            "c4_num_docs": ev.get("c4_num_docs"),
            "ptb_eval": ev.get("ptb_eval", False),
            "ptb_num_docs": ev.get("ptb_num_docs"),
            "zeroshot_tasks": ev.get("zeroshot_tasks", []),
            "fewshot_tasks": ev.get("fewshot_tasks", []),
            "zeroshot_limit": ev.get("zeroshot_limit"),
            "decode_bench_steps": ev.get("decode_bench_steps", 16),
            "max_new_tokens": ev.get("max_new_tokens", 96),
        },
    }
    sig_hash = hashlib.sha256(json.dumps(sig_obj, sort_keys=True).encode()).hexdigest()[:12]
    slug = model_slug(cfg["model"]["name_or_path"])
    return Path("experiments") / "baseline_cache" / f"{slug}__{sig_hash}.json"


def _method_cache_sig(mcfg: dict[str, Any]) -> str:
    payload = {k: v for k, v in mcfg.items() if k != "name"}
    return json.dumps(payload, sort_keys=True)


def _fmt_table_val(val: float | None, decimals: int = 2) -> str:
    if val is None or (isinstance(val, float) and val == float("inf")):
        return "inf" if isinstance(val, float) and val == float("inf") else "--"
    return f"{val:.{decimals}f}"


def _write_baseline_table(cache_root: Path) -> None:
    """Write consolidated Markdown and CSV tables for all cached non-AE baselines."""
    import csv

    md_lines = [
        "# Cached Baseline Results (FP16 & Non-Autoencoder Methods)",
        "",
        "| Model | Eval Sig | Method | BPW | SNR (dB) | Wiki2 PPL | C4 PPL | Mean KL | Top-1 (%) | Mem (MB) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    csv_rows: list[dict[str, Any]] = []

    for jp in sorted(cache_root.glob("*.json")):
        data = json.loads(jp.read_text())
        stem = jp.stem
        model_label = data.get("model") or stem.split("__")[0].replace("__", "/")
        eval_sig = stem.split("__")[-1] if "__" in stem else stem
        rows_to_emit: list[dict[str, Any]] = []
        if data.get("fp16") and data["fp16"].get("result"):
            rows_to_emit.append(data["fp16"]["result"])
        for entry in data.get("methods", {}).values():
            if entry.get("result"):
                rows_to_emit.append(entry["result"])

        for idx, r in enumerate(rows_to_emit):
            m_col = model_label if idx == 0 else ""
            s_col = eval_sig if idx == 0 else ""
            top1_pct = (r["top1_agreement"] * 100.0) if r.get("top1_agreement") is not None else None
            kl_val = r.get("mean_kl")
            kl_str = "--" if kl_val is None else (f"{kl_val:.2e}" if kl_val < 1e-3 else f"{kl_val:.4f}")
            md_lines.append(
                f"| {m_col} | {s_col} | {r['name']} | {_fmt_table_val(r.get('effective_bpw'), 2)} | "
                f"{_fmt_table_val(r.get('mean_snr_db'), 2)} | {_fmt_table_val(r.get('ppl'), 3)} | "
                f"{_fmt_table_val(r.get('c4_ppl'), 3)} | {kl_str} | {_fmt_table_val(top1_pct, 2)} | "
                f"{_fmt_table_val(r.get('peak_mem_mb'), 1)} |"
            )
            csv_rows.append(
                {
                    "model": model_label,
                    "eval_sig": eval_sig,
                    "method": r["name"],
                    "effective_bpw": r.get("effective_bpw"),
                    "mean_snr_db": r.get("mean_snr_db"),
                    "wikitext2_ppl": r.get("ppl"),
                    "c4_ppl": r.get("c4_ppl"),
                    "mean_kl": r.get("mean_kl"),
                    "top1_agreement": r.get("top1_agreement"),
                    "compress_time_s": r.get("compress_time_s"),
                    "peak_mem_mb": r.get("peak_mem_mb"),
                }
            )

    (cache_root / "baselines_table.md").write_text("\n".join(md_lines) + "\n")
    csv_path = cache_root / "baselines_table.csv"
    fieldnames = [
        "model",
        "eval_sig",
        "method",
        "effective_bpw",
        "mean_snr_db",
        "wikitext2_ppl",
        "c4_ppl",
        "mean_kl",
        "top1_agreement",
        "compress_time_s",
        "peak_mem_mb",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)


def _save_baseline_cache(cache_path: Path, cache_data: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(cache_data, indent=2))
    tmp_path.replace(cache_path)
    if cache_path.parent.name == "baseline_cache":
        _write_baseline_table(cache_path.parent)


def _load_baseline_cache(
    cfg: dict[str, Any],
    out_dir: Path,
    cache_path: Path,
) -> dict[str, Any]:
    cache_data: dict[str, Any] = {"model": cfg["model"]["name_or_path"], "fp16": None, "methods": {}}
    dirty = False
    if cache_path.exists():
        loaded = json.loads(cache_path.read_text())
        if loaded.get("model") != cfg["model"]["name_or_path"]:
            dirty = True
        cache_data["fp16"] = loaded.get("fp16")
        cache_data["methods"] = loaded.get("methods", {})

    # Also harvest any existing non-AE baselines already saved in out_dir (e.g. from prior runs)
    prior_results, prior_gens, prior_layers = _load_eval_checkpoint(out_dir)
    if cache_data["fp16"] is None and "FP16-Reference" in prior_results:
        ref_texts = None
        for glist in prior_gens.values():
            if glist:
                ref_texts = [g.get("reference", "") for g in glist]
                break
        cache_data["fp16"] = {
            "result": asdict(prior_results["FP16-Reference"]),
            "ref_texts": ref_texts,
        }
        dirty = True

    for mcfg in cfg.get("methods", []):
        if mcfg.get("type") == "autoencoder":
            continue
        mname = mcfg["name"]
        if mname not in cache_data["methods"] and mname in prior_results:
            lmap = prior_layers.get(mname, {})
            cache_data["methods"][mname] = {
                "sig": _method_cache_sig(mcfg),
                "result": asdict(prior_results[mname]),
                "generations": prior_gens.get(mname),
                "layer_snrs": {ln: float(s.snr_db) for ln, s in lmap.items()},
            }
            dirty = True

    if dirty:
        _save_baseline_cache(cache_path, cache_data)
    return cache_data


def run_eval(
    cfg: dict[str, Any],
    dummy: bool = False,
    resume: bool = False,
    refresh_baselines: bool = False,
) -> Path:
    device = resolve_device(cfg["model"].get("device", "auto"))
    out_dir = Path(cfg.get("output_dir", "experiments/latest"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "eval_checkpoint.json"
    bcache_path = _baseline_cache_path(cfg, out_dir, dummy=dummy)
    bcache = (
        {"model": cfg["model"]["name_or_path"], "fp16": None, "methods": {}}
        if refresh_baselines
        else _load_baseline_cache(cfg, out_dir, bcache_path)
    )

    resumed_results, resumed_gens, resumed_layer_stats = _load_eval_checkpoint(out_dir) if resume else ({}, {}, {})
    expected_names = [m["name"] for m in cfg["methods"]]

    cached_fp16 = bcache.get("fp16")
    cached_fp16_result = (
        BenchmarkResult(**cached_fp16["result"])
        if (cached_fp16 and cached_fp16.get("result") is not None)
        else None
    )
    cached_ref_texts: list[str] | None = cached_fp16.get("ref_texts") if cached_fp16 else None

    def _cached_non_ae_entry(mcfg: dict[str, Any]) -> dict[str, Any] | None:
        if refresh_baselines or mcfg.get("type") == "autoencoder":
            return None
        entry = bcache.get("methods", {}).get(mcfg["name"])
        if entry and entry.get("sig") == _method_cache_sig(mcfg):
            return entry
        return None

    def _is_method_skipped(mcfg: dict[str, Any]) -> bool:
        if _cached_non_ae_entry(mcfg) is not None:
            return True
        return bool(resume and mcfg["name"] in resumed_results)

    fp16_cached_ok = (cached_fp16_result is not None) or (resume and "FP16-Reference" in resumed_results)
    if fp16_cached_ok and all(_is_method_skipped(m) for m in cfg["methods"]):
        if not dummy:
            print(f"[Cache] All baseline and target methods already cached for {out_dir}; regenerating reports.", flush=True)
        fp16_res = resumed_results.get("FP16-Reference") if (resume and "FP16-Reference" in resumed_results) else cached_fp16_result
        assert fp16_res is not None
        results = [fp16_res]
        generations: dict[str, list[dict[str, Any]]] = {}
        layer_stats_by_method: dict[str, dict[str, Any]] = {}
        for mcfg in cfg["methods"]:
            mname = mcfg["name"]
            centry = _cached_non_ae_entry(mcfg)
            if centry is not None:
                results.append(BenchmarkResult(**centry["result"]))
                if centry.get("generations"):
                    generations[mname] = centry["generations"]
                if centry.get("layer_snrs"):
                    layer_stats_by_method[mname] = {
                        ln: SimpleNamespace(snr_db=float(v)) for ln, v in centry["layer_snrs"].items()
                    }
            else:
                results.append(resumed_results[mname])
                if mname in resumed_gens:
                    generations[mname] = resumed_gens[mname]
                if mname in resumed_layer_stats:
                    layer_stats_by_method[mname] = resumed_layer_stats[mname]
        if not dummy:
            results.extend(_load_cited_results(cfg))
        return save_reports_and_plots(results, layer_stats_by_method, generations, out_dir)

    if dummy:
        torch.manual_seed(0)
        ref_model: nn.Module | None = _DummyCausalLM().to(device)
        dummy_state: dict[str, torch.Tensor] | None = {
            k: v.detach().cpu().clone() for k, v in ref_model.state_dict().items()
        }
        tokenizer = None
        calib_batches = [torch.randint(0, 256, (1, 64), device=device) for _ in range(4)]
        test_ids = torch.randint(0, 256, (1, 256))
        c4_ids = None
        ptb_ids = None
        prompts: list[dict[str, str]] = []
    else:
        ref_model, tokenizer, calib_batches, test_ids, c4_ids, ptb_ids = _load_hf_eval_data(cfg, device)
        dummy_state = None
        prompts_path = Path(cfg["eval"]["prompts_file"])
        prompts = json.loads(prompts_path.read_text()) if prompts_path.exists() else []

    ev = cfg["eval"]
    max_len = 64 if dummy else ev["ppl_max_length"]
    stride = 32 if dummy else ev["ppl_stride"]
    decode_steps = ev.get("decode_bench_steps", 16)
    zs_tasks = [] if dummy else ev.get("zeroshot_tasks", [])
    fs_tasks = [] if dummy else ev.get("fewshot_tasks", [])
    zs_limit = ev.get("zeroshot_limit")
    zs_batch = ev.get("zeroshot_batch_size", 4)

    generations = dict(resumed_gens)
    layer_stats_by_method = dict(resumed_layer_stats)

    if resume and "FP16-Reference" in resumed_results:
        if not dummy:
            print("[Resume] Reusing cached FP16-Reference metrics.", flush=True)
        results = [resumed_results["FP16-Reference"]]
    elif cached_fp16_result is not None:
        if not dummy:
            print(f"[Cache] Skipping FP16-Reference eval (loaded from {bcache_path}).", flush=True)
        results = [cached_fp16_result]
        _save_eval_checkpoint(ckpt_path, results, generations, layer_stats_by_method)
    else:
        ref_ppl = evaluate_perplexity(
            ref_model, test_ids, max_length=max_len, stride=stride, device=device, label=None if dummy else "FP16-Reference"
        )
        ref_c4 = evaluate_perplexity(ref_model, c4_ids, max_length=max_len, stride=stride, device=device, label=None if dummy else "FP16-C4") if c4_ids is not None else None
        ref_ptb = evaluate_perplexity(ref_model, ptb_ids, max_length=max_len, stride=stride, device=device, label=None if dummy else "FP16-PTB") if ptb_ids is not None else None
        ref_zs = evaluate_lm_eval(ref_model, tokenizer, zs_tasks, num_fewshot=0, batch_size=zs_batch, device=device, limit=zs_limit) if (tokenizer is not None and zs_tasks) else None
        ref_fs = _run_fewshot_tasks(ref_model, tokenizer, fs_tasks, batch_size=zs_batch, device=device, limit=zs_limit)
        ref_perf = benchmark_inference(ref_model, calib_batches[0][:, :32], decode_steps=decode_steps, device=device)
        fp16_res = BenchmarkResult(
            "FP16-Reference",
            16.0,
            float("inf"),
            ref_ppl,
            None,
            None,
            *ref_perf,
            c4_ppl=ref_c4,
            ptb_ppl=ref_ptb,
            zeroshot_scores=ref_zs or None,
            fewshot_scores=ref_fs,
            compress_time_s=0.0,
            source="replicated",
        )
        results = [fp16_res]
        _save_eval_checkpoint(ckpt_path, results, generations, layer_stats_by_method)

    pending_methods = [m for m in cfg["methods"] if not _is_method_skipped(m)]
    needs_hessians = any(m.get("type") == "gptq_style" for m in pending_methods)
    needs_act_imp = any(m.get("type") in ("awq_style", "gptq_style") for m in pending_methods)
    if needs_act_imp or needs_hessians:
        if not dummy:
            print("[Eval] Collecting activation statistics...", flush=True)
        act_imp, hessians = collect_calibration_stats(ref_model, calib_batches, need_hessians=needs_hessians)
    else:
        act_imp, hessians = {}, {}

    # Cache FP16 reference logits & generations once so only ONE model copy stays in memory.
    ref_logits_cache = cache_reference_logits(ref_model, calib_batches[:4], device=device)
    if cached_ref_texts is not None and prompts and len(cached_ref_texts) == len(prompts):
        ref_texts_cache: list[str] | None = cached_ref_texts
    else:
        ref_texts_cache = (
            cache_reference_generations(
                ref_model, tokenizer, prompts, max_new_tokens=ev.get("max_new_tokens", 96), device=device
            )
            if (tokenizer is not None and prompts)
            else None
        )
    if bcache.get("fp16") is None or bcache["fp16"].get("ref_texts") != ref_texts_cache:
        bcache["fp16"] = {"result": asdict(results[0]), "ref_texts": ref_texts_cache}
        _save_baseline_cache(bcache_path, bcache)

    for mcfg in cfg["methods"]:
        name = mcfg["name"]
        centry = _cached_non_ae_entry(mcfg)
        if centry is not None:
            if not dummy:
                print(f"[Cache] Skipping baseline {name} (loaded from {bcache_path}).", flush=True)
            results.append(BenchmarkResult(**centry["result"]))
            if centry.get("generations"):
                generations[name] = centry["generations"]
            if centry.get("layer_snrs"):
                layer_stats_by_method[name] = {
                    ln: SimpleNamespace(snr_db=float(v)) for ln, v in centry["layer_snrs"].items()
                }
            _save_eval_checkpoint(ckpt_path, results, generations, layer_stats_by_method)
            continue
        if resume and name in resumed_results:
            if not dummy:
                print(f"[Resume] Skipping completed method: {name}", flush=True)
            results.append(resumed_results[name])
            continue
        if not dummy:
            print(f"[Eval] Running method: {name}...", flush=True)
        if ref_model is not None:
            comp_model = ref_model
            ref_model = None
        else:
            comp_model = _reload_model_copy(cfg, dummy=dummy, dummy_state=dummy_state, device=device)
        extra_bits = 0
        t_comp_start = time.perf_counter()

        if mcfg["type"] == "autoencoder":
            existing_art = mcfg.get("artifact_dir")
            requested_arch = (
                "3d_fold"
                if (mcfg.get("arch") == "3d" and mcfg.get("self_fold", False))
                else mcfg.get("arch")
            )
            use_existing = bool(
                existing_art
                and Path(existing_art, "compressed_model_weights", "compressed_weights.pt").exists()
                and Path(existing_art, "autoencoder_weights", "autoencoder.pt").exists()
            )
            if use_existing and requested_arch is not None:
                ckpt_meta = torch.load(
                    Path(existing_art) / "autoencoder_weights" / "autoencoder.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                if ckpt_meta.get("arch", "1d") != requested_arch:
                    use_existing = False
            if use_existing:
                art_dir = Path(existing_art)
                comp_dir = art_dir / "compressed_model_weights"
                summary = json.loads((comp_dir / "compression_summary.json").read_text())
                extra_bits = int(summary.get("ae_params", 0)) * 32
                bundle = torch.load(comp_dir / "compressed_weights.pt", map_location="cpu", weights_only=False)
                from compress import (
                    LayerCompressionStats,
                    _payload_bits,
                    decode_group_payload,
                    decode_layer_payload,
                )
                from infer import load_trained_autoencoder
                import math

                ae_loaded = load_trained_autoencoder(art_dir, device=device)
                comp_model.load_state_dict(bundle["non_linear_state"], strict=False)
                if hasattr(comp_model, "tie_weights"):
                    comp_model.tie_weights()

                stats = {}
                for _, group_payload in bundle.get("compressed_groups", {}).items():
                    recons = {k: v.cpu() for k, v in decode_group_payload(group_payload, ae_loaded).items()}
                    grp_bits = _payload_bits(group_payload)
                    layer_names = group_payload["layer_names"]
                    grp_params = sum(comp_model.get_submodule(ln).weight.numel() for ln in layer_names)
                    biases = group_payload.get("biases", {})
                    for lname in layer_names:
                        mod = comp_model.get_submodule(lname)
                        w_orig = mod.weight.detach().float().cpu()
                        w_hat = recons[lname]
                        diff = w_orig - w_hat
                        mse = float(torch.mean(diff * diff).item())
                        sig_p = float(torch.mean(w_orig * w_orig).item())
                        snr_db = 10.0 * math.log10(sig_p / max(mse, 1e-12)) if sig_p > 0 else 0.0
                        alloc_bits = round(grp_bits * mod.weight.numel() / max(grp_params, 1))
                        stats[lname] = LayerCompressionStats(
                            num_params=w_orig.numel(),
                            original_bits=w_orig.numel() * 16,
                            compressed_bits=alloc_bits,
                            effective_bpw=alloc_bits / max(w_orig.numel(), 1),
                            mse=mse,
                            snr_db=snr_db,
                        )
                        if not mcfg.get("lazy_dequant", False):
                            mod.weight.data.copy_(w_hat.to(dtype=mod.weight.dtype, device=mod.weight.device))
                            if biases.get(lname) is not None and mod.bias is not None:
                                mod.bias.data.copy_(biases[lname].to(dtype=mod.bias.dtype, device=mod.bias.device))

                for lname, payload in bundle["compressed_layers"].items():
                    mod = comp_model.get_submodule(lname)
                    w_orig = mod.weight.detach().float().cpu()
                    w_hat = decode_layer_payload(payload, ae_loaded).cpu()
                    diff = w_orig - w_hat
                    mse = float(torch.mean(diff * diff).item())
                    sig_p = float(torch.mean(w_orig * w_orig).item())
                    snr_db = 10.0 * math.log10(sig_p / max(mse, 1e-12)) if sig_p > 0 else 0.0
                    c_bits = _payload_bits(payload)
                    if payload.get("block_scales") is not None:
                        c_bits += payload["block_scales"].numel() * payload["block_scales"].element_size() * 8
                    stats[lname] = LayerCompressionStats(
                        num_params=w_orig.numel(),
                        original_bits=w_orig.numel() * 16,
                        compressed_bits=c_bits,
                        effective_bpw=c_bits / max(w_orig.numel(), 1),
                        mse=mse,
                        snr_db=snr_db,
                        fold_axis=payload.get("fold_axis"),
                    )
                    if not mcfg.get("lazy_dequant", False):
                        mod.weight.data.copy_(w_hat.to(dtype=mod.weight.dtype, device=mod.weight.device))
                        if payload["bias"] is not None and mod.bias is not None:
                            mod.bias.data.copy_(payload["bias"].to(dtype=mod.bias.dtype, device=mod.bias.device))
                if mcfg.get("lazy_dequant", False):
                    decode_and_place_weights(comp_model, art_dir, device=str(device), lazy_dequant=True)
            else:
                arch_name = mcfg.get("arch", "1d")
                if arch_name in ("3d", "3d_fold"):
                    depth_3d = mcfg.get("depth", AE3DConfig.depth)
                    th_3d = mcfg.get("tile_h", AE3DConfig.tile_h)
                    tw_3d = mcfg.get("tile_w", AE3DConfig.tile_w)
                    ae_cfg: AEConfig | AE2DConfig | AE3DConfig = AE3DConfig(
                        depth=depth_3d,
                        tile_h=th_3d,
                        tile_w=tw_3d,
                        latent_dim=mcfg.get(
                            "latent_dim_3d",
                            mcfg.get("latent_dim", depth_3d * th_3d * tw_3d),
                        ),
                        latent_bits=mcfg.get("latent_bits", AE3DConfig.latent_bits),
                        scale_group_size=mcfg.get("scale_group_size", AE3DConfig.scale_group_size),
                        self_fold=(arch_name == "3d_fold" or bool(mcfg.get("self_fold", False))),
                        fold_axis=mcfg.get("fold_axis", AE3DConfig.fold_axis),
                        use_compander=mcfg.get("use_compander", AE3DConfig.use_compander),
                        channels=mcfg.get("channels", AE3DConfig.channels),
                        weight_scale=mcfg.get("weight_scale", AE3DConfig.weight_scale),
                        epochs=mcfg.get("epochs", AE3DConfig.epochs),
                        batch_size=mcfg.get("batch_size", AE3DConfig.batch_size),
                        lr=mcfg.get("lr", AE3DConfig.lr),
                        max_batches_per_layer=mcfg.get("max_batches_per_layer"),
                        target_modules=tuple(mcfg.get("target_modules", AE3DConfig.target_modules)),
                    )
                elif arch_name == "2d":
                    ae_cfg = AE2DConfig(
                        tile_h=mcfg.get("tile_h", AE2DConfig.tile_h),
                        tile_w=mcfg.get("tile_w", AE2DConfig.tile_w),
                        latent_dim=mcfg.get("latent_dim_2d", mcfg.get("latent_dim", AE2DConfig.latent_dim)),
                        latent_bits=mcfg.get("latent_bits", AE2DConfig.latent_bits),
                        channels=mcfg.get("channels", AE2DConfig.channels),
                        weight_scale=mcfg.get("weight_scale", AE2DConfig.weight_scale),
                        epochs=mcfg.get("epochs", AE2DConfig.epochs),
                        batch_size=mcfg.get("batch_size", AE2DConfig.batch_size),
                        lr=mcfg.get("lr", AE2DConfig.lr),
                        max_batches_per_layer=mcfg.get("max_batches_per_layer"),
                        target_modules=tuple(mcfg.get("target_modules", AE2DConfig.target_modules)),
                    )
                else:
                    ae_cfg = AEConfig(
                        block_size=mcfg.get("block_size", 128),
                        latent_dim=mcfg.get("latent_dim", 32),
                        hidden_dim=mcfg.get("hidden_dim", 128),
                        epochs=mcfg.get("epochs", 3),
                        batch_size=mcfg.get("batch_size", 4096),
                        lr=mcfg.get("lr", 3e-3),
                        max_batches_per_layer=mcfg.get("max_batches_per_layer"),
                        target_modules=tuple(mcfg.get("target_modules", AEConfig.target_modules)),
                    )
                ae, _ = train_and_save_autoencoder(
                    model_name_or_path=cfg["model"]["name_or_path"],
                    artifact_dir=out_dir / f"{name}_artifacts",
                    cfg=ae_cfg,
                    device=str(device),
                    model_override=comp_model,
                    verbose=not dummy,
                )
                extra_bits = sum(p.numel() for p in ae.parameters()) * 32 + (
                    ae.fold_dir_bits.numel() if hasattr(ae, "fold_dir_bits") else 0
                )
                if mcfg.get("lazy_dequant", False):
                    art_dir, stats = compress_model_weights(
                        model_name_or_path=cfg["model"]["name_or_path"],
                        artifact_dir=out_dir / f"{name}_artifacts",
                        device=str(device),
                        model_override=comp_model,
                        ae_override=ae,
                        verbose=not dummy,
                    )
                    decode_and_place_weights(
                        comp_model,
                        art_dir,
                        device=str(device),
                        lazy_dequant=True,
                    )
                else:
                    stats = compress_and_dequant_inplace(comp_model, ae, verbose=not dummy)
        else:
            stats = apply_baseline_quantization(
                comp_model, mcfg, act_importance=act_imp, hessians=hessians
            )

        compress_time_s = time.perf_counter() - t_comp_start
        layer_stats_by_method[name] = stats
        fold_vals = [getattr(s, "fold_axis", None) for s in stats.values() if getattr(s, "fold_axis", None) is not None]
        if not dummy and fold_vals:
            print(
                f"[Self-Fold] {name}: row={sum(v == 'row' for v in fold_vals)} layers, "
                f"col={sum(v == 'col' for v in fold_vals)} layers",
                flush=True,
            )
        eff_bpw, mean_snr = aggregate_stats(stats, extra_bits=extra_bits)
        comp_ppl = evaluate_perplexity(
            comp_model, test_ids, max_length=max_len, stride=stride, device=device, label=None if dummy else name
        )
        comp_c4 = evaluate_perplexity(comp_model, c4_ids, max_length=max_len, stride=stride, device=device, label=None if dummy else f"{name}-C4") if c4_ids is not None else None
        comp_ptb = evaluate_perplexity(comp_model, ptb_ids, max_length=max_len, stride=stride, device=device, label=None if dummy else f"{name}-PTB") if ptb_ids is not None else None
        comp_zs = evaluate_lm_eval(comp_model, tokenizer, zs_tasks, num_fewshot=0, batch_size=zs_batch, device=device, limit=zs_limit) if (tokenizer is not None and zs_tasks) else None
        comp_fs = _run_fewshot_tasks(comp_model, tokenizer, fs_tasks, batch_size=zs_batch, device=device, limit=zs_limit)
        mean_kl, top1 = evaluate_logit_fidelity(
            None, comp_model, calib_batches[:4], device=device, ref_logits_cache=ref_logits_cache
        )
        compressed_bytes = (sum(s.compressed_bits for s in stats.values()) + extra_bits) // 8
        perf = benchmark_inference(
            comp_model,
            calib_batches[0][:, :32],
            decode_steps=decode_steps,
            device=device,
            compressed_bytes_override=compressed_bytes,
        )
        results.append(
            BenchmarkResult(
                name,
                eff_bpw,
                mean_snr,
                comp_ppl,
                mean_kl,
                top1,
                *perf,
                c4_ppl=comp_c4,
                ptb_ppl=comp_ptb,
                zeroshot_scores=comp_zs or None,
                fewshot_scores=comp_fs,
                compress_time_s=compress_time_s,
                source="replicated",
            )
        )

        if tokenizer is not None and prompts:
            generations[name] = compare_generations(
                None,
                comp_model,
                tokenizer,
                prompts,
                max_new_tokens=ev.get("max_new_tokens", 96),
                device=device,
                ref_texts_cache=ref_texts_cache,
            )

        del comp_model
        gc.collect()
        _empty_device_cache(device)
        _save_eval_checkpoint(ckpt_path, results, generations, layer_stats_by_method)
        if mcfg.get("type") != "autoencoder":
            bcache.setdefault("methods", {})[name] = {
                "sig": _method_cache_sig(mcfg),
                "result": asdict(results[-1]),
                "generations": generations.get(name),
                "layer_snrs": {
                    ln: float(s.snr_db) for ln, s in layer_stats_by_method.get(name, {}).items()
                },
            }
            _save_baseline_cache(bcache_path, bcache)

    if ref_model is not None:
        del ref_model
        gc.collect()
        _empty_device_cache(device)

    expected_set = set(expected_names)
    generations = {k: v for k, v in generations.items() if k in expected_set}
    layer_stats_by_method = {k: v for k, v in layer_stats_by_method.items() if k in expected_set}

    if not dummy:
        results.extend(_load_cited_results(cfg))

    return save_reports_and_plots(results, layer_stats_by_method, generations, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM Autoencoder Weight Compression & Evaluation")
    parser.add_argument("--mode", choices=["train", "compress", "infer", "all", "eval"], default="all")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B", help="HF model ID or local trained model path.")
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"), help="Root folder creating one dir per model.")
    parser.add_argument("--artifact-dir", type=Path, default=None, help="Optional explicit model directory override.")
    parser.add_argument("--ae-path", type=Path, default=None, help="Optional path to trained autoencoder.pt for --mode compress.")
    parser.add_argument("--prompt", type=str, default="Explain LLM weight quantization in two sentences.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--arch", choices=["1d", "2d", "3d", "3d_fold"], default=None, help="1D blocks, 2D tiles, 3D cross-layer cubes, or 3D intra-layer self-fold cubes (default: 1d).")
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None, help="Layers stacked per 3D projection group or self-folds per layer (default: 2).")
    parser.add_argument("--fold-axis", choices=["auto", "row", "col"], default=None, help="Self-folding mode for --arch 3d_fold: auto (paired row+col, best SNR per layer), row, or col (default: auto).")
    parser.add_argument("--tile-h", type=int, default=None)
    parser.add_argument("--tile-w", type=int, default=None)
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--latent-bits", type=int, choices=[2, 3, 4, 8, 16], default=None, help="2D/3D AE latent bit-width (2, 3, 4, 8, or 16).")
    parser.add_argument("--scale-group-size", type=int, default=None, help="Group size for quantized latent scales (default: 128 for 3D).")
    parser.add_argument("--no-compander", action="store_true", help="Ablation: disable odd quadratic de-compander in 3D AE decoder.")
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-batches-per-layer", type=int, default=None)
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--lazy-dequant", action="store_true", help="Decode per forward pass to save RAM/VRAM.")
    parser.add_argument("--compare-base", action="store_true", help="Also generate base model output during --mode infer.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--resume", action="store_true", help="Resume --mode eval from completed methods in eval_checkpoint.json / metrics.json.")
    parser.add_argument("--refresh-baselines", action="store_true", help="Recompute FP16-Reference and non-AE baselines instead of reusing baseline_cache.")
    parser.add_argument("--dummy", action="store_true", help="Offline smoke test for --mode eval.")
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model, args.artifacts_root, args.artifact_dir)
    trained_ae = None
    loaded_model = None

    if args.mode in ("train", "all"):
        arch = args.arch or "1d"
        if arch in ("3d", "3d_fold"):
            cfg: AEConfig | AE2DConfig | AE3DConfig = AE3DConfig(self_fold=(arch == "3d_fold"))
            if args.depth is not None:
                cfg.depth = args.depth
            if args.fold_axis is not None:
                cfg.fold_axis = args.fold_axis
            if args.tile_h is not None:
                cfg.tile_h = args.tile_h
            if args.tile_w is not None:
                cfg.tile_w = args.tile_w
            if args.channels is not None:
                cfg.channels = args.channels
            if args.latent_dim is None and (args.depth is not None or args.tile_h is not None or args.tile_w is not None):
                cfg.latent_dim = cfg.depth * cfg.tile_h * cfg.tile_w
        elif arch == "2d":
            cfg = AE2DConfig()
            if args.tile_h is not None:
                cfg.tile_h = args.tile_h
            if args.tile_w is not None:
                cfg.tile_w = args.tile_w
            if args.channels is not None:
                cfg.channels = args.channels
        else:
            cfg = AEConfig()
            if args.block_size is not None:
                cfg.block_size = args.block_size
            if args.hidden_dim is not None:
                cfg.hidden_dim = args.hidden_dim
        if args.latent_dim is not None:
            cfg.latent_dim = args.latent_dim
        if args.latent_bits is not None and isinstance(cfg, (AE2DConfig, AE3DConfig)):
            cfg.latent_bits = args.latent_bits
        if args.scale_group_size is not None and isinstance(cfg, AE3DConfig):
            cfg.scale_group_size = args.scale_group_size
        if args.no_compander and isinstance(cfg, AE3DConfig):
            cfg.use_compander = False
        if args.epochs is not None:
            cfg.epochs = args.epochs
        if args.batch_size is not None:
            cfg.batch_size = args.batch_size
        if args.lr is not None:
            cfg.lr = args.lr
        if args.max_batches_per_layer is not None:
            cfg.max_batches_per_layer = args.max_batches_per_layer
        trained_ae, loaded_model = train_and_save_autoencoder(
            model_name_or_path=args.model,
            artifact_dir=model_dir,
            cfg=cfg,
            dtype=args.dtype,
            device=args.device,
        )
        print(f"Saved trained autoencoder -> {model_dir / 'autoencoder_weights' / 'autoencoder.pt'}")

    if args.mode in ("compress", "all"):
        out_dir, stats = compress_model_weights(
            model_name_or_path=args.model,
            artifact_dir=model_dir,
            ae_path=args.ae_path,
            dtype=args.dtype,
            device=args.device,
            model_override=loaded_model,
            ae_override=trained_ae,
        )
        print(f"Compressed {len(stats)} layers -> {out_dir / 'compressed_model_weights' / 'compressed_weights.pt'}")

    if args.mode in ("infer", "all"):
        dev = resolve_device(args.device)
        if args.mode == "all" or args.compare_base:
            from transformers import AutoTokenizer

            base_tok = AutoTokenizer.from_pretrained(model_dir / "compressed_model_weights" / "hf_tokenizer")
            base_model = loaded_model if loaded_model is not None else load_hf_model(args.model, dtype=args.dtype)
            base_model.to(dev)
            base_reply = generate_response(
                base_model,
                base_tok,
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                device=args.device,
            )
            print(f"\n[Base ({args.dtype}) Output]\n{base_reply}")
            del base_model
            loaded_model = None
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            elif dev.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

        model, tokenizer = load_model_for_inference(
            artifact_dir=model_dir,
            device=args.device,
            dtype=args.dtype,
            lazy_dequant=args.lazy_dequant,
        )
        reply = generate_response(
            model,
            tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
        )
        print(f"\n[Compressed (AE) Output]\n{reply}")

    if args.mode == "eval":
        cfg_dict = json.loads(args.config.read_text())
        for m in cfg_dict.get("methods", []):
            if m.get("type") != "autoencoder":
                continue
            if args.arch is not None:
                m["arch"] = args.arch
            if args.depth is not None:
                m["depth"] = args.depth
            if args.tile_h is not None:
                m["tile_h"] = args.tile_h
            if args.tile_w is not None:
                m["tile_w"] = args.tile_w
            if args.channels is not None:
                m["channels"] = args.channels
            if args.epochs is not None:
                m["epochs"] = args.epochs
            if args.latent_dim is not None:
                m["latent_dim_3d"] = args.latent_dim
                m["latent_dim_2d"] = args.latent_dim
                m["latent_dim"] = args.latent_dim
            elif m.get("arch") == "3d" and (args.depth is not None or args.tile_h is not None or args.tile_w is not None):
                m["latent_dim_3d"] = (
                    m.get("depth", AE3DConfig.depth)
                    * m.get("tile_h", AE3DConfig.tile_h)
                    * m.get("tile_w", AE3DConfig.tile_w)
                )
            if args.latent_bits is not None:
                m["latent_bits"] = args.latent_bits
            if args.scale_group_size is not None:
                m["scale_group_size"] = args.scale_group_size
            if args.no_compander:
                m["use_compander"] = False
        report_path = run_eval(cfg_dict, dummy=args.dummy, resume=args.resume, refresh_baselines=args.refresh_baselines)
        print(f"Saved report, metrics, and graphs to: {report_path.parent}")


if __name__ == "__main__":
    main()
