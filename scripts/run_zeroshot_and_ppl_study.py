#!/usr/bin/env python3
"""Evaluate compressed LLMs (3D-AE, 3D-Fold, MXFP4, GroupRTN, Hadamard) on zero-shot benchmarks
and study WikiText-2/C4/Task-PPL impact on downstream reasoning accuracy."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

from datasets import load_dataset
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import apply_baseline_quantization
from compress import compress_and_dequant_inplace
from evaluate import evaluate_perplexity
from train import AE2DConfig, AE3DConfig, AEConfig, build_autoencoder, load_hf_model, resolve_device


def _safe_load_ae(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "1d")
    raw_cfg = {k: v for k, v in ckpt["ae_config"].items() if k != "use_hadamard"}
    if arch in ("3d", "3d_fold"):
        cfg = AE3DConfig(**raw_cfg)
    elif arch == "2d":
        cfg = AE2DConfig(**raw_cfg)
    else:
        cfg = AEConfig(**raw_cfg)
    ae = build_autoencoder(cfg)
    sd = dict(ckpt["state_dict"])
    if arch in ("3d", "3d_fold"):
        sub_aes = (
            [("row_ae.", ae.row_ae), ("col_ae.", ae.col_ae)]
            if hasattr(ae, "row_ae") and hasattr(ae, "col_ae")
            else [("", ae)]
        )
        for prefix, sub in sub_aes:
            key = f"{prefix}log_weight_scale"
            if hasattr(sub, "log_weight_scale"):
                if key not in sd:
                    sd[key] = sub.log_weight_scale.detach().clone()
                elif sd[key].shape != sub.log_weight_scale.shape:
                    sd[key] = torch.full_like(sub.log_weight_scale, float(sd[key].mean().item()))
        if hasattr(ae, "fold_dir_bits"):
            if "fold_dir_bits" not in sd:
                sd["fold_dir_bits"] = ae.fold_dir_bits.detach().clone()
            elif sd["fold_dir_bits"].shape != ae.fold_dir_bits.shape:
                saved_bits = sd["fold_dir_bits"].reshape(-1)
                aligned = torch.zeros_like(ae.fold_dir_bits)
                n_copy = min(aligned.numel(), saved_bits.numel())
                aligned[:n_copy] = saved_bits[:n_copy].to(torch.bool)
                sd["fold_dir_bits"] = aligned
    # Support legacy encoder checkpoints that included bias terms on 4->32->32->4 MLPs
    if arch == "3d" and getattr(ae, "full_dim_mode", False) and "encoder.0.bias" in sd:
        ae.encoder = nn.Sequential(
            nn.Linear(4, 32, bias=True),
            nn.SiLU(),
            nn.Linear(32, 32, bias=True),
            nn.SiLU(),
            nn.Linear(32, 4, bias=True),
        )
    ae.load_state_dict(sd, strict=True)
    ae.to(device)
    ae.eval()
    return ae


# ---------------------------------------------------------------------------
# EleutherAI lm-eval faithful zero-shot prompt formatters
# ---------------------------------------------------------------------------

def _preprocess_hellaswag(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def load_zeroshot_examples(task: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Return list of standardized MC items: {context, choices, gold, metric ('acc'|'acc_norm'), split_mode}."""
    items: list[dict[str, Any]] = []
    if task == "arc_easy":
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            if r["answerKey"] not in labels:
                continue
            items.append({
                "context": f"Question: {r['question']}\nAnswer:",
                "continuations": [" " + t for t in texts],
                "gold": labels.index(r["answerKey"]),
                "metric": "acc_norm",
            })
    elif task == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            if r["answerKey"] not in labels:
                continue
            items.append({
                "context": f"Question: {r['question']}\nAnswer:",
                "continuations": [" " + t for t in texts],
                "gold": labels.index(r["answerKey"]),
                "metric": "acc_norm",
            })
    elif task == "piqa":
        ds = load_dataset("lighteval/piqa", split="validation")
        for r in ds:
            lbl = int(r["label"])
            if lbl not in (0, 1):
                continue
            items.append({
                "context": f"Question: {r['goal']}\nAnswer:",
                "continuations": [" " + r["sol1"], " " + r["sol2"]],
                "gold": lbl,
                "metric": "acc_norm",
            })
    elif task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        for r in ds:
            ctx = _preprocess_hellaswag(f"{r['activity_label']}: {r['ctx_a']} {r['ctx_b'].capitalize()}")
            ends = [" " + _preprocess_hellaswag(e) for e in r["endings"]]
            items.append({
                "context": ctx,
                "continuations": ends,
                "gold": int(r["label"]),
                "metric": "acc_norm",
            })
    elif task == "winogrande":
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        for r in ds:
            sent = r["sentence"]
            idx = sent.find("_")
            if idx < 0:
                continue
            prefix = sent[:idx].rstrip()
            suffix = sent[idx + 1:]
            opt1 = (" " + r["option1"]) if prefix else r["option1"]
            opt2 = (" " + r["option2"]) if prefix else r["option2"]
            # WinoGrande scores log P(suffix | prefix + option)
            items.append({
                "contexts": [prefix + opt1, prefix + opt2],
                "continuations": [suffix, suffix],
                "gold": int(r["answer"]) - 1,
                "metric": "acc",
            })
    elif task == "boolq":
        ds = load_dataset("google/boolq", split="validation")
        for r in ds:
            q = r["question"].strip()
            if not q.endswith("?"):
                q = q + "?"
            items.append({
                "context": f"{r['passage']}\nQuestion: {q}\nAnswer:",
                "continuations": [" yes", " no"],
                "gold": 0 if bool(r["answer"]) else 1,
                "metric": "acc",
            })
    else:
        raise ValueError(f"Unknown zero-shot task: {task}")

    if limit is not None and limit > 0:
        items = items[:limit]
    return items


def _encode_pair(tokenizer: Any, context: str, continuation: str) -> tuple[list[int], int]:
    """Encode (context, continuation) faithfully following lm-eval boundary handling."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]

    whole_enc = tokenizer.encode(context + continuation, add_special_tokens=False)
    context_enc = tokenizer.encode(context, add_special_tokens=False)
    context_enc_len = len(context_enc)

    # Check if BPE merged trailing context token with first continuation token
    if context_enc_len > 0 and whole_enc[:context_enc_len] != context_enc:
        context_enc_len = max(1, context_enc_len - 1)

    bos = tokenizer.bos_token_id
    if bos is not None and (len(whole_enc) == 0 or whole_enc[0] != bos):
        whole_enc = [bos] + whole_enc
        context_enc_len += 1

    # Ensure at least 1 token of context exists so continuation position >= 1
    if context_enc_len <= 0 and len(whole_enc) > 1:
        context_enc_len = 1
    return whole_enc, context_enc_len


def _prepare_task_records(task: str, tokenizer: Any, limit: int | None = None, max_seq_len: int = 1024) -> list[dict[str, Any]]:
    items = load_zeroshot_examples(task, limit=limit)
    prepared: list[dict[str, Any]] = []
    for q_idx, item in enumerate(items):
        ctxs = item["contexts"] if "contexts" in item else [item["context"]] * len(item["continuations"])
        cands = []
        for c_idx, (ctx, cont) in enumerate(zip(ctxs, item["continuations"])):
            ids, ctx_len = _encode_pair(tokenizer, ctx, cont)
            if len(ids) > max_seq_len:
                excess = len(ids) - max_seq_len
                ids = ids[excess:]
                ctx_len = max(1, ctx_len - excess)
            cont_len = max(len(ids) - ctx_len, 1)
            byte_len = max(len(cont.encode("utf-8")), 1)
            cands.append({
                "q_idx": q_idx,
                "c_idx": c_idx,
                "ids": ids,
                "ctx_len": ctx_len,
                "cont_len": cont_len,
                "byte_len": byte_len,
            })
        prepared.append({
            "q_idx": q_idx,
            "gold": item["gold"],
            "metric": item["metric"],
            "cands": cands,
        })
    return prepared


@torch.no_grad()
def score_prepared_task(
    model: nn.Module,
    prepared: list[dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    max_tokens_per_batch: int = 2048,
) -> dict[str, float]:
    """Evaluate zero-shot accuracy (acc / acc_norm) AND gold continuation perplexity."""
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    backbone = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    can_slice_head = backbone is not None and lm_head is not None

    # Fast single-forward path for 1-token continuations (e.g. BoolQ " yes" vs " no")
    single_tok_cands = all(
        q["cands"][0]["ids"][:-q["cands"][0]["cont_len"]] == c["ids"][:-c["cont_len"]]
        and c["cont_len"] == 1
        for q in prepared
        for c in q["cands"]
    )

    if single_tok_cands and len(prepared) > 0:
        prompts = [
            {
                "q_idx": q["q_idx"],
                "ids": q["cands"][0]["ids"][:-1],
                "target_ids": [c["ids"][-1] for c in q["cands"]],
                "byte_lens": [c["byte_len"] for c in q["cands"]],
                "gold": int(q["gold"]),
            }
            for q in prepared
        ]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]["ids"]))
        correct_raw = 0
        correct_norm = 0
        gold_nll_sum = 0.0
        gold_tok_sum = 0

        idx = 0
        while idx < len(order):
            max_l = len(prompts[order[idx]]["ids"])
            batch_indices: list[int] = []
            while idx < len(order):
                cand_l = max(max_l, len(prompts[order[idx]]["ids"]))
                if batch_indices and (len(batch_indices) + 1) * cand_l > max_tokens_per_batch:
                    break
                batch_indices.append(order[idx])
                max_l = cand_l
                idx += 1

            b_n = len(batch_indices)
            inp = torch.full((b_n, max_l), pad_id, dtype=torch.long)
            mask = torch.zeros((b_n, max_l), dtype=torch.long)
            last_pos = []
            for bi, qi in enumerate(batch_indices):
                ids = prompts[qi]["ids"]
                l_i = len(ids)
                inp[bi, :l_i] = torch.tensor(ids, dtype=torch.long)
                mask[bi, :l_i] = 1
                last_pos.append(l_i - 1)

            inp_d = inp.to(device)
            mask_d = mask.to(device)
            pos_t = torch.tensor(last_pos, dtype=torch.long, device=device)
            b_idx_t = torch.arange(b_n, dtype=torch.long, device=device)
            if can_slice_head:
                h = backbone(input_ids=inp_d, attention_mask=mask_d, use_cache=False).last_hidden_state
                last_logits = lm_head(h[b_idx_t, pos_t, :]).float()
            else:
                out = model(input_ids=inp_d, attention_mask=mask_d, use_cache=False)
                logits = out.logits if hasattr(out, "logits") else out[0]
                last_logits = logits[b_idx_t, pos_t, :].float()

            lp = F.log_softmax(last_logits, dim=-1).cpu()
            for bi, qi in enumerate(batch_indices):
                pr = prompts[qi]
                scores = [float(lp[bi, tid].item()) for tid in pr["target_ids"]]
                pred_raw = max(range(len(scores)), key=lambda c: scores[c])
                pred_norm = max(range(len(scores)), key=lambda c: scores[c] / max(pr["byte_lens"][c], 1))
                gold = pr["gold"]
                if pred_raw == gold:
                    correct_raw += 1
                if pred_norm == gold:
                    correct_norm += 1
                gold_nll_sum += -scores[gold]
                gold_tok_sum += 1

        total = len(prepared)
        acc = 100.0 * correct_raw / max(total, 1)
        acc_norm = 100.0 * correct_norm / max(total, 1)
        primary = acc_norm if prepared[0]["metric"] == "acc_norm" else acc
        gold_ppl = math.exp(min(gold_nll_sum / max(gold_tok_sum, 1), 100.0))
        return {"acc": acc, "acc_norm": acc_norm, "primary": primary, "gold_ppl": gold_ppl, "n": total}

    # General multi-token continuation path with dynamic token-budget batching and sliced lm_head
    flat: list[dict[str, Any]] = []
    for q in prepared:
        flat.extend(q["cands"])
    order = sorted(range(len(flat)), key=lambda i: len(flat[i]["ids"]))

    ll_raw = [0.0] * len(flat)
    cont_toks = [0] * len(flat)
    byte_lens = [0] * len(flat)
    q_c_map = [(flat[i]["q_idx"], flat[i]["c_idx"]) for i in range(len(flat))]

    idx = 0
    while idx < len(order):
        max_l = len(flat[order[idx]]["ids"])
        batch_indices: list[int] = []
        while idx < len(order):
            cand_l = max(max_l, len(flat[order[idx]]["ids"]))
            if batch_indices and (len(batch_indices) + 1) * cand_l > max_tokens_per_batch:
                break
            batch_indices.append(order[idx])
            max_l = cand_l
            idx += 1

        b_n = len(batch_indices)
        inp = torch.full((b_n, max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((b_n, max_l), dtype=torch.long)
        for bi, orig_i in enumerate(batch_indices):
            ids = flat[orig_i]["ids"]
            l_i = len(ids)
            inp[bi, :l_i] = torch.tensor(ids, dtype=torch.long)
            mask[bi, :l_i] = 1

        inp_d = inp.to(device)
        mask_d = mask.to(device)
        if can_slice_head:
            hidden = backbone(input_ids=inp_d, attention_mask=mask_d, use_cache=False).last_hidden_state
            b_sel: list[int] = []
            p_sel: list[int] = []
            t_sel: list[torch.Tensor] = []
            slices_len: list[tuple[int, int, int]] = []
            for bi, orig_i in enumerate(batch_indices):
                rec = flat[orig_i]
                ctx_len = rec["ctx_len"]
                seq_len = len(rec["ids"])
                if seq_len <= ctx_len:
                    slices_len.append((orig_i, 0, rec["byte_len"]))
                    continue
                cnt = seq_len - ctx_len
                b_sel.extend([bi] * cnt)
                p_sel.extend(range(ctx_len - 1, seq_len - 1))
                t_sel.append(inp_d[bi, ctx_len:seq_len])
                slices_len.append((orig_i, cnt, rec["byte_len"]))

            if b_sel:
                h_cat = hidden[torch.tensor(b_sel, device=device), torch.tensor(p_sel, device=device), :]
                t_cat = torch.cat(t_sel, dim=0)
                logits_cat = lm_head(h_cat).float()
                lp_cat = F.log_softmax(logits_cat, dim=-1)
                tok_lps = lp_cat.gather(-1, t_cat.unsqueeze(-1)).squeeze(-1).cpu().tolist()
            else:
                tok_lps = []

            off = 0
            for orig_i, cnt, blen in slices_len:
                if cnt == 0:
                    ll_raw[orig_i] = -1e9
                    cont_toks[orig_i] = 1
                    byte_lens[orig_i] = blen
                else:
                    ll_raw[orig_i] = float(sum(tok_lps[off : off + cnt]))
                    cont_toks[orig_i] = cnt
                    byte_lens[orig_i] = blen
                    off += cnt
        else:
            out = model(input_ids=inp_d, attention_mask=mask_d, use_cache=False)
            logits = out.logits if hasattr(out, "logits") else out[0]
            for bi, orig_i in enumerate(batch_indices):
                rec = flat[orig_i]
                ctx_len = rec["ctx_len"]
                seq_len = len(rec["ids"])
                if seq_len <= ctx_len:
                    ll_raw[orig_i] = -1e9
                    cont_toks[orig_i] = 1
                    byte_lens[orig_i] = rec["byte_len"]
                    continue
                target_ids = inp_d[bi, ctx_len:seq_len]
                pos_logits = logits[bi, ctx_len - 1 : seq_len - 1, :].float()
                lp = F.log_softmax(pos_logits, dim=-1)
                tok_lp = lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                ll_raw[orig_i] = float(tok_lp.sum().item())
                cont_toks[orig_i] = int(target_ids.numel())
                byte_lens[orig_i] = rec["byte_len"]

    # Group back per question
    per_q: list[list[tuple[int, float, int, int]]] = [[] for _ in range(len(prepared))]
    for orig_i, (qi, ci) in enumerate(q_c_map):
        per_q[qi].append((ci, ll_raw[orig_i], byte_lens[orig_i], cont_toks[orig_i]))

    correct_raw = 0
    correct_norm = 0
    gold_nll_sum = 0.0
    gold_tok_sum = 0
    total = len(prepared)

    for qi, q in enumerate(prepared):
        cands = sorted(per_q[qi], key=lambda x: x[0])
        pred_raw = max(cands, key=lambda x: x[1])[0]
        pred_norm = max(cands, key=lambda x: x[1] / max(x[2], 1))[0]
        gold = int(q["gold"])
        if pred_raw == gold:
            correct_raw += 1
        if pred_norm == gold:
            correct_norm += 1
        gold_ll = cands[gold][1]
        gold_tk = cands[gold][3]
        gold_nll_sum += -gold_ll
        gold_tok_sum += gold_tk

    acc = 100.0 * correct_raw / max(total, 1)
    acc_norm = 100.0 * correct_norm / max(total, 1)
    primary = acc_norm if prepared[0]["metric"] == "acc_norm" else acc
    gold_ppl = math.exp(min(gold_nll_sum / max(gold_tok_sum, 1), 100.0))
    return {
        "acc": acc,
        "acc_norm": acc_norm,
        "primary": primary,
        "gold_ppl": gold_ppl,
        "n": total,
    }


# ---------------------------------------------------------------------------
# Model & compressed variant loading (reusing saved autoencoder.pt checkpoints)
# ---------------------------------------------------------------------------

MODELS_META: dict[str, dict[str, Any]] = {
    "qwen0.5b": {
        "hf": "Qwen/Qwen2.5-0.5B",
        "arxiv_dir": "experiments/arxiv_qwen0.5b",
        "fold_dir": "experiments/self_fold_qwen0.5b",
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "fold_best": "3D-Fold-d4-auto-INT4-g64",
    },
    "tinyllama": {
        "hf": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "arxiv_dir": "experiments/arxiv_tinyllama_1.1b",
        "fold_dir": "experiments/self_fold_tinyllama_1.1b",
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "fold_best": "3D-Fold-d4-auto-INT4-g64",
    },
    "qwen1.5b": {
        "hf": "Qwen/Qwen2.5-1.5B",
        "arxiv_dir": "experiments/arxiv_qwen1.5b",
        "fold_dir": "experiments/self_fold_qwen1.5b",
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "fold_best": "3D-Fold-d2-auto-INT4-g64",
    },
    "smollm2": {
        "hf": "HuggingFaceTB/SmolLM2-1.7B",
        "arxiv_dir": "experiments/arxiv_smollm2_1.7b",
        "fold_dir": "experiments/self_fold_smollm2_1.7b",
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "fold_best": "3D-Fold-d2-auto-INT4-g64",
    },
    "qwen3b": {
        "hf": "Qwen/Qwen2.5-3B",
        "arxiv_dir": "experiments/arxiv_qwen3b",
        "fold_dir": "experiments/self_fold_qwen3b",
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "fold_best": "3D-Fold-d4-auto-INT4-g64",
    },
    "phi3.5": {
        "hf": "microsoft/Phi-3.5-mini-instruct",
        "arxiv_dir": "experiments/arxiv_phi3.5_mini",
        "fold_dir": "experiments/self_fold_phi3.5_mini",
        "targets": ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
        "fold_best": "3D-Fold-d4-auto-INT4-g64",
    },
}


def _load_existing_ppl_lookup(arxiv_dir: Path, fold_dir: Path, extra_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for d in [arxiv_dir, fold_dir, extra_dir]:
        if d is None:
            continue
        mp = d / "metrics.json"
        if mp.exists():
            for row in json.loads(mp.read_text()):
                lookup[str(row["name"])] = row
    return lookup


def _load_wikitext2_tokens(tokenizer: Any, max_tokens: int = 65536) -> torch.Tensor:
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x for x in ds["text"] if x and x.strip())
    ids = tokenizer(text, return_tensors="pt")["input_ids"]
    return ids[:, :max_tokens]


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _weighted_stats(stats: dict[str, Any]) -> tuple[float, float]:
    tot_p = sum(s.num_params for s in stats.values())
    tot_b = sum(s.compressed_bits for s in stats.values())
    mean_snr = sum(s.snr_db for s in stats.values()) / max(len(stats), 1)
    return tot_b / max(tot_p, 1), mean_snr


def evaluate_model_methods(
    model_key: str,
    methods: list[str],
    tasks: list[str],
    device: torch.device,
    limit: int | None = None,
    max_tokens_per_batch: int = 2048,
    eval_wiki_ppl: bool = False,
    results_out: Path | None = None,
) -> list[dict[str, Any]]:
    from transformers import AutoTokenizer

    meta = MODELS_META[model_key]
    hf_name = meta["hf"]
    arxiv_dir = ROOT / meta["arxiv_dir"]
    fold_dir = ROOT / meta["fold_dir"]
    rev_dir = ROOT / "experiments/reviewer_qwen0.5b" if model_key == "qwen0.5b" else None
    ppl_lookup = _load_existing_ppl_lookup(arxiv_dir, fold_dir, rev_dir)

    existing_map: dict[tuple[str, str], dict[str, Any]] = {}
    if results_out is not None and results_out.exists():
        for r in json.loads(results_out.read_text()):
            existing_map[(str(r.get("model_key")), str(r.get("method")))] = r

    # Check if any methods actually remain before loading heavy HF weights
    pending_methods = [m for m in methods if (model_key, m) not in existing_map]
    if not pending_methods:
        print(f"\n[Skip] {model_key}: all {len(methods)} methods already in {results_out}", flush=True)
        return [existing_map[(model_key, m)] for m in methods]

    print(f"\n==================== {model_key} ({hf_name}) ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_name)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    prepared_tasks = {t: _prepare_task_records(t, tok, limit=limit) for t in tasks}
    wiki_tokens = _load_wikitext2_tokens(tok, max_tokens=32768) if eval_wiki_ppl else None

    # Load clean FP16 model onto CPU once and snapshot CPU state_dict for fast in-place resets
    base_model = load_hf_model(hf_name, compressed_dir=None, dtype="float16")
    base_sd_cpu = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    base_model.to(device)
    base_model.eval()

    rows: list[dict[str, Any]] = []

    for method in methods:
        if (model_key, method) in existing_map:
            rows.append(existing_map[(model_key, method)])
            print(f"  [Cached] {method}", flush=True)
            continue
        # Restore original FP16 weights cleanly before applying variant
        base_model.load_state_dict(base_sd_cpu, strict=True)
        base_model.to(device)

        bpw = 16.0
        snr_db = float("inf")
        t_prep0 = time.perf_counter()

        if method == "FP16-Reference":
            pass
        elif method == "MXFP4-E2M1-g32":
            st = apply_baseline_quantization(
                base_model,
                {"type": "mxfp", "fmt": "e2m1", "group_size": 32, "target_modules": meta["targets"]},
            )
            bpw, snr_db = _weighted_stats(st)
        elif method == "GroupRTN-INT4-g64":
            st = apply_baseline_quantization(
                base_model,
                {"type": "rtn", "bits": 4, "group_size": 64, "target_modules": meta["targets"]},
            )
            bpw, snr_db = _weighted_stats(st)
        elif method == "GroupRTN-INT4-g128":
            st = apply_baseline_quantization(
                base_model,
                {"type": "rtn", "bits": 4, "group_size": 128, "target_modules": meta["targets"]},
            )
            bpw, snr_db = _weighted_stats(st)
        elif method == "Hadamard-INT4-g64":
            st = apply_baseline_quantization(
                base_model,
                {"type": "hadamard_rtn", "bits": 4, "group_size": 64, "target_modules": meta["targets"]},
            )
            bpw, snr_db = _weighted_stats(st)
        elif method == "GroupRTN-INT3-g128":
            st = apply_baseline_quantization(
                base_model,
                {"type": "rtn", "bits": 3, "group_size": 128, "target_modules": meta["targets"]},
            )
            bpw, snr_db = _weighted_stats(st)
        else:
            # Load saved autoencoder checkpoint (3D-AE or 3D-Fold or reviewer ablation)
            candidates = [
                arxiv_dir / f"{method}_artifacts" / "autoencoder_weights" / "autoencoder.pt",
                fold_dir / f"{method}_artifacts" / "autoencoder_weights" / "autoencoder.pt",
            ]
            if rev_dir is not None:
                candidates.append(rev_dir / f"{method}_artifacts" / "autoencoder_weights" / "autoencoder.pt")
            ckpt_path = next((p for p in candidates if p.exists()), None)
            if ckpt_path is None:
                raise FileNotFoundError(f"Checkpoint not found for {model_key}/{method} in {candidates}")
            ae = _safe_load_ae(ckpt_path, device)
            st = compress_and_dequant_inplace(base_model, ae, verbose=False)
            bpw, snr_db = _weighted_stats(st)
            del ae

        _sync_device(device)
        prep_s = time.perf_counter() - t_prep0

        ref_row = ppl_lookup.get(method, {})
        wiki2_ppl = ref_row.get("ppl")
        c4_ppl = ref_row.get("c4_ppl")
        if wiki_tokens is not None:
            wiki2_ppl = evaluate_perplexity(base_model, wiki_tokens, max_length=1024, stride=512, device=device)

        zs: dict[str, Any] = {}
        t_eval0 = time.perf_counter()
        prim_list = []
        gppl_list = []
        for task in tasks:
            res = score_prepared_task(base_model, prepared_tasks[task], tok, device=device, max_tokens_per_batch=max_tokens_per_batch)
            zs[task] = res
            prim_list.append(res["primary"])
            gppl_list.append(math.log(max(res["gold_ppl"], 1e-6)))
        _sync_device(device)
        eval_s = time.perf_counter() - t_eval0

        avg_acc = sum(prim_list) / max(len(prim_list), 1)
        mean_gold_ppl = math.exp(sum(gppl_list) / max(len(gppl_list), 1))

        rec = {
            "model": hf_name,
            "model_key": model_key,
            "method": method,
            "bpw": bpw,
            "snr_db": None if math.isinf(snr_db) else snr_db,
            "wiki2_ppl": wiki2_ppl,
            "c4_ppl": c4_ppl,
            "zs_avg": avg_acc,
            "zs_gold_ppl_geomean": mean_gold_ppl,
            "tasks": zs,
            "prep_s": prep_s,
            "eval_s": eval_s,
        }
        rows.append(rec)
        task_str = " | ".join(f"{t}={zs[t]['primary']:.2f}%" for t in tasks)
        w2s = f"{wiki2_ppl:.3f}" if wiki2_ppl is not None else "--"
        print(
            f"  {method:26s} | BPW={bpw:5.2f} | SNR={snr_db:5.2f} | Wiki2={w2s:>8s} | "
            f"GoldPPL={mean_gold_ppl:6.2f} | ZS-Avg={avg_acc:5.2f}% | {task_str} ({eval_s:.1f}s)",
            flush=True,
        )
        if results_out is not None:
            # Incremental checkpoint save on every completed method
            existing = json.loads(results_out.read_text()) if results_out.exists() else []
            existing = [
                r for r in existing
                if not (r.get("model_key") == model_key and r.get("method") == method)
            ]
            existing.append(rec)
            results_out.parent.mkdir(parents=True, exist_ok=True)
            results_out.write_text(json.dumps(existing, indent=2))

        if device.type == "mps":
            torch.mps.empty_cache()

    del base_model, base_sd_cpu
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["smoke", "ppl_sweep", "six_models", "all"], default="all")
    ap.add_argument("--models", default="qwen0.5b,tinyllama,qwen1.5b,smollm2,qwen3b,phi3.5")
    ap.add_argument("--methods", default="", help="Optional comma-separated method subset for six_models")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None, help="Optional per-task example cap")
    ap.add_argument("--eval-wiki-ppl", action="store_true")
    ap.add_argument("--out", default="experiments/zeroshot_ppl_study/results.json")
    args = ap.parse_args()

    device = resolve_device(args.device)
    tasks = ["arc_easy", "arc_challenge", "piqa", "winogrande", "boolq", "hellaswag"]
    out_p = ROOT / args.out
    sel_models = [x.strip() for x in args.models.split(",") if x.strip()]
    custom_methods = [x.strip() for x in args.methods.split(",") if x.strip()]

    if args.suite == "smoke":
        evaluate_model_methods(
            "qwen0.5b",
            ["FP16-Reference", "MXFP4-E2M1-g32", "3D-Fold-d4-auto-INT4-g64"],
            tasks, device, limit=args.limit or 200, max_tokens_per_batch=args.max_tokens,
            eval_wiki_ppl=args.eval_wiki_ppl, results_out=out_p,
        )
        return

    all_rows: list[dict[str, Any]] = []
    if args.suite in ("ppl_sweep", "all"):
        ppl_methods = [
            "FP16-Reference",
            "3D-AE-INT8-g64",
            "Hadamard-INT4-g64",
            "3D-Fold-d4-auto-INT4-g64",
            "3D-Fold-d2-auto-INT4-g64",
            "3D-AE-INT4-g64",
            "GroupRTN-INT4-g64",
            "MXFP4-E2M1-g32",
            "3D-AE-INT4-NoCompand",
            "GroupRTN-INT4-g128",
            "3D-AE-INT3-g64",
            "GroupRTN-INT3-g128",
        ]
        all_rows.extend(
            evaluate_model_methods(
                "qwen0.5b", ppl_methods, tasks, device,
                limit=args.limit, max_tokens_per_batch=args.max_tokens,
                eval_wiki_ppl=args.eval_wiki_ppl, results_out=out_p,
            )
        )

    if args.suite in ("six_models", "all"):
        for mk in sel_models:
            fold_best = MODELS_META[mk]["fold_best"]
            methods = (
                [fold_best if m == "fold_best" else m for m in custom_methods]
                if custom_methods
                else [
                    "FP16-Reference",
                    "MXFP4-E2M1-g32",
                    "GroupRTN-INT4-g64",
                    "Hadamard-INT4-g64",
                    "3D-AE-INT4-g64",
                    fold_best,
                ]
            )
            # Avoid duplicating methods already evaluated in ppl_sweep during 'all'
            if args.suite == "all" and mk == "qwen0.5b":
                continue
            all_rows.extend(
                evaluate_model_methods(
                    mk, methods, tasks, device,
                    limit=args.limit, max_tokens_per_batch=args.max_tokens,
                    eval_wiki_ppl=args.eval_wiki_ppl, results_out=out_p,
                )
            )


if __name__ == "__main__":
    main()
