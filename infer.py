"""Load model + autoencoder architecture, call `ae.decode`, place weights into model, and infer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from compress import decode_group_payload, decode_layer_payload
from train import AnyAutoencoder, load_ae_checkpoint, resolve_device


def _get_submodule(root: nn.Module, name: str) -> nn.Module:
    mod = root
    for part in name.split("."):
        mod = getattr(mod, part)
    return mod


def _set_submodule(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


class OnTheFlyDecodedLinear(nn.Module):
    """Memory-saving wrapper that calls `ae.decode` per forward pass without storing FP16 weights."""

    def __init__(self, payload: dict[str, Any], shared_ae: AnyAutoencoder) -> None:
        super().__init__()
        object.__setattr__(self, "_shared_ae", shared_ae)
        self.orig_shape = tuple(payload["orig_shape"])
        self.padded_in = int(payload["padded_in"]) if "padded_in" in payload else None
        self.padded_shape = tuple(payload["padded_shape"]) if "padded_shape" in payload else None
        self.codes_shape = tuple(payload["codes_shape"]) if "codes_shape" in payload else None
        self.latent_bits = int(payload["latent_bits"]) if "latent_bits" in payload else None
        self.scale_group_size = int(payload["scale_group_size"]) if "scale_group_size" in payload else None
        self.fold_axis = payload.get("fold_axis")
        self.pack_meta = payload.get("pack_meta")
        self.group_idx = payload.get("group_idx")
        self.register_buffer("codes", payload["codes"])
        if payload.get("latent_scale") is not None:
            self.register_buffer("latent_scale", payload["latent_scale"])
        else:
            self.latent_scale = None
        if payload["bias"] is not None:
            self.bias = nn.Parameter(payload["bias"].detach().clone(), requires_grad=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ae: AnyAutoencoder = object.__getattribute__(self, "_shared_ae")
        payload: dict[str, Any] = {"codes": self.codes, "orig_shape": self.orig_shape}
        if self.padded_shape is not None:
            payload["padded_shape"] = self.padded_shape
        if self.padded_in is not None:
            payload["padded_in"] = self.padded_in
        if self.codes_shape is not None:
            payload["codes_shape"] = self.codes_shape
        if self.latent_bits is not None:
            payload["latent_bits"] = self.latent_bits
        if self.scale_group_size is not None:
            payload["scale_group_size"] = self.scale_group_size
        if self.fold_axis is not None:
            payload["fold_axis"] = self.fold_axis
        if self.pack_meta is not None:
            payload["pack_meta"] = self.pack_meta
        if self.group_idx is not None:
            payload["group_idx"] = self.group_idx
        if self.latent_scale is not None:
            payload["latent_scale"] = self.latent_scale
        w = decode_layer_payload(payload, ae).to(dtype=x.dtype, device=x.device)
        bias = self.bias.to(dtype=x.dtype, device=x.device) if self.bias is not None else None
        return F.linear(x, w, bias)


class OnTheFlyDecodedGroupProj(nn.Module):
    """On-the-fly 3D cross-layer projection decoder for lazy inference."""

    def __init__(
        self,
        layer_name: str,
        group_payload: dict[str, Any],
        shared_ae: AnyAutoencoder,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_shared_ae", shared_ae)
        self.layer_name = layer_name
        self.layer_names = list(group_payload["layer_names"])
        self.group_idx = group_payload.get("group_idx")
        self.pack_meta = group_payload["pack_meta"]
        self.codes_shape = tuple(group_payload["codes_shape"]) if "codes_shape" in group_payload else None
        self.latent_bits = int(group_payload["latent_bits"]) if "latent_bits" in group_payload else None
        self.scale_group_size = (
            int(group_payload["scale_group_size"]) if "scale_group_size" in group_payload else None
        )
        self.register_buffer("codes", group_payload["codes"])
        if group_payload.get("latent_scale") is not None:
            self.register_buffer("latent_scale", group_payload["latent_scale"])
        else:
            self.latent_scale = None
        bias_t = group_payload.get("biases", {}).get(layer_name)
        if bias_t is not None:
            self.bias = nn.Parameter(bias_t.detach().clone(), requires_grad=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ae = object.__getattribute__(self, "_shared_ae")
        payload: dict[str, Any] = {
            "codes": self.codes,
            "pack_meta": self.pack_meta,
            "layer_names": self.layer_names,
            "group_idx": self.group_idx,
        }
        if self.codes_shape is not None:
            payload["codes_shape"] = self.codes_shape
        if self.latent_bits is not None:
            payload["latent_bits"] = self.latent_bits
        if self.scale_group_size is not None:
            payload["scale_group_size"] = self.scale_group_size
        if self.latent_scale is not None:
            payload["latent_scale"] = self.latent_scale
        w = decode_group_payload(payload, ae)[self.layer_name].to(dtype=x.dtype, device=x.device)
        bias = self.bias.to(dtype=x.dtype, device=x.device) if self.bias is not None else None
        return F.linear(x, w, bias)


def load_trained_autoencoder(artifact_dir: str | Path, device: torch.device) -> AnyAutoencoder:
    """Load the saved 1D, 2D, or 3D autoencoder architecture and trained parameters."""
    return load_ae_checkpoint(Path(artifact_dir) / "autoencoder_weights" / "autoencoder.pt", device)


@torch.no_grad()
def decode_and_place_weights(
    model: nn.Module,
    artifact_dir: str | Path,
    device: str = "auto",
    lazy_dequant: bool = False,
) -> nn.Module:
    """Load compressed weights, decode with `ae.decode`, and place decoded weights into `model`."""
    dev = resolve_device(device)
    art_dir = Path(artifact_dir)
    ae = load_trained_autoencoder(art_dir, device=dev)
    bundle = torch.load(
        art_dir / "compressed_model_weights" / "compressed_weights.pt",
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(bundle["non_linear_state"], strict=False)
    if hasattr(model, "tie_weights"):
        model.tie_weights()

    first = True
    if "compressed_groups" in bundle:
        for _, group_payload in bundle["compressed_groups"].items():
            layer_names = group_payload["layer_names"]
            if lazy_dequant:
                for layer_name in layer_names:
                    wrapper = OnTheFlyDecodedGroupProj(layer_name, group_payload, shared_ae=ae)
                    if first:
                        wrapper.add_module("_shared_ae_ref", ae)
                        first = False
                    _set_submodule(model, layer_name, wrapper)
            else:
                recons = decode_group_payload(group_payload, ae)
                biases = group_payload.get("biases", {})
                for layer_name in layer_names:
                    linear = _get_submodule(model, layer_name)
                    w_decoded = recons[layer_name].to(dtype=linear.weight.dtype)
                    linear.weight.data.copy_(w_decoded.to(linear.weight.device))
                    if biases.get(layer_name) is not None and linear.bias is not None:
                        linear.bias.data.copy_(biases[layer_name].to(dtype=linear.bias.dtype, device=linear.bias.device))

    if lazy_dequant:
        for layer_name, payload in bundle["compressed_layers"].items():
            wrapper = OnTheFlyDecodedLinear(payload, shared_ae=ae)
            if first:
                # Attach AE to one wrapper (not parent nn.Sequential) so model.to(dev) still moves it.
                wrapper.add_module("_shared_ae_ref", ae)
                first = False
            _set_submodule(model, layer_name, wrapper)
    else:
        for layer_name, payload in bundle["compressed_layers"].items():
            linear = _get_submodule(model, layer_name)
            w_decoded = decode_layer_payload(payload, ae).to(dtype=linear.weight.dtype)
            linear.weight.data.copy_(w_decoded.to(linear.weight.device))
            if payload["bias"] is not None and linear.bias is not None:
                linear.bias.data.copy_(payload["bias"].to(dtype=linear.bias.dtype, device=linear.bias.device))

    model.to(dev)
    model.eval()
    return model


def load_model_for_inference(
    artifact_dir: str | Path,
    device: str = "auto",
    dtype: str = "float16",
    lazy_dequant: bool = False,
) -> tuple[nn.Module, Any]:
    """Load HF model architecture + AE, decode weights into the model, and return (model, tokenizer)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    comp_dir = Path(artifact_dir) / "compressed_model_weights"
    hf_config = AutoConfig.from_pretrained(comp_dir / "hf_config")
    tokenizer = AutoTokenizer.from_pretrained(comp_dir / "hf_tokenizer")

    torch_dtype = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_config(hf_config, torch_dtype=torch_dtype)
    model = decode_and_place_weights(model, artifact_dir, device=device, lazy_dequant=lazy_dequant)
    return model, tokenizer


@torch.no_grad()
def generate_response(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 128,
    device: str = "auto",
) -> str:
    """Run deterministic inference on the decoded model."""
    dev = resolve_device(device)
    enc = tokenizer(prompt, return_tensors="pt")
    input_ids = enc["input_ids"].to(dev)
    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
    }
    if "attention_mask" in enc:
        gen_kwargs["attention_mask"] = enc["attention_mask"].to(dev)
    if getattr(tokenizer, "pad_token_id", None) is not None:
        gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
    elif getattr(tokenizer, "eos_token_id", None) is not None:
        gen_kwargs["pad_token_id"] = tokenizer.eos_token_id

    out_ids = model.generate(**gen_kwargs)[0][input_ids.shape[1] :]
    text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    if not text:
        raw = tokenizer.decode(out_ids, skip_special_tokens=False)
        return f"<empty after stripping special/whitespace tokens; raw ({len(out_ids)} tok): {raw!r}>"
    return text
