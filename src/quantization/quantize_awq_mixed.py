#!/usr/bin/env python3
"""AWQ (W4A16) + sensitive-layer mixed precision (W8A16/BF16) + INT8 KV cache evaluation.

Supports aligned Sim-to-Device quantization granularities:
  - `lpbq`: Qualcomm Low-Power Block Quantization (FP32/FP16 per-channel scale x INT4 per-block sub-scale 1..16),
    matching QAIRT 2.48.1 `QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION`.
  - `per_row`: Whole-row symmetric per-output-channel quantization,
    matching QNN `--use_per_row_quantization`.
  - `groupwise`: Standard FP32 per-block group quantization (for ablation comparison).

Uses true matmul output MSE `||X W^T - X W_q^T||_2^2` over real calibration activations (with clean
diagonal-approximation fallback when only 1D activation means are provided), and exports searched
per-layer ONNX-foldable AWQ scales (`attn_qkv`, `mlp_gate_up`, `mlp_down`) for `export_plkv_llm.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.paths import PROJECT_ROOT as ROOT
from src.common.referring_utils import (
    IMG_CONTEXT_TOKEN,
    build_chat_prompt,
    compress_visual_tokens,
    compute_iou,
    generate_bbox_from_vlm,
    load_jsonl,
    preprocess_image,
)

VALID_GRANULARITIES = ("lpbq", "per_row", "groupwise")
DEFAULT_ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def quantize_weight_per_row(w: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Fake-quantize weight [out_features, in_features] with whole-row symmetric quantization.

    Matches QNN `--use_per_row_quantization` (MatMul/FC per-output-channel symmetric scale).
    """
    w_f = w.float()
    qmax = (1 << (bits - 1)) - 1
    scale = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / float(qmax)
    w_q = torch.clamp(torch.round(w_f / scale), -qmax, qmax) * scale
    return w_q.to(dtype=w.dtype)


def quantize_weight_groupwise(w: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    """Fake-quantize weight [out_features, in_features] with FP32 group-wise symmetric quantization."""
    orig_shape = w.shape
    out_f, in_f = orig_shape
    pad = (group_size - (in_f % group_size)) % group_size
    if pad > 0:
        w_pad = torch.nn.functional.pad(w, (0, pad))
    else:
        w_pad = w
    w_grp = w_pad.reshape(out_f, -1, group_size).float()
    qmax = (1 << (bits - 1)) - 1
    scale = w_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / float(qmax)
    w_q = torch.clamp(torch.round(w_grp / scale), -qmax, qmax) * scale
    w_rec = w_q.reshape(out_f, -1)[:, :in_f].to(dtype=w.dtype)
    return w_rec


def compute_lpbq_encoding(
    w: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    expanded_bits: int = 8,
) -> dict[str, Any]:
    """Compute Qualcomm LPBQ (`QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION`) encoding parameters.

    For each output channel c and block b along `in_features`:
      1. Ideal block float scale: s_{c,b} = max(|W_{c,b}|) / (2^(bits-1) - 1)
      2. Per-channel float scale: S_c = max_b(s_{c,b}) / M, where M = 2^(expanded_bits - bits) (= 16 for 4->8)
      3. Integer block sub-scale: k_{c,b} = clamp(round(s_{c,b} / S_c), 1, M)
      4. Effective block scale:   s_hat_{c,b} = S_c * k_{c,b}

    Verified bit-exact (max_abs_diff == 0.0) against QAIRT 2.48.1 `qnn-onnx-converter --export_format dlc`.
    """
    if expanded_bits <= bits:
        raise ValueError(f"expanded_bits ({expanded_bits}) must be > bits ({bits}) for LPBQ")
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    w_pad = torch.nn.functional.pad(w.float(), (0, pad)) if pad > 0 else w.float()
    num_blocks = w_pad.shape[1] // group_size
    w_grp = w_pad.reshape(out_f, num_blocks, group_size)

    qmax = float((1 << (bits - 1)) - 1)
    int_scale_max = float(1 << (expanded_bits - bits))

    block_scales = w_grp.abs().amax(dim=-1).clamp(min=1e-8) / qmax  # [out_f, num_blocks]
    ch_scale = (block_scales.amax(dim=-1) / int_scale_max).clamp(min=1e-10)  # [out_f]
    per_block_int_scale = torch.clamp(
        torch.round(block_scales / ch_scale.unsqueeze(-1)), 1.0, int_scale_max
    ).to(torch.int32)  # [out_f, num_blocks]
    eff_scale = ch_scale.unsqueeze(-1) * per_block_int_scale.float()  # [out_f, num_blocks]

    return {
        "ch_scale": ch_scale,
        "per_block_int_scale": per_block_int_scale,
        "eff_scale": eff_scale,
        "block_size": group_size,
        "num_blocks": num_blocks,
        "bits": bits,
        "expanded_bits": expanded_bits,
        "pad": pad,
    }


def quantize_weight_lpbq(
    w: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    expanded_bits: int = 8,
) -> torch.Tensor:
    """Fake-quantize weight [out_features, in_features] using exact Qualcomm LPBQ math."""
    out_f, in_f = w.shape
    enc = compute_lpbq_encoding(w, bits=bits, group_size=group_size, expanded_bits=expanded_bits)
    pad = enc["pad"]
    w_pad = torch.nn.functional.pad(w.float(), (0, pad)) if pad > 0 else w.float()
    w_grp = w_pad.reshape(out_f, enc["num_blocks"], group_size)
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    eff_scale = enc["eff_scale"].unsqueeze(-1)
    w_q = torch.clamp(torch.round(w_grp / eff_scale), qmin, qmax) * eff_scale
    return w_q.reshape(out_f, -1)[:, :in_f].to(dtype=w.dtype)


def quantize_weight(
    w: torch.Tensor,
    bits: int = 4,
    granularity: str = "lpbq",
    group_size: int = 128,
    expanded_bits: int = 8,
) -> torch.Tensor:
    """Unified weight fake-quantizer matching QNN deployment granularity.

    - `per_row`: symmetric per-output-channel quantization (all bitwidths).
    - `lpbq`: Qualcomm LPBQ (W4->INT8 blockwise expansion) for 4-bit weights; per-row symmetric for 8-bit weights
      (matching `compile_qnn_sm8850.py` mixed W4-LPBQ + W8-per-row overrides).
    - `groupwise`: FP32 blockwise quantization for all bitwidths.
    """
    if granularity not in VALID_GRANULARITIES:
        raise ValueError(f"Unsupported granularity '{granularity}'. Choose from {VALID_GRANULARITIES}.")
    if granularity == "per_row":
        return quantize_weight_per_row(w, bits=bits)
    if granularity == "lpbq":
        if bits < 8:
            return quantize_weight_lpbq(w, bits=bits, group_size=group_size, expanded_bits=expanded_bits)
        return quantize_weight_per_row(w, bits=bits)
    return quantize_weight_groupwise(w, bits=bits, group_size=group_size)


def _compute_candidate_scale(
    act_mean_abs: torch.Tensor,
    alpha: float,
    scale_clamp: tuple[float, float] = (0.2, 5.0),
    norm_weight: torch.Tensor | None = None,
    max_rmsnorm_abs: float | None = 32.0,
) -> torch.Tensor:
    if alpha <= 0.0:
        return torch.ones_like(act_mean_abs, dtype=torch.float32)
    s = act_mean_abs.float().clamp(min=1e-4).pow(alpha)
    s = s / torch.sqrt(s.max() * s.min()).clamp(min=1e-6)
    s = s.clamp(min=scale_clamp[0], max=scale_clamp[1])
    if norm_weight is not None and max_rmsnorm_abs is not None and max_rmsnorm_abs > 0:
        min_safe_s = norm_weight.to(device=s.device, dtype=torch.float32).abs() / float(max_rmsnorm_abs)
        s = torch.maximum(s, min_safe_s)
    return s


def search_awq_group_scales(
    weights: Sequence[torch.Tensor],
    act_mean_abs: torch.Tensor,
    act_samples: torch.Tensor | None = None,
    bits: int = 4,
    granularity: str = "lpbq",
    group_size: int = 128,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    scale_clamp: tuple[float, float] = (0.2, 5.0),
    norm_weight: torch.Tensor | None = None,
    max_rmsnorm_abs: float | None = 32.0,
) -> dict[str, Any]:
    """Search one shared AWQ channel scale vector across a group of projections using true output MSE.

    Minimizes sum_j mean((X W_j^T - X W_{j,q}(s)^T)^2) when batched calibration activations `act_samples`
    ([N_tokens, in_features]) are provided; cleanly falls back to diagonal proxy `((W - Wq) * act_mean)^2`
    if `act_samples is None`.
    """
    if not weights:
        raise ValueError("weights must be non-empty")
    device = weights[0].device
    act = act_mean_abs.to(device=device, dtype=torch.float32).clamp(min=1e-6)
    ws_f = [w.to(device=device, dtype=torch.float32) for w in weights]

    use_true_mse = act_samples is not None and act_samples.numel() > 0
    if use_true_mse:
        x_f = act_samples.to(device=device, dtype=torch.float32)
        if x_f.ndim > 2:
            x_f = x_f.reshape(-1, x_f.shape[-1])
        y_refs = [x_f @ w_f.t() for w_f in ws_f]
        objective = "true_output_mse"
    else:
        x_f = None
        y_refs = None
        objective = "diagonal_fallback"

    best_err = float("inf")
    base_err = float("inf")
    best_alpha = 0.0
    best_scales = torch.ones_like(act)
    best_weights_q: list[torch.Tensor] = []

    for alpha in alpha_grid:
        s = _compute_candidate_scale(
            act,
            alpha=float(alpha),
            scale_clamp=scale_clamp,
            norm_weight=norm_weight,
            max_rmsnorm_abs=max_rmsnorm_abs,
        )
        total_err = 0.0
        cand_ws: list[torch.Tensor] = []
        for idx, w_f in enumerate(ws_f):
            if float(alpha) == 0.0:
                w_rec = quantize_weight(w_f, bits=bits, granularity=granularity, group_size=group_size)
            else:
                w_scaled = w_f * s.unsqueeze(0)
                w_q_scaled = quantize_weight(w_scaled, bits=bits, granularity=granularity, group_size=group_size)
                w_rec = w_q_scaled / s.unsqueeze(0)
            cand_ws.append(w_rec)
            if use_true_mse:
                y_hat = x_f @ w_rec.t()
                total_err += (y_hat - y_refs[idx]).pow(2).mean().item()
            else:
                total_err += ((w_f - w_rec) * act.unsqueeze(0)).pow(2).mean().item()
        total_err /= len(ws_f)
        if float(alpha) == 0.0:
            base_err = total_err
        if total_err < best_err:
            best_err = total_err
            best_alpha = float(alpha)
            best_scales = s.detach().clone()
            best_weights_q = [w_rec.to(dtype=orig.dtype) for w_rec, orig in zip(cand_ws, weights)]

    return {
        "weights_q": best_weights_q,
        "best_alpha": best_alpha,
        "best_scales": best_scales.cpu(),
        "best_mse": best_err,
        "base_mse": base_err,
        "mse_reduction_ratio": (base_err - best_err) / max(base_err, 1e-12),
        "objective": objective,
        "granularity": granularity,
        "group_size": group_size,
    }


def search_awq_scales_true_mse(
    w: torch.Tensor,
    act_mean_abs: torch.Tensor,
    act_samples: torch.Tensor | None = None,
    bits: int = 4,
    granularity: str = "lpbq",
    group_size: int = 128,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    scale_clamp: tuple[float, float] = (0.2, 5.0),
) -> dict[str, Any]:
    """Search AWQ scales for a single Linear layer using true output MSE (with diagonal fallback)."""
    res = search_awq_group_scales(
        [w],
        act_mean_abs=act_mean_abs,
        act_samples=act_samples,
        bits=bits,
        granularity=granularity,
        group_size=group_size,
        alpha_grid=alpha_grid,
        scale_clamp=scale_clamp,
        norm_weight=None,
        max_rmsnorm_abs=None,
    )
    res["weight_q"] = res.pop("weights_q")[0]
    return res


def awq_fake_quant_weight(
    w: torch.Tensor,
    act_mean_abs: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    act_samples: torch.Tensor | None = None,
    granularity: str = "lpbq",
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    scale_clamp: tuple[float, float] = (0.2, 5.0),
) -> torch.Tensor:
    """AWQ per-channel salience scaling via grid search minimizing true output MSE (or diagonal fallback)."""
    res = search_awq_scales_true_mse(
        w,
        act_mean_abs=act_mean_abs,
        act_samples=act_samples,
        bits=bits,
        granularity=granularity,
        group_size=group_size,
        alpha_grid=alpha_grid,
        scale_clamp=scale_clamp,
    )
    return res["weight_q"]


def _get_layer_proj(layer: nn.Module, proj_name: str) -> nn.Linear:
    """Resolve projection module on either HF Qwen3DecoderLayer or StaticQwen3Layer."""
    if hasattr(layer, proj_name):
        return getattr(layer, proj_name)
    if proj_name in ("q_proj", "k_proj", "v_proj", "o_proj") and hasattr(layer, "self_attn"):
        return getattr(layer.self_attn, proj_name)
    if proj_name in ("gate_proj", "up_proj", "down_proj") and hasattr(layer, "mlp"):
        return getattr(layer.mlp, proj_name)
    raise AttributeError(f"Cannot locate projection '{proj_name}' on {type(layer).__name__}")


def search_layer_foldable_awq_scales(
    layers: Sequence[nn.Module],
    act_stats: dict[str, torch.Tensor],
    act_samples: dict[str, torch.Tensor] | None = None,
    bits: int = 4,
    granularity: str = "lpbq",
    group_size: int = 128,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    scale_clamp: tuple[float, float] = (0.2, 5.0),
    max_rmsnorm_abs: float | None = 32.0,
    layer_prefix: str = "model.layers",
) -> dict[str, Any]:
    """Jointly search ONNX-foldable AWQ scales per layer (`attn_qkv`, `mlp_gate_up`, `mlp_down`).

    The returned artifact can be directly consumed by `export_plkv_llm.py` via `--awq-scales`,
    replacing hardcoded `alpha=0.4` with exact searched per-layer/per-group scales including
    lossless `down_proj -> up_proj` SwiGLU folding.
    """
    act_samples = act_samples or {}
    layers_out: dict[str, Any] = {}
    objective_seen = set()

    def _resolve_key(li: int, subpaths: Sequence[str]) -> str | None:
        for sp in subpaths:
            for cand in (f"{layer_prefix}.{li}.{sp}", f"layers.{li}.{sp}", sp):
                if cand in act_stats:
                    return cand
        return None

    for li, layer in enumerate(layers):
        layer_entry: dict[str, Any] = {}

        # 1. Shared input_layernorm -> q/k/v_proj
        q_key = _resolve_key(li, ("self_attn.q_proj", "q_proj"))
        if q_key is not None:
            q_w = _get_layer_proj(layer, "q_proj").weight.data
            k_w = _get_layer_proj(layer, "k_proj").weight.data
            v_w = _get_layer_proj(layer, "v_proj").weight.data
            in_norm = getattr(layer, "input_layernorm", None)
            in_norm_w = in_norm.weight.data if in_norm is not None else None
            r = search_awq_group_scales(
                [q_w, k_w, v_w],
                act_mean_abs=act_stats[q_key],
                act_samples=act_samples.get(q_key),
                bits=bits,
                granularity=granularity,
                group_size=group_size,
                alpha_grid=alpha_grid,
                scale_clamp=scale_clamp,
                norm_weight=in_norm_w,
                max_rmsnorm_abs=max_rmsnorm_abs,
            )
            objective_seen.add(r["objective"])
            layer_entry["attn_qkv"] = {
                "alpha": r["best_alpha"],
                "base_mse": round(r["base_mse"], 8),
                "best_mse": round(r["best_mse"], 8),
                "mse_reduction_ratio": round(r["mse_reduction_ratio"], 6),
                "objective": r["objective"],
                "scales": [round(float(x), 6) for x in r["best_scales"].tolist()],
            }

        # 2. Shared post_attention_layernorm -> gate_proj/up_proj
        g_key = _resolve_key(li, ("mlp.gate_proj", "gate_proj"))
        if g_key is not None:
            g_w = _get_layer_proj(layer, "gate_proj").weight.data
            u_w = _get_layer_proj(layer, "up_proj").weight.data
            post_norm = getattr(layer, "post_attention_layernorm", None)
            post_norm_w = post_norm.weight.data if post_norm is not None else None
            r = search_awq_group_scales(
                [g_w, u_w],
                act_mean_abs=act_stats[g_key],
                act_samples=act_samples.get(g_key),
                bits=bits,
                granularity=granularity,
                group_size=group_size,
                alpha_grid=alpha_grid,
                scale_clamp=scale_clamp,
                norm_weight=post_norm_w,
                max_rmsnorm_abs=max_rmsnorm_abs,
            )
            objective_seen.add(r["objective"])
            layer_entry["mlp_gate_up"] = {
                "alpha": r["best_alpha"],
                "base_mse": round(r["base_mse"], 8),
                "best_mse": round(r["best_mse"], 8),
                "mse_reduction_ratio": round(r["mse_reduction_ratio"], 6),
                "objective": r["objective"],
                "scales": [round(float(x), 6) for x in r["best_scales"].tolist()],
            }

        # 3. SwiGLU lossless down_proj -> up_proj folding (does NOT touch RMSNorm!)
        d_key = _resolve_key(li, ("mlp.down_proj", "down_proj"))
        if d_key is not None:
            d_w = _get_layer_proj(layer, "down_proj").weight.data
            r = search_awq_group_scales(
                [d_w],
                act_mean_abs=act_stats[d_key],
                act_samples=act_samples.get(d_key),
                bits=bits,
                granularity=granularity,
                group_size=group_size,
                alpha_grid=alpha_grid,
                scale_clamp=scale_clamp,
                norm_weight=None,
                max_rmsnorm_abs=None,
            )
            objective_seen.add(r["objective"])
            layer_entry["mlp_down"] = {
                "alpha": r["best_alpha"],
                "base_mse": round(r["base_mse"], 8),
                "best_mse": round(r["best_mse"], 8),
                "mse_reduction_ratio": round(r["mse_reduction_ratio"], 6),
                "objective": r["objective"],
                "scales": [round(float(x), 6) for x in r["best_scales"].tolist()],
            }

        layers_out[str(li)] = layer_entry

    return {
        "schema_version": "2.0",
        "quant_granularity": granularity,
        "group_size": group_size,
        "bits": bits,
        "scale_clamp": list(scale_clamp),
        "max_rmsnorm_abs": max_rmsnorm_abs,
        "objectives": sorted(objective_seen),
        "num_layers": len(layers_out),
        "layers": layers_out,
    }


def save_awq_scales_artifact(
    payload: dict[str, Any],
    json_path: Path,
    pt_path: Path | None = None,
) -> None:
    """Persist searched AWQ scales to JSON (and optionally compact float32 `.pt` tensors)."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if pt_path is not None:
        pt_payload = {k: v for k, v in payload.items() if k != "layers"}
        pt_layers: dict[str, Any] = {}
        for li, entry in payload.get("layers", {}).items():
            pt_entry = {}
            for grp, info in entry.items():
                pt_entry[grp] = {
                    **{k: v for k, v in info.items() if k != "scales"},
                    "scales": torch.tensor(info["scales"], dtype=torch.float32),
                }
            pt_layers[li] = pt_entry
        pt_payload["layers"] = pt_layers
        pt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pt_payload, str(pt_path))


@torch.inference_mode()
def collect_calibration_activations(
    model,
    tokenizer,
    calib_rows: list[dict],
    token_budget: int,
    device: str,
    max_calib: int = 32,
    max_tokens_per_layer: int = 256,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Collect per-channel mean(|X|) AND batched activation samples X for true output-MSE AWQ search."""
    act_sums: dict[str, torch.Tensor] = {}
    act_counts: dict[str, int] = defaultdict(int)
    act_chunks: dict[str, list[torch.Tensor]] = defaultdict(list)
    handles = []

    n_samples = min(max_calib, len(calib_rows))
    tokens_per_sample = max(4, (max_tokens_per_layer + max(1, n_samples) - 1) // max(1, n_samples))

    def make_hook(name: str):
        def hook(_mod, inp):
            x = inp[0].detach().float()
            x_flat = x.reshape(-1, x.shape[-1])
            mean_abs = x_flat.abs().mean(dim=0).cpu()
            if name not in act_sums:
                act_sums[name] = mean_abs
            else:
                act_sums[name] += mean_abs
            act_counts[name] += 1

            # Evenly subsample tokens across the sequence (captures BOS, visual tokens, and text query)
            n_tok = x_flat.shape[0]
            if n_tok > tokens_per_sample:
                idxs = torch.linspace(0, n_tok - 1, steps=tokens_per_sample, device=x_flat.device).long()
                sub = x_flat.index_select(0, idxs)
            else:
                sub = x_flat
            act_chunks[name].append(sub.to(dtype=torch.float16).cpu())

        return hook

    for name, mod in model.language_model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            handles.append(mod.register_forward_pre_hook(make_hook(name)))

    img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    for row in calib_rows[:n_samples]:
        prompt = build_chat_prompt(tokenizer, row["prompt"], token_budget)
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        pixel_values = preprocess_image(row["image_path"]).to(device=device, dtype=torch.bfloat16)
        visual_embeds = compress_visual_tokens(
            model.extract_feature(pixel_values), token_budget=token_budget
        ).to(dtype=torch.bfloat16)
        inputs_embeds = model.language_model.get_input_embeddings()(input_ids).clone()
        inputs_embeds[input_ids == img_ctx_id] = visual_embeds.reshape(-1, inputs_embeds.shape[-1])
        model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=torch.ones_like(input_ids, device=device),
            use_cache=False,
        )

    for h in handles:
        h.remove()

    act_stats = {k: v / max(1, act_counts[k]) for k, v in act_sums.items()}
    act_samples = {}
    for k, chunks in act_chunks.items():
        cat = torch.cat(chunks, dim=0)
        if cat.shape[0] > max_tokens_per_layer:
            idxs = torch.linspace(0, cat.shape[0] - 1, steps=max_tokens_per_layer).long()
            cat = cat.index_select(0, idxs)
        act_samples[k] = cat
    return act_stats, act_samples


@torch.inference_mode()
def collect_activation_stats(
    model,
    tokenizer,
    calib_rows: list[dict],
    token_budget: int,
    device: str,
    max_calib: int = 32,
) -> dict[str, torch.Tensor]:
    """Backward-compatible wrapper returning per-input-channel mean(|X|) for all Linear layers."""
    act_stats, _ = collect_calibration_activations(
        model, tokenizer, calib_rows, token_budget, device, max_calib=max_calib, max_tokens_per_layer=64
    )
    return act_stats


def rank_sensitive_layers(
    model,
    act_stats: dict[str, torch.Tensor],
    top_k: int = 16,
    act_samples: dict[str, torch.Tensor] | None = None,
    granularity: str = "lpbq",
    group_size: int = 128,
) -> list[dict]:
    """Rank linear layers by AWQ W4A16 true output-MSE sensitivity (with diagonal fallback)."""
    act_samples = act_samples or {}
    scores = []
    for name, mod in model.language_model.named_modules():
        if not isinstance(mod, nn.Linear) or name not in act_stats:
            continue
        w = mod.weight.data
        res = search_awq_scales_true_mse(
            w,
            act_mean_abs=act_stats[name],
            act_samples=act_samples.get(name),
            bits=4,
            granularity=granularity,
            group_size=group_size,
        )
        scores.append(
            {
                "layer": name,
                "output_mse": round(res["best_mse"], 8),
                "weighted_mse": round(res["best_mse"], 8),
                "best_alpha": res["best_alpha"],
                "objective": res["objective"],
                "granularity": granularity,
            }
        )
    scores.sort(key=lambda x: x["output_mse"], reverse=True)
    return scores[:top_k]


def apply_weight_quantization(
    model,
    orig_weights: dict[str, torch.Tensor],
    act_stats: dict[str, torch.Tensor],
    mode: str,
    sensitive_set: set[str],
    act_samples: dict[str, torch.Tensor] | None = None,
    granularity: str = "lpbq",
    group_size: int = 128,
) -> dict:
    """Restore BF16 weights and apply requested quantization scheme with aligned granularity."""
    act_samples = act_samples or {}
    counts = {"w4a16": 0, "w8a16": 0, "bf16": 0}
    for name, mod in model.language_model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        w_orig = orig_weights[name].to(device=mod.weight.device, dtype=mod.weight.dtype)
        if mode == "bf16":
            mod.weight.data.copy_(w_orig)
            counts["bf16"] += 1
        elif mode == "naive_w4a16":
            if "lm_head" in name:
                mod.weight.data.copy_(w_orig)
                counts["bf16"] += 1
            else:
                mod.weight.data.copy_(
                    quantize_weight(w_orig, bits=4, granularity=granularity, group_size=group_size)
                )
                counts["w4a16"] += 1
        elif mode == "awq_mixed":
            if "lm_head" in name:
                mod.weight.data.copy_(w_orig)
                counts["bf16"] += 1
            elif name in sensitive_set:
                mod.weight.data.copy_(
                    quantize_weight(w_orig, bits=8, granularity=granularity, group_size=group_size)
                )
                counts["w8a16"] += 1
            elif name in act_stats:
                mod.weight.data.copy_(
                    awq_fake_quant_weight(
                        w_orig,
                        act_stats[name],
                        bits=4,
                        group_size=group_size,
                        act_samples=act_samples.get(name),
                        granularity=granularity,
                    )
                )
                counts["w4a16"] += 1
            else:
                mod.weight.data.copy_(
                    quantize_weight(w_orig, bits=4, granularity=granularity, group_size=group_size)
                )
                counts["w4a16"] += 1
    return counts


class Int8KVCacheHooks:
    """Simulates symmetric INT8 KV Cache quantization in self-attention (with optional BOS slot decoupling)."""

    def __init__(self, model, decouple_bos_slot: bool = False) -> None:
        self.handles = []
        self.decouple_bos_slot = decouple_bos_slot
        for layer in model.language_model.model.layers:
            attn = layer.self_attn
            self.handles.append(attn.k_proj.register_forward_hook(self._quant_hook))
            self.handles.append(attn.v_proj.register_forward_hook(self._quant_hook))

    def _quant_hook(self, _mod, _inp, out: torch.Tensor) -> torch.Tensor:
        x = out.float()
        if self.decouple_bos_slot and x.ndim == 3 and x.shape[1] > 1:
            # Keep BOS slot 0 at high precision (A16/FP32) and quantize normal tokens 1..T with decoupled scale
            normal = x[:, 1:, :]
            scale = normal.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            normal_q = torch.clamp(torch.round(normal / scale), -127, 127) * scale
            out_q = torch.cat([x[:, :1, :], normal_q], dim=1)
            return out_q.to(dtype=out.dtype)
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.clamp(torch.round(x / scale), -127, 127) * scale
        return q.to(dtype=out.dtype)

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def eval_referring(model, tokenizer, test_rows: list[dict], token_budget: int, device: str) -> dict:
    ious = []
    acc05 = 0
    parsed = 0
    lat_ms = []
    for row in test_rows:
        t0 = time.perf_counter()
        _, pred = generate_bbox_from_vlm(
            model, tokenizer, row["image_path"], row["query"], token_budget=token_budget, device=device
        )
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if pred is not None:
            parsed += 1
            iou = compute_iou(pred, row["bbox_xyxy_norm1000"])
        else:
            iou = 0.0
        ious.append(iou)
        if iou >= 0.5:
            acc05 += 1
    n = max(1, len(test_rows))
    return {
        "num_samples": len(test_rows),
        "acc_at_0_5": round(acc05 / n, 4),
        "mean_iou": round(sum(ious) / n, 4),
        "parse_rate": round(parsed / n, 4),
        "avg_latency_ms": round(sum(lat_ms) / n, 2),
    }


def main() -> None:
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(
        description="Aligned AWQ + Mixed Precision evaluation and ONNX-foldable scale search."
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(ROOT / "models" / "finetuned" / "internvl3_5-2b-referring-tb256"),
    )
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument("--max-eval", type=int, default=80)
    parser.add_argument("--max-calib", type=int, default=32)
    parser.add_argument("--max-calib-tokens", type=int, default=256)
    parser.add_argument("--sensitive-top-k", type=int, default=20)
    parser.add_argument(
        "--quant-granularity",
        type=str,
        choices=VALID_GRANULARITIES,
        default="lpbq",
        help="Weight quantization granularity aligned with QNN compile (`lpbq` or `per_row`, or `groupwise` ablation).",
    )
    parser.add_argument("--group-size", type=int, default=128, help="Block/group size for LPBQ or groupwise W4.")
    parser.add_argument(
        "--decouple-bos-kv",
        action="store_true",
        help="Simulate decoupled high-precision BOS KV slot 0 during INT8 KV cache evaluation.",
    )
    parser.add_argument(
        "--save-awq-scales",
        type=str,
        default=str(ROOT / "results" / "quantization" / "awq_scales.json"),
        help="Output JSON path for searched ONNX-foldable AWQ scales (consumable by export_plkv_llm.py).",
    )
    parser.add_argument(
        "--save-awq-scales-pt",
        type=str,
        default="",
        help="Optional .pt path for float32 tensor AWQ scale artifact.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "results" / "quantization"),
        help="Output directory for sensitive_layers.json and awq_mixed_eval.json.",
    )
    parser.add_argument(
        "--calib-jsonl",
        type=str,
        default=str(ROOT / "data" / "referring" / "calib.jsonl"),
        help="Calibration JSONL path.",
    )
    parser.add_argument(
        "--test-jsonl",
        type=str,
        default=str(ROOT / "data" / "referring" / "test.jsonl"),
        help="Evaluation JSONL path.",
    )
    parser.add_argument("--skip-eval", action="store_true", help="Only search & export AWQ scales + sensitive layers.")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    calib_rows = load_jsonl(Path(args.calib_jsonl))
    test_rows = load_jsonl(Path(args.test_jsonl))[: args.max_eval]

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, trust_remote_code=True, use_fast=False, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
        use_flash_attn=False,
    ).eval().to(args.device)

    orig_weights = {
        name: mod.weight.data.detach().cpu().clone()
        for name, mod in model.language_model.named_modules()
        if isinstance(mod, nn.Linear)
    }

    print(
        f"Collecting AWQ calibration activations (max_calib={args.max_calib}, "
        f"granularity={args.quant_granularity}, group_size={args.group_size})...",
        flush=True,
    )
    act_stats, act_samples = collect_calibration_activations(
        model,
        tokenizer,
        calib_rows,
        args.token_budget,
        args.device,
        max_calib=args.max_calib,
        max_tokens_per_layer=args.max_calib_tokens,
    )

    print("Searching ONNX-foldable AWQ scales via true output MSE (attn_qkv, mlp_gate_up, mlp_down)...", flush=True)
    awq_scales_payload = search_layer_foldable_awq_scales(
        model.language_model.model.layers,
        act_stats=act_stats,
        act_samples=act_samples,
        bits=4,
        granularity=args.quant_granularity,
        group_size=args.group_size,
    )
    pt_path = Path(args.save_awq_scales_pt) if args.save_awq_scales_pt else None
    save_awq_scales_artifact(awq_scales_payload, Path(args.save_awq_scales), pt_path=pt_path)
    print(f"Saved ONNX-foldable AWQ scales to {args.save_awq_scales}", flush=True)

    sensitive = rank_sensitive_layers(
        model,
        act_stats,
        top_k=args.sensitive_top_k,
        act_samples=act_samples,
        granularity=args.quant_granularity,
        group_size=args.group_size,
    )
    sensitive_names = {s["layer"] for s in sensitive}
    for must_keep in ["model.layers.0.mlp.down_proj", "model.layers.27.mlp.down_proj"]:
        if must_keep in orig_weights:
            sensitive_names.add(must_keep)

    (out_dir / "sensitive_layers.json").write_text(
        json.dumps(
            {
                "quant_granularity": args.quant_granularity,
                "group_size": args.group_size,
                "objective": "true_output_mse",
                "top_sensitive": sensitive,
                "protected_w8a16": sorted(sensitive_names),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if args.skip_eval:
        print("Skipping referring evaluation (--skip-eval).", flush=True)
        return

    results = {}
    for label, mode, use_int8_kv in [
        ("bf16_baseline", "bf16", False),
        ("naive_w4a16", "naive_w4a16", False),
        ("awq_w4a16_mixed_w8a16", "awq_mixed", False),
        ("awq_w4a16_mixed_w8a16_kv_int8", "awq_mixed", True),
    ]:
        counts = apply_weight_quantization(
            model,
            orig_weights,
            act_stats,
            mode,
            sensitive_names,
            act_samples=act_samples,
            granularity=args.quant_granularity,
            group_size=args.group_size,
        )
        kv_hooks = Int8KVCacheHooks(model, decouple_bos_slot=args.decouple_bos_kv) if use_int8_kv else None
        metrics = eval_referring(model, tokenizer, test_rows, args.token_budget, args.device)
        if kv_hooks is not None:
            kv_hooks.remove()
        metrics["layer_precision_counts"] = counts
        metrics["kv_cache_dtype"] = "int8" if use_int8_kv else "bf16"
        metrics["quant_granularity"] = args.quant_granularity
        metrics["group_size"] = args.group_size if args.quant_granularity != "per_row" else None
        metrics["decouple_bos_kv"] = bool(args.decouple_bos_kv and use_int8_kv)
        metrics["awq_scales_artifact"] = str(args.save_awq_scales)
        results[label] = metrics
        print(f"QUANT_EVAL [{label}]:", json.dumps(metrics), flush=True)

    base_acc = results["bf16_baseline"]["acc_at_0_5"]
    for k, v in results.items():
        v["acc_drop_vs_bf16"] = round(base_acc - v["acc_at_0_5"], 4)

    (out_dir / "awq_mixed_eval.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
