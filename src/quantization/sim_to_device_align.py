#!/usr/bin/env python3
"""Full-layer Sim-to-Device alignment for InternVL3.5-2B Qwen3 (FP32 vs LPBQ/Per-Row Sim vs QNN HTP Sim vs SM8850).

Fixes Issues #1 & #3:
  - Explicit `--input-mode {real,synthetic}` (default `real`), loading real multimodal embeddings with
    activation outlier diagnostics (no silent fallback to random noise) and computing true per-layer KV
    caches across all probed layers instead of replicating layer 0 KV.
  - Configurable `--layers` defaulting to `all` (full 28 layers `0..27`) instead of hardcoded `[0, 1, 2, 3]`.
  - End-to-end `final_norm + lm_head` alignment metrics: Top-1 agreement rate, Top-5 overlap, KL divergence,
    Jensen-Shannon divergence, and logit cosine similarity across multiple decode positions.
  - Supports aligned LPBQ (`--quant-granularity lpbq`) and per-row (`--quant-granularity per_row`) modes,
    plus offline `--eval-backend pytorch_sim` (no adb required) alongside `qnn_sim` and `sm8850`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.paths import (
    ARTIFACTS_DIR,
    BASE_MODEL_DIR,
    FINETUNED_MODEL_DIR,
    PROJECT_ROOT as ROOT,
    QAIRT_ROOT,
    materialize_htp_context_configs,
)
from src.common.qwen3_static_block import StaticQwen3Layer, StaticQwen3Shard, compute_rope_cos_sin
from src.qnn_deploy.compile_qnn_sm8850 import (
    _make_asym_v1_encoding,
    _make_lpbq_v1_encoding,
    _make_per_row_sym_v1_encoding,
    _qairt_subprocess_env,
    resolve_tool_cmd,
)
from src.quantization.quantize_awq_mixed import quantize_weight

TOTAL_QWEN3_LAYERS = 28
CONTEXT_CFG = ARTIFACTS_DIR / "sim_to_device" / "configs" / "ctx_v81_std.json"
DEVICE_DIR = "/data/local/tmp/edgevlm_qnn_align"


def which_tool(name: str) -> str:
    return resolve_tool_cmd(name)[-1]


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, env=_qairt_subprocess_env())
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def parse_layer_spec(spec: str, total_layers: int = TOTAL_QWEN3_LAYERS) -> list[int]:
    """Parse `--layers` spec: `'all'`, `'0-27'`, `'0-3'`, `'0,7,14,21,27'`, or combinations."""
    s = spec.strip().lower()
    if s in ("all", "*"):
        return list(range(total_layers))
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo < 0 or hi >= total_layers or lo > hi:
                raise ValueError(f"Invalid layer range '{part}' for total_layers={total_layers}")
            out.extend(range(lo, hi + 1))
        else:
            idx = int(part)
            if idx < 0 or idx >= total_layers:
                raise ValueError(f"Layer index {idx} out of range [0, {total_layers - 1}]")
            out.append(idx)
    if not out:
        raise ValueError(f"Empty layer spec: '{spec}'")
    return sorted(set(out))


def compare_arrays(ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    a = np.asarray(ref, dtype=np.float64).reshape(-1)
    b = np.asarray(got, dtype=np.float64).reshape(-1)
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    delta = a - b
    rel_l2 = float(np.linalg.norm(delta) / max(np.linalg.norm(a), 1e-30))
    cos = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
    return {
        "shape": list(ref.shape),
        "finite": finite,
        "max_abs_error": round(float(np.max(np.abs(delta))), 6),
        "rmse": round(float(np.sqrt(np.mean(delta * delta))), 6),
        "relative_l2": round(rel_l2, 6),
        "cosine_similarity": round(cos, 6),
    }


def compute_activation_outlier_stats(embeds: np.ndarray) -> dict[str, Any]:
    """Compute activation distribution & outlier statistics for real vs synthetic input verification."""
    x = np.asarray(embeds, dtype=np.float64)
    flat = x.reshape(-1)
    abs_flat = np.abs(flat)
    mean = float(np.mean(flat))
    std = float(np.std(flat))
    centered = flat - mean
    kurt_excess = float(np.mean(centered ** 4) / max(std ** 4, 1e-30) - 3.0)
    p50 = float(np.percentile(abs_flat, 50.0))
    p95 = float(np.percentile(abs_flat, 95.0))
    p99 = float(np.percentile(abs_flat, 99.0))
    p999 = float(np.percentile(abs_flat, 99.9))
    abs_max = float(np.max(abs_flat))

    stats: dict[str, Any] = {
        "shape": list(x.shape),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "min": round(float(np.min(flat)), 6),
        "max": round(float(np.max(flat)), 6),
        "abs_p50": round(p50, 6),
        "abs_p95": round(p95, 6),
        "abs_p99": round(p99, 6),
        "abs_p999": round(p999, 6),
        "abs_max": round(abs_max, 6),
        "outlier_ratio_max_over_p50": round(abs_max / max(p50, 1e-9), 3),
        "kurtosis_excess": round(kurt_excess, 3),
    }
    if x.ndim == 3 and x.shape[1] >= 2:
        tok_norms = np.linalg.norm(x[0], axis=-1)
        stats["bos_token_l2_norm"] = round(float(tok_norms[0]), 4)
        stats["normal_token_mean_l2_norm"] = round(float(np.mean(tok_norms[1:])), 4)
    return stats


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def compute_logit_alignment(
    ref_logits: np.ndarray,
    got_logits: np.ndarray,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute end-to-end lm_head Top-1 agreement, Top-k overlap, KL/JS divergence, and cosine similarity."""
    ref = np.asarray(ref_logits, dtype=np.float64)
    got = np.asarray(got_logits, dtype=np.float64)
    if ref.ndim == 1:
        ref = ref[None, :]
        got = got[None, :]
    assert ref.shape == got.shape, f"Logit shape mismatch: {ref.shape} vs {got.shape}"

    n_tok, vocab_size = ref.shape
    eff_k = min(top_k, vocab_size)

    log_p = _log_softmax_np(ref)
    log_q = _log_softmax_np(got)
    p = np.exp(log_p)
    q = np.exp(log_q)

    # KL(P || Q) = sum P * (log P - log Q)
    kl_per_tok = np.sum(p * (log_p - log_q), axis=-1)
    kl_per_tok = np.maximum(kl_per_tok, 0.0)

    # Symmetric JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    m = np.clip(0.5 * (p + q), 1e-30, 1.0)
    log_m = np.log(m)
    js_per_tok = 0.5 * np.sum(p * (log_p - log_m), axis=-1) + 0.5 * np.sum(q * (log_q - log_m), axis=-1)
    js_per_tok = np.maximum(js_per_tok, 0.0)

    top1_matches = 0
    top_k_overlaps = []
    cos_vals = []
    rmse_vals = []
    per_tok = []

    for t in range(n_tok):
        r_t = ref[t]
        g_t = got[t]
        r_top1 = int(np.argmax(r_t))
        g_top1 = int(np.argmax(g_t))
        match = r_top1 == g_top1
        top1_matches += int(match)

        r_topk = set(np.argpartition(r_t, -eff_k)[-eff_k:].tolist())
        g_topk = set(np.argpartition(g_t, -eff_k)[-eff_k:].tolist())
        overlap = len(r_topk & g_topk) / float(eff_k)
        top_k_overlaps.append(overlap)

        cos = float(np.dot(r_t, g_t) / max(np.linalg.norm(r_t) * np.linalg.norm(g_t), 1e-30))
        rmse = float(np.sqrt(np.mean((r_t - g_t) ** 2)))
        cos_vals.append(cos)
        rmse_vals.append(rmse)
        per_tok.append(
            {
                "token_idx": t,
                "top1_ref": r_top1,
                "top1_got": g_top1,
                "top1_match": match,
                f"top{eff_k}_overlap": round(overlap, 4),
                "kl_divergence": round(float(kl_per_tok[t]), 6),
                "js_divergence": round(float(js_per_tok[t]), 6),
                "ref_top1_prob": round(float(p[t, r_top1]), 6),
                "got_prob_of_ref_top1": round(float(q[t, r_top1]), 6),
                "logit_cosine": round(cos, 6),
            }
        )

    return {
        "num_tokens": n_tok,
        "vocab_size": vocab_size,
        "top1_agreement_rate": round(top1_matches / max(1, n_tok), 4),
        "top1_matches": top1_matches,
        f"top{eff_k}_overlap_mean": round(float(np.mean(top_k_overlaps)), 4),
        "kl_divergence_mean": round(float(np.mean(kl_per_tok)), 6),
        "kl_divergence_max": round(float(np.max(kl_per_tok)), 6),
        "js_divergence_mean": round(float(np.mean(js_per_tok)), 6),
        "logit_cosine_similarity_mean": round(float(np.mean(cos_vals)), 6),
        "logit_rmse_mean": round(float(np.mean(rmse_vals)), 6),
        "logit_max_abs_error": round(float(np.max(np.abs(ref - got))), 6),
        "per_token": per_tok,
    }


def compute_lm_head_logits(
    hidden_states: torch.Tensor,
    final_norm_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply Qwen3 final RMSNorm + lm_head projection to hidden states [..., hidden_size] -> [..., vocab]."""
    with torch.no_grad():
        x = hidden_states.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        xn = x * torch.rsqrt(var + eps) * final_norm_w.to(device=x.device, dtype=torch.float32)
        logits = xn @ lm_head_w.to(device=x.device, dtype=torch.float32).t()
        return logits.cpu().numpy()


def resolve_safetensors_path(explicit: str = "") -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Explicit --model-safetensors path does not exist: {p}")
        return p
    candidates = [
        FINETUNED_MODEL_DIR / "model.safetensors",
        BASE_MODEL_DIR / "model.safetensors",
        ROOT.parent / "models" / "finetuned" / "internvl3_5-2b-referring-tb256" / "model.safetensors",
        ROOT.parent / "models" / "original" / "InternVL3_5-2B" / "model.safetensors",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not locate model.safetensors in candidates: {[str(c) for c in candidates]}")


def load_real_multimodal_embeddings(explicit_path: str = "") -> tuple[np.ndarray, str]:
    """Load real saved InternVL3.5-2B multimodal prefill embeddings without silent synthetic fallback."""
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(
                f"Explicit --real-embeds-path does not exist: {p}. "
                "Provide a valid `.npy` path or use `--input-mode synthetic` for smoke tests."
            )
        return np.load(str(p)).astype(np.float32), str(p)
    candidates = [
        ROOT / "results" / "language-interface" / "prefill_inputs_embeds_float32.npy",
        ROOT.parent / "results" / "language-interface" / "prefill_inputs_embeds_float32.npy",
    ]
    for p in candidates:
        if p.exists():
            arr = np.load(str(p)).astype(np.float32)
            return arr, str(p)
    raise FileNotFoundError(
        "Real multimodal embeddings (`prefill_inputs_embeds_float32.npy`) not found in: "
        f"{[str(c) for c in candidates]}. Pass `--real-embeds-path` or `--input-mode synthetic` for smoke tests."
    )


class LayerProbeQwen3(nn.Module):
    """Multi-layer InternVL3.5-2B Qwen3 probe returning per-layer hidden outputs for Sim-to-Device alignment."""

    def __init__(self, safetensors_path: Path | None, layer_indices: list[int]):
        super().__init__()
        self.layer_indices = list(layer_indices)
        if safetensors_path is not None:
            self.shard = StaticQwen3Shard(safetensors_path, layer_indices)
        else:
            self.shard = nn.Module()
            self.shard.layer_indices = list(layer_indices)
            self.shard.layers = nn.ModuleList([StaticQwen3Layer(return_new_kv_only=False) for _ in layer_indices])

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_keys: torch.Tensor,
        past_values: torch.Tensor,
        attention_mask: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ):
        h = hidden_states
        layer_outs = []
        for i, layer in enumerate(self.shard.layers):
            h, _, _ = layer(h, past_keys[i], past_values[i], attention_mask, rope_cos, rope_sin)
            layer_outs.append(h)
        return tuple(layer_outs)


@torch.inference_mode()
def run_full_sequence_probe_pytorch(
    layers: nn.ModuleList,
    embeds: torch.Tensor,
    eval_positions: list[int],
    device: str = "cpu",
    quant_cfg: dict[str, Any] | None = None,
    layer_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Run causal sequence forward across all probed layers and capture per-layer outputs + final hidden states.

    Unlike single-layer KV duplication, every layer receives its OWN true causal KV history!
    """
    seq_len = embeds.shape[1]
    h = embeds.to(device=device, dtype=torch.float32)
    positions = torch.arange(seq_len, dtype=torch.long, device=device)
    cos, sin = compute_rope_cos_sin(positions.cpu())
    cos, sin = cos.to(device), sin.to(device)

    # Standard causal additive mask [1, 1, seq_len, seq_len]
    mask = torch.full((1, 1, seq_len, seq_len), -1e4, dtype=torch.float32, device=device)
    mask = torch.triu(mask, diagonal=1)
    empty_k = torch.zeros((1, 8, 0, 128), dtype=torch.float32, device=device)
    empty_v = torch.zeros((1, 8, 0, 128), dtype=torch.float32, device=device)

    per_layer_eval_hidden: list[np.ndarray] = []
    per_layer_prefix_k: list[np.ndarray] = []
    per_layer_prefix_v: list[np.ndarray] = []
    prefix_len = min(eval_positions[0], seq_len - 1) if eval_positions else seq_len - 1

    for li, orig_layer in enumerate(layers):
        global_li = layer_indices[li] if layer_indices is not None else li
        layer = orig_layer
        if quant_cfg is not None:
            layer = copy.deepcopy(orig_layer).to(device)
            gran = quant_cfg["granularity"]
            gsize = quant_cfg.get("group_size", 128)
            default_bits = quant_cfg["weights_bits"]
            sens_kws = tuple(quant_cfg.get("sensitive_keywords", ()))
            sens_layers = quant_cfg.get("full_w8_layer_indices", set())
            for pname, mod in layer.named_modules():
                if isinstance(mod, nn.Linear):
                    if global_li in sens_layers or any(kw in pname for kw in sens_kws):
                        bw = 8
                    else:
                        bw = default_bits
                    mod.weight.data.copy_(quantize_weight(mod.weight.data, bits=bw, granularity=gran, group_size=gsize))
        else:
            layer = orig_layer.to(device)

        h, k_all, v_all = layer(h, empty_k, empty_v, mask, cos, sin)
        eval_idx = torch.tensor(eval_positions, dtype=torch.long, device=device)
        per_layer_eval_hidden.append(h.index_select(1, eval_idx).cpu().numpy())
        if quant_cfg is None:
            per_layer_prefix_k.append(k_all[:, :, :prefix_len, :].cpu().numpy())
            per_layer_prefix_v.append(v_all[:, :, :prefix_len, :].cpu().numpy())
        if quant_cfg is not None:
            del layer

    return {
        "per_layer_eval_hidden": per_layer_eval_hidden,
        "final_eval_hidden": per_layer_eval_hidden[-1],
        "prefix_keys": per_layer_prefix_k,
        "prefix_values": per_layer_prefix_v,
    }


def build_rmsnorm_base_overrides(
    onnx_path: Path,
    out_json: Path,
    quant_granularity: str = "per_row",
    block_size: int = 128,
    weights_bw: int = 4,
) -> dict[str, Any]:
    """Build QNN overrides for RmsNorm UFIXED_POINT_16 (+ optional LPBQ W4 MatMul overrides)."""
    model = onnx.load(str(onnx_path), load_external_data=True)
    init_map = {init.name: init for init in model.graph.initializer}

    if quant_granularity == "lpbq":
        param_encs = []
        seen = set()
        for name, init in init_map.items():
            if any(kw in name for kw in ("layernorm", "q_norm", "k_norm")):
                arr = onnx.numpy_helper.to_array(init).astype(np.float64)
                param_encs.append(_make_asym_v1_encoding(name, float(arr.min()), float(arr.max()), bw=16))
                seen.add(name)
        for node in model.graph.node:
            if node.op_type == "MatMul":
                for inp in node.input:
                    if inp in init_map and inp not in seen:
                        arr = onnx.numpy_helper.to_array(init_map[inp]).astype(np.float32)
                        if arr.ndim == 2:
                            if weights_bw == 4:
                                param_encs.append(_make_lpbq_v1_encoding(inp, arr, block_size=block_size))
                            else:
                                param_encs.append(_make_per_row_sym_v1_encoding(inp, arr, bw=weights_bw))
                            seen.add(inp)
        payload = {"version": "1.0.0", "activation_encodings": [], "param_encodings": param_encs}
        out_json.write_text(json.dumps(payload, indent=2) + "\n")
        return {"num_overridden_params": len(param_encs), "schema_version": "1.0.0", "path": str(out_json)}

    param_encodings = {}
    for init in model.graph.initializer:
        if any(kw in init.name for kw in ("layernorm", "q_norm", "k_norm")):
            arr = onnx.numpy_helper.to_array(init).astype(np.float64)
            mn, mx = float(np.min(arr)), float(np.max(arr))
            if mx <= mn:
                mx = mn + 1e-5
            param_encodings[init.name] = [
                {"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": mn, "max": mx}
            ]
    payload = {"activation_encodings": {}, "param_encodings": param_encodings, "version": "0.6.1"}
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    return {"num_overridden_params": len(param_encodings), "schema_version": "0.6.1", "path": str(out_json)}


def build_mixed_precision_overrides(
    onnx_path: Path,
    out_json: Path,
    sensitive_keywords: tuple[str, ...],
    quant_granularity: str = "per_row",
    block_size: int = 128,
) -> dict[str, Any]:
    """Build QNN mixed-precision overrides (supporting both v1.0.0 LPBQ and v0.6.1 per-row)."""
    model = onnx.load(str(onnx_path), load_external_data=True)
    init_map = {init.name: init for init in model.graph.initializer}

    if quant_granularity == "lpbq":
        param_encs = []
        seen = set()
        for name, init in init_map.items():
            if any(kw in name for kw in ("layernorm", "q_norm", "k_norm")):
                arr = onnx.numpy_helper.to_array(init).astype(np.float64)
                param_encs.append(_make_asym_v1_encoding(name, float(arr.min()), float(arr.max()), bw=16))
                seen.add(name)
        for node in model.graph.node:
            if node.op_type == "MatMul":
                for inp in node.input:
                    if inp in init_map and inp not in seen:
                        arr = onnx.numpy_helper.to_array(init_map[inp]).astype(np.float32)
                        if arr.ndim != 2:
                            continue
                        if any(kw in node.name for kw in sensitive_keywords):
                            param_encs.append(_make_per_row_sym_v1_encoding(inp, arr, bw=8))
                        else:
                            param_encs.append(_make_lpbq_v1_encoding(inp, arr, block_size=block_size))
                        seen.add(inp)
        payload = {"version": "1.0.0", "activation_encodings": [], "param_encodings": param_encs}
        out_json.write_text(json.dumps(payload, indent=2) + "\n")
        return {"num_overridden_params": len(param_encs), "schema_version": "1.0.0", "path": str(out_json)}

    param_encodings = {}
    for name, init in init_map.items():
        if any(kw in name for kw in ("layernorm", "q_norm", "k_norm")):
            arr = onnx.numpy_helper.to_array(init).astype(np.float64)
            mn, mx = float(np.min(arr)), float(np.max(arr))
            if mx <= mn:
                mx = mn + 1e-5
            param_encodings[name] = [
                {"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": mn, "max": mx}
            ]
    for node in model.graph.node:
        if node.op_type == "MatMul" and any(kw in node.name for kw in sensitive_keywords):
            for inp in node.input:
                if inp in init_map and inp not in param_encodings:
                    arr = onnx.numpy_helper.to_array(init_map[inp]).astype(np.float64)
                    absmax = max(float(np.max(np.abs(arr))), 1e-5)
                    param_encodings[inp] = [
                        {"bitwidth": 8, "dtype": "int", "is_symmetric": "True", "min": -absmax, "max": absmax}
                    ]
    payload = {"activation_encodings": {}, "param_encodings": param_encodings, "version": "0.6.1"}
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    return {"num_overridden_params": len(param_encodings), "schema_version": "0.6.1", "path": str(out_json)}


def setup_device_runtime() -> None:
    src_dir = QAIRT_ROOT / "lib" / "aarch64-android"
    bin_dir = QAIRT_ROOT / "bin" / "aarch64-android"
    dsp_dir = QAIRT_ROOT / "lib" / "hexagon-v81" / "unsigned"
    run_cmd(["adb", "shell", f"mkdir -p {DEVICE_DIR}"])
    for f in [
        bin_dir / "qnn-net-run",
        src_dir / "libQnnHtp.so",
        src_dir / "libQnnHtpV81Stub.so",
        src_dir / "libQnnHtpPrepare.so",
        src_dir / "libQnnSystem.so",
        dsp_dir / "libQnnHtpV81Skel.so",
    ]:
        if f.exists():
            run_cmd(["adb", "push", str(f), f"{DEVICE_DIR}/"])
    run_cmd(["adb", "shell", f"chmod +x {DEVICE_DIR}/qnn-net-run"])


def compile_and_eval_variant(
    onnx_path: Path,
    work_dir: Path,
    calib_list: Path,
    input_list: Path,
    ort_refs: list[np.ndarray],
    out_names: list[str],
    weights_bw: int,
    act_bw: int,
    extra_args: list[str],
    name: str,
    quant_granularity: str = "per_row",
    run_device: bool = True,
    final_norm_w: torch.Tensor | None = None,
    lm_head_w: torch.Tensor | None = None,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    ctx_dir = work_dir / "context"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    ctx_name = f"{name}_v81"
    ctx_bin = ctx_dir / f"{ctx_name}.bin"

    use_dlc = quant_granularity == "lpbq"
    if not ctx_bin.exists():
        if use_dlc:
            dlc_path = work_dir / f"{name}.dlc"
            conv_cmd = resolve_tool_cmd("qnn-onnx-converter") + [
                "--input_network", str(onnx_path),
                "--output_path", str(dlc_path),
                "--export_format", "dlc",
                "--input_list", str(calib_list),
                "--weights_bitwidth", str(weights_bw),
                "--act_bitwidth", str(act_bw),
                "--bias_bitwidth", "8",
                "--param_quantizer_schema", "symmetric",
                "--use_per_row_quantization",
                "--preserve_io", "layout",
            ] + extra_args
            run_cmd(conv_cmd)
            run_cmd(
                resolve_tool_cmd("qnn-context-binary-generator")
                + [
                    "--backend", str(QAIRT_ROOT / "lib" / "x86_64-linux-clang" / "libQnnHtp.so"),
                    "--model", str(QAIRT_ROOT / "lib" / "x86_64-linux-clang" / "libQnnModelDlc.so"),
                    "--dlc_path", str(dlc_path),
                    "--binary_file", ctx_name,
                    "--output_dir", str(ctx_dir),
                    "--config_file", str(CONTEXT_CFG),
                ]
            )
        else:
            cpp_path = work_dir / f"{name}.cpp"
            conv_cmd = resolve_tool_cmd("qnn-onnx-converter") + [
                "--input_network", str(onnx_path),
                "--output_path", str(cpp_path),
                "--input_list", str(calib_list),
                "--weights_bitwidth", str(weights_bw),
                "--act_bitwidth", str(act_bw),
                "--bias_bitwidth", "8",
                "--param_quantizer_schema", "symmetric",
                "--use_per_row_quantization",
                "--use_dynamic_16_bit_weights",
                "--preserve_io", "layout",
            ] + extra_args
            lib_dir = work_dir / "model_libs"
            run_cmd(conv_cmd)
            run_cmd(
                resolve_tool_cmd("qnn-model-lib-generator")
                + [
                    "-c", str(cpp_path),
                    "-b", str(work_dir / f"{name}.bin"),
                    "-o", str(lib_dir),
                    "-t", "x86_64-linux-clang",
                ]
            )
            run_cmd(
                resolve_tool_cmd("qnn-context-binary-generator")
                + [
                    "--backend", str(QAIRT_ROOT / "lib" / "x86_64-linux-clang" / "libQnnHtp.so"),
                    "--model", str(lib_dir / "x86_64-linux-clang" / f"lib{name}.so"),
                    "--binary_file", ctx_name,
                    "--output_dir", str(ctx_dir),
                    "--config_file", str(CONTEXT_CFG),
                ]
            )

    # Run QNN Host x86_64 HTP Simulator
    sim_out_dir = work_dir / "htp_sim_out"
    run_cmd(
        resolve_tool_cmd("qnn-net-run")
        + [
            "--backend", str(QAIRT_ROOT / "lib" / "x86_64-linux-clang" / "libQnnHtp.so"),
            "--retrieve_context", str(ctx_bin),
            "--input_list", str(input_list),
            "--output_dir", str(sim_out_dir),
            "--config_file", str(CONTEXT_CFG),
        ]
    )

    local_htp_out = work_dir / "htp_out"
    if run_device:
        run_cmd(["adb", "push", str(ctx_bin), f"{DEVICE_DIR}/{ctx_name}.bin"])
        dev_out_dir = f"{DEVICE_DIR}/out_{name}"
        run_cmd(
            [
                "adb",
                "shell",
                f"cd {DEVICE_DIR} && rm -rf out_{name} && "
                f"LD_LIBRARY_PATH={DEVICE_DIR}:/system/lib64:/vendor/lib64 "
                f"ADSP_LIBRARY_PATH='{DEVICE_DIR};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp' "
                f"./qnn-net-run --backend ./libQnnHtp.so --retrieve_context ./{ctx_name}.bin "
                f"--input_list input_list.txt --output_dir out_{name} --profiling_level basic",
            ]
        )
        if local_htp_out.exists():
            shutil.rmtree(local_htp_out)
        run_cmd(["adb", "pull", dev_out_dir, str(local_htp_out)])

    per_layer = []
    last_ref = None
    last_sim = None
    last_htp = None
    for out_name, ref_arr in zip(out_names, ort_refs):
        sim_raw = np.fromfile(sim_out_dir / "Result_0" / f"{out_name}.raw", dtype=np.float32).reshape(ref_arr.shape)
        entry: dict[str, Any] = {
            "output_name": out_name,
            "ort_fp32_vs_qnn_htp_sim": compare_arrays(ref_arr, sim_raw),
        }
        last_ref, last_sim = ref_arr, sim_raw
        if run_device:
            htp_raw = np.fromfile(local_htp_out / "Result_0" / f"{out_name}.raw", dtype=np.float32).reshape(ref_arr.shape)
            entry["ort_fp32_vs_sm8850_htp"] = compare_arrays(ref_arr, htp_raw)
            entry["qnn_htp_sim_vs_sm8850_htp"] = compare_arrays(sim_raw, htp_raw)
            last_htp = htp_raw
        per_layer.append(entry)

    result: dict[str, Any] = {
        "variant": name,
        "quant_granularity": quant_granularity,
        "weights_bitwidth": weights_bw,
        "act_bitwidth": act_bw,
        "context_binary_mb": round(ctx_bin.stat().st_size / (1024 * 1024), 2),
        "per_layer_alignment": per_layer,
    }
    if final_norm_w is not None and lm_head_w is not None and last_ref is not None and last_sim is not None:
        ref_logits = compute_lm_head_logits(torch.from_numpy(last_ref).reshape(-1, last_ref.shape[-1]), final_norm_w, lm_head_w)
        sim_logits = compute_lm_head_logits(torch.from_numpy(last_sim).reshape(-1, last_sim.shape[-1]), final_norm_w, lm_head_w)
        lm_align: dict[str, Any] = {
            "ort_fp32_vs_qnn_htp_sim": compute_logit_alignment(ref_logits, sim_logits),
        }
        if last_htp is not None:
            htp_logits = compute_lm_head_logits(torch.from_numpy(last_htp).reshape(-1, last_htp.shape[-1]), final_norm_w, lm_head_w)
            lm_align["ort_fp32_vs_sm8850_htp"] = compute_logit_alignment(ref_logits, htp_logits)
            lm_align["qnn_htp_sim_vs_sm8850_htp"] = compute_logit_alignment(sim_logits, htp_logits)
        result["lm_head_alignment"] = lm_align
    return result


def main() -> None:
    global CONTEXT_CFG

    parser = argparse.ArgumentParser(
        description="Full-layer (default 28L) real-input Sim-to-Device alignment with lm_head Top-1 / KL divergence."
    )
    parser.add_argument(
        "--input-mode",
        type=str,
        choices=("real", "synthetic"),
        default="real",
        help="`real` loads saved InternVL3.5-2B multimodal embeddings with outlier stats; `synthetic` is for smoke tests.",
    )
    parser.add_argument("--real-embeds-path", type=str, default="", help="Optional explicit path to prefill_inputs_embeds_float32.npy.")
    parser.add_argument(
        "--layers",
        type=str,
        default="all",
        help="Layers to probe: `all` (default: 0..27 = full 28 layers), `0-3`, `0,7,14,21,27`, etc.",
    )
    parser.add_argument("--model-safetensors", type=str, default="", help="Path to model.safetensors (defaults to finetuned then base).")
    parser.add_argument("--quant-granularity", type=str, choices=("lpbq", "per_row"), default="lpbq")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument(
        "--eval-backend",
        type=str,
        choices=("pytorch_sim", "qnn_sim", "sm8850", "all"),
        default="pytorch_sim",
        help="`pytorch_sim`: full 28L FP32 vs LPBQ/per-row/mixed + lm_head Top-1/KL offline; `qnn_sim`/`sm8850`/`all`: also run QNN HTP.",
    )
    parser.add_argument("--seq-len", type=int, default=128, help="Prefix+eval sequence length for causal real-KV probing.")
    parser.add_argument("--num-eval-tokens", type=int, default=8, help="Number of sequence positions for multi-token Top-1 & KL evaluation.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-json", type=str, default=str(ROOT / "results" / "sim_to_device" / "alignment_report.json"))
    args = parser.parse_args()

    torch.manual_seed(2481)
    work_root = ROOT / "artifacts" / "sim_to_device"
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    sf_path = resolve_safetensors_path(args.model_safetensors)
    layer_indices = parse_layer_spec(args.layers, total_layers=TOTAL_QWEN3_LAYERS)
    out_names = [f"layer{i}_out" for i in layer_indices]

    # 1. Load real multimodal features (or explicit synthetic smoke-test input) + compute outlier stats
    if args.input_mode == "real":
        real_embeds, embeds_src = load_real_multimodal_embeddings(args.real_embeds_path)
    else:
        rng = np.random.default_rng(2481)
        real_embeds = rng.normal(0.0, 0.5, size=(1, max(args.seq_len, 256), 2048)).astype(np.float32)
        embeds_src = "synthetic_rng_2481"

    eff_seq_len = min(args.seq_len, int(real_embeds.shape[1]))
    seq_embeds = real_embeds[:, :eff_seq_len, :].astype(np.float32)
    outlier_stats = compute_activation_outlier_stats(seq_embeds)
    num_eval = min(args.num_eval_tokens, max(1, eff_seq_len - 1))
    eval_positions = list(range(eff_seq_len - num_eval, eff_seq_len))

    # Load final_norm + lm_head weights for end-to-end Top-1 / KL logit alignment
    with safe_open(str(sf_path), framework="pt") as sf:
        final_norm_w = sf.get_tensor("language_model.model.norm.weight").float()
        lm_head_w = sf.get_tensor("language_model.lm_head.weight").float()

    print(
        f"Loading {len(layer_indices)} Qwen3 layers ({layer_indices[0]}..{layer_indices[-1]}) from {sf_path} "
        f"| input_mode={args.input_mode} ({embeds_src}) | backend={args.eval_backend}",
        flush=True,
    )
    probe = LayerProbeQwen3(sf_path, layer_indices).eval()

    # 2. Full causal FP32 reference across ALL probed layers (with true per-layer KV history!)
    fp32_run = run_full_sequence_probe_pytorch(
        probe.shard.layers,
        torch.from_numpy(seq_embeds),
        eval_positions=eval_positions,
        device=args.device,
        quant_cfg=None,
        layer_indices=layer_indices,
    )
    ref_logits = compute_lm_head_logits(
        torch.from_numpy(fp32_run["final_eval_hidden"][0]),
        final_norm_w,
        lm_head_w,
    )

    pytorch_variants: list[dict[str, Any]] = []
    sim_configs = [
        {
            "name": f"w4a16_lpbq_b{args.block_size}",
            "granularity": "lpbq",
            "group_size": args.block_size,
            "weights_bits": 4,
            "sensitive_keywords": (),
            "full_w8_layer_indices": set(),
        },
        {
            "name": "w4a16_per_row",
            "granularity": "per_row",
            "group_size": args.block_size,
            "weights_bits": 4,
            "sensitive_keywords": (),
            "full_w8_layer_indices": set(),
        },
        {
            "name": f"mixed_w4w8_{args.quant_granularity}",
            "granularity": args.quant_granularity,
            "group_size": args.block_size,
            "weights_bits": 4,
            "sensitive_keywords": ("down_proj", "o_proj", "q_proj", "k_proj", "v_proj"),
            "full_w8_layer_indices": {i for i in range(14, 28)},
        },
        {
            "name": "w8a16_per_row",
            "granularity": "per_row",
            "group_size": args.block_size,
            "weights_bits": 8,
            "sensitive_keywords": (),
            "full_w8_layer_indices": set(),
        },
    ]

    for cfg in sim_configs:
        q_run = run_full_sequence_probe_pytorch(
            probe.shard.layers,
            torch.from_numpy(seq_embeds),
            eval_positions=eval_positions,
            device=args.device,
            quant_cfg=cfg,
            layer_indices=layer_indices,
        )
        per_layer_metrics = []
        for idx_in_probe, (li, ref_h, got_h) in enumerate(
            zip(layer_indices, fp32_run["per_layer_eval_hidden"], q_run["per_layer_eval_hidden"])
        ):
            per_layer_metrics.append(
                {
                    "layer_index": li,
                    "output_name": f"layer{li}_out",
                    "fp32_vs_sim": compare_arrays(ref_h, got_h),
                }
            )
        got_logits = compute_lm_head_logits(
            torch.from_numpy(q_run["final_eval_hidden"][0]),
            final_norm_w,
            lm_head_w,
        )
        lm_metrics = compute_logit_alignment(ref_logits, got_logits)
        v_summary = {
            "variant": cfg["name"],
            "quant_granularity": cfg["granularity"],
            "block_size": cfg["group_size"] if cfg["granularity"] == "lpbq" else None,
            "weights_bitwidth": cfg["weights_bits"],
            "final_layer_cosine": per_layer_metrics[-1]["fp32_vs_sim"]["cosine_similarity"],
            "final_layer_rel_l2": per_layer_metrics[-1]["fp32_vs_sim"]["relative_l2"],
            "lm_head_alignment": lm_metrics,
            "per_layer_alignment": per_layer_metrics,
        }
        pytorch_variants.append(v_summary)
        print(
            f"PYTORCH_ALIGN [{cfg['name']}]: final_cos={v_summary['final_layer_cosine']:.6f} "
            f"top1={lm_metrics['top1_agreement_rate']:.4f} kl_mean={lm_metrics['kl_divergence_mean']:.6f}",
            flush=True,
        )

    # 3. Optional QNN HTP Simulator & SM8850 Hardware evaluation (uses true per-layer prefix KV!)
    qnn_variants: list[dict[str, Any]] = []
    override_meta: dict[str, Any] | None = None
    if args.eval_backend in ("qnn_sim", "sm8850", "all"):
        work_root.mkdir(parents=True, exist_ok=True)
        CONTEXT_CFG, _ = materialize_htp_context_configs(work_root / "configs")
        run_device = args.eval_backend in ("sm8850", "all")
        probe_cpu = probe.cpu().eval()
        decode_pos = eval_positions[0]
        h_in = torch.from_numpy(seq_embeds[:, decode_pos : decode_pos + 1, :])
        # True per-layer prefix KV (NOT duplicated layer 0 KV!)
        pk_in = torch.from_numpy(np.stack(fp32_run["prefix_keys"], axis=0).astype(np.float32))
        pv_in = torch.from_numpy(np.stack(fp32_run["prefix_values"], axis=0).astype(np.float32))
        mask_in = torch.zeros(1, 1, 1, decode_pos + 1, dtype=torch.float32)
        rope_cos, rope_sin = compute_rope_cos_sin(torch.tensor([decode_pos]))

        onnx_dir = work_root / "onnx"
        onnx_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = onnx_dir / f"qwen3_{len(layer_indices)}layer_probe.onnx"
        torch.onnx.export(
            probe_cpu,
            (h_in, pk_in, pv_in, mask_in, rope_cos, rope_sin),
            str(onnx_path),
            input_names=["hidden_states", "past_keys", "past_values", "attention_mask", "rope_cos", "rope_sin"],
            output_names=out_names,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        onnx.checker.check_model(str(onnx_path))

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_refs = sess.run(
            None,
            {
                "hidden_states": h_in.numpy(),
                "past_keys": pk_in.numpy(),
                "past_values": pv_in.numpy(),
                "attention_mask": mask_in.numpy(),
                "rope_cos": rope_cos.numpy(),
                "rope_sin": rope_sin.numpy(),
            },
        )

        raw_dir = work_root / "raw_inputs"
        raw_dir.mkdir(parents=True, exist_ok=True)
        calib_positions = [decode_pos] + [
            int(p) for p in np.linspace(1, eff_seq_len - 1, min(5, max(1, eff_seq_len - 1)), dtype=int)
        ]
        calib_lines = []
        for idx, pos in enumerate(calib_positions):
            h_slice = seq_embeds[:, pos : pos + 1, :].astype(np.float32)
            c_pos, s_pos = compute_rope_cos_sin(torch.tensor([pos]))
            (raw_dir / f"h_{idx}.raw").write_bytes(h_slice.tobytes())
            (raw_dir / f"pk_{idx}.raw").write_bytes(pk_in.numpy().astype(np.float32).tobytes())
            (raw_dir / f"pv_{idx}.raw").write_bytes(pv_in.numpy().astype(np.float32).tobytes())
            (raw_dir / f"mask_{idx}.raw").write_bytes(mask_in.numpy().astype(np.float32).tobytes())
            (raw_dir / f"cos_{idx}.raw").write_bytes(c_pos.numpy().astype(np.float32).tobytes())
            (raw_dir / f"sin_{idx}.raw").write_bytes(s_pos.numpy().astype(np.float32).tobytes())
            calib_lines.append(
                f"hidden_states:={raw_dir}/h_{idx}.raw "
                f"past_keys:={raw_dir}/pk_{idx}.raw "
                f"past_values:={raw_dir}/pv_{idx}.raw "
                f"attention_mask:={raw_dir}/mask_{idx}.raw "
                f"rope_cos:={raw_dir}/cos_{idx}.raw "
                f"rope_sin:={raw_dir}/sin_{idx}.raw"
            )
        calib_list = work_root / "calib_list.txt"
        calib_list.write_text("\n".join(calib_lines) + "\n")
        input_list = work_root / "input_list.txt"
        input_list.write_text(calib_lines[0] + "\n")

        if run_device:
            setup_device_runtime()
            for fname in ["h_0.raw", "pk_0.raw", "pv_0.raw", "mask_0.raw", "cos_0.raw", "sin_0.raw"]:
                run_cmd(["adb", "push", str(raw_dir / fname), f"{DEVICE_DIR}/{fname}"])
            dev_input_list = work_root / "dev_input_list.txt"
            dev_input_list.write_text(
                "hidden_states:=h_0.raw past_keys:=pk_0.raw past_values:=pv_0.raw "
                "attention_mask:=mask_0.raw rope_cos:=cos_0.raw rope_sin:=sin_0.raw\n"
            )
            run_cmd(["adb", "push", str(dev_input_list), f"{DEVICE_DIR}/input_list.txt"])

        common_layout = [
            "--input_layout", "hidden_states", "NONTRIVIAL",
            "--input_layout", "past_keys", "NONTRIVIAL",
            "--input_layout", "past_values", "NONTRIVIAL",
            "--input_layout", "attention_mask", "NONTRIVIAL",
            "--input_layout", "rope_cos", "NONTRIVIAL",
            "--input_layout", "rope_sin", "NONTRIVIAL",
        ]

        rmsnorm_ovr_path = work_root / f"rmsnorm_u16_{args.quant_granularity}_overrides.json"
        build_rmsnorm_base_overrides(
            onnx_path, rmsnorm_ovr_path, quant_granularity=args.quant_granularity, block_size=args.block_size, weights_bw=4
        )
        rmsnorm_w8_ovr_path = work_root / f"rmsnorm_w8_{args.quant_granularity}_overrides.json"
        build_rmsnorm_base_overrides(
            onnx_path, rmsnorm_w8_ovr_path, quant_granularity=args.quant_granularity, block_size=args.block_size, weights_bw=8
        )
        overrides_path = work_root / f"mixed_{args.quant_granularity}_overrides.json"
        override_meta = build_mixed_precision_overrides(
            onnx_path,
            overrides_path,
            sensitive_keywords=("down_proj", "o_proj"),
            quant_granularity=args.quant_granularity,
            block_size=args.block_size,
        )

        # Compute lm_head logits only when final layer 27 is included (still works on any layer subset if requested)
        use_lm_head = layer_indices[-1] == (TOTAL_QWEN3_LAYERS - 1)
        fn_w = final_norm_w if use_lm_head else None
        lh_w = lm_head_w if use_lm_head else None

        qnn_variants.append(
            compile_and_eval_variant(
                onnx_path, work_root / f"w4a16_{args.quant_granularity}", calib_list, input_list, ort_refs, out_names,
                weights_bw=4, act_bw=16,
                extra_args=["--quantization_overrides", str(rmsnorm_ovr_path)] + common_layout,
                name=f"qwen3_{len(layer_indices)}L_w4a16_{args.quant_granularity}",
                quant_granularity=args.quant_granularity,
                run_device=run_device,
                final_norm_w=fn_w,
                lm_head_w=lh_w,
            )
        )
        qnn_variants.append(
            compile_and_eval_variant(
                onnx_path, work_root / f"mixed_w4_w8_{args.quant_granularity}", calib_list, input_list, ort_refs, out_names,
                weights_bw=4, act_bw=16,
                extra_args=["--quantization_overrides", str(overrides_path)] + common_layout,
                name=f"qwen3_{len(layer_indices)}L_mixed_w4w8_{args.quant_granularity}",
                quant_granularity=args.quant_granularity,
                run_device=run_device,
                final_norm_w=fn_w,
                lm_head_w=lh_w,
            )
        )
        qnn_variants.append(
            compile_and_eval_variant(
                onnx_path, work_root / f"w8a16_{args.quant_granularity}", calib_list, input_list, ort_refs, out_names,
                weights_bw=8, act_bw=16,
                extra_args=["--quantization_overrides", str(rmsnorm_w8_ovr_path)] + common_layout,
                name=f"qwen3_{len(layer_indices)}L_w8a16_{args.quant_granularity}",
                quant_granularity=args.quant_granularity,
                run_device=run_device,
                final_norm_w=fn_w,
                lm_head_w=lh_w,
            )
        )

    summary = {
        "device": "SM8850 (canoe, HTP v81, soc_id=87)",
        "eval_backend": args.eval_backend,
        "input_mode": args.input_mode,
        "input_source": embeds_src,
        "input_outlier_stats": outlier_stats,
        "source_weights": str(sf_path),
        "layers_aligned": layer_indices,
        "num_layers_aligned": len(layer_indices),
        "eval_positions": eval_positions,
        "quant_granularity": args.quant_granularity,
        "block_size": args.block_size if args.quant_granularity == "lpbq" else None,
        "mixed_precision_overrides": override_meta,
        "pytorch_sim_variants": pytorch_variants,
        "variants": qnn_variants,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"SIM_TO_DEVICE_REPORT saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
