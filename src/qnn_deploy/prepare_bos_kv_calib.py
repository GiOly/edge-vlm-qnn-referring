#!/usr/bin/env python3
"""Precompute constant BOS (token 0 <|im_start|>) KV cache and generate BOS-decoupled INT8 KV calibration.

Fixes Issue #4 (BOS Bypass vs INT8 KV Quantization Scale Coupling):
  - Previously, precomputed BOS KV extreme outliers (e.g. Layer 0 K in [-238, +363]) were mixed into
    normal-token per-layer INT8 `(min, max)` calibration, inflating INT8 step size and crushing the
    resolution of normal tokens.
  - Now supports:
      1. `decoupled` (`--decoupled-bos-kv`): Separate A16 (`UFIXED_POINT_16`) `bos_k_l`/`bos_v_l`
         graph inputs + normal-token-only INT8 `pk_l`/`pv_l` calibration (zero BOS clipping AND full
         normal-token INT8 resolution).
      2. `normal_only` (default on legacy single-tensor graphs): Excludes slot-0 BOS outliers from
         per-layer INT8 `(min, max)` calibration statistics while logging BOS ranges & SQNR gain.
      3. `legacy_mixed`: Original BOS-included exact min/max calibration (for ablation comparison).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.paths import ARTIFACTS_DIR, FINETUNED_MODEL_DIR as FT_MODEL_DIR, PROJECT_ROOT as ROOT
from src.common.qwen3_static_block import (
    StaticQwen3DecoupledBOSPerLayerKVShard,
    StaticQwen3PerLayerKVShard,
    apply_awq_scales_to_shard,
    apply_rope_qk_norm_equalization_to_shard,
    compute_rope_cos_sin,
    load_awq_scales_artifact,
)
from src.common.referring_utils import build_chat_prompt, get_system_prompt, load_jsonl, preprocess_image

SAFETENSORS = FT_MODEL_DIR / "model.safetensors"
OUT_ROOT = ARTIFACTS_DIR / "e2e_vlm_sm8850"

MAX_KV_LEN = 512
PREFILL_CHUNK = 64
NUM_SHARDS = 4
LAYERS_PER_SHARD = 7
TOKEN_BUDGET = 256
MASK_NEG = -100.0

INPUT_NAMES = (
    ["hidden_states", "attention_mask", "rope_cos", "rope_sin"]
    + [f"pk_{i}" for i in range(LAYERS_PER_SHARD)]
    + [f"pv_{i}" for i in range(LAYERS_PER_SHARD)]
)
DECOUPLED_INPUT_NAMES = (
    ["hidden_states", "attention_mask", "rope_cos", "rope_sin"]
    + [f"bos_k_{i}" for i in range(LAYERS_PER_SHARD)]
    + [f"bos_v_{i}" for i in range(LAYERS_PER_SHARD)]
    + [f"pk_{i}" for i in range(LAYERS_PER_SHARD)]
    + [f"pv_{i}" for i in range(LAYERS_PER_SHARD)]
)


def compute_int8_quant_snr(
    values: np.ndarray,
    lo: float,
    hi: float,
    bits: int = 8,
) -> dict[str, float]:
    """Simulate QNN asymmetric affine quantization (UFIXED_POINT_{bits}) and return SNR/error metrics."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    qmax = float((1 << bits) - 1)
    lo_f = min(float(lo), 0.0)
    hi_f = max(float(hi), 0.0)
    if hi_f <= lo_f:
        hi_f = lo_f + 1e-5
    scale = (hi_f - lo_f) / qmax
    offset = round(lo_f / scale)
    q = np.clip(np.round(x / scale - offset), 0.0, qmax)
    x_hat = (q + offset) * scale
    err = x - x_hat
    sig_pow = float(np.mean(x * x))
    noise_pow = float(np.mean(err * err))
    sqnr_db = float(10.0 * np.log10(max(sig_pow, 1e-30) / max(noise_pow, 1e-30)))
    clip_frac = float(np.mean((x < lo_f) | (x > hi_f)))
    return {
        "step_size": round(scale, 6),
        "rmse": round(float(np.sqrt(noise_pow)), 6),
        "max_abs_err": round(float(np.max(np.abs(err))), 6),
        "sqnr_db": round(sqnr_db, 3),
        "clip_fraction": round(clip_frac, 6),
    }


def compute_decoupled_kv_ranges(
    bos_k: np.ndarray,
    bos_v: np.ndarray,
    normal_k: np.ndarray,
    normal_v: np.ndarray,
    percentile_lo: float = 0.02,
    percentile_hi: float = 99.98,
    margin: float = 0.1,
) -> dict[str, Any]:
    """Compute decoupled normal-only INT8 ranges, BOS-only A16 ranges, legacy BOS-mixed ranges, and SNR gain."""
    bk = np.asarray(bos_k, dtype=np.float64).reshape(-1)
    bv = np.asarray(bos_v, dtype=np.float64).reshape(-1)
    nk = np.asarray(normal_k, dtype=np.float64).reshape(-1)
    nv = np.asarray(normal_v, dtype=np.float64).reshape(-1)

    def _range_with_margin(lo: float, hi: float, min_pad: float) -> list[float]:
        pad = max((hi - lo) * margin, min_pad)
        return [round(lo - pad, 4), round(hi + pad, 4)]

    # 1. Normal-token-only range (strictly excluding slot 0 BOS outliers!)
    nk_lo, nk_hi = float(np.percentile(nk, percentile_lo)), float(np.percentile(nk, percentile_hi))
    nv_lo, nv_hi = float(np.percentile(nv, percentile_lo)), float(np.percentile(nv, percentile_hi))
    normal_only = {
        "k": _range_with_margin(nk_lo, nk_hi, 0.5),
        "v": _range_with_margin(nv_lo, nv_hi, 0.2),
    }

    # 2. BOS-only range (for decoupled A16 UFIXED_POINT_16 bos_k_l / bos_v_l inputs)
    bos_only = {
        "k": _range_with_margin(float(bk.min()), float(bk.max()), 0.5),
        "v": _range_with_margin(float(bv.min()), float(bv.max()), 0.2),
    }

    # 3. Legacy BOS-mixed exact min/max range (for comparison / ablation)
    mk_lo, mk_hi = min(float(bk.min()), float(nk.min())), max(float(bk.max()), float(nk.max()))
    mv_lo, mv_hi = min(float(bv.min()), float(nv.min())), max(float(bv.max()), float(nv.max()))
    legacy_mixed = {
        "k": _range_with_margin(mk_lo, mk_hi, 0.5),
        "v": _range_with_margin(mv_lo, mv_hi, 0.2),
    }

    # 4. Quantization SNR diagnostics on normal tokens (INT8) and BOS token (A16 vs INT8)
    k_snr_normal = compute_int8_quant_snr(nk, normal_only["k"][0], normal_only["k"][1], bits=8)
    k_snr_legacy = compute_int8_quant_snr(nk, legacy_mixed["k"][0], legacy_mixed["k"][1], bits=8)
    v_snr_normal = compute_int8_quant_snr(nv, normal_only["v"][0], normal_only["v"][1], bits=8)
    v_snr_legacy = compute_int8_quant_snr(nv, legacy_mixed["v"][0], legacy_mixed["v"][1], bits=8)
    bos_k_a16 = compute_int8_quant_snr(bk, bos_only["k"][0], bos_only["k"][1], bits=16)
    bos_v_a16 = compute_int8_quant_snr(bv, bos_only["v"][0], bos_only["v"][1], bits=16)

    return {
        "normal_only": normal_only,
        "bos_only": bos_only,
        "legacy_mixed": legacy_mixed,
        "diagnostics": {
            "k_normal_int8_snr_db": k_snr_normal["sqnr_db"],
            "k_legacy_mixed_int8_snr_db": k_snr_legacy["sqnr_db"],
            "k_snr_gain_db": round(k_snr_normal["sqnr_db"] - k_snr_legacy["sqnr_db"], 3),
            "k_step_reduction_ratio": round(
                k_snr_legacy["step_size"] / max(k_snr_normal["step_size"], 1e-9), 3
            ),
            "v_normal_int8_snr_db": v_snr_normal["sqnr_db"],
            "v_legacy_mixed_int8_snr_db": v_snr_legacy["sqnr_db"],
            "v_snr_gain_db": round(v_snr_normal["sqnr_db"] - v_snr_legacy["sqnr_db"], 3),
            "v_step_reduction_ratio": round(
                v_snr_legacy["step_size"] / max(v_snr_normal["step_size"], 1e-9), 3
            ),
            "bos_k_a16_snr_db": bos_k_a16["sqnr_db"],
            "bos_v_a16_snr_db": bos_v_a16["sqnr_db"],
        },
    }


def build_prefill_mask(
    cur_pos: int,
    valid_in_chunk: int,
    max_kv_len: int = MAX_KV_LEN,
    prefill_chunk: int = PREFILL_CHUNK,
) -> torch.Tensor:
    past_cap = max_kv_len - prefill_chunk
    mask = torch.full((1, 1, prefill_chunk, max_kv_len), MASK_NEG, dtype=torch.float32)
    for i in range(prefill_chunk):
        if i < valid_in_chunk:
            if cur_pos > 0:
                mask[0, 0, i, :cur_pos] = 0.0
            mask[0, 0, i, past_cap : past_cap + i + 1] = 0.0
        else:
            mask[0, 0, i, past_cap + i] = 0.0
    return mask


def build_decode_mask(cur_pos: int, max_kv_len: int = MAX_KV_LEN) -> torch.Tensor:
    mask = torch.full((1, 1, 1, max_kv_len), MASK_NEG, dtype=torch.float32)
    if cur_pos > 0:
        mask[0, 0, 0, :cur_pos] = 0.0
    mask[0, 0, 0, max_kv_len - 1] = 0.0
    return mask


def save_calib_lists(
    items: list[list[np.ndarray]],
    calib_dir: Path,
    list_name: str,
    max_items: int,
    decoupled_bos_kv: bool = False,
) -> Path:
    calib_dir.mkdir(parents=True, exist_ok=True)
    input_names = DECOUPLED_INPUT_NAMES if decoupled_bos_kv else INPUT_NAMES
    if len(items) > max_items:
        idxs = np.linspace(0, len(items) - 1, max_items, dtype=int)
        picked = [items[i] for i in idxs]
    else:
        picked = items
    lines = []
    for idx, arrays in enumerate(picked):
        parts = []
        for nm, arr in zip(input_names, arrays):
            rf = calib_dir / f"{list_name}_{idx}_{nm}.raw"
            rf.write_bytes(np.asarray(arr, dtype=np.float32).tobytes())
            parts.append(f"{nm}:={rf}")
        lines.append(" ".join(parts))
    lp = calib_dir / f"{list_name}_calib.txt"
    lp.write_text("\n".join(lines) + "\n")
    return lp


@torch.inference_mode()
def main() -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(
        description="Precompute constant BOS KV cache and generate BOS-decoupled INT8 KV calibration."
    )
    parser.add_argument("--out-root", type=str, default=str(OUT_ROOT))
    parser.add_argument("--assets-dir", type=str, default="", help="Optional read-only assets dir (defaults to <out-root>/assets).")
    parser.add_argument("--bos-kv-out", type=str, default="", help="Optional output path for bos_kv_fp32.bin (defaults to <out-root>/assets/bos_kv_fp32.bin).")
    parser.add_argument("--calib-subdir", type=str, default="calib_plkv")
    parser.add_argument("--snr-report-json", type=str, default="", help="Optional standalone JSON path for per-layer BOS decoupling SNR report.")
    parser.add_argument("--calib-jsonl", type=str, default=str(ROOT / "data" / "referring" / "calib.jsonl"))
    parser.add_argument("--model-dir", type=str, default=str(FT_MODEL_DIR))
    parser.add_argument("--safetensors", type=str, default="")
    parser.add_argument("--max-kv-len", type=int, default=0, help="Override MAX_KV_LEN (0 = inherit from summary/512).")
    parser.add_argument("--prefill-chunk", type=int, default=0, help="Override PREFILL_CHUNK (0 = inherit/64).")
    parser.add_argument(
        "--bos-calib-mode",
        type=str,
        choices=("auto", "decoupled", "normal_only", "legacy_mixed"),
        default="auto",
        help=(
            "`decoupled`: separate A16 bos_k_l/bos_v_l + normal-only INT8 pk_l/pv_l; "
            "`normal_only`: single-tensor graph with normal-token-only INT8 calibration excluding slot 0; "
            "`legacy_mixed`: old BOS-included min/max range (ablation)."
        ),
    )
    parser.add_argument(
        "--decoupled-bos-kv",
        action="store_true",
        help="Shorthand to enable `--bos-calib-mode decoupled`.",
    )
    parser.add_argument(
        "--rope-qk-equalize",
        action="store_true",
        help="Force enable lossless RoPE-paired Q/K-norm equalization (otherwise inherited from export_plkv_summary.json).",
    )
    parser.add_argument(
        "--no-rope-qk-equalize",
        action="store_true",
        help="Force disable RoPE-paired Q/K-norm equalization.",
    )
    parser.add_argument("--rope-qk-c-max", type=float, default=0.0, help="Override RoPE Q/K c_max (0 = inherit/8.0).")
    parser.add_argument("--rope-qk-min-ratio", type=float, default=0.0, help="Override RoPE Q/K min_ratio (0 = inherit/1.05).")
    parser.add_argument("--num-calib-prompts", type=int, default=8, help="Number of diverse calibration prompts to run.")
    parser.add_argument("--calib-decode-steps", type=int, default=36, help="Decode steps per prompt (covers full <ref>+<box> digits).")
    parser.add_argument("--max-prefill-calib", type=int, default=16, help="Max prefill calibration samples written per shard.")
    parser.add_argument("--max-decode-calib", type=int, default=32, help="Max decode calibration samples written per shard.")
    parser.add_argument("--vit-onnx-path", type=str, default="", help="Optional override path to ViT ONNX.")
    parser.add_argument("--percentile-lo", type=float, default=0.02)
    parser.add_argument("--percentile-hi", type=float, default=99.98)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_root = Path(args.out_root)
    assets_dir = Path(args.assets_dir) if args.assets_dir else (out_root / "assets")
    model_dir = Path(args.model_dir)
    sf_path = Path(args.safetensors) if args.safetensors else (model_dir / "model.safetensors")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    plkv_summary = json.loads((out_root / "export_plkv_summary.json").read_text())
    meta = plkv_summary["meta"]
    max_kv_len = args.max_kv_len or int(meta.get("max_kv_len", MAX_KV_LEN))
    prefill_chunk = args.prefill_chunk or int(meta.get("prefill_chunk", PREFILL_CHUNK))
    use_conv1x1 = bool(plkv_summary.get("use_conv1x1_proj", False))

    summary_decoupled = bool(plkv_summary.get("decoupled_bos_kv", False))
    if args.decoupled_bos_kv:
        bos_calib_mode = "decoupled"
    elif args.bos_calib_mode == "auto":
        bos_calib_mode = "decoupled" if summary_decoupled else "normal_only"
    else:
        bos_calib_mode = args.bos_calib_mode
    decoupled_graph = bos_calib_mode == "decoupled"

    calib_rows = load_jsonl(Path(args.calib_jsonl))

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=True, use_fast=False, local_files_only=True
    )
    embed_w = torch.from_numpy(
        np.fromfile(assets_dir / "embed_tokens_fp16.bin", dtype=np.float16).reshape(meta["vocab_size"], 2048)
    ).float()
    final_norm_w = torch.from_numpy(np.fromfile(assets_dir / "final_norm_fp32.bin", dtype=np.float32))
    lm_head_q8 = torch.from_numpy(
        np.fromfile(assets_dir / "lm_head_q8.bin", dtype=np.int8).reshape(meta["vocab_size"], 2048)
    ).float()
    lm_head_scales = torch.from_numpy(np.fromfile(assets_dir / "lm_head_scales_fp32.bin", dtype=np.float32))

    # Apply identical AWQ folding & RoPE-paired Q/K-norm equalization if recorded by export_plkv_llm.py
    awq_info = plkv_summary.get("awq_folding") or {}
    awq_payload = None
    if awq_info.get("enabled") and awq_info.get("scales_path"):
        sp = Path(awq_info["scales_path"])
        if sp.exists():
            awq_payload = load_awq_scales_artifact(sp)

    qkeq_info = plkv_summary.get("rope_qk_equalization") or {}
    if args.no_rope_qk_equalize:
        use_rope_qk_eq = False
    elif args.rope_qk_equalize:
        use_rope_qk_eq = True
    else:
        use_rope_qk_eq = bool(qkeq_info.get("enabled", False))
    qkeq_c_max = float(args.rope_qk_c_max) if args.rope_qk_c_max > 0 else float(qkeq_info.get("c_max", 8.0))
    qkeq_min_ratio = float(args.rope_qk_min_ratio) if args.rope_qk_min_ratio > 0 else float(qkeq_info.get("min_ratio", 1.05))

    shard_cls = StaticQwen3DecoupledBOSPerLayerKVShard if decoupled_graph else StaticQwen3PerLayerKVShard
    shards = []
    rope_qk_eq_summary: dict[str, Any] = {}
    for s in range(NUM_SHARDS):
        shard = shard_cls(
            sf_path,
            list(range(s * LAYERS_PER_SHARD, (s + 1) * LAYERS_PER_SHARD)),
            use_conv1x1_proj=use_conv1x1,
        ).eval()
        if awq_payload is not None:
            apply_awq_scales_to_shard(
                shard,
                awq_payload,
                quant_granularity=awq_info.get("quant_granularity"),
                fold_mode=awq_info.get("fold_mode", "auto"),
            )
        if use_rope_qk_eq:
            eq_res = apply_rope_qk_norm_equalization_to_shard(
                shard, c_min=1.0, c_max=qkeq_c_max, min_ratio=qkeq_min_ratio
            )
            for li, info in eq_res.items():
                rope_qk_eq_summary[str(li)] = info
        shards.append(shard.to(device))
    if use_rope_qk_eq and "0" in rope_qk_eq_summary:
        l0_eq = rope_qk_eq_summary["0"]
        print(
            f"Applied RoPE-paired Q/K-norm equalization before BOS KV precompute "
            f"(L00 k_norm max: {l0_eq['kn_max_before']} -> {l0_eq['kn_max_after']})",
            flush=True,
        )

    # 1. Precompute EXACT constant BOS Token-0 (<|im_start|>) KV across all 28 layers
    bos_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    bos_kv = np.zeros((NUM_SHARDS * LAYERS_PER_SHARD, 2, 8, 128), dtype=np.float32)
    h_bos = embed_w[bos_id].reshape(1, 1, 2048).to(device)
    cos0, sin0 = compute_rope_cos_sin(torch.tensor([0]))
    mask0 = torch.full((1, 1, 1, max_kv_len), MASK_NEG, device=device)
    mask0[0, 0, 0, max_kv_len - 1] = 0.0
    if decoupled_graph:
        zero_bos = [torch.zeros((1, 8, 1, 128), device=device) for _ in range(LAYERS_PER_SHARD)]
        zero_pk = [torch.zeros((1, 8, max_kv_len - 2, 128), device=device) for _ in range(LAYERS_PER_SHARD)]
        for s in range(NUM_SHARDS):
            outs = shards[s](h_bos, mask0, cos0.to(device), sin0.to(device), *zero_bos, *zero_bos, *zero_pk, *zero_pk)
            h_bos = outs[0]
            for l in range(LAYERS_PER_SHARD):
                bos_kv[s * LAYERS_PER_SHARD + l, 0] = outs[1 + l][0, :, 0, :].cpu().numpy()
                bos_kv[s * LAYERS_PER_SHARD + l, 1] = outs[1 + LAYERS_PER_SHARD + l][0, :, 0, :].cpu().numpy()
    else:
        zero_pk = [torch.zeros((1, 8, max_kv_len - 1, 128), device=device) for _ in range(LAYERS_PER_SHARD)]
        for s in range(NUM_SHARDS):
            outs = shards[s](h_bos, mask0, cos0.to(device), sin0.to(device), *zero_pk, *zero_pk)
            h_bos = outs[0]
            for l in range(LAYERS_PER_SHARD):
                bos_kv[s * LAYERS_PER_SHARD + l, 0] = outs[1 + l][0, :, 0, :].cpu().numpy()
                bos_kv[s * LAYERS_PER_SHARD + l, 1] = outs[1 + LAYERS_PER_SHARD + l][0, :, 0, :].cpu().numpy()

    bos_path = Path(args.bos_kv_out) if args.bos_kv_out else (out_root / "assets" / "bos_kv_fp32.bin")
    bos_path.parent.mkdir(parents=True, exist_ok=True)
    bos_path.write_bytes(bos_kv.tobytes())
    print(
        f"Saved constant BOS KV cache ({bos_kv.nbytes} bytes) for token_id={bos_id} to {bos_path} "
        f"(bos_calib_mode={bos_calib_mode})",
        flush=True,
    )

    # 2. Run BOS-bypassed Prefill (cur_pos=1..P-1) + full Decode trajectories across diverse calib images.
    #    Keep normal-token KV samples strictly separated from bos_kv!
    vit_onnx_path = args.vit_onnx_path or plkv_summary["vit_export"]["onnx_path"]
    vit_sess = ort.InferenceSession(vit_onnx_path, providers=["CPUExecutionProvider"])
    img_ctx_id = meta["img_ctx_id"]
    stop_ids = {meta["eos_token_id"], meta["im_end_token_id"]}

    rec_pre = [[] for _ in range(NUM_SHARDS)]
    rec_dec = [[] for _ in range(NUM_SHARDS)]
    normal_kv_vals = [[{"k": [], "v": []} for _ in range(LAYERS_PER_SHARD)] for _ in range(NUM_SHARDS)]

    bos_ks_t = [
        [torch.from_numpy(bos_kv[s * 7 + l, 0]).reshape(1, 8, 1, 128).to(device) for l in range(LAYERS_PER_SHARD)]
        for s in range(NUM_SHARDS)
    ]
    bos_vs_t = [
        [torch.from_numpy(bos_kv[s * 7 + l, 1]).reshape(1, 8, 1, 128).to(device) for l in range(LAYERS_PER_SHARD)]
        for s in range(NUM_SHARDS)
    ]

    past_cap_pre = (max_kv_len - 1 - prefill_chunk) if decoupled_graph else (max_kv_len - prefill_chunk)
    past_cap_dec = (max_kv_len - 2) if decoupled_graph else (max_kv_len - 1)

    n_calib = min(max(1, int(args.num_calib_prompts)), len(calib_rows))
    decode_steps = max(1, int(args.calib_decode_steps))
    for row in calib_rows[:n_calib]:
        px = preprocess_image(row["image_path"]).numpy().astype(np.float32)
        vis = torch.from_numpy(vit_sess.run(None, {"pixel_values": px})[0])
        sys_p = get_system_prompt(row.get("output_format", "legacy"))
        prompt = build_chat_prompt(tokenizer, row["prompt"], TOKEN_BUDGET, system_prompt=sys_p)
        pids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
        assert pids[0] == bos_id, f"Expected BOS {bos_id}, got {pids[0]}"

        ids_t = torch.tensor(pids, dtype=torch.long)
        full_embeds = embed_w[ids_t].unsqueeze(0).clone()
        full_embeds[0, ids_t == img_ctx_id] = vis.reshape(-1, 2048)

        k_c = [[torch.zeros((1, 8, past_cap_dec, 128), device=device) for _ in range(7)] for _ in range(4)]
        v_c = [[torch.zeros((1, 8, past_cap_dec, 128), device=device) for _ in range(7)] for _ in range(4)]
        if not decoupled_graph:
            for s in range(NUM_SHARDS):
                for l in range(LAYERS_PER_SHARD):
                    k_c[s][l][0, :, 0, :] = torch.from_numpy(bos_kv[s * 7 + l, 0]).to(device)
                    v_c[s][l][0, :, 0, :] = torch.from_numpy(bos_kv[s * 7 + l, 1]).to(device)

        cur = 1
        last_h = None
        while cur < len(pids):
            valid = min(prefill_chunk, len(pids) - cur)
            ch = torch.zeros((1, prefill_chunk, 2048), device=device)
            ch[:, :valid, :] = full_embeds[:, cur : cur + valid, :].to(device)
            pos = torch.arange(cur, cur + prefill_chunk, dtype=torch.long)
            pos[valid:] = 0
            cos, sin = compute_rope_cos_sin(pos)
            cos, sin = cos.to(device), sin.to(device)
            mask = build_prefill_mask(cur, valid, max_kv_len=max_kv_len, prefill_chunk=prefill_chunk).to(device)

            h = ch
            for s in range(NUM_SHARDS):
                pks = [k_c[s][l][:, :, :past_cap_pre, :] for l in range(7)]
                pvs = [v_c[s][l][:, :, :past_cap_pre, :] for l in range(7)]
                if decoupled_graph:
                    rec_pre[s].append(
                        [h.cpu().numpy(), mask.cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy()]
                        + [t.cpu().numpy() for t in bos_ks_t[s]]
                        + [t.cpu().numpy() for t in bos_vs_t[s]]
                        + [t.cpu().numpy() for t in pks]
                        + [t.cpu().numpy() for t in pvs]
                    )
                    outs = shards[s](h, mask, cos, sin, *bos_ks_t[s], *bos_vs_t[s], *pks, *pvs)
                    dst_start = cur - 1
                else:
                    rec_pre[s].append(
                        [h.cpu().numpy(), mask.cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy()]
                        + [t.cpu().numpy() for t in pks]
                        + [t.cpu().numpy() for t in pvs]
                    )
                    outs = shards[s](h, mask, cos, sin, *pks, *pvs)
                    dst_start = cur
                h = outs[0]
                for l in range(7):
                    k_c[s][l][:, :, dst_start : dst_start + valid, :] = outs[1 + l][:, :, :valid, :]
                    v_c[s][l][:, :, dst_start : dst_start + valid, :] = outs[8 + l][:, :, :valid, :]
                    # Strictly normal tokens (cur >= 1) — BOS slot 0 is NEVER mixed in here!
                    normal_kv_vals[s][l]["k"].append(outs[1 + l][:, :, :valid, :].cpu().numpy().reshape(-1))
                    normal_kv_vals[s][l]["v"].append(outs[8 + l][:, :, :valid, :].cpu().numpy().reshape(-1))
            if cur + valid == len(pids):
                last_h = h[:, valid - 1 : valid, :]
            cur += valid

        def sample(hl):
            x = hl.reshape(2048).cpu().float()
            xn = x * torch.rsqrt(x.pow(2).mean() + 1e-6) * final_norm_w
            return int(((lm_head_q8 @ xn) * lm_head_scales).argmax().item())

        nxt = sample(last_h)
        for _step in range(decode_steps):
            if nxt in stop_ids or cur >= max_kv_len - 1:
                break
            h = embed_w[nxt].reshape(1, 1, 2048).to(device)
            cos, sin = compute_rope_cos_sin(torch.tensor([cur]))
            cos, sin = cos.to(device), sin.to(device)
            mask = build_decode_mask(cur, max_kv_len=max_kv_len).to(device)
            for s in range(NUM_SHARDS):
                if decoupled_graph:
                    rec_dec[s].append(
                        [h.cpu().numpy(), mask.cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy()]
                        + [t.cpu().numpy() for t in bos_ks_t[s]]
                        + [t.cpu().numpy() for t in bos_vs_t[s]]
                        + [t.cpu().numpy() for t in k_c[s]]
                        + [t.cpu().numpy() for t in v_c[s]]
                    )
                    outs = shards[s](h, mask, cos, sin, *bos_ks_t[s], *bos_vs_t[s], *k_c[s], *v_c[s])
                    dst_idx = cur - 1
                else:
                    rec_dec[s].append(
                        [h.cpu().numpy(), mask.cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy()]
                        + [t.cpu().numpy() for t in k_c[s]]
                        + [t.cpu().numpy() for t in v_c[s]]
                    )
                    outs = shards[s](h, mask, cos, sin, *k_c[s], *v_c[s])
                    dst_idx = cur
                h = outs[0]
                for l in range(7):
                    k_c[s][l][:, :, dst_idx : dst_idx + 1, :] = outs[1 + l]
                    v_c[s][l][:, :, dst_idx : dst_idx + 1, :] = outs[8 + l]
                    normal_kv_vals[s][l]["k"].append(outs[1 + l].cpu().numpy().reshape(-1))
                    normal_kv_vals[s][l]["v"].append(outs[8 + l].cpu().numpy().reshape(-1))
            cur += 1
            nxt = sample(h)

    # 3. Compute BOS-decoupled vs legacy-mixed ranges and exact normal-token INT8 SQNR gain
    snr_report: list[dict[str, Any]] = []
    for s in range(NUM_SHARDS):
        cdir = out_root / args.calib_subdir / f"shard_{s}"
        pre_l = save_calib_lists(
            rec_pre[s], cdir, "prefill", max_items=int(args.max_prefill_calib), decoupled_bos_kv=decoupled_graph
        )
        dec_l = save_calib_lists(
            rec_dec[s], cdir, "decode", max_items=int(args.max_decode_calib), decoupled_bos_kv=decoupled_graph
        )
        layer_kv_selected = []
        layer_bos_kv = []
        layer_legacy_kv = []
        for l in range(LAYERS_PER_SHARD):
            g_layer = s * LAYERS_PER_SHARD + l
            nk_all = np.concatenate(normal_kv_vals[s][l]["k"])
            nv_all = np.concatenate(normal_kv_vals[s][l]["v"])
            dec_info = compute_decoupled_kv_ranges(
                bos_kv[g_layer, 0],
                bos_kv[g_layer, 1],
                nk_all,
                nv_all,
                percentile_lo=args.percentile_lo,
                percentile_hi=args.percentile_hi,
            )
            layer_bos_kv.append(dec_info["bos_only"])
            layer_legacy_kv.append(dec_info["legacy_mixed"])
            if bos_calib_mode == "legacy_mixed":
                layer_kv_selected.append(dec_info["legacy_mixed"])
            else:
                # Both `decoupled` and `normal_only` strictly exclude BOS outliers from normal-token INT8 scale!
                layer_kv_selected.append(dec_info["normal_only"])
            snr_report.append({"layer": g_layer, **dec_info["diagnostics"]})

        plkv_summary["shard_exports"][s]["prefill_calib"] = str(pre_l)
        plkv_summary["shard_exports"][s]["decode_calib"] = str(dec_l)
        plkv_summary["shard_exports"][s]["per_layer_kv_ranges"] = layer_kv_selected
        plkv_summary["shard_exports"][s]["per_layer_bos_kv_ranges"] = layer_bos_kv
        plkv_summary["shard_exports"][s]["legacy_mixed_kv_ranges"] = layer_legacy_kv

    mean_k_gain = round(float(np.mean([r["k_snr_gain_db"] for r in snr_report])), 3)
    mean_v_gain = round(float(np.mean([r["v_snr_gain_db"] for r in snr_report])), 3)
    max_k_gain = round(float(np.max([r["k_snr_gain_db"] for r in snr_report])), 3)
    max_v_gain = round(float(np.max([r["v_snr_gain_db"] for r in snr_report])), 3)

    plkv_summary["bos_bypass_enabled"] = True
    plkv_summary["decoupled_bos_kv"] = decoupled_graph
    plkv_summary["bos_calib_mode"] = bos_calib_mode
    plkv_summary["bos_token_id"] = int(bos_id)
    plkv_summary["bos_kv_path"] = str(bos_path)
    plkv_summary["calib_coverage"] = {
        "num_calib_prompts": n_calib,
        "calib_decode_steps": decode_steps,
        "max_prefill_calib": int(args.max_prefill_calib),
        "max_decode_calib": int(args.max_decode_calib),
        "recorded_prefill_total": len(rec_pre[0]),
        "recorded_decode_total": len(rec_dec[0]),
    }
    if use_rope_qk_eq:
        plkv_summary["rope_qk_equalization"] = {
            "enabled": True,
            "c_min": 1.0,
            "c_max": qkeq_c_max,
            "min_ratio": qkeq_min_ratio,
            "per_layer": rope_qk_eq_summary,
        }
    plkv_summary["bos_decoupling_snr_summary"] = {
        "mean_k_snr_gain_db": mean_k_gain,
        "mean_v_snr_gain_db": mean_v_gain,
        "max_k_snr_gain_db": max_k_gain,
        "max_v_snr_gain_db": max_v_gain,
        "per_layer": snr_report,
    }
    (out_root / "export_plkv_summary.json").write_text(json.dumps(plkv_summary, indent=2) + "\n")
    if args.snr_report_json:
        snr_p = Path(args.snr_report_json)
        snr_p.parent.mkdir(parents=True, exist_ok=True)
        snr_p.write_text(
            json.dumps(
                {
                    "bos_calib_mode": bos_calib_mode,
                    "decoupled_bos_kv": decoupled_graph,
                    "bos_token_id": int(bos_id),
                    "bos_kv_path": str(bos_path),
                    **plkv_summary["bos_decoupling_snr_summary"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(
        f"BOS_CALIB_READY in {time.perf_counter() - t0:.1f}s | mode={bos_calib_mode} | "
        f"mean_K_SNR_gain=+{mean_k_gain:.2f}dB (max=+{max_k_gain:.2f}dB), "
        f"mean_V_SNR_gain=+{mean_v_gain:.2f}dB (max=+{max_v_gain:.2f}dB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
