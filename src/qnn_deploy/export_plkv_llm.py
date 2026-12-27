#!/usr/bin/env python3
"""Export 4-shard per-layer INT8 KV Qwen3 ONNX (optional searched AWQ folding + optional decoupled A16 BOS KV)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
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
from src.common.referring_utils import (
    IMG_CONTEXT_TOKEN,
    build_chat_prompt,
    get_system_prompt,
    load_jsonl,
    parse_bbox_norm1000,
    preprocess_image,
)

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
OUTPUT_NAMES = (
    ["hidden_out"]
    + [f"nk_{i}" for i in range(LAYERS_PER_SHARD)]
    + [f"nv_{i}" for i in range(LAYERS_PER_SHARD)]
)


def get_input_names(decoupled_bos_kv: bool = False) -> list[str]:
    return list(DECOUPLED_INPUT_NAMES if decoupled_bos_kv else INPUT_NAMES)


def build_prefill_mask(
    cur_pos: int,
    valid_in_chunk: int,
    max_kv_len: int = MAX_KV_LEN,
    prefill_chunk: int = PREFILL_CHUNK,
    mask_neg: float = MASK_NEG,
) -> torch.Tensor:
    past_cap = max_kv_len - prefill_chunk
    mask = torch.full((1, 1, prefill_chunk, max_kv_len), mask_neg, dtype=torch.float32)
    for i in range(prefill_chunk):
        if i < valid_in_chunk:
            if cur_pos > 0:
                mask[0, 0, i, :cur_pos] = 0.0
            mask[0, 0, i, past_cap : past_cap + i + 1] = 0.0
        else:
            mask[0, 0, i, past_cap + i] = 0.0
    return mask


def build_decode_mask(
    cur_pos: int,
    max_kv_len: int = MAX_KV_LEN,
    mask_neg: float = MASK_NEG,
) -> torch.Tensor:
    mask = torch.full((1, 1, 1, max_kv_len), mask_neg, dtype=torch.float32)
    if cur_pos > 0:
        mask[0, 0, 0, :cur_pos] = 0.0
    mask[0, 0, 0, max_kv_len - 1] = 0.0
    return mask


@torch.inference_mode()
def precompute_bos_kv(
    shards: list[StaticQwen3PerLayerKVShard | StaticQwen3DecoupledBOSPerLayerKVShard],
    embed_w_fp32: torch.Tensor,
    bos_id: int,
    max_kv_len: int = MAX_KV_LEN,
    decoupled_bos_kv: bool = False,
    device: str = "cuda:0",
) -> np.ndarray:
    """Precompute exact FP32 constant BOS (token 0) KV across all shards/layers: [28, 2, 8, 128]."""
    num_shards = len(shards)
    bos_kv = np.zeros((num_shards * LAYERS_PER_SHARD, 2, 8, 128), dtype=np.float32)
    h_bos = embed_w_fp32[bos_id].reshape(1, 1, 2048).to(device)
    cos0, sin0 = compute_rope_cos_sin(torch.tensor([0]))
    cos0, sin0 = cos0.to(device), sin0.to(device)
    mask0 = torch.full((1, 1, 1, max_kv_len), MASK_NEG, dtype=torch.float32, device=device)
    mask0[0, 0, 0, max_kv_len - 1] = 0.0
    if decoupled_bos_kv:
        zero_bos = [torch.zeros((1, 8, 1, 128), dtype=torch.float32, device=device) for _ in range(LAYERS_PER_SHARD)]
        zero_pk = [
            torch.zeros((1, 8, max_kv_len - 2, 128), dtype=torch.float32, device=device)
            for _ in range(LAYERS_PER_SHARD)
        ]
        for s_idx, shard in enumerate(shards):
            outs = shard(h_bos, mask0, cos0, sin0, *zero_bos, *zero_bos, *zero_pk, *zero_pk)
            h_bos = outs[0]
            for l in range(LAYERS_PER_SHARD):
                bos_kv[s_idx * LAYERS_PER_SHARD + l, 0] = outs[1 + l][0, :, 0, :].cpu().numpy()
                bos_kv[s_idx * LAYERS_PER_SHARD + l, 1] = outs[1 + LAYERS_PER_SHARD + l][0, :, 0, :].cpu().numpy()
    else:
        zero_pk = [
            torch.zeros((1, 8, max_kv_len - 1, 128), dtype=torch.float32, device=device)
            for _ in range(LAYERS_PER_SHARD)
        ]
        for s_idx, shard in enumerate(shards):
            outs = shard(h_bos, mask0, cos0, sin0, *zero_pk, *zero_pk)
            h_bos = outs[0]
            for l in range(LAYERS_PER_SHARD):
                bos_kv[s_idx * LAYERS_PER_SHARD + l, 0] = outs[1 + l][0, :, 0, :].cpu().numpy()
                bos_kv[s_idx * LAYERS_PER_SHARD + l, 1] = outs[1 + LAYERS_PER_SHARD + l][0, :, 0, :].cpu().numpy()
    return bos_kv


@torch.inference_mode()
def run_static_4shard_per_layer(
    shards: list[StaticQwen3PerLayerKVShard | StaticQwen3DecoupledBOSPerLayerKVShard],
    embed_w_fp32: torch.Tensor,
    final_norm_w: torch.Tensor,
    lm_head_q8: torch.Tensor,
    lm_head_scales: torch.Tensor,
    visual_embeds: torch.Tensor,
    prompt_ids: list[int],
    img_ctx_id: int,
    stop_ids: set[int],
    max_new_tokens: int = 36,
    calib_decode_steps: int = 36,
    record_calib: dict | None = None,
    device: str = "cuda:0",
    max_kv_len: int = MAX_KV_LEN,
    prefill_chunk: int = PREFILL_CHUNK,
    decoupled_bos_kv: bool = False,
    bos_kv_fp32: np.ndarray | None = None,
) -> list[int]:
    prompt_len = len(prompt_ids)
    ids_t = torch.tensor(prompt_ids, dtype=torch.long)
    full_embeds = embed_w_fp32[ids_t].unsqueeze(0).clone()
    full_embeds[0, ids_t == img_ctx_id] = visual_embeds.reshape(-1, 2048).cpu().float()

    if decoupled_bos_kv:
        if bos_kv_fp32 is None:
            raise ValueError("bos_kv_fp32 must be provided when decoupled_bos_kv=True")
        past_cap_pre = max_kv_len - 1 - prefill_chunk
        past_cap_dec = max_kv_len - 2
        bos_ks = [
            [
                torch.from_numpy(bos_kv_fp32[s * LAYERS_PER_SHARD + l, 0]).reshape(1, 8, 1, 128).to(device)
                for l in range(LAYERS_PER_SHARD)
            ]
            for s in range(NUM_SHARDS)
        ]
        bos_vs = [
            [
                torch.from_numpy(bos_kv_fp32[s * LAYERS_PER_SHARD + l, 1]).reshape(1, 8, 1, 128).to(device)
                for l in range(LAYERS_PER_SHARD)
            ]
            for s in range(NUM_SHARDS)
        ]
        cur_pos = 1  # Slot 0 is constant A16 BOS KV
    else:
        past_cap_pre = max_kv_len - prefill_chunk
        past_cap_dec = max_kv_len - 1
        bos_ks = None
        bos_vs = None
        cur_pos = 0

    k_caches = [
        [torch.zeros((1, 8, past_cap_dec, 128), dtype=torch.float32, device=device) for _ in range(LAYERS_PER_SHARD)]
        for _ in range(NUM_SHARDS)
    ]
    v_caches = [
        [torch.zeros((1, 8, past_cap_dec, 128), dtype=torch.float32, device=device) for _ in range(LAYERS_PER_SHARD)]
        for _ in range(NUM_SHARDS)
    ]

    last_hidden = None
    while cur_pos < prompt_len:
        valid = min(prefill_chunk, prompt_len - cur_pos)
        chunk = torch.zeros((1, prefill_chunk, 2048), dtype=torch.float32, device=device)
        chunk[:, :valid, :] = full_embeds[:, cur_pos : cur_pos + valid, :].to(device)
        positions = torch.arange(cur_pos, cur_pos + prefill_chunk, dtype=torch.long)
        positions[valid:] = 0
        cos, sin = compute_rope_cos_sin(positions)
        cos, sin = cos.to(device), sin.to(device)
        mask = build_prefill_mask(cur_pos, valid, max_kv_len=max_kv_len, prefill_chunk=prefill_chunk).to(device)

        h = chunk
        for s_idx, shard in enumerate(shards):
            pks = [k_caches[s_idx][l][:, :, :past_cap_pre, :] for l in range(LAYERS_PER_SHARD)]
            pvs = [v_caches[s_idx][l][:, :, :past_cap_pre, :] for l in range(LAYERS_PER_SHARD)]
            if decoupled_bos_kv:
                if record_calib is not None:
                    record_calib["prefill"][s_idx].append(
                        [h.cpu().numpy(), mask.cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy()]
                        + [t.cpu().numpy() for t in bos_ks[s_idx]]
                        + [t.cpu().numpy() for t in bos_vs[s_idx]]
                        + [t.cpu().numpy() for t in pks]
                        + [t.cpu().numpy() for t in pvs]
                    )
                outs = shard(h, mask, cos, sin, *bos_ks[s_idx], *bos_vs[s_idx], *pks, *pvs)
                dst_start = cur_pos - 1
            else:
                if record_calib is not None:
                    record_calib["prefill"][s_idx].append(
                        [h.cpu().numpy(), mask.cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy()]
                        + [t.cpu().numpy() for t in pks]
                        + [t.cpu().numpy() for t in pvs]
                    )
                outs = shard(h, mask, cos, sin, *pks, *pvs)
                dst_start = cur_pos
            h = outs[0]
            for l in range(LAYERS_PER_SHARD):
                nk_slice = outs[1 + l][:, :, :valid, :]
                nv_slice = outs[1 + LAYERS_PER_SHARD + l][:, :, :valid, :]
                k_caches[s_idx][l][:, :, dst_start : dst_start + valid, :] = nk_slice
                v_caches[s_idx][l][:, :, dst_start : dst_start + valid, :] = nv_slice
                if record_calib is not None:
                    # In non-decoupled mode, also skip slot 0 when cur_pos==0 if tracking normal-only stats
                    if not decoupled_bos_kv and cur_pos == 0 and valid > 1:
                        record_calib["kv_samples"][s_idx][l]["k"].append(nk_slice[:, :, 1:, :].cpu().numpy())
                        record_calib["kv_samples"][s_idx][l]["v"].append(nv_slice[:, :, 1:, :].cpu().numpy())
                    else:
                        record_calib["kv_samples"][s_idx][l]["k"].append(nk_slice.cpu().numpy())
                        record_calib["kv_samples"][s_idx][l]["v"].append(nv_slice.cpu().numpy())

        if cur_pos + valid == prompt_len:
            last_hidden = h[:, valid - 1 : valid, :]
        cur_pos += valid

    def sample_next_token(h_last: torch.Tensor) -> int:
        x = h_last.reshape(2048).cpu().float()
        xn = x * torch.rsqrt(x.pow(2).mean() + 1e-6) * final_norm_w
        logits = (lm_head_q8.float() @ xn) * lm_head_scales
        return int(logits.argmax().item())

    generated = []
    next_tok = sample_next_token(last_hidden)
    generated.append(next_tok)

    max_pos_limit = max_kv_len - 1
    for step in range(max_new_tokens - 1):
        if next_tok in stop_ids or cur_pos >= max_pos_limit:
            break
        h = embed_w_fp32[next_tok].reshape(1, 1, 2048).to(device)
        cos, sin = compute_rope_cos_sin(torch.tensor([cur_pos], dtype=torch.long))
        cos, sin = cos.to(device), sin.to(device)
        mask = build_decode_mask(cur_pos, max_kv_len=max_kv_len).to(device)

        for s_idx, shard in enumerate(shards):
            pks = k_caches[s_idx]
            pvs = v_caches[s_idx]
            if decoupled_bos_kv:
                if record_calib is not None and step < calib_decode_steps:
                    record_calib["decode"][s_idx].append(
                        [h.cpu().numpy(), mask.cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy()]
                        + [t.cpu().numpy() for t in bos_ks[s_idx]]
                        + [t.cpu().numpy() for t in bos_vs[s_idx]]
                        + [t.cpu().numpy() for t in pks]
                        + [t.cpu().numpy() for t in pvs]
                    )
                outs = shard(h, mask, cos, sin, *bos_ks[s_idx], *bos_vs[s_idx], *pks, *pvs)
                dst_idx = cur_pos - 1
            else:
                if record_calib is not None and step < calib_decode_steps:
                    record_calib["decode"][s_idx].append(
                        [h.cpu().numpy(), mask.cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy()]
                        + [t.cpu().numpy() for t in pks]
                        + [t.cpu().numpy() for t in pvs]
                    )
                outs = shard(h, mask, cos, sin, *pks, *pvs)
                dst_idx = cur_pos
            h = outs[0]
            for l in range(LAYERS_PER_SHARD):
                k_caches[s_idx][l][:, :, dst_idx : dst_idx + 1, :] = outs[1 + l]
                v_caches[s_idx][l][:, :, dst_idx : dst_idx + 1, :] = outs[1 + LAYERS_PER_SHARD + l]
                if record_calib is not None:
                    record_calib["kv_samples"][s_idx][l]["k"].append(outs[1 + l].cpu().numpy())
                    record_calib["kv_samples"][s_idx][l]["v"].append(outs[1 + LAYERS_PER_SHARD + l].cpu().numpy())

        cur_pos += 1
        next_tok = sample_next_token(h)
        generated.append(next_tok)

    return generated


def export_shard_onnx(
    shard: StaticQwen3PerLayerKVShard | StaticQwen3DecoupledBOSPerLayerKVShard,
    seq_len: int,
    out_dir: Path,
    name: str,
    max_kv_len: int = MAX_KV_LEN,
    decoupled_bos_kv: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_cpu = shard.cpu().eval()
    h = torch.zeros((1, seq_len, 2048), dtype=torch.float32)
    mask = torch.zeros((1, 1, seq_len, max_kv_len), dtype=torch.float32)
    cos, sin = compute_rope_cos_sin(torch.arange(seq_len))
    if decoupled_bos_kv:
        past_len = max_kv_len - 1 - seq_len
        bos_ks = [torch.zeros((1, 8, 1, 128), dtype=torch.float32) for _ in range(LAYERS_PER_SHARD)]
        bos_vs = [torch.zeros((1, 8, 1, 128), dtype=torch.float32) for _ in range(LAYERS_PER_SHARD)]
        pks = [torch.zeros((1, 8, past_len, 128), dtype=torch.float32) for _ in range(LAYERS_PER_SHARD)]
        pvs = [torch.zeros((1, 8, past_len, 128), dtype=torch.float32) for _ in range(LAYERS_PER_SHARD)]
        dummy_inputs = (h, mask, cos, sin, *bos_ks, *bos_vs, *pks, *pvs)
    else:
        past_len = max_kv_len - seq_len
        pks = [torch.zeros((1, 8, past_len, 128), dtype=torch.float32) for _ in range(LAYERS_PER_SHARD)]
        pvs = [torch.zeros((1, 8, past_len, 128), dtype=torch.float32) for _ in range(LAYERS_PER_SHARD)]
        dummy_inputs = (h, mask, cos, sin, *pks, *pvs)

    onnx_path = out_dir / f"{name}.onnx"
    torch.onnx.export(
        shard_cpu,
        dummy_inputs,
        str(onnx_path),
        input_names=get_input_names(decoupled_bos_kv),
        output_names=OUTPUT_NAMES,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    return onnx_path


def save_calib_lists(
    items: list[list[np.ndarray]],
    calib_dir: Path,
    list_name: str,
    max_items: int = 8,
    decoupled_bos_kv: bool = False,
) -> Path:
    calib_dir.mkdir(parents=True, exist_ok=True)
    input_names = get_input_names(decoupled_bos_kv)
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


def main() -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(
        description="Export 4-shard per-layer INT8 KV Qwen3 ONNX with optional searched AWQ folding & decoupled A16 BOS KV."
    )
    parser.add_argument("--max-kv-len", type=int, default=MAX_KV_LEN)
    parser.add_argument("--prefill-chunk", type=int, default=PREFILL_CHUNK)
    parser.add_argument(
        "--awq-scales",
        type=str,
        default="",
        help="Path to searched AWQ scales artifact (.json or .pt) from quantize_awq_mixed.py.",
    )
    parser.add_argument(
        "--awq-fold-mode",
        type=str,
        choices=("auto", "full", "down_only", "none"),
        default="",
        help="AWQ folding mode: defaults to `auto` when --awq-scales is given, else `none`.",
    )
    parser.add_argument(
        "--quant-granularity",
        type=str,
        choices=("lpbq", "per_row", "groupwise"),
        default="lpbq",
        help="Target QNN quantization granularity (guards RMSNorm folding under per_row when fold-mode=auto).",
    )
    parser.add_argument(
        "--decoupled-bos-kv",
        action="store_true",
        help="Export decoupled A16 BOS KV inputs (`bos_k_0..6`, `bos_v_0..6`) separate from normal-token INT8 `pk_l`/`pv_l`.",
    )
    parser.add_argument(
        "--rope-qk-equalize",
        action="store_true",
        help="Apply lossless RoPE-paired Q/K-norm equalization (`k_norm /= c, q_norm *= c`, auto-enabled with `--decoupled-bos-kv` unless `--no-rope-qk-equalize`).",
    )
    parser.add_argument(
        "--no-rope-qk-equalize",
        action="store_true",
        help="Disable RoPE-paired Q/K-norm equalization even when `--decoupled-bos-kv` is set.",
    )
    parser.add_argument("--rope-qk-c-max", type=float, default=8.0, help="Max RoPE-paired Q/K equalization scale factor.")
    parser.add_argument("--rope-qk-min-ratio", type=float, default=1.05, help="Min paired |k_norm|/|q_norm| ratio to trigger equalization.")
    parser.add_argument("--num-calib-prompts", type=int, default=8, help="Number of diverse calibration prompts to run for KV & A16 range capture.")
    parser.add_argument("--calib-decode-steps", type=int, default=36, help="Max decode steps recorded per calibration prompt (covers full <ref>+<box> digits).")
    parser.add_argument("--max-prefill-calib", type=int, default=16, help="Max prefill calibration samples written per shard.")
    parser.add_argument("--max-decode-calib", type=int, default=32, help="Max decode calibration samples written per shard.")
    parser.add_argument("--vit-onnx-path", type=str, default="", help="Optional override path to fine-tuned ViT ONNX (for v3 fresh ViT exports).")
    parser.add_argument(
        "--use-conv1x1-proj",
        action="store_true",
        help="Export linear projections as 1x1 Conv2d ops (required for QNN HTP v81 LPBQ compilation; auto-enabled for `lpbq` unless `--no-conv1x1-proj`).",
    )
    parser.add_argument(
        "--no-conv1x1-proj",
        action="store_true",
        help="Force legacy ONNX MatMul projections even when `--quant-granularity lpbq`.",
    )
    parser.add_argument("--out-root", type=str, default=str(OUT_ROOT))
    parser.add_argument("--onnx-subdir", type=str, default="onnx_plkv")
    parser.add_argument("--calib-subdir", type=str, default="calib_plkv")
    parser.add_argument("--export-summary", type=str, default="", help="Optional path to base export_summary.json (defaults to <out-root>/export_summary.json).")
    parser.add_argument("--assets-dir", type=str, default="", help="Optional path to read-only assets dir (defaults to <out-root>/assets).")
    parser.add_argument("--test-cases-dir", type=str, default="", help="Optional path to test_cases dir (defaults to <out-root>/test_cases).")
    parser.add_argument("--bos-kv-out", type=str, default="", help="Optional output path for bos_kv_fp32.bin (defaults to <out-root>/assets/bos_kv_fp32.bin).")
    parser.add_argument("--calib-jsonl", type=str, default=str(ROOT / "data" / "referring" / "calib.jsonl"))
    parser.add_argument("--model-dir", type=str, default=str(FT_MODEL_DIR))
    parser.add_argument("--safetensors", type=str, default="")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir)
    sf_path = Path(args.safetensors) if args.safetensors else (model_dir / "model.safetensors")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    export_summary_path = Path(args.export_summary) if args.export_summary else (out_root / "export_summary.json")
    assets_dir = Path(args.assets_dir) if args.assets_dir else (out_root / "assets")
    test_cases_dir = Path(args.test_cases_dir) if args.test_cases_dir else (out_root / "test_cases")
    if export_summary_path.exists():
        export_prev = json.loads(export_summary_path.read_text())
        meta = dict(export_prev["meta"])
        vit_export_info = dict(export_prev.get("vit_export", {}))
    else:
        meta = json.loads((assets_dir / "model_meta.json").read_text())
        vit_export_info = {}
    if args.vit_onnx_path:
        vit_export_info["onnx_path"] = str(args.vit_onnx_path)
    if not vit_export_info.get("onnx_path"):
        raise FileNotFoundError("Missing ViT ONNX path: pass --vit-onnx-path or provide --export-summary with vit_export.onnx_path.")
    meta["max_kv_len"] = int(args.max_kv_len)
    meta["prefill_chunk"] = int(args.prefill_chunk)
    test_manifest = json.loads((test_cases_dir / "manifest.json").read_text()) if (test_cases_dir / "manifest.json").exists() else []
    calib_rows = load_jsonl(Path(args.calib_jsonl))

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=True, use_fast=False, local_files_only=True
    )

    embed_w_fp32 = torch.from_numpy(
        np.fromfile(assets_dir / "embed_tokens_fp16.bin", dtype=np.float16).reshape(meta["vocab_size"], 2048)
    ).float()
    final_norm_w = torch.from_numpy(np.fromfile(assets_dir / "final_norm_fp32.bin", dtype=np.float32))
    lm_head_q8 = torch.from_numpy(
        np.fromfile(assets_dir / "lm_head_q8.bin", dtype=np.int8).reshape(meta["vocab_size"], 2048)
    )
    lm_head_scales = torch.from_numpy(np.fromfile(assets_dir / "lm_head_scales_fp32.bin", dtype=np.float32))

    use_conv1x1 = bool(args.use_conv1x1_proj or (args.quant_granularity == "lpbq" and not args.no_conv1x1_proj))
    fold_mode = args.awq_fold_mode or ("auto" if args.awq_scales else "none")
    awq_payload: dict[str, Any] | None = None
    if args.awq_scales and fold_mode != "none":
        awq_payload = load_awq_scales_artifact(args.awq_scales)
        print(
            f"Loaded searched AWQ scales from {args.awq_scales} "
            f"(granularity={awq_payload.get('quant_granularity')}, fold_mode={fold_mode})",
            flush=True,
        )

    use_rope_qk_eq = bool((args.rope_qk_equalize or args.decoupled_bos_kv) and not args.no_rope_qk_equalize)
    shard_cls = StaticQwen3DecoupledBOSPerLayerKVShard if args.decoupled_bos_kv else StaticQwen3PerLayerKVShard
    print(
        f"Loading 4 per-layer-KV fine-tuned Qwen3 shards "
        f"(decoupled_bos_kv={args.decoupled_bos_kv}, rope_qk_equalize={use_rope_qk_eq}, "
        f"use_conv1x1_proj={use_conv1x1}, max_kv_len={args.max_kv_len})...",
        flush=True,
    )
    shards = []
    awq_applied_summary: dict[str, Any] = {}
    rope_qk_eq_summary: dict[str, Any] = {}
    for s_idx in range(NUM_SHARDS):
        layer_ids = list(range(s_idx * LAYERS_PER_SHARD, (s_idx + 1) * LAYERS_PER_SHARD))
        shard = shard_cls(sf_path, layer_ids, use_conv1x1_proj=use_conv1x1).eval()
        if awq_payload is not None:
            applied = apply_awq_scales_to_shard(
                shard,
                awq_payload,
                quant_granularity=args.quant_granularity,
                fold_mode=fold_mode,
            )
            for li, flags in applied.items():
                awq_applied_summary[str(li)] = flags
        if use_rope_qk_eq:
            eq_res = apply_rope_qk_norm_equalization_to_shard(
                shard,
                c_min=1.0,
                c_max=float(args.rope_qk_c_max),
                min_ratio=float(args.rope_qk_min_ratio),
            )
            for li, info in eq_res.items():
                rope_qk_eq_summary[str(li)] = info
        shards.append(shard.to(device))
    if use_rope_qk_eq and "0" in rope_qk_eq_summary:
        l0_eq = rope_qk_eq_summary["0"]
        print(
            f"Applied lossless RoPE-paired Q/K-norm equalization (L00 k_norm max: "
            f"{l0_eq['kn_max_before']} -> {l0_eq['kn_max_after']}, q_norm max: "
            f"{l0_eq['qn_max_before']} -> {l0_eq['qn_max_after']})",
            flush=True,
        )

    bos_kv_fp32: np.ndarray | None = None
    bos_path: Path | None = None
    bos_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    if args.decoupled_bos_kv:
        bos_kv_fp32 = precompute_bos_kv(
            shards,
            embed_w_fp32,
            bos_id=bos_id,
            max_kv_len=args.max_kv_len,
            decoupled_bos_kv=True,
            device=device,
        )
        bos_path = Path(args.bos_kv_out) if args.bos_kv_out else (out_root / "assets" / "bos_kv_fp32.bin")
        bos_path.parent.mkdir(parents=True, exist_ok=True)
        bos_path.write_bytes(bos_kv_fp32.tobytes())
        print(f"Precomputed decoupled FP32 BOS KV ({bos_kv_fp32.nbytes} bytes) to {bos_path}", flush=True)

    vit_sess = ort.InferenceSession(vit_export_info["onnx_path"], providers=["CPUExecutionProvider"])
    img_ctx_id = meta["img_ctx_id"]
    stop_ids = {meta["eos_token_id"], meta["im_end_token_id"]}

    n_calib = min(max(1, int(args.num_calib_prompts)), len(calib_rows))
    print(
        f"Collecting prefill + {args.calib_decode_steps}-step decode per-layer KV & A16 calibration "
        f"across {n_calib} prompts (normal tokens decoupled from BOS)...",
        flush=True,
    )
    record_calib = {
        "prefill": [[] for _ in range(NUM_SHARDS)],
        "decode": [[] for _ in range(NUM_SHARDS)],
        "kv_samples": [[{"k": [], "v": []} for _ in range(LAYERS_PER_SHARD)] for _ in range(NUM_SHARDS)],
    }
    for row in calib_rows[:n_calib]:
        px = preprocess_image(row["image_path"]).numpy().astype(np.float32)
        vis = torch.from_numpy(vit_sess.run(None, {"pixel_values": px})[0])
        sys_p = get_system_prompt(row.get("output_format", "legacy"))
        prompt = build_chat_prompt(tokenizer, row["prompt"], TOKEN_BUDGET, system_prompt=sys_p)
        pids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
        run_static_4shard_per_layer(
            shards,
            embed_w_fp32,
            final_norm_w,
            lm_head_q8,
            lm_head_scales,
            vis,
            pids,
            img_ctx_id,
            stop_ids,
            max_new_tokens=max(36, int(args.calib_decode_steps)),
            calib_decode_steps=int(args.calib_decode_steps),
            record_calib=record_calib,
            device=device,
            max_kv_len=args.max_kv_len,
            prefill_chunk=args.prefill_chunk,
            decoupled_bos_kv=args.decoupled_bos_kv,
            bos_kv_fp32=bos_kv_fp32,
        )

    # Verify exact match on test cases 1 & 2 (if test_cases_dir exists)
    for idx in (1, 2):
        cdir = test_cases_dir / f"case_{idx}"
        if not (cdir / "pixel_values.raw").exists() or idx >= len(test_manifest):
            continue
        px = np.fromfile(cdir / "pixel_values.raw", dtype=np.float32).reshape(1, 3, 448, 448)
        pids = np.fromfile(cdir / "prompt_ids.bin", dtype=np.int32).tolist()
        vis = torch.from_numpy(vit_sess.run(None, {"pixel_values": px})[0])
        gen_ids = run_static_4shard_per_layer(
            shards,
            embed_w_fp32,
            final_norm_w,
            lm_head_q8,
            lm_head_scales,
            vis,
            pids,
            img_ctx_id,
            stop_ids,
            max_new_tokens=36,
            record_calib=None,
            device=device,
            max_kv_len=args.max_kv_len,
            prefill_chunk=args.prefill_chunk,
            decoupled_bos_kv=args.decoupled_bos_kv,
            bos_kv_fp32=bos_kv_fp32,
        )
        txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        box = parse_bbox_norm1000(txt)
        ref = test_manifest[idx]
        print(f"VERIFY_PLKV case_{idx}: box={box} vs ref={ref.get('bf16_ref_box')} text={txt}", flush=True)

    # Compute tight normal-token per-layer KV percentile ranges (excluding BOS slot 0) + separate BOS ranges
    embed_range = [float(embed_w_fp32.min()), float(embed_w_fp32.max())]
    shard_exports = []
    for s_idx, shard in enumerate(shards):
        layer_kv = []
        layer_bos_kv = []
        for l in range(LAYERS_PER_SHARD):
            k_all = np.concatenate(record_calib["kv_samples"][s_idx][l]["k"], axis=2).reshape(-1)
            v_all = np.concatenate(record_calib["kv_samples"][s_idx][l]["v"], axis=2).reshape(-1)
            k_lo, k_hi = float(np.percentile(k_all, 0.02)), float(np.percentile(k_all, 99.98))
            v_lo, v_hi = float(np.percentile(v_all, 0.02)), float(np.percentile(v_all, 99.98))
            k_pad = max((k_hi - k_lo) * 0.1, 0.5)
            v_pad = max((v_hi - v_lo) * 0.1, 0.2)
            layer_kv.append(
                {"k": [round(k_lo - k_pad, 4), round(k_hi + k_pad, 4)], "v": [round(v_lo - v_pad, 4), round(v_hi + v_pad, 4)]}
            )
            if bos_kv_fp32 is not None:
                bk = bos_kv_fp32[s_idx * LAYERS_PER_SHARD + l, 0]
                bv = bos_kv_fp32[s_idx * LAYERS_PER_SHARD + l, 1]
                bk_lo, bk_hi = float(bk.min()), float(bk.max())
                bv_lo, bv_hi = float(bv.min()), float(bv.max())
                bkp = max((bk_hi - bk_lo) * 0.1, 0.5)
                bvp = max((bv_hi - bv_lo) * 0.1, 0.2)
                layer_bos_kv.append(
                    {"k": [round(bk_lo - bkp, 4), round(bk_hi + bkp, 4)], "v": [round(bv_lo - bvp, 4), round(bv_hi + bvp, 4)]}
                )

        cdir = out_root / args.calib_subdir / f"shard_{s_idx}"
        pre_list = save_calib_lists(
            record_calib["prefill"][s_idx], cdir, "prefill", max_items=int(args.max_prefill_calib), decoupled_bos_kv=args.decoupled_bos_kv
        )
        dec_list = save_calib_lists(
            record_calib["decode"][s_idx], cdir, "decode", max_items=int(args.max_decode_calib), decoupled_bos_kv=args.decoupled_bos_kv
        )
        odir = out_root / args.onnx_subdir / f"shard_{s_idx}"
        pre_onnx = export_shard_onnx(
            shard,
            args.prefill_chunk,
            odir,
            f"shard{s_idx}_prefill",
            max_kv_len=args.max_kv_len,
            decoupled_bos_kv=args.decoupled_bos_kv,
        )
        dec_onnx = export_shard_onnx(
            shard,
            1,
            odir,
            f"shard{s_idx}_decode",
            max_kv_len=args.max_kv_len,
            decoupled_bos_kv=args.decoupled_bos_kv,
        )
        shard_entry: dict[str, Any] = {
            "shard": s_idx,
            "layers": shard.layer_indices,
            "prefill_onnx": str(pre_onnx),
            "decode_onnx": str(dec_onnx),
            "prefill_calib": str(pre_list),
            "decode_calib": str(dec_list),
            "per_layer_kv_ranges": layer_kv,
        }
        if layer_bos_kv:
            shard_entry["per_layer_bos_kv_ranges"] = layer_bos_kv
        shard_exports.append(shard_entry)
        print(f"EXPORTED PLKV SHARD {s_idx}", flush=True)

    plkv_summary: dict[str, Any] = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "meta": meta,
        "embed_tokens_range": [round(embed_range[0], 4), round(embed_range[1], 4)],
        "mask_neg_value": MASK_NEG,
        "quant_granularity": args.quant_granularity,
        "use_conv1x1_proj": use_conv1x1,
        "decoupled_bos_kv": bool(args.decoupled_bos_kv),
        "awq_folding": {
            "enabled": bool(awq_payload is not None and fold_mode != "none"),
            "fold_mode": fold_mode,
            "scales_path": str(args.awq_scales) if args.awq_scales else None,
            "quant_granularity": args.quant_granularity,
            "applied_per_layer": awq_applied_summary,
        },
        "rope_qk_equalization": {
            "enabled": use_rope_qk_eq,
            "c_min": 1.0,
            "c_max": float(args.rope_qk_c_max),
            "min_ratio": float(args.rope_qk_min_ratio),
            "per_layer": rope_qk_eq_summary,
        },
        "calib_coverage": {
            "num_calib_prompts": n_calib,
            "calib_decode_steps": int(args.calib_decode_steps),
            "max_prefill_calib": int(args.max_prefill_calib),
            "max_decode_calib": int(args.max_decode_calib),
            "recorded_prefill_total": len(record_calib["prefill"][0]),
            "recorded_decode_total": len(record_calib["decode"][0]),
        },
        "vit_export": vit_export_info,
        "shard_exports": shard_exports,
    }
    if args.decoupled_bos_kv and bos_path is not None:
        plkv_summary["bos_bypass_enabled"] = True
        plkv_summary["bos_token_id"] = int(bos_id)
        plkv_summary["bos_kv_path"] = str(bos_path)
    (out_root / "export_plkv_summary.json").write_text(json.dumps(plkv_summary, indent=2) + "\n")
    print("PLKV_EXPORT_COMPLETE in", plkv_summary["elapsed_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
