#!/usr/bin/env python3
"""Track B Part 2: Controlled Quantization Ablation Ladder on LaSOT-100 (seed=2481).

Isolates each quantization component on the EXACT 100 test_cases_100_legacy cases:
  Stage 0:  BF16 ViT + BF16 LLM (sanity check vs bf16_100_ref.json = 62.0%)
  Stage 1:  SM8850 QNN ViT W8A16 + BF16 LLM  -> isolates ViT W8A16 alone
  Stage 2:  BF16 ViT + AWQ-folded W4-LPBQ(175)/W8(21) LLM (BF16 KV) -> isolates LLM weights alone
  Stage 3a: BF16 ViT + BF16 LLM + Static Per-Tensor Decoupled BOS INT8 KV -> isolates Static KV8 alone
  Stage 3b: BF16 ViT + AWQ-folded W4-LPBQ(175)/W8(21) LLM + Static Decoupled BOS INT8 KV
  Stage 4:  SM8850 QNN ViT W8A16 + AWQ-folded W4-LPBQ(175)/W8(21) LLM + Static Decoupled BOS INT8 KV
  Stage 4b: Stage 4 + deployed Q8 embed_tokens + Q4 lm_head -> exact Sim-to-Device boundary
            (remaining gap to SM8850 50.0% = QNN HTP A16 static activations / intermediate ops / runtime)
"""

from __future__ import annotations

import copy
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from transformers.cache_utils import DynamicCache

PROJ = Path(__file__).resolve().parents[3]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
from src.common.referring_utils import compute_iou, parse_bbox_norm1000_detailed
from src.evaluation import WORKSPACE_ROOT
from src.quantization.quantize_awq_mixed import quantize_weight_lpbq, quantize_weight_per_row

ROOT = WORKSPACE_ROOT
MODEL_DIR = ROOT / "models/finetuned/internvl3_5-2b-referring-tb256"
CASES_DIR = ROOT / "artifacts/e2e_vlm_sm8850_v2/test_cases_100_legacy"
VIT_QNN_DIR = Path("/tmp/bottleneck_vit_out/tmp_vit_out")
COMPILE_DIR = ROOT / "artifacts/e2e_vlm_sm8850_v2/compile_plkv"
ASSETS_DIR = ROOT / "artifacts/e2e_vlm_sm8850_v2/assets"
AWQ_DIR = ROOT / "results/v2_tests/awq_lpbq"
BF16_REF_JSON = ROOT / "results/v2_tests/bf16_100_ref.json"
OUT_DIR = ROOT / "results/v2_tests/bottleneck_analysis"


def load_static_kv_encodings() -> dict[int, dict[str, tuple[float, int, int]]]:
    """Load exact SM8850 static per-tensor encodings for pk/pv (INT8) & bos_k/bos_v (INT16) across 28 layers."""
    enc: dict[int, dict[str, tuple[float, int, int]]] = {}
    for s in range(4):
        ov = json.loads((COMPILE_DIR / f"shard_{s}_lpbq/shard{s}_dec_ovr.json").read_text())
        by_name = {x["name"]: x for x in ov["activation_encodings"]}
        for local_l in range(7):
            g_l = s * 7 + local_l
            enc[g_l] = {}
            for key in ("pk", "pv", "bos_k", "bos_v"):
                it = by_name[f"{key}_{local_l}"]
                enc[g_l][key] = (float(it["scale"][0]), int(it["offset"][0]), int(it["bw"]))
    return enc


def fake_quant_asym(x: torch.Tensor, scale: float, offset: int, bw: int) -> torch.Tensor:
    qmax = (1 << bw) - 1
    xf = x.float()
    q = torch.clamp(torch.round(xf / scale) - offset, 0.0, float(qmax))
    return ((q + offset) * scale).to(dtype=x.dtype)


class StaticDecoupledBOSKVQuantCache(DynamicCache):
    """Exact replica of SM8850 decoupled BOS (INT16 slot 0) + Static Per-Tensor INT8 KV (slots 1..T) post-RoPE."""

    def __init__(self, kv_enc: dict[int, dict[str, tuple[float, int, int]]]) -> None:
        super().__init__()
        self.kv_enc = kv_enc

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        e = self.kv_enc[layer_idx]
        pk_s, pk_o, pk_bw = e["pk"]
        pv_s, pv_o, pv_bw = e["pv"]
        bk_s, bk_o, bk_bw = e["bos_k"]
        bv_s, bv_o, bv_bw = e["bos_v"]

        cur_len = self.get_seq_length(layer_idx)
        seq = key_states.shape[2]
        if cur_len == 0 and seq > 1:
            # Prefill: slot 0 is BOS (INT16 decoupled), slots 1..T are normal tokens (static per-tensor INT8)
            k_bos = fake_quant_asym(key_states[:, :, :1, :], bk_s, bk_o, bk_bw)
            v_bos = fake_quant_asym(value_states[:, :, :1, :], bv_s, bv_o, bv_bw)
            k_norm = fake_quant_asym(key_states[:, :, 1:, :], pk_s, pk_o, pk_bw)
            v_norm = fake_quant_asym(value_states[:, :, 1:, :], pv_s, pv_o, pv_bw)
            key_q = torch.cat([k_bos, k_norm], dim=2)
            val_q = torch.cat([v_bos, v_norm], dim=2)
        elif cur_len == 0 and seq == 1:
            key_q = fake_quant_asym(key_states, bk_s, bk_o, bk_bw)
            val_q = fake_quant_asym(value_states, bv_s, bv_o, bv_bw)
        else:
            key_q = fake_quant_asym(key_states, pk_s, pk_o, pk_bw)
            val_q = fake_quant_asym(value_states, pv_s, pv_o, pv_bw)
        return super().update(key_q, val_q, layer_idx, cache_kwargs)


def apply_deployed_awq_and_lpbq(
    llm: nn.Module,
    orig_sd: dict[str, torch.Tensor],
    awq_payload: dict[str, Any],
    protected_w8: set[str],
    quantize_weights: bool = True,
    group_size: int = 128,
) -> dict[str, int]:
    """Restore original weights, apply EXACT deployed AWQ folding (awq_scales.json), and optionally W4-LPBQ/W8."""
    # Restore clean weights first
    with torch.no_grad():
        for name, param in llm.named_parameters():
            if name in orig_sd:
                param.data.copy_(orig_sd[name].to(device=param.device, dtype=param.dtype))

    layers_cfg = awq_payload.get("layers", awq_payload)
    scale_clamp = tuple(awq_payload.get("scale_clamp", [0.2, 5.0]))
    max_rmsnorm_abs = float(awq_payload.get("max_rmsnorm_abs", 32.0))

    stats = {"folded_attn": 0, "folded_mlp": 0, "folded_down": 0, "w4_lpbq": 0, "w8_per_row": 0}
    with torch.no_grad():
        for li, layer in enumerate(llm.model.layers):
            entry = layers_cfg.get(str(li), layers_cfg.get(li))
            if isinstance(entry, dict):
                # 1. attn_qkv -> input_layernorm
                s_attn = entry.get("attn_qkv")
                if isinstance(s_attn, dict):
                    s_attn = s_attn.get("scales")
                if s_attn is not None:
                    s = torch.as_tensor(s_attn, dtype=torch.float32, device=layer.input_layernorm.weight.device)
                    s = s.clamp(min=scale_clamp[0], max=scale_clamp[1])
                    min_safe = layer.input_layernorm.weight.float().abs() / max_rmsnorm_abs
                    s = torch.maximum(s, min_safe)
                    if not torch.allclose(s, torch.ones_like(s), atol=1e-6):
                        layer.input_layernorm.weight.copy_((layer.input_layernorm.weight.float() / s).to(layer.input_layernorm.weight.dtype))
                        for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                            proj.weight.copy_((proj.weight.float() * s.unsqueeze(0)).to(proj.weight.dtype))
                        stats["folded_attn"] += 1

                # 2. mlp_gate_up -> post_attention_layernorm
                s_mlp = entry.get("mlp_gate_up")
                if isinstance(s_mlp, dict):
                    s_mlp = s_mlp.get("scales")
                if s_mlp is not None:
                    s = torch.as_tensor(s_mlp, dtype=torch.float32, device=layer.post_attention_layernorm.weight.device)
                    s = s.clamp(min=scale_clamp[0], max=scale_clamp[1])
                    min_safe = layer.post_attention_layernorm.weight.float().abs() / max_rmsnorm_abs
                    s = torch.maximum(s, min_safe)
                    if not torch.allclose(s, torch.ones_like(s), atol=1e-6):
                        layer.post_attention_layernorm.weight.copy_(
                            (layer.post_attention_layernorm.weight.float() / s).to(layer.post_attention_layernorm.weight.dtype)
                        )
                        for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
                            proj.weight.copy_((proj.weight.float() * s.unsqueeze(0)).to(proj.weight.dtype))
                        stats["folded_mlp"] += 1

                # 3. mlp_down -> up_proj
                s_down = entry.get("mlp_down")
                if isinstance(s_down, dict):
                    s_down = s_down.get("scales")
                if s_down is not None:
                    s = torch.as_tensor(s_down, dtype=torch.float32, device=layer.mlp.down_proj.weight.device)
                    s = s.clamp(min=scale_clamp[0], max=scale_clamp[1])
                    if not torch.allclose(s, torch.ones_like(s), atol=1e-6):
                        layer.mlp.up_proj.weight.copy_((layer.mlp.up_proj.weight.float() / s.unsqueeze(1)).to(layer.mlp.up_proj.weight.dtype))
                        layer.mlp.down_proj.weight.copy_((layer.mlp.down_proj.weight.float() * s.unsqueeze(0)).to(layer.mlp.down_proj.weight.dtype))
                        stats["folded_down"] += 1

            if quantize_weights:
                proj_map = {
                    f"model.layers.{li}.self_attn.q_proj": layer.self_attn.q_proj,
                    f"model.layers.{li}.self_attn.k_proj": layer.self_attn.k_proj,
                    f"model.layers.{li}.self_attn.v_proj": layer.self_attn.v_proj,
                    f"model.layers.{li}.self_attn.o_proj": layer.self_attn.o_proj,
                    f"model.layers.{li}.mlp.gate_proj": layer.mlp.gate_proj,
                    f"model.layers.{li}.mlp.up_proj": layer.mlp.up_proj,
                    f"model.layers.{li}.mlp.down_proj": layer.mlp.down_proj,
                }
                for pname, mod in proj_map.items():
                    if pname in protected_w8:
                        wq = quantize_weight_per_row(mod.weight.data, bits=8)
                        stats["w8_per_row"] += 1
                    else:
                        wq = quantize_weight_lpbq(mod.weight.data, bits=4, group_size=group_size)
                        stats["w4_lpbq"] += 1
                    mod.weight.data.copy_(wq)
    return stats


def apply_deployed_q8_embed_and_q4_lmhead(llm: nn.Module, vocab_size: int, hidden_size: int) -> None:
    """Load exact deployed embed_tokens_q8.bin & lm_head_q4.bin into llm.model.embed_tokens & llm.lm_head."""
    with torch.no_grad():
        # embed_tokens_q8: int8[vocab, hidden] * fp32[vocab, 1]
        eq = np.fromfile(ASSETS_DIR / "embed_tokens_q8.bin", dtype=np.int8).reshape(vocab_size, hidden_size)
        es = np.fromfile(ASSETS_DIR / "embed_tokens_scales_fp32.bin", dtype=np.float32).reshape(vocab_size, 1)
        emb = torch.from_numpy(eq.astype(np.float32) * es).to(
            device=llm.model.embed_tokens.weight.device, dtype=llm.model.embed_tokens.weight.dtype
        )
        llm.model.embed_tokens.weight.data.copy_(emb)

        # lm_head_q4: packed uint8[vocab, hidden // 2], group_size = hidden // (scales_len / vocab)
        lm_packed = np.fromfile(ASSETS_DIR / "lm_head_q4.bin", dtype=np.uint8).reshape(vocab_size, hidden_size // 2)
        lm_scales = np.fromfile(ASSETS_DIR / "lm_head_q4_scales_fp32.bin", dtype=np.float32)
        num_groups = lm_scales.size // vocab_size
        gsize = hidden_size // num_groups
        lm_scales = lm_scales.reshape(vocab_size, num_groups, 1)
        # Unpack low nibble (even col) and high nibble (odd col), signed [-8, 7] via (nibble - 8) or two's complement
        # Check format: unpack both conventions and pick the one closest to original lm_head!
        lo = (lm_packed & 0x0F).astype(np.int16)
        hi = ((lm_packed >> 4) & 0x0F).astype(np.int16)
        # Convention A: offset-8 (q in [0..15] -> q - 8)
        u_a = np.empty((vocab_size, hidden_size), dtype=np.float32)
        u_a[:, 0::2] = lo - 8
        u_a[:, 1::2] = hi - 8
        w_a = (u_a.reshape(vocab_size, num_groups, gsize) * lm_scales).reshape(vocab_size, hidden_size)
        # Convention B: 4-bit two's complement (q >= 8 -> q - 16)
        u_b = np.empty((vocab_size, hidden_size), dtype=np.float32)
        u_b[:, 0::2] = np.where(lo >= 8, lo - 16, lo)
        u_b[:, 1::2] = np.where(hi >= 8, hi - 16, hi)
        w_b = (u_b.reshape(vocab_size, num_groups, gsize) * lm_scales).reshape(vocab_size, hidden_size)

        orig_row0 = llm.lm_head.weight.data[:16].float().cpu().numpy()
        err_a = float(np.mean((w_a[:16] - orig_row0) ** 2))
        err_b = float(np.mean((w_b[:16] - orig_row0) ** 2))
        chosen = w_a if err_a <= err_b else w_b
        print(f"  [lm_head_q4] unpacked gsize={gsize} err_offset8={err_a:.3e} err_twos={err_b:.3e} -> using {'offset8' if err_a <= err_b else 'twos'}")
        llm.lm_head.weight.data.copy_(
            torch.from_numpy(chosen).to(device=llm.lm_head.weight.device, dtype=llm.lm_head.weight.dtype)
        )


def greedy_decode_case(
    llm: nn.Module,
    tokenizer,
    prompt_ids: np.ndarray,
    visual_embeds: torch.Tensor,
    img_ctx_id: int,
    stop_ids: set[int],
    kv_enc: dict[int, dict[str, tuple[float, int, int]]] | None = None,
    max_new_tokens: int = 36,
    stop_string: str = "</box>",
) -> tuple[str, list[int], str]:
    device = llm.model.embed_tokens.weight.device
    dtype = llm.model.embed_tokens.weight.dtype

    ids_t = torch.from_numpy(prompt_ids.astype(np.int64)).unsqueeze(0).to(device)
    inputs_embeds = llm.model.embed_tokens(ids_t)  # [1, L, H]
    vis_mask = (ids_t[0] == img_ctx_id)
    n_vis = int(vis_mask.sum().item())
    inputs_embeds[0, vis_mask] = visual_embeds[:n_vis].to(device=device, dtype=dtype)

    past = StaticDecoupledBOSKVQuantCache(kv_enc) if kv_enc is not None else DynamicCache()
    gen_ids: list[int] = []
    stopped_by = "max_tokens"

    with torch.no_grad():
        out = llm(inputs_embeds=inputs_embeds, past_key_values=past, use_cache=True)
        next_tok = int(out.logits[0, -1].argmax().item())
        gen_ids.append(next_tok)
        past = out.past_key_values

        if next_tok in stop_ids:
            stopped_by = "eos"
        else:
            decoded_so_far = tokenizer.decode(gen_ids, skip_special_tokens=False)
            if stop_string and stop_string in decoded_so_far:
                stopped_by = "stop_string"

        for _ in range(max_new_tokens - 1):
            if stopped_by in ("eos", "stop_string"):
                break
            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            out = llm(input_ids=tok_t, past_key_values=past, use_cache=True)
            next_tok = int(out.logits[0, -1].argmax().item())
            gen_ids.append(next_tok)
            past = out.past_key_values
            if next_tok in stop_ids:
                stopped_by = "eos"
                break
            decoded_so_far = tokenizer.decode(gen_ids, skip_special_tokens=False)
            if stop_string and stop_string in decoded_so_far:
                stopped_by = "stop_string"
                break

    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
    return raw_text, gen_ids, stopped_by


def raw_nums(txt: str) -> list[int] | None:
    m = re.search(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", txt or "")
    return [int(x) for x in m.groups()] if m else None


def evaluate_stage(
    stage_name: str,
    llm: nn.Module,
    tokenizer,
    cases_meta: list[dict],
    prompt_ids_list: list[np.ndarray],
    vis_embeds_list: list[torch.Tensor],
    img_ctx_id: int,
    stop_ids: set[int],
    bf16_ref_by_id: dict[int, dict],
    kv_enc: dict[int, dict[str, tuple[float, int, int]]] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    rows = []
    both_pass = reg = rec = both_fail = 0
    clamped_cnt = 0
    over1000_cnt = 0
    trailing_digits: dict[str, int] = {}
    parsed_cnt = strict_cnt = 0
    ious_gt = []
    ious_bf16 = []

    for i, meta in enumerate(cases_meta):
        cid = meta["case_id"]
        gt = meta["gt_box"]
        raw_txt, gen_ids, stopped_by = greedy_decode_case(
            llm, tokenizer, prompt_ids_list[i], vis_embeds_list[i],
            img_ctx_id=img_ctx_id, stop_ids=stop_ids, kv_enc=kv_enc,
        )
        det = parse_bbox_norm1000_detailed(raw_txt)
        box = det["bbox"]
        iou = compute_iou(box, gt) if box is not None else 0.0
        ious_gt.append(iou)
        if box is not None:
            parsed_cnt += 1
        if det["strict_valid"]:
            strict_cnt += 1
        if det["clamped"]:
            clamped_cnt += 1
        rn = raw_nums(raw_txt)
        if rn and any(v > 1000 for v in rn):
            over1000_cnt += 1
            for v in rn:
                if v > 1000:
                    d = str(v)[-1]
                    trailing_digits[d] = trailing_digits.get(d, 0) + 1

        bref = bf16_ref_by_id[cid]
        b_iou = float(bref["bf16_ref_iou"])
        b_box = bref["bf16_ref_box"]
        if box is not None and b_box is not None:
            ious_bf16.append(compute_iou(box, b_box))

        bp = b_iou >= 0.5
        sp = iou >= 0.5
        if bp and sp:
            both_pass += 1
        elif bp and not sp:
            reg += 1
        elif not bp and sp:
            rec += 1
        else:
            both_fail += 1

        rows.append({
            "case_id": cid,
            "iou": round(iou, 4),
            "box": box,
            "raw_nums": rn,
            "clamped": bool(det["clamped"]),
            "strict_valid": bool(det["strict_valid"]),
            "stopped_by": stopped_by,
            "gen_len": len(gen_ids),
            "raw_text": raw_txt,
        })

    elapsed = time.time() - t0
    acc = (both_pass + rec) / len(cases_meta)
    miou = float(np.mean(ious_gt))
    summary = {
        "stage": stage_name,
        "elapsed_s": round(elapsed, 2),
        "acc_at_0_5": round(acc, 4),
        "mean_iou": round(miou, 4),
        "parse_rate": round(parsed_cnt / len(cases_meta), 4),
        "strict_parse_rate": round(strict_cnt / len(cases_meta), 4),
        "clamped_count": clamped_cnt,
        "over1000_count": over1000_cnt,
        "spurious_trailing_digits": trailing_digits,
        "mean_iou_vs_bf16": round(float(np.mean(ious_bf16)), 4) if ious_bf16 else 0.0,
        "confusion_vs_bf16": {
            "both_pass": both_pass,
            "bf16_pass_stage_fail": reg,
            "bf16_fail_stage_pass": rec,
            "both_fail": both_fail,
        },
        "cases": rows,
    }
    print(
        f"[{stage_name}] Acc@0.5={acc:.4f} | mIoU={miou:.4f} | parse={parsed_cnt}/100 | "
        f"clamped={clamped_cnt} (>1000={over1000_cnt}, trail={trailing_digits}) | "
        f"vsBF16: BP={both_pass} Reg={reg} Rec={rec} BF={both_fail} | {elapsed:.1f}s",
        flush=True,
    )
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    print(f"Loading InternVL3.5-2B from {MODEL_DIR} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(
        str(MODEL_DIR), torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True
    ).to(device).eval()

    img_ctx_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_ids = {tokenizer.eos_token_id, im_end_id}
    print(f"img_ctx_id={img_ctx_id}, stop_ids={stop_ids}", flush=True)

    # Load all 100 cases, BF16 reference, and QNN SM8850 ViT W8A16 embeddings
    bf16_ref = json.loads(BF16_REF_JSON.read_text())["legacy"]["cases"]
    bf16_ref_by_id = {c["case_id"]: c for c in bf16_ref}

    cases_meta: list[dict] = []
    prompt_ids_list: list[np.ndarray] = []
    bf16_vis_list: list[torch.Tensor] = []
    qnn_vis_list: list[torch.Tensor] = []

    cos_list, rel_l2_list, max_abs_list, rmse_list = [], [], [], []
    bf16_abs_max, qnn_abs_max = 0.0, 0.0

    print("Computing PyTorch BF16 ViT embeddings & comparing with SM8850 QNN ViT W8A16 across 100 images...", flush=True)
    with torch.no_grad():
        for i in range(100):
            cdir = CASES_DIR / f"case_{i}"
            meta = json.loads((cdir / "meta.json").read_text())
            cases_meta.append(meta)
            pids = np.fromfile(cdir / "prompt_ids.bin", dtype=np.int32)
            prompt_ids_list.append(pids)

            px = np.fromfile(cdir / "pixel_values.raw", dtype=np.float32).reshape(1, 3, 448, 448)
            px_t = torch.from_numpy(px).to(device=device, dtype=torch.bfloat16)
            v_bf16 = model.extract_feature(px_t)[0].float().cpu()  # [256, 2048]
            v_qnn = torch.from_numpy(
                np.fromfile(VIT_QNN_DIR / f"Result_{i}/visual_embeddings.raw", dtype=np.float32).reshape(256, 2048)
            )
            bf16_vis_list.append(v_bf16)
            qnn_vis_list.append(v_qnn)

            diff = v_qnn - v_bf16
            cos = float(torch.nn.functional.cosine_similarity(v_qnn.flatten(), v_bf16.flatten(), dim=0).item())
            rel_l2 = float(diff.norm().item() / max(v_bf16.norm().item(), 1e-8))
            max_abs = float(diff.abs().max().item())
            rmse = float(torch.sqrt(torch.mean(diff ** 2)).item())
            cos_list.append(cos)
            rel_l2_list.append(rel_l2)
            max_abs_list.append(max_abs)
            rmse_list.append(rmse)
            bf16_abs_max = max(bf16_abs_max, float(v_bf16.abs().max().item()))
            qnn_abs_max = max(qnn_abs_max, float(v_qnn.abs().max().item()))

    vit_stats = {
        "num_images": 100,
        "embedding_shape": [256, 2048],
        "cosine_mean": round(float(np.mean(cos_list)), 6),
        "cosine_min": round(float(np.min(cos_list)), 6),
        "cosine_p10": round(float(np.percentile(cos_list, 10)), 6),
        "rel_l2_mean": round(float(np.mean(rel_l2_list)), 6),
        "rel_l2_max": round(float(np.max(rel_l2_list)), 6),
        "rmse_mean": round(float(np.mean(rmse_list)), 6),
        "max_abs_diff_mean": round(float(np.mean(max_abs_list)), 5),
        "max_abs_diff_global_max": round(float(np.max(max_abs_list)), 5),
        "bf16_vit_global_abs_max": round(bf16_abs_max, 4),
        "qnn_vit_global_abs_max": round(qnn_abs_max, 4),
    }
    print(f"[ViT W8A16 vs BF16] {json.dumps(vit_stats)}", flush=True)

    # Free vision encoder VRAM; keep only LLM on GPU
    llm = model.language_model
    del model.vision_model
    del model.mlp1
    torch.cuda.empty_cache()

    # Keep CPU copy of clean BF16 LLM weights
    orig_sd = {k: v.detach().cpu().clone() for k, v in llm.named_parameters()}
    kv_enc = load_static_kv_encodings()
    awq_payload = json.loads((AWQ_DIR / "awq_scales.json").read_text())
    sens_payload = json.loads((AWQ_DIR / "sensitive_layers.json").read_text())
    protected_w8 = set(sens_payload["protected_w8a16"])
    print(f"Loaded AWQ scales + {len(protected_w8)} protected W8 layers + 28-layer static KV8/BOS16 encodings.", flush=True)

    results: dict[str, Any] = {"vit_w8a16_vs_bf16_numerical": vit_stats, "stages": {}}

    # Stage 0: BF16 ViT + BF16 LLM (sanity check)
    results["stages"]["stage0_bf16_vit_bf16_llm"] = evaluate_stage(
        "stage0_bf16_vit_bf16_llm", llm, tokenizer, cases_meta, prompt_ids_list, bf16_vis_list,
        img_ctx_id, stop_ids, bf16_ref_by_id, kv_enc=None,
    )

    # Stage 1: SM8850 QNN ViT W8A16 + BF16 LLM (isolates ViT W8A16 alone)
    results["stages"]["stage1_qnn_vit_bf16_llm"] = evaluate_stage(
        "stage1_qnn_vit_bf16_llm", llm, tokenizer, cases_meta, prompt_ids_list, qnn_vis_list,
        img_ctx_id, stop_ids, bf16_ref_by_id, kv_enc=None,
    )

    # Stage 3a: BF16 ViT + BF16 LLM + Static Decoupled BOS INT8 KV (isolates Static Per-Tensor KV8 alone)
    results["stages"]["stage3a_bf16_vit_bf16_llm_static_kv8"] = evaluate_stage(
        "stage3a_bf16_vit_bf16_llm_static_kv8", llm, tokenizer, cases_meta, prompt_ids_list, bf16_vis_list,
        img_ctx_id, stop_ids, bf16_ref_by_id, kv_enc=kv_enc,
    )

    # Stage 2: BF16 ViT + AWQ-folded W4-LPBQ(175)/W8(21) LLM (BF16 KV) (isolates deployed LLM weights alone)
    w_stats = apply_deployed_awq_and_lpbq(llm, orig_sd, awq_payload, protected_w8, quantize_weights=True, group_size=128)
    print(f"  Applied deployed AWQ+LPBQ weights: {w_stats}", flush=True)
    results["weight_quant_stats"] = w_stats
    results["stages"]["stage2_bf16_vit_lpbq_llm"] = evaluate_stage(
        "stage2_bf16_vit_lpbq_llm", llm, tokenizer, cases_meta, prompt_ids_list, bf16_vis_list,
        img_ctx_id, stop_ids, bf16_ref_by_id, kv_enc=None,
    )

    # Stage 3b: BF16 ViT + AWQ-folded W4-LPBQ(175)/W8(21) LLM + Static Decoupled BOS INT8 KV
    results["stages"]["stage3b_bf16_vit_lpbq_llm_static_kv8"] = evaluate_stage(
        "stage3b_bf16_vit_lpbq_llm_static_kv8", llm, tokenizer, cases_meta, prompt_ids_list, bf16_vis_list,
        img_ctx_id, stop_ids, bf16_ref_by_id, kv_enc=kv_enc,
    )

    # Stage 4: SM8850 QNN ViT W8A16 + AWQ-folded W4-LPBQ(175)/W8(21) LLM + Static Decoupled BOS INT8 KV
    results["stages"]["stage4_qnn_vit_lpbq_llm_static_kv8"] = evaluate_stage(
        "stage4_qnn_vit_lpbq_llm_static_kv8", llm, tokenizer, cases_meta, prompt_ids_list, qnn_vis_list,
        img_ctx_id, stop_ids, bf16_ref_by_id, kv_enc=kv_enc,
    )

    # Stage 4b: Stage 4 + deployed Q8 embed_tokens + Q4 lm_head
    vocab_size, hidden_size = llm.model.embed_tokens.weight.shape
    apply_deployed_q8_embed_and_q4_lmhead(llm, vocab_size=vocab_size, hidden_size=hidden_size)
    results["stages"]["stage4b_qnn_vit_lpbq_llm_static_kv8_q8emb_q4lm"] = evaluate_stage(
        "stage4b_qnn_vit_lpbq_llm_static_kv8_q8emb_q4lm", llm, tokenizer, cases_meta, prompt_ids_list, qnn_vis_list,
        img_ctx_id, stop_ids, bf16_ref_by_id, kv_enc=kv_enc,
    )

    out_path = OUT_DIR / "part2_pytorch_ablation_ladder.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSaved full Part 2 ablation ladder to {out_path}", flush=True)


if __name__ == "__main__":
    main()
