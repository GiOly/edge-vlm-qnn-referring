#!/usr/bin/env python3
"""Track B Part 2b: Exact SM8850 Chunk-64 Static Per-Tensor INT8 KV Isolation (K-only vs V-only vs Full vs KV16).

Matches StaticQwen3DecoupledBOSPerLayerKVShard & edgevlm_qnn.cpp EXACTLY:
  - Slot 0 (BOS) is stored at INT16 (bos_k_l / bos_v_l).
  - Prefill runs in 64-token chunks starting at pos=1 (after BOS).
  - Inside every prefill chunk (seq=64) and every decode step (seq=1), current k_cur & v_cur
    remain in high precision (A16/BF16) for self-attention, while past tokens (pk_l / pv_l)
    are quantized to Static Per-Tensor INT8 using exact shard{0..3}_dec_ovr.json encodings.
  - Also uses exact split_half_32_bias8 unpacking for lm_head_q4.bin.
"""

from __future__ import annotations

import json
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


def fake_quant_static_range_bits(x: torch.Tensor, lo: float, hi: float, bw: int) -> torch.Tensor:
    qmax = (1 << bw) - 1
    scale = (hi - lo) / float(qmax)
    offset = int(round(lo / scale))
    return fake_quant_asym(x, scale, offset, bw)


class ExactSM8850StaticKVCache(DynamicCache):
    """Exact replica of SM8850 StaticQwen3DecoupledBOSPerLayerKVShard KV precision:
      - Current chunk / token (k_cur, v_cur) stays in BF16 (A16) during self-attention!
      - Stored past cache holds BOS at INT16 and normal past tokens at Static Per-Tensor INT8 (or K-only/V-only/INT16).
    """

    def __init__(
        self,
        kv_enc: dict[int, dict[str, tuple[float, int, int]]],
        quant_k: bool = True,
        quant_v: bool = True,
        override_bw: int | None = None,
    ) -> None:
        super().__init__()
        self.kv_enc = kv_enc
        self.quant_k = quant_k
        self.quant_v = quant_v
        self.override_bw = override_bw

    def _quant_tensor(self, x: torch.Tensor, spec: tuple[float, int, int], enable: bool) -> torch.Tensor:
        if not enable:
            return x
        sc, off, bw = spec
        if self.override_bw is not None and self.override_bw != bw:
            lo = off * sc
            hi = ((1 << bw) - 1 + off) * sc
            return fake_quant_static_range_bits(x, lo, hi, self.override_bw)
        return fake_quant_asym(x, sc, off, bw)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        e = self.kv_enc[layer_idx]
        cur_len = self.get_seq_length(layer_idx)

        # Build high-precision attention K/V: [already_stored_past_quantized, unquantized_cur]
        if cur_len > 0:
            attn_k = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            attn_v = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        else:
            attn_k = key_states
            attn_v = value_states

        # Now quantize the newly produced (k_cur, v_cur) BEFORE storing into past cache for future chunks/steps!
        if cur_len == 0:
            # First call is BOS alone (seq=1) in chunked prefill!
            if key_states.shape[-2] == 1:
                store_k = fake_quant_asym(key_states, *e["bos_k"])
                store_v = fake_quant_asym(value_states, *e["bos_v"])
            else:
                k_bos = fake_quant_asym(key_states[:, :, :1, :], *e["bos_k"])
                v_bos = fake_quant_asym(value_states[:, :, :1, :], *e["bos_v"])
                k_n = self._quant_tensor(key_states[:, :, 1:, :], e["pk"], self.quant_k)
                v_n = self._quant_tensor(value_states[:, :, 1:, :], e["pv"], self.quant_v)
                store_k = torch.cat([k_bos, k_n], dim=-2)
                store_v = torch.cat([v_bos, v_n], dim=-2)
        else:
            store_k = self._quant_tensor(key_states, e["pk"], self.quant_k)
            store_v = self._quant_tensor(value_states, e["pv"], self.quant_v)

        # Append quantized store_k/store_v into DynamicCache storage
        super().update(store_k, store_v, layer_idx, cache_kwargs)
        # Return [past_quantized, cur_A16] to self-attention (exact match to QNN HTP graph!)
        return attn_k, attn_v


def apply_deployed_awq_and_lpbq(
    llm: nn.Module,
    orig_sd: dict[str, torch.Tensor],
    awq_payload: dict[str, Any],
    protected_w8: set[str],
    quantize_weights: bool = True,
    group_size: int = 128,
) -> None:
    with torch.no_grad():
        for name, param in llm.named_parameters():
            if name in orig_sd:
                param.data.copy_(orig_sd[name].to(device=param.device, dtype=param.dtype))
    if not quantize_weights:
        return

    layers_cfg = awq_payload.get("layers", awq_payload)
    scale_clamp = tuple(awq_payload.get("scale_clamp", [0.2, 5.0]))
    max_rmsnorm_abs = float(awq_payload.get("max_rmsnorm_abs", 32.0))
    with torch.no_grad():
        for li, layer in enumerate(llm.model.layers):
            entry = layers_cfg.get(str(li), layers_cfg.get(li))
            if isinstance(entry, dict):
                s_attn = entry.get("attn_qkv")
                if isinstance(s_attn, dict): s_attn = s_attn.get("scales")
                if s_attn is not None:
                    s = torch.as_tensor(s_attn, dtype=torch.float32, device=layer.input_layernorm.weight.device).clamp(*scale_clamp)
                    s = torch.maximum(s, layer.input_layernorm.weight.float().abs() / max_rmsnorm_abs)
                    if not torch.allclose(s, torch.ones_like(s), atol=1e-6):
                        layer.input_layernorm.weight.copy_((layer.input_layernorm.weight.float() / s).to(layer.input_layernorm.weight.dtype))
                        for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                            proj.weight.copy_((proj.weight.float() * s.unsqueeze(0)).to(proj.weight.dtype))
                s_mlp = entry.get("mlp_gate_up")
                if isinstance(s_mlp, dict): s_mlp = s_mlp.get("scales")
                if s_mlp is not None:
                    s = torch.as_tensor(s_mlp, dtype=torch.float32, device=layer.post_attention_layernorm.weight.device).clamp(*scale_clamp)
                    s = torch.maximum(s, layer.post_attention_layernorm.weight.float().abs() / max_rmsnorm_abs)
                    if not torch.allclose(s, torch.ones_like(s), atol=1e-6):
                        layer.post_attention_layernorm.weight.copy_((layer.post_attention_layernorm.weight.float() / s).to(layer.post_attention_layernorm.weight.dtype))
                        for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
                            proj.weight.copy_((proj.weight.float() * s.unsqueeze(0)).to(proj.weight.dtype))
                s_down = entry.get("mlp_down")
                if isinstance(s_down, dict): s_down = s_down.get("scales")
                if s_down is not None:
                    s = torch.as_tensor(s_down, dtype=torch.float32, device=layer.mlp.down_proj.weight.device).clamp(*scale_clamp)
                    if not torch.allclose(s, torch.ones_like(s), atol=1e-6):
                        layer.mlp.up_proj.weight.copy_((layer.mlp.up_proj.weight.float() / s.unsqueeze(1)).to(layer.mlp.up_proj.weight.dtype))
                        layer.mlp.down_proj.weight.copy_((layer.mlp.down_proj.weight.float() * s.unsqueeze(0)).to(layer.mlp.down_proj.weight.dtype))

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
                    mod.weight.data.copy_(quantize_weight_per_row(mod.weight.data, bits=8))
                else:
                    mod.weight.data.copy_(quantize_weight_lpbq(mod.weight.data, bits=4, group_size=group_size))


def apply_q8_embed_and_split32_q4_lmhead(llm: nn.Module, use_q8_embed: bool, use_q4_lm: bool) -> None:
    vocab_size, hidden_size = llm.model.embed_tokens.weight.shape
    with torch.no_grad():
        if use_q8_embed:
            eq = np.fromfile(ASSETS_DIR / "embed_tokens_q8.bin", dtype=np.int8).reshape(vocab_size, hidden_size)
            es = np.fromfile(ASSETS_DIR / "embed_tokens_scales_fp32.bin", dtype=np.float32).reshape(vocab_size, 1)
            emb = torch.from_numpy(eq.astype(np.float32) * es).to(
                device=llm.model.embed_tokens.weight.device, dtype=llm.model.embed_tokens.weight.dtype
            )
            llm.model.embed_tokens.weight.data.copy_(emb)
        if use_q4_lm:
            # Exact split_half_32_bias8 unpacking (matches edgevlm_qnn.cpp lines 1625-1646)
            lm_packed = np.fromfile(ASSETS_DIR / "lm_head_q4.bin", dtype=np.uint8).reshape(vocab_size, hidden_size // 32, 16)
            lm_scales = np.fromfile(ASSETS_DIR / "lm_head_q4_scales_fp32.bin", dtype=np.float32)
            num_groups = lm_scales.size // vocab_size
            gsize = hidden_size // num_groups
            lo = (lm_packed & 0x0F).astype(np.float32) - 8.0
            hi = ((lm_packed >> 4) & 0x0F).astype(np.float32) - 8.0
            unpacked = np.concatenate([lo, hi], axis=2).reshape(vocab_size, num_groups, gsize)
            w_q4 = (unpacked * lm_scales.reshape(vocab_size, num_groups, 1)).reshape(vocab_size, hidden_size)
            orig_row0 = llm.lm_head.weight.data[:16].float().cpu().numpy()
            mse = float(np.mean((w_q4[:16] - orig_row0) ** 2))
            cos = float(np.sum(w_q4[:16] * orig_row0) / (np.linalg.norm(w_q4[:16]) * np.linalg.norm(orig_row0)))
            print(f"  [lm_head_q4 split_half_32_bias8] gsize={gsize} mse={mse:.3e} cos={cos:.6f}", flush=True)
            llm.lm_head.weight.data.copy_(
                torch.from_numpy(w_q4).to(device=llm.lm_head.weight.device, dtype=llm.lm_head.weight.dtype)
            )


def greedy_decode_chunked_sm8850(
    llm: nn.Module,
    tokenizer,
    prompt_ids: np.ndarray,
    visual_embeds: torch.Tensor,
    img_ctx_id: int,
    stop_ids: set[int],
    past: DynamicCache,
    prefill_chunk: int = 64,
    max_new_tokens: int = 36,
    stop_string: str = "</box>",
) -> tuple[str, list[int], str]:
    device = llm.model.embed_tokens.weight.device
    dtype = llm.model.embed_tokens.weight.dtype

    ids_t = torch.from_numpy(prompt_ids.astype(np.int64)).unsqueeze(0).to(device)
    full_embeds = llm.model.embed_tokens(ids_t)  # [1, L, H]
    vis_mask = (ids_t[0] == img_ctx_id)
    n_vis = int(vis_mask.sum().item())
    full_embeds[0, vis_mask] = visual_embeds[:n_vis].to(device=device, dtype=dtype)
    prompt_len = full_embeds.shape[1]

    gen_ids: list[int] = []
    stopped_by = "max_tokens"

    with torch.no_grad():
        # Step 1: BOS token (pos 0) -> populates INT16 bos_k / bos_v in cache
        out = llm(inputs_embeds=full_embeds[:, :1, :], past_key_values=past, use_cache=True)
        past = out.past_key_values
        # Step 2: Chunk-64 prefill for positions 1..prompt_len-1 (exact match to edgevlm_qnn.cpp!)
        cur = 1
        while cur < prompt_len:
            end = min(prompt_len, cur + prefill_chunk)
            out = llm(inputs_embeds=full_embeds[:, cur:end, :], past_key_values=past, use_cache=True)
            past = out.past_key_values
            cur = end

        next_tok = int(out.logits[0, -1].argmax().item())
        gen_ids.append(next_tok)
        if next_tok in stop_ids:
            stopped_by = "eos"
        else:
            if stop_string and stop_string in tokenizer.decode(gen_ids, skip_special_tokens=False):
                stopped_by = "stop_string"

        for _ in range(max_new_tokens - 1):
            if stopped_by in ("eos", "stop_string"):
                break
            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            out = llm(input_ids=tok_t, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax().item())
            gen_ids.append(next_tok)
            if next_tok in stop_ids:
                stopped_by = "eos"
                break
            if stop_string and stop_string in tokenizer.decode(gen_ids, skip_special_tokens=False):
                stopped_by = "stop_string"
                break

    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
    return raw_text, gen_ids, stopped_by


def raw_nums(txt: str) -> list[int] | None:
    m = re.search(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", txt or "")
    return [int(x) for x in m.groups()] if m else None


def eval_cfg(
    label: str,
    llm: nn.Module,
    tokenizer,
    cases_meta: list[dict],
    prompt_ids_list: list[np.ndarray],
    vis_list: list[torch.Tensor],
    img_ctx_id: int,
    stop_ids: set[int],
    bf16_by_id: dict[int, dict],
    cache_factory,
) -> dict[str, Any]:
    t0 = time.time()
    bp = reg = rec = bf = clamped = over1000 = parsed = strict = 0
    trailing: dict[str, int] = {}
    ious_gt, ious_bf = [], []
    rows = []
    for i, meta in enumerate(cases_meta):
        cid = meta["case_id"]
        gt = meta["gt_box"]
        raw_txt, gen_ids, stopped_by = greedy_decode_chunked_sm8850(
            llm, tokenizer, prompt_ids_list[i], vis_list[i], img_ctx_id, stop_ids, cache_factory()
        )
        det = parse_bbox_norm1000_detailed(raw_txt)
        box = det["bbox"]
        iou = compute_iou(box, gt) if box is not None else 0.0
        ious_gt.append(iou)
        if box is not None: parsed += 1
        if det["strict_valid"]: strict += 1
        if det["clamped"]: clamped += 1
        rn = raw_nums(raw_txt)
        if rn and any(v > 1000 for v in rn):
            over1000 += 1
            for v in rn:
                if v > 1000:
                    d = str(v)[-1]
                    trailing[d] = trailing.get(d, 0) + 1
        bref = bf16_by_id[cid]
        if box is not None and bref["bf16_ref_box"] is not None:
            ious_bf.append(compute_iou(box, bref["bf16_ref_box"]))
        b_p, s_p = bref["bf16_ref_iou"] >= 0.5, iou >= 0.5
        if b_p and s_p: bp += 1
        elif b_p and not s_p: reg += 1
        elif not b_p and s_p: rec += 1
        else: bf += 1
        rows.append({"case_id": cid, "iou": round(iou, 4), "box": box, "raw_nums": rn, "clamped": bool(det["clamped"]), "raw_text": raw_txt})

    elapsed = time.time() - t0
    acc = (bp + rec) / 100.0
    miou = float(np.mean(ious_gt))
    out = {
        "label": label,
        "elapsed_s": round(elapsed, 2),
        "acc_at_0_5": round(acc, 4),
        "mean_iou": round(miou, 4),
        "parse_rate": round(parsed / 100.0, 4),
        "strict_parse_rate": round(strict / 100.0, 4),
        "clamped_count": clamped,
        "over1000_count": over1000,
        "spurious_trailing_digits": trailing,
        "mean_iou_vs_bf16": round(float(np.mean(ious_bf)), 4) if ious_bf else 0.0,
        "confusion_vs_bf16": {"both_pass": bp, "bf16_pass_stage_fail": reg, "bf16_fail_stage_pass": rec, "both_fail": bf},
        "cases": rows,
    }
    print(
        f"[{label}] Acc@0.5={acc:.4f} | mIoU={miou:.4f} | parse={parsed}/100 | "
        f"clamped={clamped} (>1000={over1000}, trail={trailing}) | "
        f"vsBF16: BP={bp} Reg={reg} Rec={rec} BF={bf} | {elapsed:.1f}s",
        flush=True,
    )
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    print(f"Loading model for exact SM8850 chunk-64 KV isolation on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(str(MODEL_DIR), torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True).to(device).eval()
    img_ctx_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    stop_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}

    bf16_by_id = {c["case_id"]: c for c in json.loads(BF16_REF_JSON.read_text())["legacy"]["cases"]}
    cases_meta, prompt_ids_list, bf16_vis_list, qnn_vis_list = [], [], [], []
    with torch.no_grad():
        for i in range(100):
            cdir = CASES_DIR / f"case_{i}"
            cases_meta.append(json.loads((cdir / "meta.json").read_text()))
            prompt_ids_list.append(np.fromfile(cdir / "prompt_ids.bin", dtype=np.int32))
            px = np.fromfile(cdir / "pixel_values.raw", dtype=np.float32).reshape(1, 3, 448, 448)
            bf16_vis_list.append(model.extract_feature(torch.from_numpy(px).to(device=device, dtype=torch.bfloat16))[0].float().cpu())
            qnn_vis_list.append(torch.from_numpy(np.fromfile(VIT_QNN_DIR / f"Result_{i}/visual_embeddings.raw", dtype=np.float32).reshape(256, 2048)))

    llm = model.language_model
    del model.vision_model, model.mlp1
    torch.cuda.empty_cache()

    orig_sd = {k: v.detach().cpu().clone() for k, v in llm.named_parameters()}
    kv_enc = load_static_kv_encodings()
    awq_payload = json.loads((AWQ_DIR / "awq_scales.json").read_text())
    protected_w8 = set(json.loads((AWQ_DIR / "sensitive_layers.json").read_text())["protected_w8a16"])

    res: dict[str, Any] = {}
    # K1: BF16 ViT + BF16 LLM + Exact SM8850 Chunk-64 Static INT8 KV (both K & V)
    res["k1_bf16_llm_exact_chunk64_kv8"] = eval_cfg(
        "k1_bf16_llm_exact_chunk64_kv8", llm, tokenizer, cases_meta, prompt_ids_list, bf16_vis_list,
        img_ctx_id, stop_ids, bf16_by_id,
        lambda: ExactSM8850StaticKVCache(kv_enc, quant_k=True, quant_v=True),
    )
    # K2a: ONLY Key static INT8 (V kept BF16)
    res["k2a_bf16_llm_exact_chunk64_k8_only"] = eval_cfg(
        "k2a_bf16_llm_exact_chunk64_k8_only", llm, tokenizer, cases_meta, prompt_ids_list, bf16_vis_list,
        img_ctx_id, stop_ids, bf16_by_id,
        lambda: ExactSM8850StaticKVCache(kv_enc, quant_k=True, quant_v=False),
    )
    # K2b: ONLY Value static INT8 (K kept BF16)
    res["k2b_bf16_llm_exact_chunk64_v8_only"] = eval_cfg(
        "k2b_bf16_llm_exact_chunk64_v8_only", llm, tokenizer, cases_meta, prompt_ids_list, bf16_vis_list,
        img_ctx_id, stop_ids, bf16_by_id,
        lambda: ExactSM8850StaticKVCache(kv_enc, quant_k=False, quant_v=True),
    )

    # Now apply deployed AWQ-folded W4-LPBQ(175)/W8(21) weights
    apply_deployed_awq_and_lpbq(llm, orig_sd, awq_payload, protected_w8, quantize_weights=True, group_size=128)

    # K4 (counterfactual): QNN ViT W8A16 + AWQ-LPBQ(175)/W8(21) + Static INT16 KV (proves KV16 recovery!)
    res["k4_qnnvit_lpbq_static_kv16_counterfactual"] = eval_cfg(
        "k4_qnnvit_lpbq_static_kv16_counterfactual", llm, tokenizer, cases_meta, prompt_ids_list, qnn_vis_list,
        img_ctx_id, stop_ids, bf16_by_id,
        lambda: ExactSM8850StaticKVCache(kv_enc, quant_k=True, quant_v=True, override_bw=16),
    )

    # K3a: QNN ViT W8A16 + AWQ-LPBQ(175)/W8(21) + Exact Chunk-64 Static INT8 KV (FP16 embed, BF16 lm_head)
    res["k3a_qnnvit_lpbq_exact_chunk64_kv8_fp16emb"] = eval_cfg(
        "k3a_qnnvit_lpbq_exact_chunk64_kv8_fp16emb", llm, tokenizer, cases_meta, prompt_ids_list, qnn_vis_list,
        img_ctx_id, stop_ids, bf16_by_id,
        lambda: ExactSM8850StaticKVCache(kv_enc, quant_k=True, quant_v=True),
    )

    # K3b: Full Sim-to-Device replica (+ Q8 embed + split32 Q4 lm_head)
    apply_q8_embed_and_split32_q4_lmhead(llm, use_q8_embed=True, use_q4_lm=True)
    res["k3b_qnnvit_lpbq_exact_chunk64_kv8_q8emb_q4lm"] = eval_cfg(
        "k3b_qnnvit_lpbq_exact_chunk64_kv8_q8emb_q4lm", llm, tokenizer, cases_meta, prompt_ids_list, qnn_vis_list,
        img_ctx_id, stop_ids, bf16_by_id,
        lambda: ExactSM8850StaticKVCache(kv_enc, quant_k=True, quant_v=True),
    )

    out_path = OUT_DIR / "part2b_exact_kv_isolation.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSaved Part 2b exact KV isolation results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
