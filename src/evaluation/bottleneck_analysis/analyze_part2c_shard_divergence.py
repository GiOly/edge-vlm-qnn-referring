#!/usr/bin/env python3
"""Track B Part 2c: Per-Shard Hidden-State Divergence (SM8850 --debug-dump vs PyTorch BF16 / LPBQ / Static-KV8)
and exact KV-scale diagnostic on 8 representative LaSOT cases.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from transformers.cache_utils import DynamicCache

PROJ = Path(__file__).resolve().parents[3]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
from src.evaluation import WORKSPACE_ROOT
from src.evaluation.bottleneck_analysis.run_part2b_exact_kv_isolation import (
    ExactSM8850StaticKVCache,
    apply_deployed_awq_and_lpbq,
    apply_q8_embed_and_split32_q4_lmhead,
    load_static_kv_encodings,
)

ROOT = WORKSPACE_ROOT
MODEL_DIR = ROOT / "models/finetuned/internvl3_5-2b-referring-tb256"
CASES_DIR = ROOT / "artifacts/e2e_vlm_sm8850_v2/test_cases_100_legacy"
AWQ_DIR = ROOT / "results/v2_tests/awq_lpbq"
DBG_ROOT = Path("/tmp/sm8850_shard_dbg")
OUT_DIR = ROOT / "results/v2_tests/bottleneck_analysis"

CASES = [
    (41, "clamped_digit_reg"),
    (52, "clamped_digit_reg"),
    (73, "clamped_digit_reg"),
    (86, "clamped_digit_reg"),
    (26, "near_miss_reg"),
    (1, "wrong_object_flip_reg"),
    (2, "clean_both_pass"),
    (6, "clean_both_pass"),
]


def vec_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    rel = float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-12))
    max_abs = float(np.max(np.abs(af - bf)))
    return {"cosine": round(cos, 6), "rel_l2": round(rel, 6), "max_abs": round(max_abs, 4)}


def run_prefill_collect_shards(
    llm,
    prompt_ids: np.ndarray,
    vis_emb: torch.Tensor,
    img_ctx_id: int,
    past: DynamicCache,
    chunked: bool = False,
) -> tuple[dict[int, np.ndarray], torch.Tensor]:
    device = llm.model.embed_tokens.weight.device
    dtype = llm.model.embed_tokens.weight.dtype
    ids_t = torch.from_numpy(prompt_ids.astype(np.int64)).unsqueeze(0).to(device)
    full_embeds = llm.model.embed_tokens(ids_t)
    vis_mask = (ids_t[0] == img_ctx_id)
    full_embeds[0, vis_mask] = vis_emb[: int(vis_mask.sum().item())].to(device=device, dtype=dtype)
    prompt_len = full_embeds.shape[1]

    captured: dict[int, np.ndarray] = {}
    hooks = []

    def make_hook(shard_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[shard_idx] = h[0, -1, :].float().detach().cpu().numpy()
        return _hook

    for s_idx, layer_idx in enumerate([6, 13, 20, 27]):
        hooks.append(llm.model.layers[layer_idx].register_forward_hook(make_hook(s_idx)))

    try:
        with torch.no_grad():
            if not chunked:
                out = llm(inputs_embeds=full_embeds, past_key_values=past, use_cache=True)
            else:
                out = llm(inputs_embeds=full_embeds[:, :1, :], past_key_values=past, use_cache=True)
                past = out.past_key_values
                cur = 1
                while cur < prompt_len:
                    end = min(prompt_len, cur + 64)
                    out = llm(inputs_embeds=full_embeds[:, cur:end, :], past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    cur = end
            logits = out.logits[0, -1].float().cpu()
    finally:
        for h in hooks:
            h.remove()
    return captured, logits


def main() -> None:
    device = "cuda:0"
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(str(MODEL_DIR), torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True).to(device).eval()
    img_ctx_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    # Precompute BF16 & SM8850 ViT embeddings for the 8 cases
    bf16_vis, sm_vis, pids_map = {}, {}, {}
    with torch.no_grad():
        for cid, _ in CASES:
            cdir = CASES_DIR / f"case_{cid}"
            pids_map[cid] = np.fromfile(cdir / "prompt_ids.bin", dtype=np.int32)
            px = np.fromfile(cdir / "pixel_values.raw", dtype=np.float32).reshape(1, 3, 448, 448)
            bf16_vis[cid] = model.extract_feature(torch.from_numpy(px).to(device=device, dtype=torch.bfloat16))[0].float().cpu()
            sm_vis[cid] = torch.from_numpy(np.fromfile(DBG_ROOT / f"case_{cid}/vit_out.bin", dtype=np.float32).reshape(256, 2048))

    llm = model.language_model
    del model.vision_model, model.mlp1
    torch.cuda.empty_cache()
    orig_sd = {k: v.detach().cpu().clone() for k, v in llm.named_parameters()}
    kv_enc = load_static_kv_encodings()
    awq_payload = json.loads((AWQ_DIR / "awq_scales.json").read_text())
    protected_w8 = set(json.loads((AWQ_DIR / "sensitive_layers.json").read_text())["protected_w8a16"])

    # Also check Qwen3 actual K/V tensor stats on case_41 (to compare with static KV8 step sizes!)
    kv_actual_stats: dict[str, Any] = {}
    kv_hooks = []
    def mk_kv_stat(li: int, kind: str):
        def _h(_m, _i, o):
            arr = o[0, 1:].float().detach().cpu()  # exclude BOS slot 0
            kv_actual_stats[f"L{li:02d}_{kind}"] = {
                "min": round(float(arr.min()), 3),
                "max": round(float(arr.max()), 3),
                "std": round(float(arr.std()), 3),
                "p99_abs": round(float(torch.quantile(arr.abs().flatten(), 0.99)), 3),
            }
        return _h
    for li in [0, 7, 14, 21, 24, 27]:
        kv_hooks.append(llm.model.layers[li].self_attn.v_proj.register_forward_hook(mk_kv_stat(li, "v")))
        kv_hooks.append(llm.model.layers[li].self_attn.k_proj.register_forward_hook(mk_kv_stat(li, "k_pre_norm")))

    # Mode A: Pure BF16
    mode_a = {}
    for cid, _ in CASES:
        mode_a[cid] = run_prefill_collect_shards(llm, pids_map[cid], bf16_vis[cid], img_ctx_id, DynamicCache(), chunked=False)
        for h in kv_hooks:
            h.remove()
        kv_hooks.clear()

    # Mode A_chunk64_unquant (sanity check chunked prefill without KV quant!)
    a_c64_41 = run_prefill_collect_shards(llm, pids_map[41], bf16_vis[41], img_ctx_id, DynamicCache(), chunked=True)
    print("Sanity check chunk-64 unquant vs single-shot BF16 on case_41 s3:", vec_metrics(a_c64_41[0][3], mode_a[41][0][3]))

    # Mode B: QNN ViT + AWQ-LPBQ(175)/W8(21) + BF16 KV
    apply_deployed_awq_and_lpbq(llm, orig_sd, awq_payload, protected_w8, quantize_weights=True, group_size=128)
    mode_b = {}
    for cid, _ in CASES:
        mode_b[cid] = run_prefill_collect_shards(llm, pids_map[cid], sm_vis[cid], img_ctx_id, DynamicCache(), chunked=False)

    # Mode C: QNN ViT + AWQ-LPBQ(175)/W8(21) + Exact Chunk-64 Static KV8 + Q8 embed + Q4 lm_head
    apply_q8_embed_and_split32_q4_lmhead(llm, use_q8_embed=True, use_q4_lm=True)
    mode_c = {}
    for cid, _ in CASES:
        mode_c[cid] = run_prefill_collect_shards(
            llm, pids_map[cid], sm_vis[cid], img_ctx_id,
            ExactSM8850StaticKVCache(kv_enc, quant_k=True, quant_v=True), chunked=True,
        )

    # Also compute SM8850 final_norm + lm_head logits from pre_last_s3.bin!
    # Load original BF16 final_norm & lm_head (and Q4 lm_head is currently on llm.lm_head!)
    report_cases = []
    agg = {k: {s: [] for s in range(4)} for k in ("sm8850_vs_bf16", "lpbq_nokv_vs_bf16", "lpbq_kv8_vs_bf16", "sm8850_vs_lpbq_kv8")}
    for cid, cat in CASES:
        sm_s = {s: np.fromfile(DBG_ROOT / f"case_{cid}/pre_last_s{s}.bin", dtype=np.float32) for s in range(4)}
        a_s, a_logits = mode_a[cid]
        b_s, _ = mode_b[cid]
        c_s, c_logits = mode_c[cid]

        # Run SM8850's pre_last_s3 through llm.model.norm + llm.lm_head (Q4) to get exact SM8850 first-token logits!
        with torch.no_grad():
            h_sm = torch.from_numpy(sm_s[3]).to(device=device, dtype=llm.lm_head.weight.dtype).view(1, 1, -1)
            sm_logits = llm.lm_head(llm.model.norm(h_sm))[0, 0].float().cpu()

        p_a = F.softmax(a_logits, dim=-1)
        p_sm = F.softmax(sm_logits, dim=-1)
        kl_a_sm = float(F.kl_div(p_sm.clamp(min=1e-12).log(), p_a, reduction="sum").item())
        top1_a = int(a_logits.argmax().item())
        top1_sm = int(sm_logits.argmax().item())

        per_shard = {}
        for s in range(4):
            m_sm_bf = vec_metrics(sm_s[s], a_s[s])
            m_b_bf = vec_metrics(b_s[s], a_s[s])
            m_c_bf = vec_metrics(c_s[s], a_s[s])
            m_sm_c = vec_metrics(sm_s[s], c_s[s])
            per_shard[f"shard_{s}"] = {
                "sm8850_vs_bf16": m_sm_bf,
                "lpbq_nokv_vs_bf16": m_b_bf,
                "lpbq_kv8_vs_bf16": m_c_bf,
                "sm8850_vs_lpbq_kv8": m_sm_c,
            }
            agg["sm8850_vs_bf16"][s].append(m_sm_bf)
            agg["lpbq_nokv_vs_bf16"][s].append(m_b_bf)
            agg["lpbq_kv8_vs_bf16"][s].append(m_c_bf)
            agg["sm8850_vs_lpbq_kv8"][s].append(m_sm_c)

        report_cases.append({
            "case_id": cid,
            "category": cat,
            "first_tok_bf16": tokenizer.decode([top1_a]),
            "first_tok_sm8850": tokenizer.decode([top1_sm]),
            "first_tok_top1_match": top1_a == top1_sm,
            "first_tok_kl_bf16_to_sm8850": round(kl_a_sm, 5),
            "shards": per_shard,
        })

    mean_summary = {}
    for pair_key, by_s in agg.items():
        mean_summary[pair_key] = {
            f"shard_{s}": {
                "cosine_mean": round(float(np.mean([x["cosine"] for x in by_s[s]])), 6),
                "rel_l2_mean": round(float(np.mean([x["rel_l2"] for x in by_s[s]])), 6),
                "max_abs_mean": round(float(np.mean([x["max_abs"] for x in by_s[s]])), 4),
            }
            for s in range(4)
        }

    out = {
        "num_cases": len(CASES),
        "case41_actual_kv_stats": kv_actual_stats,
        "mean_per_shard_divergence": mean_summary,
        "cases": report_cases,
    }
    out_path = OUT_DIR / "part2c_shard_divergence.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print("\n=== MEAN PER-SHARD HIDDEN-STATE DIVERGENCE (8 CASES, pos=prompt_len-1) ===")
    for k, v in mean_summary.items():
        line = " | ".join(f"S{s}: cos={v[f'shard_{s}']['cosine_mean']:.4f} rel={v[f'shard_{s}']['rel_l2_mean']:.4f}" for s in range(4))
        print(f"  {k:22s}: {line}")
    print("\ncase_41 actual K/V stats (excluding BOS):", json.dumps(kv_actual_stats, indent=2))


if __name__ == "__main__":
    main()
