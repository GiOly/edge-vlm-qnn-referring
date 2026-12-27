#!/usr/bin/env python3
"""Evaluate v3 BF16 (unfrozen mlp1 + dual-format SFT) on LaSOT-100 & GOT-10k-180 and export v3 SM8850 test cases."""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.evaluation import GOT10K_VAL_ROOT, WORKSPACE_ROOT

PARENT = WORKSPACE_ROOT

from src.common.referring_utils import (
    DEFAULT_STOP_STRINGS,
    IMG_CONTEXT_TOKEN,
    OUTPUT_FORMAT_COMPACT,
    OUTPUT_FORMAT_LEGACY,
    _make_stop_string_criteria,
    build_chat_prompt,
    build_referring_prompt,
    compute_iou,
    get_system_prompt,
    parse_bbox_norm1000_detailed,
    preprocess_image,
)
from src.qnn_deploy.run_sm8850_e2e_benchmark import (
    bootstrap_mean_ci,
    prepare_benchmark_cases,
    summarize_distribution,
    wilson_score_interval,
)
from src.referring_sot.vlm_sot_pipeline import (
    compute_bounded_rect_iou,
    load_got10k_val_sequences,
    norm1000_to_xywh_pixel,
)

MODEL_V3 = PARENT / "models" / "finetuned" / "internvl3_5-2b-referring-v3-mlp1"
MODEL_BASE = PARENT / "models" / "original" / "InternVL3_5-2B"
LASOT_TEST_JSONL = PARENT / "data" / "referring" / "test.jsonl"
GOT10K_VAL_DIR = GOT10K_VAL_ROOT
ART_V3 = PARENT / "artifacts" / "e2e_vlm_sm8850_v3"
OUT_DIR = PARENT / "results" / "v3_opt" / "opt2_sft"


def _area_bucket(rel_area: float) -> str:
    if rel_area < 0.01:
        return "<1%"
    if rel_area < 0.03:
        return "1-3%"
    if rel_area < 0.10:
        return "3-10%"
    return ">10%"


@torch.inference_mode()
def generate_one(
    model,
    tokenizer,
    img_ctx_id: int,
    image_path: str,
    query: str,
    output_format: str,
    max_new_tokens: int,
    stop_string: str,
) -> tuple[str, int, int, float]:
    t0 = time.perf_counter()
    prompt_raw = build_referring_prompt(query, output_format=output_format)
    sys_prompt = get_system_prompt(output_format)
    chat_prompt = build_chat_prompt(tokenizer, prompt_raw, num_image_tokens=256, system_prompt=sys_prompt)
    input_ids = tokenizer(chat_prompt, return_tensors="pt").input_ids.to("cuda:0")
    prompt_len = int(input_ids.shape[1])

    px = preprocess_image(image_path).to(device="cuda:0", dtype=torch.bfloat16)
    vis = model.extract_feature(px).to(dtype=torch.bfloat16)
    inputs_embeds = model.language_model.get_input_embeddings()(input_ids).clone()
    selected = input_ids == img_ctx_id
    inputs_embeds[selected] = vis.reshape(-1, inputs_embeds.shape[-1])

    gen_kwargs: dict[str, Any] = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": torch.ones_like(input_ids, device="cuda:0"),
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    }
    if stop_string:
        crit = _make_stop_string_criteria(tokenizer, [stop_string])
        if crit is not None:
            gen_kwargs["stopping_criteria"] = crit

    out_ids = model.language_model.generate(**gen_kwargs)
    gen_tokens = int(out_ids.shape[1])
    text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
    if stop_string:
        pos = text.find(stop_string)
        if pos != -1:
            text = text[: pos + len(stop_string)]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return text, prompt_len, gen_tokens, dt_ms


def summarize_eval(cases: list[dict[str, Any]], output_format: str, max_new_tokens: int, stop_string: str) -> dict[str, Any]:
    n = len(cases)
    ious = [c["iou"] for c in cases]
    acc_hits = sum(1 for x in ious if x >= 0.5)
    sr75_hits = sum(1 for x in ious if x > 0.75)
    parse_hits = sum(1 for c in cases if c["parsed"])
    strict_hits = sum(1 for c in cases if c["strict_valid"])
    clamped_hits = sum(1 for c in cases if c["clamped"])
    fmt_counts = collections.Counter(c["parse_format"] for c in cases)

    # Stratified by GT relative area
    by_area: dict[str, Any] = {}
    for b in ("<1%", "1-3%", "3-10%", ">10%"):
        sub = [c for c in cases if c["area_bucket"] == b]
        if not sub:
            by_area[b] = {"count": 0, "acc_at_0_5": None, "mean_iou": None}
        else:
            by_area[b] = {
                "count": len(sub),
                "acc_at_0_5": round(sum(1 for c in sub if c["iou"] >= 0.5) / len(sub), 4),
                "mean_iou": round(float(np.mean([c["iou"] for c in sub])), 4),
            }

    # 5-bucket taxonomy
    tax = {
        "pass_iou_ge_0_5": sum(1 for c in cases if c["parsed"] and c["iou"] >= 0.5),
        "near_miss_0_3_to_0_5": sum(1 for c in cases if c["parsed"] and 0.3 <= c["iou"] < 0.5),
        "coarse_partial_0_1_to_0_3": sum(1 for c in cases if c["parsed"] and 0.1 <= c["iou"] < 0.3),
        "wrong_object_lt_0_1": sum(1 for c in cases if c["parsed"] and c["iou"] < 0.1),
        "parse_truncation_fail": sum(1 for c in cases if not c["parsed"]),
    }

    return {
        "output_format": output_format,
        "max_new_tokens": max_new_tokens,
        "stop_string": stop_string,
        "num_samples": n,
        "acc_at_0_5": round(acc_hits / n, 4),
        "acc_at_0_5_ci": wilson_score_interval(acc_hits, n, 0.95),
        "sr75": round(sr75_hits / n, 4),
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_iou_ci": bootstrap_mean_ci(ious, 0.95, 2000, 2481),
        "parse_rate": round(parse_hits / n, 4),
        "parse_rate_ci": wilson_score_interval(parse_hits, n, 0.95),
        "strict_parse_rate": round(strict_hits / n, 4),
        "clamped_count": clamped_hits,
        "parse_format_counts": dict(sorted(fmt_counts.items())),
        "prompt_len_stats": summarize_distribution([c["prompt_len"] for c in cases], 2),
        "generated_tokens_stats": summarize_distribution([c["generated_tokens"] for c in cases], 2),
        "latency_ms_stats": summarize_distribution([c["latency_ms"] for c in cases[1:]] if n > 1 else [cases[0]["latency_ms"]], 2),
        "by_gt_rel_area": by_area,
        "error_taxonomy": tax,
        "cases": cases,
    }


def run_lasot_task() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_V3.mkdir(parents=True, exist_ok=True)
    print(f"[lasot] Loading v3 model {MODEL_V3}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_V3, trust_remote_code=True, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(
        MODEL_V3,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
        use_flash_attn=False,
    ).eval().to("cuda:0")
    img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

    report: dict[str, Any] = {
        "model_dir": str(MODEL_V3),
        "dataset": str(LASOT_TEST_JSONL),
        "num_samples": 100,
        "seed": 2481,
        "sample_strategy": "shuffle",
    }

    for fmt, max_tok, stop_str in (
        (OUTPUT_FORMAT_LEGACY, 40, DEFAULT_STOP_STRINGS[OUTPUT_FORMAT_LEGACY]),
        (OUTPUT_FORMAT_COMPACT, 22, DEFAULT_STOP_STRINGS[OUTPUT_FORMAT_COMPACT]),
    ):
        cases_dir = ART_V3 / f"test_cases_100_{fmt}"
        manifest = prepare_benchmark_cases(
            dataset_path=LASOT_TEST_JSONL,
            cases_dir=cases_dir,
            tokenizer_dir=MODEL_V3,
            output_format=fmt,
            num_samples=100,
            seed=2481,
            sample_strategy="shuffle",
            token_budget=256,
            tokenizer=tokenizer,
        )
        eval_rows = []
        for idx, m in enumerate(manifest):
            text, plen, gtok, dt_ms = generate_one(
                model, tokenizer, img_ctx_id, m["image_path"], m["query"], fmt, max_tok, stop_str
            )
            parsed = parse_bbox_norm1000_detailed(text)
            pred = parsed["bbox"]
            gt = [float(v) for v in m["gt_box"]]
            iou = compute_iou(pred, gt) if pred is not None else 0.0
            rel_area = max(0.0, (gt[2] - gt[0]) / 1000.0) * max(0.0, (gt[3] - gt[1]) / 1000.0)

            # Update manifest & case meta.json with v3 BF16 references for Stage B SM8850 comparison!
            m["bf16_ref_text"] = text
            m["bf16_ref_box"] = pred
            m["bf16_ref_iou"] = round(iou, 4)
            m["bf16_ref_tokens"] = gtok
            m["bf16_ref_parse_format"] = parsed["format"]
            m["bf16_ref_strict_valid"] = parsed["strict_valid"]
            (cases_dir / f"case_{m['case_id']}" / "meta.json").write_text(
                json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            eval_rows.append({
                "case_id": m["case_id"],
                "sequence": m["sequence"],
                "query": m["query"],
                "prompt_len": plen,
                "gt_box": m["gt_box"],
                "gt_rel_area": round(rel_area, 5),
                "area_bucket": _area_bucket(rel_area),
                "bf16_ref_text": text,
                "bf16_ref_box": pred,
                "iou": round(iou, 4),
                "parsed": pred is not None,
                "parse_format": parsed["format"],
                "strict_valid": parsed["strict_valid"],
                "clamped": parsed["clamped"],
                "generated_tokens": gtok,
                "latency_ms": round(dt_ms, 2),
            })
            if (idx + 1) % 25 == 0:
                acc_now = sum(1 for r in eval_rows if r["iou"] >= 0.5) / len(eval_rows)
                miou_now = sum(r["iou"] for r in eval_rows) / len(eval_rows)
                print(f"[lasot:{fmt}] {idx+1}/100 | Acc@0.5={acc_now:.4f} mIoU={miou_now:.4f}", flush=True)

        (cases_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        summary = summarize_eval(eval_rows, fmt, max_tok, stop_str)
        report[f"{fmt}_cases_dir"] = str(cases_dir)
        report[fmt] = summary
        print(
            f"[lasot:{fmt}] FINAL: Acc@0.5={summary['acc_at_0_5']*100:.2f}% | "
            f"mIoU={summary['mean_iou']:.4f} | Parse={summary['parse_rate']*100:.1f}% | "
            f"AvgTok={summary['generated_tokens_stats']['mean']:.2f} | Area={summary['by_gt_rel_area']}",
            flush=True,
        )

    # Check v3 extract_feature smoothness vs Base InternVL3_5-2B on first 10 images
    first10 = [m["image_path"] for m in manifest[:10]]
    v3_feats = []
    with torch.inference_mode():
        for p in first10:
            px = preprocess_image(p).to(device="cuda:0", dtype=torch.bfloat16)
            v3_feats.append(model.extract_feature(px).float().cpu())
    del model
    torch.cuda.empty_cache()

    base_model = AutoModel.from_pretrained(
        MODEL_BASE,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
        use_flash_attn=False,
    ).eval().to("cuda:0")
    base_feats = []
    with torch.inference_mode():
        for p in first10:
            px = preprocess_image(p).to(device="cuda:0", dtype=torch.bfloat16)
            base_feats.append(base_model.extract_feature(px).float().cpu())
    del base_model
    torch.cuda.empty_cache()

    v3_cat = torch.cat(v3_feats, dim=0)
    base_cat = torch.cat(base_feats, dim=0)
    diff = v3_cat - base_cat
    cos = torch.nn.functional.cosine_similarity(v3_cat.reshape(-1, v3_cat.shape[-1]), base_cat.reshape(-1, base_cat.shape[-1]), dim=-1).mean().item()
    report["vit_mlp1_activation_check_10_imgs"] = {
        "v3_min": round(float(v3_cat.min().item()), 4),
        "v3_max": round(float(v3_cat.max().item()), 4),
        "v3_std": round(float(v3_cat.std().item()), 4),
        "base_min": round(float(base_cat.min().item()), 4),
        "base_max": round(float(base_cat.max().item()), 4),
        "base_std": round(float(base_cat.std().item()), 4),
        "v3_vs_base_max_abs_diff": round(float(diff.abs().max().item()), 4),
        "v3_vs_base_rel_l2": round(float(diff.norm().item() / max(1e-8, base_cat.norm().item())), 4),
        "v3_vs_base_cosine": round(float(cos), 5),
    }
    print("[lasot] ViT+mlp1 activation check:", json.dumps(report["vit_mlp1_activation_check_10_imgs"]), flush=True)

    out_path = OUT_DIR / "v3_bf16_lasot_100.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[lasot] SAVED {out_path}", flush=True)


def export_got10k_cases(tokenizer, output_format: str, cases_dir: Path, query_style: str = "object_motion") -> list[dict[str, Any]]:
    seqs = load_got10k_val_sequences(GOT10K_VAL_DIR, query_style=query_style)
    cases_dir.mkdir(parents=True, exist_ok=True)
    sys_prompt = get_system_prompt(output_format)
    manifest: list[dict[str, Any]] = []
    for idx, s in enumerate(seqs):
        f0 = s["frames"][0]
        prompt_raw = build_referring_prompt(s["query"], output_format=output_format)
        chat_prompt = build_chat_prompt(tokenizer, prompt_raw, num_image_tokens=256, system_prompt=sys_prompt)
        prompt_ids = tokenizer(chat_prompt, return_tensors="pt").input_ids[0].tolist()
        px = preprocess_image(f0["image_path"]).numpy().astype(np.float32)

        cdir = cases_dir / f"case_{idx}"
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "pixel_values.raw").write_bytes(px.tobytes())
        (cdir / "prompt_ids.bin").write_bytes(np.asarray(prompt_ids, dtype=np.int32).tobytes())
        info = {
            "case_id": idx,
            "sequence": s["sequence"],
            "image_path": f0["image_path"],
            "query": s["query"],
            "gt_xywh": f0["gt_xywh"],
            "prompt_len": len(prompt_ids),
            "output_format": output_format,
            "query_style": query_style,
        }
        (cdir / "meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest.append(info)
    (cases_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def run_got10k_major_and_export_task() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_V3.mkdir(parents=True, exist_ok=True)
    print(f"[got10k_major] Loading v3 model {MODEL_V3}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_V3, trust_remote_code=True, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(
        MODEL_V3,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
        use_flash_attn=False,
    ).eval().to("cuda:0")
    img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

    # 1. Export GOT-10k 180-case binary inputs for Stage B SM8850 (both legacy and compact, object_motion)
    print("[got10k_major] Exporting Stage B GOT-10k 180 cases (legacy & compact)...", flush=True)
    m_leg = export_got10k_cases(tokenizer, OUTPUT_FORMAT_LEGACY, ART_V3 / "got10k_val_cases_legacy", "object_motion")
    m_cmp = export_got10k_cases(tokenizer, OUTPUT_FORMAT_COMPACT, ART_V3 / "got10k_val_cases_compact", "object_motion")
    print(f"[got10k_major] Exported {len(m_leg)} legacy + {len(m_cmp)} compact GOT-10k cases into {ART_V3}", flush=True)

    # 2. Evaluate GOT-10k Frame-0 major_class (legacy & compact) on v3 BF16
    seqs = load_got10k_val_sequences(GOT10K_VAL_DIR, query_style="major_class")
    report: dict[str, Any] = {
        "model_dir": str(MODEL_V3),
        "dataset": str(GOT10K_VAL_DIR),
        "query_style": "major_class",
        "num_sequences": len(seqs),
        "exported_got10k_legacy_cases_dir": str(ART_V3 / "got10k_val_cases_legacy"),
        "exported_got10k_compact_cases_dir": str(ART_V3 / "got10k_val_cases_compact"),
    }

    for fmt, max_tok, stop_str in (
        (OUTPUT_FORMAT_LEGACY, 40, DEFAULT_STOP_STRINGS[OUTPUT_FORMAT_LEGACY]),
        (OUTPUT_FORMAT_COMPACT, 22, DEFAULT_STOP_STRINGS[OUTPUT_FORMAT_COMPACT]),
    ):
        rows = []
        for idx, s in enumerate(seqs):
            f0 = s["frames"][0]
            res = s["resolution"]
            if res is None:
                with Image.open(f0["image_path"]) as im:
                    w, h = im.size
            else:
                w, h = int(res[0]), int(res[1])
            text, plen, gtok, dt_ms = generate_one(
                model, tokenizer, img_ctx_id, f0["image_path"], s["query"], fmt, max_tok, stop_str
            )
            parsed = parse_bbox_norm1000_detailed(text)
            pred = parsed["bbox"]
            if pred is not None:
                pred_xywh = list(norm1000_to_xywh_pixel(pred, w, h))
                iou = compute_bounded_rect_iou(pred_xywh, f0["gt_xywh"], bound_wh=(w, h))
            else:
                iou = 0.0
            gx, gy, gw, gh = f0["gt_xywh"]
            rel_area = max(0.0, gw / w) * max(0.0, gh / h)
            rows.append({
                "case_id": idx,
                "sequence": s["sequence"],
                "query": s["query"],
                "prompt_len": plen,
                "gt_xywh": f0["gt_xywh"],
                "gt_rel_area": round(rel_area, 5),
                "area_bucket": _area_bucket(rel_area),
                "bf16_ref_text": text,
                "bf16_ref_box": pred,
                "iou": round(iou, 4),
                "parsed": pred is not None,
                "parse_format": parsed["format"],
                "strict_valid": parsed["strict_valid"],
                "clamped": parsed["clamped"],
                "generated_tokens": gtok,
                "latency_ms": round(dt_ms, 2),
            })
            if (idx + 1) % 60 == 0:
                acc_now = sum(1 for r in rows if r["iou"] >= 0.5) / len(rows)
                print(f"[got10k_major:{fmt}] {idx+1}/180 | Acc@0.5={acc_now:.4f} mIoU={sum(r['iou'] for r in rows)/len(rows):.4f}", flush=True)
        summary = summarize_eval(rows, fmt, max_tok, stop_str)
        report[fmt] = summary
        print(
            f"[got10k_major:{fmt}] FINAL: Acc@0.5={summary['acc_at_0_5']*100:.2f}% | "
            f"mIoU={summary['mean_iou']:.4f} | Parse={summary['parse_rate']*100:.1f}%",
            flush=True,
        )

    out_path = OUT_DIR / "v3_bf16_got10k_major_class_f0.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[got10k_major] SAVED {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["lasot", "got10k_major"], required=True)
    args = parser.parse_args()
    if args.task == "lasot":
        run_lasot_task()
    else:
        run_got10k_major_and_export_task()


if __name__ == "__main__":
    main()
