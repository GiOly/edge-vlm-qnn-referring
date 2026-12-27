#!/usr/bin/env python3
"""Multi-GPU BF16 REC worker: evaluates Base (1-tile / tile12), tb256, or v3-mlp1 on RefCOCO/+/g & Flickr30k."""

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

from src.evaluation import WORKSPACE_ROOT

PARENT = WORKSPACE_ROOT

from src.common.referring_utils import (
    DEFAULT_STOP_STRINGS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_CONTEXT_TOKEN,
    OUTPUT_FORMAT_COMPACT,
    OUTPUT_FORMAT_LEGACY,
    _make_stop_string_criteria,
    build_chat_prompt,
    build_referring_prompt,
    compute_iou,
    get_system_prompt,
    load_jsonl,
    parse_bbox_norm1000_detailed,
)
from src.qnn_deploy.run_sm8850_e2e_benchmark import (
    bootstrap_mean_ci,
    summarize_distribution,
    wilson_score_interval,
)

DATA_DIR = PARENT / "data" / "refcoco_eval"
OUT_DIR = PARENT / "results" / "v3_opt" / "refcoco_eval"
DATASETS = [
    ("refcoco", DATA_DIR / "refcoco_val_500.jsonl"),
    ("refcocoplus", DATA_DIR / "refcocoplus_val_500.jsonl"),
    ("refcocog", DATA_DIR / "refcocog_val_500.jsonl"),
    ("flickr30k", DATA_DIR / "flickr30k_val_500.jsonl"),
]


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image: Image.Image, min_num: int = 1, max_num: int = 12, image_size: int = 448, use_thumbnail: bool = True) -> list[Image.Image]:
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height), Image.BICUBIC)
    tiles = []
    cols = target_width // image_size
    for i in range(blocks):
        box = (
            (i % cols) * image_size,
            (i // cols) * image_size,
            ((i % cols) + 1) * image_size,
            ((i // cols) + 1) * image_size,
        )
        tiles.append(resized_img.crop(box))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size), Image.BICUBIC))
    return tiles


def load_image_tiles(image_path: str | Path, max_num: int = 1, image_size: int = 448) -> tuple[torch.Tensor, int]:
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        if max_num <= 1:
            tiles = [rgb.resize((image_size, image_size), Image.BICUBIC)]
        else:
            tiles = dynamic_preprocess(rgb, min_num=1, max_num=max_num, image_size=image_size, use_thumbnail=True)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    tensors = []
    for t in tiles:
        arr = (np.asarray(t, dtype=np.float32) / 255.0 - mean) / std
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
    return torch.stack(tensors, dim=0), len(tensors)


def compute_pixel_iou(pred_norm1000: list[float] | None, gt_xyxy_pixel: list[float], img_w: int, img_h: int) -> float:
    if pred_norm1000 is None:
        return 0.0
    px1 = pred_norm1000[0] / 1000.0 * img_w
    py1 = pred_norm1000[1] / 1000.0 * img_h
    px2 = pred_norm1000[2] / 1000.0 * img_w
    py2 = pred_norm1000[3] / 1000.0 * img_h
    return compute_iou([px1, py1, px2, py2], gt_xyxy_pixel)


@torch.inference_mode()
def run_one(
    model,
    tokenizer,
    img_ctx_id: int,
    image_path: str,
    query: str,
    mode: str,
    max_num: int,
    max_new_tokens: int,
    stop_string: str,
) -> tuple[str, int, int, float]:
    t0 = time.perf_counter()
    px, n_tiles = load_image_tiles(image_path, max_num=max_num)
    px = px.to(device="cuda:0", dtype=torch.bfloat16)

    if mode == "base_native":
        prompt_raw = f"<image>\nPlease provide the bounding box coordinate of the region this sentence describes: <ref>{query}</ref>"
        gen_cfg = dict(max_new_tokens=max_new_tokens, do_sample=False)
        text = model.chat(tokenizer, px, prompt_raw, gen_cfg)
        gen_tok = len(tokenizer.encode(text, add_special_tokens=False))
    else:
        fmt = OUTPUT_FORMAT_COMPACT if mode == "compact" else OUTPUT_FORMAT_LEGACY
        prompt_raw = build_referring_prompt(query, output_format=fmt)
        sys_prompt = get_system_prompt(fmt)
        chat_prompt = build_chat_prompt(tokenizer, prompt_raw, num_image_tokens=256 * n_tiles, system_prompt=sys_prompt)
        input_ids = tokenizer(chat_prompt, return_tensors="pt").input_ids.to("cuda:0")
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
        gen_tok = int(out_ids.shape[1])
        text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        if stop_string:
            pos = text.find(stop_string)
            if pos != -1:
                text = text[: pos + len(stop_string)]

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return text, n_tiles, gen_tok, dt_ms


def summarize_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(cases)
    ious = [c["iou_pixel"] for c in cases]
    acc50 = sum(1 for x in ious if x >= 0.5)
    sr75 = sum(1 for x in ious if x > 0.75)
    parsed = sum(1 for c in cases if c["parsed"])
    strict = sum(1 for c in cases if c["strict_valid"])
    clamped = sum(1 for c in cases if c["clamped"])
    by_area: dict[str, Any] = {}
    for b in ("<1%", "1-3%", "3-10%", ">10%"):
        sub = [c for c in cases if c["area_bucket"] == b]
        by_area[b] = {
            "count": len(sub),
            "acc_at_0_5": round(sum(1 for c in sub if c["iou_pixel"] >= 0.5) / len(sub), 4) if sub else None,
            "mean_iou": round(float(np.mean([c["iou_pixel"] for c in sub])), 4) if sub else None,
        }
    single = [c for c in cases if not c["is_crowded_multi_instance"]]
    multi = [c for c in cases if c["is_crowded_multi_instance"]]
    by_crowd = {
        "single_instance": {
            "count": len(single),
            "acc_at_0_5": round(sum(1 for c in single if c["iou_pixel"] >= 0.5) / len(single), 4) if single else None,
            "mean_iou": round(float(np.mean([c["iou_pixel"] for c in single])), 4) if single else None,
        },
        "multi_instance_crowded": {
            "count": len(multi),
            "acc_at_0_5": round(sum(1 for c in multi if c["iou_pixel"] >= 0.5) / len(multi), 4) if multi else None,
            "mean_iou": round(float(np.mean([c["iou_pixel"] for c in multi])), 4) if multi else None,
        },
    }
    return {
        "num_samples": n,
        "acc_at_0_5": round(acc50 / n, 4),
        "acc_at_0_5_ci": wilson_score_interval(acc50, n, 0.95),
        "sr75": round(sr75 / n, 4),
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_iou_ci": bootstrap_mean_ci(ious, 0.95, 2000, 2481),
        "parse_rate": round(parsed / n, 4),
        "strict_parse_rate": round(strict / n, 4),
        "clamped_count": clamped,
        "avg_tiles": round(float(np.mean([c["num_tiles"] for c in cases])), 2),
        "avg_generated_tokens": round(float(np.mean([c["generated_tokens"] for c in cases])), 2),
        "latency_ms_stats": summarize_distribution([c["latency_ms"] for c in cases[1:]] if n > 1 else [cases[0]["latency_ms"]], 2),
        "by_gt_rel_area": by_area,
        "by_crowding": by_crowd,
    }


def eval_split(
    tag: str,
    model,
    tokenizer,
    img_ctx_id: int,
    ds_name: str,
    rows: list[dict[str, Any]],
    mode: str,
    max_num: int,
    max_new_tokens: int,
    stop_string: str,
) -> dict[str, Any]:
    cases = []
    t0 = time.perf_counter()
    for idx, r in enumerate(rows):
        text, n_tiles, gtok, dt_ms = run_one(
            model, tokenizer, img_ctx_id, r["image_path"], r["query"], mode, max_num, max_new_tokens, stop_string
        )
        p = parse_bbox_norm1000_detailed(text)
        pred = p["bbox"]
        iou_px = compute_pixel_iou(pred, r["bbox_xyxy_pixel"], r["width"], r["height"])
        iou_n1000 = compute_iou(pred, r["bbox_xyxy_norm1000"]) if pred is not None else 0.0
        cases.append({
            "case_id": r["case_id"],
            "sequence": r["sequence"],
            "image_id": r["image_id"],
            "query": r["query"],
            "category": r["category"],
            "same_cat_count": r["same_cat_count"],
            "is_crowded_multi_instance": r["is_crowded_multi_instance"],
            "area_bucket": r["area_bucket"],
            "gt_rel_area": r["gt_rel_area"],
            "gt_box_norm1000": r["bbox_xyxy_norm1000"],
            "gt_box_pixel": r["bbox_xyxy_pixel"],
            "pred_box_norm1000": pred,
            "iou_pixel": round(iou_px, 4),
            "iou_norm1000": round(iou_n1000, 4),
            "parsed": pred is not None,
            "strict_valid": p["strict_valid"],
            "clamped": p["clamped"],
            "parse_format": p["format"],
            "num_tiles": n_tiles,
            "generated_tokens": gtok,
            "raw_text": text,
            "latency_ms": round(dt_ms, 2),
        })
        if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
            acc_now = sum(1 for c in cases if c["iou_pixel"] >= 0.5) / len(cases)
            miou_now = sum(c["iou_pixel"] for c in cases) / len(cases)
            pr_now = sum(1 for c in cases if c["parsed"]) / len(cases)
            print(
                f"[{tag}] {idx+1}/{len(rows)} | Acc@0.5={acc_now*100:.2f}% | mIoU={miou_now:.4f} | "
                f"Parse={pr_now*100:.1f}% | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    summary = summarize_cases(cases)
    out = {
        "tag": tag,
        "dataset": ds_name,
        "mode": mode,
        "max_num": max_num,
        "max_new_tokens": max_new_tokens,
        "stop_string": stop_string,
        **summary,
        "cases": cases,
    }
    if ds_name == "refcoco" and len(cases) >= 200:
        out["refcoco_val_200_subset"] = summarize_cases(cases[:200])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["base_1tile", "base_tile12", "tb256", "v3"], required=True)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.role in ("base_1tile", "base_tile12"):
        model_dir = PARENT / "models" / "original" / "InternVL3_5-2B"
    elif args.role == "tb256":
        model_dir = PARENT / "models" / "finetuned" / "internvl3_5-2b-referring-tb256"
    else:
        model_dir = PARENT / "models" / "finetuned" / "internvl3_5-2b-referring-v3-mlp1"

    out_path = OUT_DIR / f"bf16_rec_{args.role}.json"
    print(f"[{args.role}] Loading {model_dir} on cuda:0...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
        use_flash_attn=False,
    ).eval().to("cuda:0")
    img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

    runs: dict[str, Any] = {}

    def save_ckpt():
        out_path.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.role == "base_1tile":
        for ds_name, ds_path in DATASETS:
            rows = load_jsonl(ds_path)
            tag = f"base_1tile_{ds_name}"
            runs[tag] = eval_split(tag, model, tokenizer, img_ctx_id, ds_name, rows, "base_native", 1, 64, "")
            save_ckpt()
    elif args.role == "base_tile12":
        for ds_name, ds_path in DATASETS:
            rows = load_jsonl(ds_path)
            tag = f"base_tile12_{ds_name}"
            runs[tag] = eval_split(tag, model, tokenizer, img_ctx_id, ds_name, rows, "base_native", 12, 64, "")
            save_ckpt()
    elif args.role == "tb256":
        for ds_name, ds_path in DATASETS:
            rows = load_jsonl(ds_path)
            tag = f"tb256_legacy_{ds_name}"
            runs[tag] = eval_split(tag, model, tokenizer, img_ctx_id, ds_name, rows, "legacy", 1, 64, "</box>")
            save_ckpt()
        rows_rc = load_jsonl(DATA_DIR / "refcoco_val_500.jsonl")
        runs["tb256_compact_refcoco"] = eval_split(
            "tb256_compact_refcoco", model, tokenizer, img_ctx_id, "refcoco", rows_rc, "compact", 1, 22, "]"
        )
        save_ckpt()
    else:
        for ds_name, ds_path in DATASETS:
            rows = load_jsonl(ds_path)
            tag_l = f"v3_legacy_{ds_name}"
            runs[tag_l] = eval_split(tag_l, model, tokenizer, img_ctx_id, ds_name, rows, "legacy", 1, 64, "</box>")
            save_ckpt()
            tag_c = f"v3_compact_{ds_name}"
            runs[tag_c] = eval_split(tag_c, model, tokenizer, img_ctx_id, ds_name, rows, "compact", 1, 22, "]")
            save_ckpt()

    save_ckpt()
    print(f"[{args.role}] SAVED {out_path} ({len(runs)} runs)", flush=True)
    for k, v in runs.items():
        sub200 = f" | val200={v['refcoco_val_200_subset']['acc_at_0_5']*100:.2f}%" if "refcoco_val_200_subset" in v else ""
        print(
            f"  SUMMARY {k:28s}: Acc@0.5={v['acc_at_0_5']*100:5.2f}% mIoU={v['mean_iou']:.4f} "
            f"Parse={v['parse_rate']*100:5.1f}% tiles={v['avg_tiles']:.2f}{sub200}",
            flush=True,
        )


if __name__ == "__main__":
    main()
