#!/usr/bin/env python3
"""Track A GPU worker: evaluates Base InternVL3.5-2B or Finetuned tb256 across prompts, resolutions & query styles."""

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
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_CONTEXT_TOKEN,
    OUTPUT_FORMAT_LEGACY,
    build_chat_prompt,
    build_referring_prompt,
    compute_iou,
    parse_bbox_norm1000_detailed,
    preprocess_image,
    _make_stop_string_criteria,
)
from src.qnn_deploy.run_sm8850_e2e_benchmark import (
    bootstrap_mean_ci,
    summarize_distribution,
    wilson_score_interval,
)
from src.referring_sot.vlm_sot_pipeline import (
    _GOT10K_INVALID_TOKENS,
    _GOT10K_MOTION_REMAP,
    compute_bounded_rect_iou,
    load_got10k_val_sequences,
    norm1000_to_xywh_pixel,
)

LASOT_MANIFEST = PARENT / "artifacts" / "e2e_vlm_sm8850_v2" / "test_cases_100_legacy" / "manifest.json"
GOT10K_VAL_DIR = GOT10K_VAL_ROOT
OUT_DIR = PARENT / "results" / "v2_tests" / "bottleneck_analysis"


# Official InternVL3.5 dynamic_preprocess (verbatim from models/original/InternVL3_5-2B/README.md)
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


def load_image_tiles(image_path: str | Path, max_num: int = 1, image_size: int = 448) -> tuple[torch.Tensor, int, int, int]:
    """Return (pixel_values [N_tiles, 3, 448, 448], num_tiles, orig_w, orig_h)."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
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
    return torch.stack(tensors, dim=0), len(tensors), orig_w, orig_h


def build_prompt_text(query: str, prompt_style: str) -> str:
    if prompt_style == "our_legacy":
        return build_referring_prompt(query, OUTPUT_FORMAT_LEGACY)
    if prompt_style == "native_ref":
        return f"<image>\nPlease provide the bounding box coordinate of the region this sentence describes: <ref>{query}</ref>"
    raise ValueError(f"Unknown prompt_style: {prompt_style}")


def build_got10k_custom_query(meta_info: dict[str, str], style: str) -> str:
    obj = str(meta_info.get("object_class", "")).strip()
    mot = str(meta_info.get("motion_class", "")).strip()
    maj = str(meta_info.get("major_class", "")).strip()
    if obj.lower() in _GOT10K_INVALID_TOKENS:
        obj = maj if maj.lower() not in _GOT10K_INVALID_TOKENS else "target object"
    maj_clean = maj if maj.lower() not in _GOT10K_INVALID_TOKENS else obj
    mot_clean = ""
    if mot.lower() not in _GOT10K_INVALID_TOKENS:
        mot_mapped = _GOT10K_MOTION_REMAP.get(mot.lower(), mot)
        mot_clean = mot_mapped

    if style == "object_motion":
        return f"{obj} {mot_clean}".strip() if mot_clean.lower() != obj.lower() else obj
    if style == "object_only":
        return obj
    if style == "major_class":
        return maj_clean
    if style == "major_motion":
        return f"{maj_clean} {mot_clean}".strip() if mot_clean.lower() != maj_clean.lower() else maj_clean
    if style == "object_major_motion":
        noun = f"{obj} ({maj_clean})" if maj_clean.lower() != obj.lower() else obj
        return f"{noun} {mot_clean}".strip() if mot_clean.lower() != obj.lower() else noun
    raise ValueError(f"Unknown got10k query style: {style}")


@torch.inference_mode()
def run_single_inference(
    model,
    tokenizer,
    image_path: str,
    query: str,
    prompt_style: str,
    max_num: int,
    use_model_chat: bool,
    max_new_tokens: int,
    stop_string: str,
) -> tuple[str, int, int, int, float]:
    t0 = time.perf_counter()
    px, n_tiles, img_w, img_h = load_image_tiles(image_path, max_num=max_num)
    px = px.to(device="cuda:0", dtype=torch.bfloat16)
    prompt_raw = build_prompt_text(query, prompt_style)

    if use_model_chat:
        gen_cfg: dict[str, Any] = dict(max_new_tokens=max_new_tokens, do_sample=False)
        if stop_string:
            crit = _make_stop_string_criteria(tokenizer, [stop_string])
            if crit is not None:
                gen_cfg["stopping_criteria"] = crit
        text = model.chat(tokenizer, px, prompt_raw, gen_cfg)
    else:
        num_img_tokens = 256 * n_tiles
        chat_prompt = build_chat_prompt(tokenizer, prompt_raw, num_image_tokens=num_img_tokens, system_prompt=None)
        input_ids = tokenizer(chat_prompt, return_tensors="pt").input_ids.to("cuda:0")
        vis = model.extract_feature(px).to(dtype=torch.bfloat16)
        inputs_embeds = model.language_model.get_input_embeddings()(input_ids).clone()
        img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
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
        text = tokenizer.decode(out_ids[0], skip_special_tokens=True)

    if stop_string:
        pos = text.find(stop_string)
        if pos != -1:
            text = text[: pos + len(stop_string)]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return text, n_tiles, img_w, img_h, dt_ms


def eval_dataset(
    tag: str,
    model,
    tokenizer,
    samples: list[dict[str, Any]],
    dataset_kind: str,
    prompt_style: str,
    max_num: int,
    use_model_chat: bool,
    max_new_tokens: int,
    stop_string: str,
) -> dict[str, Any]:
    rows = []
    ious = []
    tiles_list = []
    lats = []
    t_start = time.perf_counter()
    for idx, s in enumerate(samples):
        text, n_tiles, img_w, img_h, dt_ms = run_single_inference(
            model=model,
            tokenizer=tokenizer,
            image_path=s["image_path"],
            query=s["query"],
            prompt_style=prompt_style,
            max_num=max_num,
            use_model_chat=use_model_chat,
            max_new_tokens=max_new_tokens,
            stop_string=stop_string,
        )
        parsed = parse_bbox_norm1000_detailed(text)
        pred_norm = parsed["bbox"]
        if dataset_kind == "got10k":
            if pred_norm is not None:
                pred_xywh = list(norm1000_to_xywh_pixel(pred_norm, img_w, img_h))
                iou = compute_bounded_rect_iou(pred_xywh, s["gt_xywh"], bound_wh=(img_w, img_h))
            else:
                pred_xywh = [0.0, 0.0, 0.0, 0.0]
                iou = 0.0
        else:
            pred_xywh = list(norm1000_to_xywh_pixel(pred_norm, img_w, img_h)) if pred_norm is not None else None
            iou = compute_iou(pred_norm, s["gt_box_norm1000"]) if pred_norm is not None else 0.0

        ious.append(iou)
        tiles_list.append(n_tiles)
        lats.append(dt_ms)
        rows.append({
            "id": s["id"],
            "sequence": s["sequence"],
            "query": s["query"],
            "img_w": img_w,
            "img_h": img_h,
            "num_tiles": n_tiles,
            "visual_tokens": n_tiles * 256,
            "gt_box_norm1000": s["gt_box_norm1000"],
            "pred_box_norm1000": pred_norm,
            "iou": round(iou, 4),
            "parsed": pred_norm is not None,
            "strict_valid": parsed["strict_valid"],
            "clamped": parsed["clamped"],
            "has_think": "<think>" in text,
            "raw_text": text,
            "latency_ms": round(dt_ms, 2),
        })
        if (idx + 1) % 30 == 0 or (idx + 1) == len(samples):
            acc_now = sum(1 for x in ious if x >= 0.5) / len(ious)
            parse_now = sum(1 for r in rows if r["parsed"]) / len(rows)
            print(
                f"[{tag}] {idx+1}/{len(samples)} | Acc@0.5={acc_now:.4f} | mIoU={sum(ious)/len(ious):.4f} | "
                f"Parse={parse_now:.4f} | avg_tiles={sum(tiles_list)/len(tiles_list):.2f} | "
                f"elapsed={time.perf_counter()-t_start:.1f}s",
                flush=True,
            )

    n = len(rows)
    acc_hits = sum(1 for x in ious if x >= 0.5)
    sr75_hits = sum(1 for x in ious if x > 0.75)
    parse_hits = sum(1 for r in rows if r["parsed"])
    strict_hits = sum(1 for r in rows if r["strict_valid"])
    think_hits = sum(1 for r in rows if r["has_think"])
    return {
        "tag": tag,
        "dataset": dataset_kind,
        "prompt_style": prompt_style,
        "max_num": max_num,
        "use_model_chat": use_model_chat,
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
        "think_mode_rate": round(think_hits / n, 4),
        "avg_tiles": round(float(np.mean(tiles_list)), 2),
        "avg_visual_tokens": round(float(np.mean(tiles_list)) * 256.0, 1),
        "latency_ms_stats": summarize_distribution(lats[1:] if n > 1 else lats, 2),
        "cases": rows,
    }


def load_lasot_100() -> list[dict[str, Any]]:
    manifest = json.loads(LASOT_MANIFEST.read_text(encoding="utf-8"))
    return [
        {
            "id": m["case_id"],
            "sequence": m["sequence"],
            "image_path": m["image_path"],
            "query": m["query"],
            "gt_box_norm1000": [float(v) for v in m["gt_box"]],
        }
        for m in manifest
    ]


def load_got10k_180(query_style: str) -> list[dict[str, Any]]:
    seqs = load_got10k_val_sequences(GOT10K_VAL_DIR, query_style="object_motion")
    out = []
    for idx, s in enumerate(seqs):
        f0 = s["frames"][0]
        res = s["resolution"]
        if res is None:
            with Image.open(f0["image_path"]) as im:
                w, h = im.size
        else:
            w, h = res[0], res[1]
        gx, gy, gw, gh = f0["gt_xywh"]
        gt_norm = [
            round(max(0.0, min(1000.0, gx / w * 1000.0)), 2),
            round(max(0.0, min(1000.0, gy / h * 1000.0)), 2),
            round(max(0.0, min(1000.0, (gx + gw) / w * 1000.0)), 2),
            round(max(0.0, min(1000.0, (gy + gh) / h * 1000.0)), 2),
        ]
        out.append({
            "id": idx,
            "sequence": s["sequence"],
            "image_path": f0["image_path"],
            "query": build_got10k_custom_query(s["meta_info"], query_style),
            "meta_info": s["meta_info"],
            "gt_xywh": f0["gt_xywh"],
            "gt_box_norm1000": gt_norm,
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["base", "tb256"], required=True)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lasot = load_lasot_100()

    if args.role == "base":
        model_dir = PARENT / "models" / "original" / "InternVL3_5-2B"
        out_path = OUT_DIR / "track_a_base_runs.json"
    else:
        model_dir = PARENT / "models" / "finetuned" / "internvl3_5-2b-referring-tb256"
        out_path = OUT_DIR / "track_a_tb256_runs.json"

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

    def save_checkpoint():
        out_path.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    runs: dict[str, Any] = {}
    if args.role == "base":
        got_om = load_got10k_180("object_motion")
        # 1. Confirm why historical baseline without internvl2_5 system_message failed (<think> truncation)
        runs["base_lasot_no_sys_our_1tile"] = eval_dataset(
            "base_lasot_no_sys_our_1tile", model, tokenizer, lasot, "lasot",
            prompt_style="our_legacy", max_num=1, use_model_chat=False, max_new_tokens=48, stop_string="</box>",
        )
        save_checkpoint()
        # 2. Fair Base VLM via model.chat() (internvl2_5 template) — our prompt vs native_ref, 1-tile vs multi-tile
        runs["base_lasot_chat_our_1tile"] = eval_dataset(
            "base_lasot_chat_our_1tile", model, tokenizer, lasot, "lasot",
            prompt_style="our_legacy", max_num=1, use_model_chat=True, max_new_tokens=64, stop_string="",
        )
        save_checkpoint()
        runs["base_lasot_chat_native_1tile"] = eval_dataset(
            "base_lasot_chat_native_1tile", model, tokenizer, lasot, "lasot",
            prompt_style="native_ref", max_num=1, use_model_chat=True, max_new_tokens=64, stop_string="",
        )
        save_checkpoint()
        runs["base_lasot_chat_native_tile6"] = eval_dataset(
            "base_lasot_chat_native_tile6", model, tokenizer, lasot, "lasot",
            prompt_style="native_ref", max_num=6, use_model_chat=True, max_new_tokens=64, stop_string="",
        )
        save_checkpoint()
        runs["base_lasot_chat_native_tile12"] = eval_dataset(
            "base_lasot_chat_native_tile12", model, tokenizer, lasot, "lasot",
            prompt_style="native_ref", max_num=12, use_model_chat=True, max_new_tokens=64, stop_string="",
        )
        save_checkpoint()
        runs["base_got10k_chat_our_1tile"] = eval_dataset(
            "base_got10k_chat_our_1tile", model, tokenizer, got_om, "got10k",
            prompt_style="our_legacy", max_num=1, use_model_chat=True, max_new_tokens=64, stop_string="",
        )
        save_checkpoint()
        runs["base_got10k_chat_native_1tile"] = eval_dataset(
            "base_got10k_chat_native_1tile", model, tokenizer, got_om, "got10k",
            prompt_style="native_ref", max_num=1, use_model_chat=True, max_new_tokens=64, stop_string="",
        )
        save_checkpoint()
        runs["base_got10k_chat_native_tile6"] = eval_dataset(
            "base_got10k_chat_native_tile6", model, tokenizer, got_om, "got10k",
            prompt_style="native_ref", max_num=6, use_model_chat=True, max_new_tokens=64, stop_string="",
        )
        save_checkpoint()
        runs["base_got10k_chat_native_tile12"] = eval_dataset(
            "base_got10k_chat_native_tile12", model, tokenizer, got_om, "got10k",
            prompt_style="native_ref", max_num=12, use_model_chat=True, max_new_tokens=64, stop_string="",
        )
        save_checkpoint()
    else:
        got_om = load_got10k_180("object_motion")
        # 0. Check tb256 1-tile on LaSOT-100 with generous max_new_tokens=64 (vs bf16_100_ref max_new_tokens=36)
        runs["tb256_lasot_our_1tile_mnt64"] = eval_dataset(
            "tb256_lasot_our_1tile_mnt64", model, tokenizer, lasot, "lasot",
            prompt_style="our_legacy", max_num=1, use_model_chat=False, max_new_tokens=64, stop_string="</box>",
        )
        save_checkpoint()
        # 1. Multi-tile resolution ablation on finetuned tb256 (matching exact SFT prompt format)
        runs["tb256_lasot_our_tile6"] = eval_dataset(
            "tb256_lasot_our_tile6", model, tokenizer, lasot, "lasot",
            prompt_style="our_legacy", max_num=6, use_model_chat=False, max_new_tokens=64, stop_string="</box>",
        )
        save_checkpoint()
        runs["tb256_lasot_our_tile12"] = eval_dataset(
            "tb256_lasot_our_tile12", model, tokenizer, lasot, "lasot",
            prompt_style="our_legacy", max_num=12, use_model_chat=False, max_new_tokens=64, stop_string="</box>",
        )
        save_checkpoint()
        runs["tb256_got10k_our_tile6"] = eval_dataset(
            "tb256_got10k_our_tile6", model, tokenizer, got_om, "got10k",
            prompt_style="our_legacy", max_num=6, use_model_chat=False, max_new_tokens=64, stop_string="</box>",
        )
        save_checkpoint()
        runs["tb256_got10k_our_tile12"] = eval_dataset(
            "tb256_got10k_our_tile12", model, tokenizer, got_om, "got10k",
            prompt_style="our_legacy", max_num=12, use_model_chat=False, max_new_tokens=64, stop_string="</box>",
        )
        save_checkpoint()
        # 2. GOT-10k Query Style Ablation on tb256 (single-tile 448x448)
        for qstyle in ("object_only", "major_class", "major_motion", "object_major_motion"):
            got_q = load_got10k_180(qstyle)
            runs[f"tb256_got10k_qstyle_{qstyle}_1tile"] = eval_dataset(
                f"tb256_got10k_qstyle_{qstyle}_1tile", model, tokenizer, got_q, "got10k",
                prompt_style="our_legacy", max_num=1, use_model_chat=False, max_new_tokens=64, stop_string="</box>",
            )
            save_checkpoint()

    save_checkpoint()
    print(f"[{args.role}] SAVED {out_path} ({len(runs)} runs)", flush=True)
    for k, v in runs.items():
        print(
            f"  SUMMARY {k:34s}: Acc@0.5={v['acc_at_0_5']:.4f} mIoU={v['mean_iou']:.4f} "
            f"Parse={v['parse_rate']:.4f} tiles={v['avg_tiles']:.2f} think={v['think_mode_rate']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
