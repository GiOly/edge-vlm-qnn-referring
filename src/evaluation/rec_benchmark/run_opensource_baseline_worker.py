#!/usr/bin/env python3
"""Evaluate open-source grounding/segmentation baselines (SAM3, GroundingDINO-Base,
MM-GroundingDINO-Large, LLMDet-Large) across all 6 benchmarks:
  1. RefCOCO val_500 (plus nested val_200 subset)
  2. RefCOCO+ val_500
  3. RefCOCOg val_500
  4. Flickr30k Entities val_500
  5. LaSOT-100 (exact same 100 cases as SM8850 v1/v2/v3 benchmarks)
  6. GOT-10k val 180 Frame-0 (object_motion, exact same 180 sequences)

Computes both:
  - REC Top-1 metrics (Acc@0.5 / Prec@0.5 + Wilson 95% CI, SR@0.75, Mean IoU + Bootstrap 95% CI,
    default-threshold @0.25 / @0.30 recall & Acc@0.5, area & crowding breakdowns)
  - Detection-style COCO 101-point PR-curve AP@0.5, AP@0.75, mAP@[0.5:0.95]
    for both Top-1 ranked predictions and Multi-Box Top-K (NMS IoU=0.7 & IoU=0.5).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms as tv_nms

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.evaluation import GOT10K_VAL_ROOT, WORKSPACE_ROOT

PARENT = WORKSPACE_ROOT
SAM3_REPO = Path(os.environ.get("SAM3_REPO", "/path/to/third_party/sam3"))
SAM3_CKPT = Path(os.environ.get("SAM3_CKPT", "/path/to/checkpoints/sam3.pt"))
SAM3_BPE = SAM3_REPO / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
GOT10K_VAL = GOT10K_VAL_ROOT
LASOT_MANIFEST = PARENT / "artifacts" / "e2e_vlm_sm8850_v2" / "test_cases_100_legacy" / "manifest.json"
REFCOCO_DIR = PARENT / "data" / "refcoco_eval"
OUT_DIR = PARENT / "results" / "v3_opt" / "refcoco_eval"

HF_MODELS = {
    "gdino_base": {
        "name": "GroundingDINO-Base",
        "hf_id": "IDEA-Research/grounding-dino-base",
        "path": "/root/.cache/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
        "arch": "Swin-B + BERT-base (GroundingDinoForObjectDetection)",
    },
    "mm_gdino_large": {
        "name": "MM-GroundingDINO-Large",
        "hf_id": "rziga/mm_grounding_dino_large_all",
        "path": "/root/.cache/huggingface/hub/models--rziga--mm_grounding_dino_large_all/snapshots/0445d0a0ae5f0fa6be689cf7243d4d0ef4ba7de0",
        "arch": "Swin-L + BERT-base (MMGroundingDinoForObjectDetection)",
    },
    "llmdet_large": {
        "name": "LLMDet-Large",
        "hf_id": "iSEE-Laboratory/llmdet_large",
        "path": "/root/.cache/huggingface/hub/models--iSEE-Laboratory--llmdet_large/snapshots/bec37f296f05b22f6c6b39bc05a6c611239f4e31",
        "arch": "Swin-L + BERT-base (MMGroundingDinoForObjectDetection, LLaVA co-trained)",
    },
}

from src.qnn_deploy.run_sm8850_e2e_benchmark import bootstrap_mean_ci, wilson_score_interval
from src.referring_sot.vlm_sot_pipeline import load_got10k_val_sequences


def area_bucket_from_rel(rel_area: float) -> str:
    if rel_area < 0.01:
        return "<1%"
    if rel_area < 0.03:
        return "1-3%"
    if rel_area < 0.10:
        return "3-10%"
    return ">10%"


def compute_iou_xyxy(a: Optional[List[float]], b: List[float]) -> float:
    if a is None or len(a) != 4:
        return 0.0
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def clamp_box_xyxy(box: List[float], w: int, h: int) -> List[float]:
    x1 = max(0.0, min(float(w), float(box[0])))
    y1 = max(0.0, min(float(h), float(box[1])))
    x2 = max(x1, min(float(w), float(box[2])))
    y2 = max(y1, min(float(h), float(box[3])))
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def compute_coco_ap_single_gt(
    gt_boxes_by_idx: List[List[float]],
    preds_by_idx: List[List[Tuple[List[float], float]]],
    iou_thresholds: Optional[List[float]] = None,
) -> Dict[str, float]:
    """Exact COCO 101-point interpolated AP for single-class, 1-GT-per-image evaluation.

    Args:
        gt_boxes_by_idx: list of length N, each entry is [x1, y1, x2, y2] GT box.
        preds_by_idx: list of length N, each entry is list of (box_xyxy, score) predictions
            for image i.
    Returns:
        dict with ap50, ap75, map_50_95, and per-threshold AP values.
    """
    if iou_thresholds is None:
        iou_thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    n_gt = len(gt_boxes_by_idx)
    if n_gt == 0:
        return {"ap50": 0.0, "ap75": 0.0, "map_50_95": 0.0}

    # Flatten all predictions: (score, img_idx, iou_with_gt)
    flat: List[Tuple[float, int, float]] = []
    for img_idx, (gt_b, plist) in enumerate(zip(gt_boxes_by_idx, preds_by_idx)):
        for box, score in plist:
            iou = compute_iou_xyxy(box, gt_b)
            flat.append((float(score), img_idx, iou))
    # Sort descending by confidence score (stable tie-break by img_idx)
    flat.sort(key=lambda x: (-x[0], x[1]))

    recall_grid = np.linspace(0.0, 1.0, 101)
    ap_per_thr: Dict[str, float] = {}
    for thr in iou_thresholds:
        matched = [False] * n_gt
        tp = np.zeros(len(flat), dtype=np.float64)
        fp = np.zeros(len(flat), dtype=np.float64)
        for k, (_sc, img_idx, iou) in enumerate(flat):
            if iou >= thr and not matched[img_idx]:
                tp[k] = 1.0
                matched[img_idx] = True
            else:
                fp[k] = 1.0
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / float(n_gt)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        # Monotonic precision envelope from right to left
        if len(precisions) > 0:
            p_env = np.maximum.accumulate(precisions[::-1])[::-1]
            # 101-point COCO interpolation
            ap_vals = []
            for r in recall_grid:
                idx = np.searchsorted(recalls, r, side="left")
                ap_vals.append(float(p_env[idx]) if idx < len(p_env) else 0.0)
            ap = float(np.mean(ap_vals))
        else:
            ap = 0.0
        ap_per_thr[f"{thr:.2f}"] = round(ap, 6)

    ap50 = ap_per_thr.get("0.50", 0.0)
    ap75 = ap_per_thr.get("0.75", 0.0)
    map_all = float(np.mean([ap_per_thr[f"{t:.2f}"] for t in iou_thresholds]))
    return {
        "ap50": round(ap50, 4),
        "ap75": round(ap75, 4),
        "map_50_95": round(map_all, 4),
        "ap_by_iou": {k: round(v, 4) for k, v in ap_per_thr.items()},
    }


def apply_nms_topk(
    boxes_xyxy: torch.Tensor,
    scores: torch.Tensor,
    nms_iou: float,
    top_k: int = 20,
) -> List[Tuple[List[float], float]]:
    if boxes_xyxy.numel() == 0 or scores.numel() == 0:
        return []
    keep = tv_nms(boxes_xyxy.float(), scores.float(), nms_iou)
    keep = keep[:top_k]
    out: List[Tuple[List[float], float]] = []
    for idx in keep.tolist():
        b = [round(float(x), 2) for x in boxes_xyxy[idx].tolist()]
        s = round(float(scores[idx]), 6)
        out.append((b, s))
    return out


def load_all_6_datasets() -> Dict[str, List[Dict[str, Any]]]:
    datasets: Dict[str, List[Dict[str, Any]]] = {}

    # 1-4: RefCOCO, RefCOCO+, RefCOCOg, Flickr30k (500 each)
    for ds_name, fname in [
        ("refcoco", "refcoco_val_500.jsonl"),
        ("refcocoplus", "refcocoplus_val_500.jsonl"),
        ("refcocog", "refcocog_val_500.jsonl"),
        ("flickr30k", "flickr30k_val_500.jsonl"),
    ]:
        rows = []
        with open(REFCOCO_DIR / fname) as f:
            for line in f:
                r = json.loads(line)
                rows.append({
                    "case_id": int(r["case_id"]),
                    "sequence": str(r["sequence"]),
                    "image_path": str(r["image_path"]),
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                    "query": str(r["query"]),
                    "gt_box_pixel": [float(x) for x in r["bbox_xyxy_pixel"]],
                    "gt_box_norm1000": [float(x) for x in r["bbox_xyxy_norm1000"]],
                    "area_bucket": str(r["area_bucket"]),
                    "gt_rel_area": float(r["gt_rel_area"]),
                    "same_cat_count": int(r.get("same_cat_count", 1)),
                    "category": str(r.get("category", "")),
                })
        datasets[ds_name] = rows

    # 5: LaSOT-100 (exact same 100 cases as SM8850 manifest, exact pixel GT from groundtruth.txt)
    m_lasot = json.load(open(LASOT_MANIFEST))
    lasot_rows = []
    for c in m_lasot:
        img_path = str(c["image_path"])
        with Image.open(img_path) as im:
            W, H = im.size
        seq_dir = os.path.dirname(os.path.dirname(img_path))
        f_idx = int(os.path.splitext(os.path.basename(img_path))[0]) - 1
        gt_line = open(os.path.join(seq_dir, "groundtruth.txt")).read().strip().splitlines()[f_idx]
        gx, gy, gw, gh = map(float, gt_line.split(","))
        gt_px = [gx, gy, gx + gw, gy + gh]
        rel_area = max(0.0, gw * gh) / float(W * H)
        lasot_rows.append({
            "case_id": int(c["case_id"]),
            "sequence": str(c["sequence"]),
            "image_path": img_path,
            "width": int(W),
            "height": int(H),
            "query": str(c["query"]),
            "gt_box_pixel": gt_px,
            "gt_box_norm1000": [float(x) for x in c["gt_box"]],
            "area_bucket": area_bucket_from_rel(rel_area),
            "gt_rel_area": round(rel_area, 6),
            "same_cat_count": 1,
            "category": str(c["sequence"]).split("-")[0],
        })
    datasets["lasot_100"] = lasot_rows

    # 6: GOT-10k val 180 Frame-0 (object_motion)
    seqs = load_got10k_val_sequences(GOT10K_VAL, query_style="object_motion")
    got_rows = []
    for idx, seq in enumerate(seqs):
        f0 = seq["frames"][0]
        img_path = str(f0["image_path"])
        with Image.open(img_path) as im:
            W, H = im.size
        gx, gy, gw, gh = map(float, f0["gt_xywh"])
        gt_px = [gx, gy, gx + gw, gy + gh]
        gt_norm = [gx / W * 1000.0, gy / H * 1000.0, (gx + gw) / W * 1000.0, (gy + gh) / H * 1000.0]
        rel_area = max(0.0, gw * gh) / float(W * H)
        got_rows.append({
            "case_id": idx,
            "sequence": str(seq["sequence"]),
            "image_path": img_path,
            "width": int(W),
            "height": int(H),
            "query": str(seq["query"]),
            "gt_box_pixel": gt_px,
            "gt_box_norm1000": [round(x, 2) for x in gt_norm],
            "area_bucket": area_bucket_from_rel(rel_area),
            "gt_rel_area": round(rel_area, 6),
            "same_cat_count": 1,
            "category": str(seq.get("meta_info", {}).get("object_class", "")),
        })
    datasets["got10k_180"] = got_rows
    return datasets


def prep_gdino_text(q: str) -> str:
    # Lowercase, replace internal periods (which GDINO treats as class separators) with space, append single trailing '.'
    s = re.sub(r"\.+", " ", q.strip().lower())
    s = re.sub(r"\s+", " ", s).strip()
    return (s + ".") if s else "object."


def summarize_cases(
    cases: List[Dict[str, Any]],
    iou_key: str = "top1_iou_pixel",
    score_key: str = "top1_score",
    include_ap: bool = True,
) -> Dict[str, Any]:
    n = len(cases)
    ious = [float(c[iou_key]) for c in cases]
    scores = [float(c[score_key]) for c in cases]
    hits50 = sum(1 for x in ious if x >= 0.5)
    hits75 = sum(1 for x in ious if x >= 0.75)

    acc_ci = wilson_score_interval(hits50, n, confidence=0.95)
    miou_ci = bootstrap_mean_ci(ious, confidence=0.95, n_bootstrap=2000, seed=2481)

    # Default threshold diagnostics (0.25 and 0.30)
    thr_stats: Dict[str, Any] = {}
    for thr in (0.25, 0.30):
        det_cnt = sum(1 for sc in scores if sc >= thr)
        hit_cnt = sum(1 for sc, io in zip(scores, ious) if sc >= thr and io >= 0.5)
        miou_thr = float(np.mean([io if sc >= thr else 0.0 for sc, io in zip(scores, ious)])) if n else 0.0
        thr_stats[f"thr_{thr:.2f}"] = {
            "det_rate": round(det_cnt / n, 4) if n else 0.0,
            "acc_at_0_5": round(hit_cnt / n, 4) if n else 0.0,
            "mean_iou": round(miou_thr, 4),
        }

    # Area bucket & crowding tier breakdowns
    by_area: Dict[str, Any] = {}
    for b in ("<1%", "1-3%", "3-10%", ">10%"):
        sub = [float(c[iou_key]) for c in cases if c["area_bucket"] == b]
        if sub:
            by_area[b] = {
                "count": len(sub),
                "acc_at_0_5": round(sum(1 for x in sub if x >= 0.5) / len(sub), 4),
                "sr75": round(sum(1 for x in sub if x >= 0.75) / len(sub), 4),
                "mean_iou": round(float(np.mean(sub)), 4),
            }
        else:
            by_area[b] = {"count": 0, "acc_at_0_5": None, "sr75": None, "mean_iou": None}

    by_crowd: Dict[str, Any] = {}
    for cname, cond in [
        ("moderate_crowding_le3", lambda c: c["same_cat_count"] <= 3),
        ("heavy_crowding_ge4", lambda c: c["same_cat_count"] >= 4),
    ]:
        sub = [float(c[iou_key]) for c in cases if cond(c)]
        if sub:
            by_crowd[cname] = {
                "count": len(sub),
                "acc_at_0_5": round(sum(1 for x in sub if x >= 0.5) / len(sub), 4),
                "mean_iou": round(float(np.mean(sub)), 4),
            }
        else:
            by_crowd[cname] = {"count": 0, "acc_at_0_5": None, "mean_iou": None}

    latencies = [float(c["latency_ms"]) for c in cases]
    steady_lat = latencies[2:] if len(latencies) > 4 else latencies
    lat_stats = {
        "mean_ms": round(float(np.mean(steady_lat)), 2) if steady_lat else 0.0,
        "p50_ms": round(float(np.percentile(steady_lat, 50)), 2) if steady_lat else 0.0,
        "p90_ms": round(float(np.percentile(steady_lat, 90)), 2) if steady_lat else 0.0,
        "all_mean_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
    }

    summary: Dict[str, Any] = {
        "num_samples": n,
        "acc_at_0_5": round(hits50 / n, 4) if n else 0.0,
        "acc_at_0_5_ci": acc_ci,
        "sr75": round(hits75 / n, 4) if n else 0.0,
        "mean_iou": round(float(np.mean(ious)), 4) if n else 0.0,
        "mean_iou_ci": miou_ci,
        "top1_score_mean": round(float(np.mean(scores)), 4) if n else 0.0,
        "top1_score_median": round(float(np.median(scores)), 4) if n else 0.0,
        "default_thresholds": thr_stats,
        "by_gt_rel_area": by_area,
        "by_crowding_tier": by_crowd,
        "latency_ms": lat_stats,
    }

    if include_ap:
        gts = [c["gt_box_pixel"] for c in cases]
        top1_preds = [
            ([(c["top1_box_pixel"], float(c[score_key]))] if c.get("top1_box_pixel") is not None else [])
            for c in cases
        ]
        summary["coco_ap_top1_ranked"] = compute_coco_ap_single_gt(gts, top1_preds)

        nms07_preds = [
            [(p["box"], float(p["score"])) for p in c.get("topk_nms_0p7", [])]
            for c in cases
        ]
        summary["coco_ap_multibox_nms07"] = compute_coco_ap_single_gt(gts, nms07_preds)

        nms05_preds = [
            [(p["box"], float(p["score"])) for p in c.get("topk_nms_0p5", [])]
            for c in cases
        ]
        summary["coco_ap_multibox_nms05"] = compute_coco_ap_single_gt(gts, nms05_preds)

    return summary


def run_sam3(datasets: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    sys.path.insert(0, str(SAM3_REPO))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    print("[sam3] Loading native Meta SAM3 (1008x1008, bf16 autocast)...", flush=True)
    t_load = time.time()
    model = build_sam3_image_model(
        bpe_path=str(SAM3_BPE),
        checkpoint_path=str(SAM3_CKPT),
        device="cuda",
        eval_mode=True,
        load_from_HF=False,
    )
    total_params = sum(p.numel() for p in model.parameters())
    proc = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.0)
    print(f"[sam3] Loaded in {time.time()-t_load:.1f}s | params={total_params/1e6:.2f}M", flush=True)

    output: Dict[str, Any] = {
        "model_key": "sam3",
        "model_name": "SAM3 (Promptable Concept Segmentation)",
        "architecture": "Meta SAM3 ViTDet/PE-L + MaskFormer + Presence Head (native 1008x1008, BF16)",
        "checkpoint": str(SAM3_CKPT),
        "total_params": int(total_params),
        "total_params_m": round(total_params / 1e6, 2),
        "precision": "bf16_autocast",
        "input_resolution": "1008x1008",
        "scoring_rule": "native Sam3Processor out_probs = sigmoid(pred_logits) * sigmoid(presence_logit_dec); top-1 argmax with threshold=0.0 (both native box head and mask tight bbox logged)",
        "gpu_name": torch.cuda.get_device_name(0),
        "results": {},
    }

    for ds_name in ("refcoco", "refcocoplus", "refcocog", "flickr30k", "lasot_100", "got10k_180"):
        rows = datasets[ds_name]
        cases: List[Dict[str, Any]] = []
        t_ds = time.time()
        torch.cuda.reset_peak_memory_stats()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for idx, r in enumerate(rows):
                img = Image.open(r["image_path"]).convert("RGB")
                W, H = img.size
                torch.cuda.synchronize()
                t0 = time.time()
                state = proc.set_image(img)
                out = proc.set_text_prompt(prompt=r["query"], state=state)
                torch.cuda.synchronize()
                lat_ms = (time.time() - t0) * 1000.0

                scores_t = out["scores"].float().cpu()
                boxes_t = out["boxes"].float().cpu()

                if scores_t.numel() > 0:
                    top_idx = int(scores_t.argmax().item())
                    top_score = float(scores_t[top_idx].item())
                    top_box = clamp_box_xyxy(boxes_t[top_idx].tolist(), W, H)

                    # Extract tight axis-aligned box from top-1 mask as well
                    mask0 = out["masks"][top_idx, 0].cpu().numpy()
                    ys, xs = mask0.nonzero()
                    if len(xs) > 0:
                        mask_box = clamp_box_xyxy(
                            [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                            W, H,
                        )
                    else:
                        mask_box = top_box

                    # Multi-box NMS (0.7 and 0.5) top-20
                    nms07 = apply_nms_topk(boxes_t, scores_t, nms_iou=0.7, top_k=20)
                    nms05 = apply_nms_topk(boxes_t, scores_t, nms_iou=0.5, top_k=20)
                else:
                    top_score = 0.0
                    top_box = None
                    mask_box = None
                    nms07 = []
                    nms05 = []

                gt_px = r["gt_box_pixel"]
                top1_iou = compute_iou_xyxy(top_box, gt_px)
                mask_iou = compute_iou_xyxy(mask_box, gt_px)

                # Also compute norm1000-quantized IoU for LaSOT cross-check
                gt_n = r["gt_box_norm1000"]
                gt_n_px = [gt_n[0]*W/1000.0, gt_n[1]*H/1000.0, gt_n[2]*W/1000.0, gt_n[3]*H/1000.0]
                iou_vs_norm1000 = compute_iou_xyxy(top_box, gt_n_px)

                cases.append({
                    "case_id": r["case_id"],
                    "sequence": r["sequence"],
                    "query": r["query"],
                    "width": W,
                    "height": H,
                    "area_bucket": r["area_bucket"],
                    "gt_rel_area": r["gt_rel_area"],
                    "same_cat_count": r["same_cat_count"],
                    "gt_box_pixel": [round(x, 2) for x in gt_px],
                    "top1_box_pixel": top_box,
                    "top1_score": round(top_score, 6),
                    "top1_iou_pixel": round(top1_iou, 6),
                    "top1_iou_vs_norm1000_gt": round(iou_vs_norm1000, 6),
                    "top1_mask_box_pixel": mask_box,
                    "top1_mask_iou_pixel": round(mask_iou, 6),
                    "latency_ms": round(lat_ms, 2),
                    "topk_nms_0p7": [{"box": clamp_box_xyxy(b, W, H), "score": sc} for b, sc in nms07],
                    "topk_nms_0p5": [{"box": clamp_box_xyxy(b, W, H), "score": sc} for b, sc in nms05],
                })

                if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
                    cur_acc = sum(1 for c in cases if c["top1_iou_pixel"] >= 0.5) / len(cases) * 100.0
                    cur_miou = float(np.mean([c["top1_iou_pixel"] for c in cases]))
                    print(
                        f"[sam3|{ds_name}] {idx+1}/{len(rows)} | Acc@0.5={cur_acc:.2f}% | "
                        f"mIoU={cur_miou:.4f} | elapsed={time.time()-t_ds:.1f}s",
                        flush=True,
                    )

        ds_summary = summarize_cases(cases, iou_key="top1_iou_pixel", score_key="top1_score", include_ap=True)
        # Also attach mask-box summary
        mask_ious = [c["top1_mask_iou_pixel"] for c in cases]
        ds_summary["mask_tight_box_metrics"] = {
            "acc_at_0_5": round(sum(1 for x in mask_ious if x >= 0.5) / len(mask_ious), 4),
            "sr75": round(sum(1 for x in mask_ious if x >= 0.75) / len(mask_ious), 4),
            "mean_iou": round(float(np.mean(mask_ious)), 4),
        }
        if ds_name == "refcoco":
            ds_summary["refcoco_val_200_subset"] = summarize_cases(cases[:200], include_ap=True)
            m200 = [c["top1_mask_iou_pixel"] for c in cases[:200]]
            ds_summary["refcoco_val_200_subset"]["mask_tight_box_metrics"] = {
                "acc_at_0_5": round(sum(1 for x in m200 if x >= 0.5) / len(m200), 4),
                "mean_iou": round(float(np.mean(m200)), 4),
            }
        ds_summary["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        ds_summary["cases"] = cases
        output["results"][ds_name] = ds_summary

        # Atomic incremental save after every dataset
        tmp_path = out_path.with_suffix(".json.tmp")
        with open(tmp_path, "w") as f:
            json.dump(output, f, indent=2)
        tmp_path.replace(out_path)
        print(
            f"[sam3] SAVED {ds_name}: Acc@0.5={ds_summary['acc_at_0_5']*100:.2f}% "
            f"(mask={ds_summary['mask_tight_box_metrics']['acc_at_0_5']*100:.2f}%) | "
            f"mIoU={ds_summary['mean_iou']:.4f} | AP50_top1={ds_summary['coco_ap_top1_ranked']['ap50']*100:.2f}% | "
            f"AP50_nms07={ds_summary['coco_ap_multibox_nms07']['ap50']*100:.2f}% | "
            f"mAP_nms07={ds_summary['coco_ap_multibox_nms07']['map_50_95']*100:.2f}% | "
            f"lat={ds_summary['latency_ms']['mean_ms']:.1f}ms",
            flush=True,
        )


def run_hf_detector(model_key: str, datasets: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from transformers.image_transforms import center_to_corners_format

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    meta = HF_MODELS[model_key]
    print(f"[{model_key}] Loading {meta['name']} from {meta['path']} (FP32+TF32)...", flush=True)
    t_load = time.time()
    processor = AutoProcessor.from_pretrained(meta["path"], local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        meta["path"], local_files_only=True
    ).to("cuda").eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_key}] Loaded in {time.time()-t_load:.1f}s | params={total_params/1e6:.2f}M", flush=True)

    dot_id = processor.tokenizer.convert_tokens_to_ids(".")
    cls_id = processor.tokenizer.cls_token_id
    sep_id = processor.tokenizer.sep_token_id
    pad_id = processor.tokenizer.pad_token_id

    output: Dict[str, Any] = {
        "model_key": model_key,
        "model_name": meta["name"],
        "hf_id": meta["hf_id"],
        "architecture": meta["arch"],
        "checkpoint": meta["path"],
        "total_params": int(total_params),
        "total_params_m": round(total_params / 1e6, 2),
        "precision": "fp32_tf32",
        "input_resolution": "800x1333 (shortest=800, longest=1333)",
        "scoring_rule": "Official MMDet/GroundingDINO REC phrase-mean score over valid query tokens (excluding [CLS],[SEP],'.',[PAD]), threshold=0.0; HF max-token score also logged for verification",
        "text_preprocessing": "lowercase, internal periods normalized to space, single trailing '.'",
        "gpu_name": torch.cuda.get_device_name(0),
        "results": {},
    }

    for ds_name in ("refcoco", "refcocoplus", "refcocog", "flickr30k", "lasot_100", "got10k_180"):
        rows = datasets[ds_name]
        cases: List[Dict[str, Any]] = []
        t_ds = time.time()
        torch.cuda.reset_peak_memory_stats()

        with torch.inference_mode():
            for idx, r in enumerate(rows):
                img = Image.open(r["image_path"]).convert("RGB")
                W, H = img.size
                txt = prep_gdino_text(r["query"])
                inputs = processor(images=img, text=txt, return_tensors="pt").to("cuda")
                ids = inputs["input_ids"][0]
                seq_len = int(len(ids))
                valid_mask = (ids != cls_id) & (ids != sep_id) & (ids != dot_id) & (ids != pad_id)

                torch.cuda.synchronize()
                t0 = time.time()
                out = model(**inputs)
                torch.cuda.synchronize()
                lat_ms = (time.time() - t0) * 1000.0

                probs = out.logits[0].float().sigmoid()  # (900, 256)
                scale = torch.tensor([W, H, W, H], device=out.pred_boxes.device, dtype=torch.float32)
                boxes_t = (center_to_corners_format(out.pred_boxes[0].float()) * scale).cpu()

                # Official MMDet positive_map phrase-mean score (primary)
                p_valid = probs[:, :seq_len][:, valid_mask]
                if p_valid.shape[1] > 0:
                    scores_mean = p_valid.mean(dim=-1).cpu()
                else:
                    scores_mean = probs.max(dim=-1)[0].cpu()
                scores_max = probs.max(dim=-1)[0].cpu()

                top_idx = int(scores_mean.argmax().item())
                top_score = float(scores_mean[top_idx].item())
                top_box = clamp_box_xyxy(boxes_t[top_idx].tolist(), W, H)

                max_idx = int(scores_max.argmax().item())
                max_score = float(scores_max[max_idx].item())
                max_box = clamp_box_xyxy(boxes_t[max_idx].tolist(), W, H)

                nms07 = apply_nms_topk(boxes_t, scores_mean, nms_iou=0.7, top_k=20)
                nms05 = apply_nms_topk(boxes_t, scores_mean, nms_iou=0.5, top_k=20)

                gt_px = r["gt_box_pixel"]
                top1_iou = compute_iou_xyxy(top_box, gt_px)
                max_iou = compute_iou_xyxy(max_box, gt_px)

                gt_n = r["gt_box_norm1000"]
                gt_n_px = [gt_n[0]*W/1000.0, gt_n[1]*H/1000.0, gt_n[2]*W/1000.0, gt_n[3]*H/1000.0]
                iou_vs_norm1000 = compute_iou_xyxy(top_box, gt_n_px)

                cases.append({
                    "case_id": r["case_id"],
                    "sequence": r["sequence"],
                    "query": r["query"],
                    "prompt_text": txt,
                    "width": W,
                    "height": H,
                    "area_bucket": r["area_bucket"],
                    "gt_rel_area": r["gt_rel_area"],
                    "same_cat_count": r["same_cat_count"],
                    "gt_box_pixel": [round(x, 2) for x in gt_px],
                    "top1_box_pixel": top_box,
                    "top1_score": round(top_score, 6),
                    "top1_iou_pixel": round(top1_iou, 6),
                    "top1_iou_vs_norm1000_gt": round(iou_vs_norm1000, 6),
                    "hf_max_tok_box_pixel": max_box,
                    "hf_max_tok_score": round(max_score, 6),
                    "hf_max_tok_iou_pixel": round(max_iou, 6),
                    "latency_ms": round(lat_ms, 2),
                    "topk_nms_0p7": [{"box": clamp_box_xyxy(b, W, H), "score": sc} for b, sc in nms07],
                    "topk_nms_0p5": [{"box": clamp_box_xyxy(b, W, H), "score": sc} for b, sc in nms05],
                })

                if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
                    cur_acc = sum(1 for c in cases if c["top1_iou_pixel"] >= 0.5) / len(cases) * 100.0
                    cur_miou = float(np.mean([c["top1_iou_pixel"] for c in cases]))
                    print(
                        f"[{model_key}|{ds_name}] {idx+1}/{len(rows)} | Acc@0.5={cur_acc:.2f}% | "
                        f"mIoU={cur_miou:.4f} | elapsed={time.time()-t_ds:.1f}s",
                        flush=True,
                    )

        ds_summary = summarize_cases(cases, iou_key="top1_iou_pixel", score_key="top1_score", include_ap=True)
        max_ious = [c["hf_max_tok_iou_pixel"] for c in cases]
        ds_summary["hf_max_tok_metrics"] = {
            "acc_at_0_5": round(sum(1 for x in max_ious if x >= 0.5) / len(max_ious), 4),
            "sr75": round(sum(1 for x in max_ious if x >= 0.75) / len(max_ious), 4),
            "mean_iou": round(float(np.mean(max_ious)), 4),
        }
        if ds_name == "refcoco":
            ds_summary["refcoco_val_200_subset"] = summarize_cases(cases[:200], include_ap=True)
            m200 = [c["hf_max_tok_iou_pixel"] for c in cases[:200]]
            ds_summary["refcoco_val_200_subset"]["hf_max_tok_metrics"] = {
                "acc_at_0_5": round(sum(1 for x in m200 if x >= 0.5) / len(m200), 4),
                "mean_iou": round(float(np.mean(m200)), 4),
            }
        ds_summary["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        ds_summary["cases"] = cases
        output["results"][ds_name] = ds_summary

        tmp_path = out_path.with_suffix(".json.tmp")
        with open(tmp_path, "w") as f:
            json.dump(output, f, indent=2)
        tmp_path.replace(out_path)
        print(
            f"[{model_key}] SAVED {ds_name}: Acc@0.5={ds_summary['acc_at_0_5']*100:.2f}% "
            f"(max_tok={ds_summary['hf_max_tok_metrics']['acc_at_0_5']*100:.2f}%) | "
            f"mIoU={ds_summary['mean_iou']:.4f} | AP50_top1={ds_summary['coco_ap_top1_ranked']['ap50']*100:.2f}% | "
            f"AP50_nms07={ds_summary['coco_ap_multibox_nms07']['ap50']*100:.2f}% | "
            f"mAP_nms07={ds_summary['coco_ap_multibox_nms07']['map_50_95']*100:.2f}% | "
            f"lat={ds_summary['latency_ms']['mean_ms']:.1f}ms",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["sam3", "gdino_base", "mm_gdino_large", "llmdet_large"])
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = load_all_6_datasets()
    print(
        f"[{args.model}] Loaded 6 datasets: "
        + ", ".join(f"{k}={len(v)}" for k, v in datasets.items())
        + f" (total={sum(len(v) for v in datasets.values())} images)",
        flush=True,
    )
    out_path = OUT_DIR / f"os_baseline_{args.model}.json"
    if args.model == "sam3":
        run_sam3(datasets, out_path)
    else:
        run_hf_detector(args.model, datasets, out_path)
    print(f"[{args.model}] ALL 6 DATASETS COMPLETE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
