#!/usr/bin/env python3
"""Build unified apples-to-apples comparison JSON combining:
  1. Original Base VLM (InternVL3_5-2B, 1-tile & tile12)
  2. Open-source baselines (SAM3, GroundingDINO-Base, MM-GroundingDINO-Large, LLMDet-Large)
  3. Finetuned BF16 VLMs (tb256, v3-mlp1 Legacy & Compact)
  4. All 5 deployed SM8850 NPU versions (9 configs: v1 -> v2 -> Opt#1 -> v3 Q8 -> v3+Opt#3 + FSM)
across all 6 benchmarks:
  RefCOCO (val_500 & nested val_200), RefCOCO+ (val_500), RefCOCOg (val_500),
  Flickr30k Entities (val_500), LaSOT-100, and GOT-10k val 180 Frame-0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.evaluation import GOT10K_VAL_ROOT, WORKSPACE_ROOT

PARENT = WORKSPACE_ROOT
OUT_DIR = PARENT / "results" / "v3_opt" / "refcoco_eval"
GOT10K_VAL = GOT10K_VAL_ROOT

from src.qnn_deploy.run_sm8850_e2e_benchmark import bootstrap_mean_ci, wilson_score_interval
from src.referring_sot.vlm_sot_pipeline import load_got10k_val_sequences


def iou_xyxy(a: Optional[List[float]], b: List[float]) -> float:
    if not a or len(a) != 4:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def pack_cell(acc: Optional[float], sr75: Optional[float], miou: Optional[float], n: Optional[int] = None,
              extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "acc_at_0_5": round(float(acc), 4) if acc is not None else None,
        "sr75": round(float(sr75), 4) if sr75 is not None else None,
        "mean_iou": round(float(miou), 4) if miou is not None else None,
    }
    if n is not None:
        d["num_samples"] = int(n)
    if extra:
        d.update(extra)
    return d


def load_lasot_sm8850_cell(rel_path: str) -> Dict[str, Any]:
    d = json.load(open(PARENT / rel_path))
    cases = d.get("cases", [])
    ious = [float(c.get("device_iou_vs_gt", c.get("device_iou", c.get("iou", 0.0)))) for c in cases]
    acc = d.get("sm8850_device_acc_at_0_5", d.get("acc_at_0_5"))
    miou = d.get("sm8850_mean_iou_vs_gt", d.get("mean_iou_vs_gt"))
    sr75 = (sum(1 for x in ious if x >= 0.75) / len(ious)) if ious else None
    extra = {
        "avg_e2e_ms": d.get("avg_e2e_ms"),
        "avg_decode_tps": d.get("avg_decode_tps"),
        "avg_lm_head_ms": d.get("avg_lm_head_ms"),
        "peak_rss_mb": d.get("peak_rss_mb"),
        "parse_rate": d.get("sm8850_parse_rate", d.get("parse_rate")),
        "clamped_count": d.get("sm8850_clamped_count", d.get("clamped_count")),
        "source": rel_path,
    }
    return pack_cell(acc, sr75, miou, n=len(ious) or d.get("num_cases", 100), extra=extra)


def load_got10k_frame0_cell(rel_path: str, got_gt_map: Dict[str, tuple]) -> Dict[str, Any]:
    d = json.load(open(PARENT / rel_path))
    res = d["results"]
    ious: List[float] = []
    lats: List[float] = []
    for r in res:
        if r.get("frame0_iou") is not None:
            ious.append(float(r["frame0_iou"]))
        else:
            W, H, gt_px = got_gt_map[r["sequence"]]
            nb = r.get("bbox_norm1000")
            if nb and len(nb) == 4:
                pred_px = [nb[0] * W / 1000.0, nb[1] * H / 1000.0, nb[2] * W / 1000.0, nb[3] * H / 1000.0]
                ious.append(iou_xyxy(pred_px, gt_px))
            else:
                ious.append(0.0)
        if r.get("latency_ms") is not None:
            lats.append(float(r["latency_ms"]))
    acc = sum(1 for x in ious if x >= 0.5) / len(ious)
    sr75 = sum(1 for x in ious if x >= 0.75) / len(ious)
    miou = float(np.mean(ious))
    extra = {
        "avg_e2e_ms": round(float(np.mean(lats)), 2) if lats else d.get("avg_e2e_ms"),
        "peak_rss_mb": d.get("peak_rss_mb"),
        "source": rel_path,
    }
    return pack_cell(acc, sr75, miou, n=len(ious), extra=extra)


def main() -> None:
    ref_summary = json.load(open(OUT_DIR / "refcoco_all_versions_summary.json"))
    track_a = json.load(open(PARENT / "results/v2_tests/bottleneck_analysis/track_a_base_vlm_report.json"))
    bf16_100 = json.load(open(PARENT / "results/v2_tests/bf16_100_ref.json"))
    v3_bf16_lasot = json.load(open(PARENT / "results/v3_opt/opt2_sft/v3_bf16_lasot_100.json"))

    # Preload GOT-10k GT pixel boxes for any legacy JSON missing frame0_iou
    got_seqs = load_got10k_val_sequences(GOT10K_VAL, query_style="object_motion")
    got_gt_map: Dict[str, tuple] = {}
    for seq in got_seqs:
        f0 = seq["frames"][0]
        with Image.open(f0["image_path"]) as im:
            W, H = im.size
        gx, gy, gw, gh = map(float, f0["gt_xywh"])
        got_gt_map[seq["sequence"]] = (W, H, [gx, gy, gx + gw, gy + gh])

    # Load all 4 open-source baselines
    os_models: Dict[str, Dict[str, Any]] = {}
    for key in ("sam3", "gdino_base", "mm_gdino_large", "llmdet_large"):
        p = OUT_DIR / f"os_baseline_{key}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing open-source baseline output: {p}")
        os_models[key] = json.load(open(p))

    s1 = ref_summary["stage1_bf16_500_per_dataset"]
    s2_bf = ref_summary["stage2_refcoco_val_200_bf16_refs"]
    s2_sm = ref_summary["stage2_refcoco_val_200_sm8850_all5"]

    def s1_cell(ds: str, mk: str) -> Optional[Dict[str, Any]]:
        if mk not in s1[ds]:
            return None
        m = s1[ds][mk]
        return pack_cell(
            m["acc_at_0_5"], m["sr75"], m["mean_iou"], n=m["num_samples"],
            extra={"acc_ci95": [m["acc_at_0_5_ci"]["ci_low"], m["acc_at_0_5_ci"]["ci_high"]],
                   "avg_tiles": m.get("avg_tiles")},
        )

    def s2_bf_cell(mk: str) -> Optional[Dict[str, Any]]:
        if mk not in s2_bf:
            return None
        m = s2_bf[mk]
        return pack_cell(
            m["acc_at_0_5"], m["sr75"], m["mean_iou"], n=200,
            extra={"acc_ci95": [m["acc_at_0_5_ci"]["ci_low"], m["acc_at_0_5_ci"]["ci_high"]]},
        )

    def s2_sm_cell(mk: str) -> Dict[str, Any]:
        m = s2_sm[mk]
        ref_acc = m["bf16_200_ref_acc_at_0_5"]
        ret_pct = round(m["sm8850_acc_at_0_5"] / ref_acc * 100.0, 2) if ref_acc else None
        return pack_cell(
            m["sm8850_acc_at_0_5"], m["sr75"], m["mean_iou"], n=200,
            extra={
                "acc_ci95": [m["sm8850_acc_at_0_5_ci"]["ci_low"], m["sm8850_acc_at_0_5_ci"]["ci_high"]],
                "bf16_retention_pct": ret_pct,
                "delta_vs_bf16_pp": m["quant_drop_pp_vs_bf16"],
                "parse_rate": m["parse_rate"],
                "strict_parse_rate": m["strict_parse_rate"],
                "clamped_count": m["clamped_count"],
                "avg_e2e_ms": m["avg_e2e_ms"],
                "p50_e2e_ms": m["p50_e2e_ms"],
                "avg_decode_tps": m["avg_decode_tps"],
                "avg_lm_head_ms": m["avg_lm_head_ms"],
                "peak_rss_mb": m["peak_rss_mb"],
            },
        )

    def ta_cell(d: Dict[str, Any]) -> Dict[str, Any]:
        return pack_cell(d["acc_at_0_5"], d.get("sr75"), d["mean_iou"], n=d.get("num_samples"),
                         extra={"avg_tiles": d.get("avg_tiles")})

    # Compute SR75 for bf16_100_ref legacy/compact from manifest cases if available
    def bf16_100_cell(mode: str) -> Dict[str, Any]:
        m = bf16_100[mode]
        cases = m.get("cases", [])
        sr75 = None
        if cases:
            ious = [float(c.get("iou", c.get("bf16_ref_iou", 0.0))) for c in cases]
            sr75 = sum(1 for x in ious if x >= 0.75) / len(ious)
        if mode == "legacy" and sr75 is None:
            sr75 = track_a["experiment_2_resolution_ablation"]["tb256_lasot_100"]["overall_1tile"].get("sr75")
        return pack_cell(m["acc_at_0_5"], sr75, m["mean_iou"], n=100)

    def os_cell(mkey: str, ds: str, subset_200: bool = False) -> Dict[str, Any]:
        r = os_models[mkey]["results"][ds]
        if subset_200:
            r = r["refcoco_val_200_subset"]
        extra: Dict[str, Any] = {
            "acc_ci95": [r["acc_at_0_5_ci"]["ci_low"], r["acc_at_0_5_ci"]["ci_high"]],
            "ap50_top1": r["coco_ap_top1_ranked"]["ap50"],
            "map_50_95_top1": r["coco_ap_top1_ranked"]["map_50_95"],
            "ap50_nms07": r["coco_ap_multibox_nms07"]["ap50"],
            "ap75_nms07": r["coco_ap_multibox_nms07"]["ap75"],
            "map_50_95_nms07": r["coco_ap_multibox_nms07"]["map_50_95"],
            "ap50_nms05": r["coco_ap_multibox_nms05"]["ap50"],
            "map_50_95_nms05": r["coco_ap_multibox_nms05"]["map_50_95"],
            "thr_0p25_det_rate": r["default_thresholds"]["thr_0.25"]["det_rate"],
            "thr_0p25_acc50": r["default_thresholds"]["thr_0.25"]["acc_at_0_5"],
            "thr_0p30_det_rate": r["default_thresholds"]["thr_0.30"]["det_rate"],
            "thr_0p30_acc50": r["default_thresholds"]["thr_0.30"]["acc_at_0_5"],
            "latency_mean_ms": r["latency_ms"]["mean_ms"],
            "latency_p50_ms": r["latency_ms"]["p50_ms"],
        }
        if "mask_tight_box_metrics" in r:
            extra["mask_tight_box_acc50"] = r["mask_tight_box_metrics"]["acc_at_0_5"]
            extra["mask_tight_box_miou"] = r["mask_tight_box_metrics"]["mean_iou"]
        if "hf_max_tok_metrics" in r:
            extra["hf_max_tok_acc50"] = r["hf_max_tok_metrics"]["acc_at_0_5"]
            extra["hf_max_tok_miou"] = r["hf_max_tok_metrics"]["mean_iou"]
        return pack_cell(r["acc_at_0_5"], r["sr75"], r["mean_iou"], n=r["num_samples"], extra=extra)

    rows: List[Dict[str, Any]] = [
        # --- Family 1: Original Base VLM ---
        {
            "id": "base_vlm_tile12",
            "family": "1_base_vlm_bf16",
            "name": "InternVL3.5-2B Base (tile12, ~9.5 tiles)",
            "params_m": 2348.35,
            "hardware": "A100-40GB (BF16)",
            "input_resolution": "Dynamic up to 12x448x448",
            "benchmarks": {
                "refcoco_500": s1_cell("refcoco", "base_tile12_native"),
                "refcoco_200": s2_bf_cell("base_tile12_native"),
                "refcocoplus_500": s1_cell("refcocoplus", "base_tile12_native"),
                "refcocog_500": s1_cell("refcocog", "base_tile12_native"),
                "flickr30k_500": s1_cell("flickr30k", "base_tile12_native"),
                "lasot_100": ta_cell(track_a["experiment_2_resolution_ablation"]["base_lasot_100"]["overall_tile12"]),
                "got10k_180": ta_cell(track_a["experiment_2_resolution_ablation"]["base_got10k_180"]["overall_tile12"]),
            },
        },
        {
            "id": "base_vlm_1tile",
            "family": "1_base_vlm_bf16",
            "name": "InternVL3.5-2B Base (1-tile, 448x448)",
            "params_m": 2348.35,
            "hardware": "A100-40GB (BF16)",
            "input_resolution": "448x448 (1 tile)",
            "benchmarks": {
                "refcoco_500": s1_cell("refcoco", "base_1tile_native"),
                "refcoco_200": s2_bf_cell("base_1tile_native"),
                "refcocoplus_500": s1_cell("refcocoplus", "base_1tile_native"),
                "refcocog_500": s1_cell("refcocog", "base_1tile_native"),
                "flickr30k_500": s1_cell("flickr30k", "base_1tile_native"),
                "lasot_100": ta_cell(track_a["experiment_2_resolution_ablation"]["base_lasot_100"]["overall_1tile"]),
                "got10k_180": ta_cell(track_a["experiment_2_resolution_ablation"]["base_got10k_180"]["overall_1tile"]),
            },
        },
    ]

    # --- Family 2: Open-Source Grounding / Segmentation Baselines ---
    for mkey in ("sam3", "gdino_base", "mm_gdino_large", "llmdet_large"):
        om = os_models[mkey]
        avg_lat = round(float(np.mean([om["results"][d]["latency_ms"]["mean_ms"] for d in om["results"]])), 1)
        rows.append({
            "id": f"os_{mkey}",
            "family": "2_opensource_baselines",
            "name": om["model_name"],
            "architecture": om["architecture"],
            "params_m": om["total_params_m"],
            "hardware": f"A100-40GB ({om['precision']})",
            "input_resolution": om["input_resolution"],
            "avg_latency_ms_a100": avg_lat,
            "benchmarks": {
                "refcoco_500": os_cell(mkey, "refcoco", subset_200=False),
                "refcoco_200": os_cell(mkey, "refcoco", subset_200=True),
                "refcocoplus_500": os_cell(mkey, "refcocoplus"),
                "refcocog_500": os_cell(mkey, "refcocog"),
                "flickr30k_500": os_cell(mkey, "flickr30k"),
                "lasot_100": os_cell(mkey, "lasot_100"),
                "got10k_180": os_cell(mkey, "got10k_180"),
            },
        })

    # --- Family 3: Finetuned BF16 VLMs (1-tile) ---
    rows.extend([
        {
            "id": "sft_tb256_legacy",
            "family": "3_finetuned_vlm_bf16",
            "name": "tb256 SFT (600 SOT, Legacy, 1-tile)",
            "params_m": 2348.35,
            "hardware": "A100-40GB (BF16)",
            "input_resolution": "448x448 (1 tile)",
            "benchmarks": {
                "refcoco_500": s1_cell("refcoco", "tb256_1tile_legacy"),
                "refcoco_200": s2_bf_cell("tb256_1tile_legacy"),
                "refcocoplus_500": s1_cell("refcocoplus", "tb256_1tile_legacy"),
                "refcocog_500": s1_cell("refcocog", "tb256_1tile_legacy"),
                "flickr30k_500": s1_cell("flickr30k", "tb256_1tile_legacy"),
                "lasot_100": bf16_100_cell("legacy"),
                "got10k_180": load_got10k_frame0_cell("results/v2_tests/got10k_val_init_only/bf16_frame0_init.json", got_gt_map),
            },
        },
        {
            "id": "sft_tb256_compact_0shot",
            "family": "3_finetuned_vlm_bf16",
            "name": "tb256 SFT (600 SOT, Compact 0-shot, 1-tile)",
            "params_m": 2348.35,
            "hardware": "A100-40GB (BF16)",
            "input_resolution": "448x448 (1 tile)",
            "benchmarks": {
                "refcoco_500": s1_cell("refcoco", "tb256_1tile_compact_0shot"),
                "refcoco_200": s2_bf_cell("tb256_1tile_compact_0shot"),
                "refcocoplus_500": None,
                "refcocog_500": None,
                "flickr30k_500": None,
                "lasot_100": bf16_100_cell("compact"),
                "got10k_180": None,
            },
        },
        {
            "id": "sft_v3_legacy",
            "family": "3_finetuned_vlm_bf16",
            "name": "v3-mlp1 SFT (10k Dual-Format, Legacy, 1-tile)",
            "params_m": 2348.35,
            "hardware": "A100-40GB (BF16)",
            "input_resolution": "448x448 (1 tile)",
            "benchmarks": {
                "refcoco_500": s1_cell("refcoco", "v3_1tile_legacy"),
                "refcoco_200": s2_bf_cell("v3_1tile_legacy"),
                "refcocoplus_500": s1_cell("refcocoplus", "v3_1tile_legacy"),
                "refcocog_500": s1_cell("refcocog", "v3_1tile_legacy"),
                "flickr30k_500": s1_cell("flickr30k", "v3_1tile_legacy"),
                "lasot_100": pack_cell(v3_bf16_lasot["legacy"]["acc_at_0_5"], v3_bf16_lasot["legacy"]["sr75"], v3_bf16_lasot["legacy"]["mean_iou"], n=100),
                "got10k_180": load_got10k_frame0_cell("results/v3_opt/opt2_sft/v3_bf16_got10k_frame0_legacy.json", got_gt_map),
            },
        },
        {
            "id": "sft_v3_compact",
            "family": "3_finetuned_vlm_bf16",
            "name": "v3-mlp1 SFT (10k Dual-Format, Compact, 1-tile)",
            "params_m": 2348.35,
            "hardware": "A100-40GB (BF16)",
            "input_resolution": "448x448 (1 tile)",
            "benchmarks": {
                "refcoco_500": s1_cell("refcoco", "v3_1tile_compact"),
                "refcoco_200": s2_bf_cell("v3_1tile_compact"),
                "refcocoplus_500": s1_cell("refcocoplus", "v3_1tile_compact"),
                "refcocog_500": s1_cell("refcocog", "v3_1tile_compact"),
                "flickr30k_500": s1_cell("flickr30k", "v3_1tile_compact"),
                "lasot_100": pack_cell(v3_bf16_lasot["compact"]["acc_at_0_5"], v3_bf16_lasot["compact"]["sr75"], v3_bf16_lasot["compact"]["mean_iou"], n=100),
                "got10k_180": load_got10k_frame0_cell("results/v3_opt/opt2_sft/v3_bf16_got10k_frame0_compact.json", got_gt_map),
            },
        },
    ])

    # --- Family 4: All 5 Deployed SM8850 Edge NPU Versions (9 configs) ---
    sm_specs = [
        ("sm8850_v1_plkv_legacy", "v1 plkv (W8 raw, no BOS, Legacy)", "results/v2_tests/sm8850_e2e_100_plkv_legacy.json", None),
        ("sm8850_v2_lpbq_bos_legacy", "v2 lpbq_bos (W4-LPBQ+BOS, q8+q4, Legacy)", "results/v2_tests/sm8850_e2e_100_lpbq_bos_legacy.json", "results/v2_tests/got10k_val_init_only/sm8850_lpbq_bos_frame0_init.json"),
        ("sm8850_v2_lpbq_bos_compact", "v2 lpbq_bos (Compact 0-shot)", "results/v2_tests/sm8850_e2e_100_lpbq_bos_compact.json", None),
        ("sm8850_opt1_tb256_qkeq_fp16q8_legacy", "v2 + Opt#1 tb256_qkeq (RoPE Q/K-Eq, fp16+q8, Legacy)", "results/v3_opt/opt1_tb256_qkeq/lasot100_tb256_qkeq_fp16emb_q8lm.json", None),
        ("sm8850_opt1_tb256_qkeq_q8q4_legacy", "v2 + Opt#1 tb256_qkeq (RoPE Q/K-Eq, q8+q4, Legacy)", "results/v3_opt/opt1_tb256_qkeq/lasot100_tb256_qkeq_q8emb_q4lm.json", None),
        ("sm8850_v3_q8_legacy", "v3 (10k SFT + mlp1 + Q/K-Eq, fp16+q8, Legacy)", "results/v3_opt/v3_sm8850/sm8850_v3_lasot_100_legacy.json", "results/v3_opt/v3_sm8850/sm8850_v3_got10k_frame0_legacy.json"),
        ("sm8850_v3_q8_compact", "v3 (10k SFT + mlp1 + Q/K-Eq, fp16+q8, Compact)", "results/v3_opt/v3_sm8850/sm8850_v3_lasot_100_compact.json", "results/v3_opt/v3_sm8850/sm8850_v3_got10k_frame0_compact.json"),
        ("sm8850_v3_opt3_sub_compact", "v3 + Opt#3 (16-row FP32 sub_compact, Compact)", "results/v3_opt/opt3_sub_lm_head/sm8850_v3_lasot_100_compact_sub_head.json", "results/v3_opt/opt3_sub_lm_head/sm8850_v3_got10k_frame0_compact_sub_head.json"),
        ("sm8850_v3_opt3_sub_compact_fsm", "v3 + Opt#3 (sub_compact + --coord-fsm, Compact)", "results/v3_opt/opt3_sub_lm_head/sm8850_v3_lasot_100_compact_sub_head_fsm.json", None),
    ]
    for sm_key, sm_name, lasot_rel, got_rel in sm_specs:
        ref_cell = s2_sm_cell(sm_key)
        rows.append({
            "id": sm_key,
            "family": "4_sm8850_edge_npu",
            "name": sm_name,
            "params_m": 2348.35,
            "hardware": "SM8850 Hexagon HTP NPU (W4A16/W8A16 QNN)",
            "input_resolution": "448x448 (1 tile)",
            "refcoco_200_e2e_ms": ref_cell["avg_e2e_ms"],
            "refcoco_200_decode_tps": ref_cell["avg_decode_tps"],
            "refcoco_200_lm_head_ms": ref_cell["avg_lm_head_ms"],
            "refcoco_200_peak_rss_mb": ref_cell["peak_rss_mb"],
            "benchmarks": {
                "refcoco_500": None,
                "refcoco_200": ref_cell,
                "refcocoplus_500": None,
                "refcocog_500": None,
                "flickr30k_500": None,
                "lasot_100": load_lasot_sm8850_cell(lasot_rel) if lasot_rel else None,
                "got10k_180": load_got10k_frame0_cell(got_rel, got_gt_map) if got_rel else None,
            },
        })

    # Compact AP/mAP summary table for all 4 open-source detectors across all 6 benchmarks
    ap_table: Dict[str, Any] = {}
    for mkey in ("sam3", "gdino_base", "mm_gdino_large", "llmdet_large"):
        om = os_models[mkey]
        ap_table[mkey] = {
            "model_name": om["model_name"],
            "params_m": om["total_params_m"],
            "input_resolution": om["input_resolution"],
            "datasets": {},
        }
        for ds in ("refcoco", "refcocoplus", "refcocog", "flickr30k", "lasot_100", "got10k_180"):
            r = om["results"][ds]
            entry = {
                "acc_at_0_5": r["acc_at_0_5"],
                "sr75": r["sr75"],
                "mean_iou": r["mean_iou"],
                "ap50_top1": r["coco_ap_top1_ranked"]["ap50"],
                "ap75_top1": r["coco_ap_top1_ranked"]["ap75"],
                "map_50_95_top1": r["coco_ap_top1_ranked"]["map_50_95"],
                "ap50_nms07": r["coco_ap_multibox_nms07"]["ap50"],
                "ap75_nms07": r["coco_ap_multibox_nms07"]["ap75"],
                "map_50_95_nms07": r["coco_ap_multibox_nms07"]["map_50_95"],
                "ap50_nms05": r["coco_ap_multibox_nms05"]["ap50"],
                "map_50_95_nms05": r["coco_ap_multibox_nms05"]["map_50_95"],
                "thr_0p25_det_rate": r["default_thresholds"]["thr_0.25"]["det_rate"],
                "thr_0p25_acc50": r["default_thresholds"]["thr_0.25"]["acc_at_0_5"],
                "thr_0p30_det_rate": r["default_thresholds"]["thr_0.30"]["det_rate"],
                "thr_0p30_acc50": r["default_thresholds"]["thr_0.30"]["acc_at_0_5"],
                "latency_mean_ms": r["latency_ms"]["mean_ms"],
            }
            if "mask_tight_box_metrics" in r:
                entry["mask_tight_box_acc50"] = r["mask_tight_box_metrics"]["acc_at_0_5"]
                entry["mask_tight_box_miou"] = r["mask_tight_box_metrics"]["mean_iou"]
            if "hf_max_tok_metrics" in r:
                entry["hf_max_tok_acc50"] = r["hf_max_tok_metrics"]["acc_at_0_5"]
                entry["hf_max_tok_miou"] = r["hf_max_tok_metrics"]["mean_iou"]
            ap_table[mkey]["datasets"][ds] = entry

    master = {
        "title": "Unified Apples-to-Apples Benchmark: Base VLM vs Open-Source Baselines (SAM3, GroundingDINO-Base, MM-GroundingDINO-Large, LLMDet-Large) vs Finetuned BF16 VLMs vs SM8850 Edge NPU Versions",
        "metric_conventions": {
            "official_rec_primary_metric": "Acc@0.5 (equivalently Prec@0.5 / Top-1 Accuracy @ IoU >= 0.5): standard across RefCOCO, RefCOCO+, RefCOCOg, and Flickr30k Entities papers because each referring query specifies exactly 1 target GT box and models emit 1 predicted box.",
            "supplementary_rec_metrics": "SR@0.75 (strict box tightness @ IoU >= 0.75) and Mean IoU (average overlap across all samples).",
            "why_not_map_for_vlm": "Standard COCO mAP@[0.5:0.95] / AP@0.5 integrates the Precision-Recall curve by sorting multi-box predictions across images by a calibrated confidence score. Autoregressive generative VLMs emit a single deterministic coordinate string without a detection confidence score.",
            "mathematical_link_top1_ap_vs_acc50": "For any single-GT-per-image Top-1 predictor with Acc@0.5 = p: maximum recall = p, and AP@0.5_top1 <= p with equality if and only if confidence scores perfectly rank every TP above every FP. If scores are uncalibrated/constant (as in a generative VLM), AP@0.5 collapses to p^2.",
            "multibox_nms_ap_note": "For open-source detectors (SAM3, GroundingDINO, MM-GroundingDINO, LLMDet), we also compute standard COCO 101-point single-class AP@0.5, AP@0.75, and mAP@[0.5:0.95] using both Top-1 ranked outputs and Multi-Box Top-20 post-NMS (IoU=0.7 and IoU=0.5) outputs.",
        },
        "total_new_opensource_inferences": sum(
            sum(os_models[k]["results"][d]["num_samples"] for d in os_models[k]["results"])
            for k in os_models
        ),
        "unified_matrix": rows,
        "opensource_detection_ap_table": ap_table,
    }

    out_path = OUT_DIR / "opensource_vs_vlm_comparison.json"
    with open(out_path, "w") as f:
        json.dump(master, f, indent=2)
    print(f"WROTE {out_path} ({len(rows)} model rows, {master['total_new_opensource_inferences']} new open-source inferences)")

    # Print clean summary table to stdout
    print("\n=== UNIFIED 6-BENCHMARK COMPARISON (Acc@0.5 % / mIoU) ===")
    hdr = f"{'Model':46s} | {'Params':7s} | {'RefC500':11s} | {'RefC200':11s} | {'RefC+':11s} | {'RefCg':11s} | {'Flk30k':11s} | {'LaSOT':11s} | {'GOT10k':11s}"
    print(hdr)
    print("-" * len(hdr))
    def fmt(c):
        if not c or c.get("acc_at_0_5") is None:
            return "    --     "
        return f"{c['acc_at_0_5']*100:5.1f}/{c['mean_iou']:.3f}" if c.get("mean_iou") is not None else f"{c['acc_at_0_5']*100:5.1f}/  -- "
    for r in rows:
        b = r["benchmarks"]
        print(
            f"{r['name'][:46]:46s} | {r['params_m']:6.1f}M | "
            f"{fmt(b['refcoco_500'])} | {fmt(b['refcoco_200'])} | "
            f"{fmt(b['refcocoplus_500'])} | {fmt(b['refcocog_500'])} | "
            f"{fmt(b['flickr30k_500'])} | {fmt(b['lasot_100'])} | {fmt(b['got10k_180'])}"
        )

    print("\n=== OPEN-SOURCE REC Acc@0.5 vs COCO AP@0.5 & mAP@[0.5:0.95] ===")
    for mkey, info in ap_table.items():
        print(f"\n[{info['model_name']} | {info['params_m']}M | {info['input_resolution']}]")
        for ds, d in info["datasets"].items():
            extra = ""
            if "mask_tight_box_acc50" in d:
                extra = f" maskAcc={d['mask_tight_box_acc50']*100:.1f}%"
            elif "hf_max_tok_acc50" in d:
                extra = f" maxTok={d['hf_max_tok_acc50']*100:.1f}%"
            print(
                f"  {ds:11s}: Acc@0.5={d['acc_at_0_5']*100:5.2f}% SR75={d['sr75']*100:5.2f}% mIoU={d['mean_iou']:.4f} | "
                f"AP50(top1)={d['ap50_top1']*100:5.2f}% mAP(top1)={d['map_50_95_top1']*100:5.2f}% | "
                f"AP50(nms07)={d['ap50_nms07']*100:5.2f}% mAP(nms07)={d['map_50_95_nms07']*100:5.2f}% | "
                f"thr0.25={d['thr_0p25_det_rate']*100:5.1f}%det/{d['thr_0p25_acc50']*100:5.1f}%acc | "
                f"{d['latency_mean_ms']:5.1f}ms{extra}"
            )


if __name__ == "__main__":
    main()
