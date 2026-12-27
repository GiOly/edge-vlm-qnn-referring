#!/usr/bin/env python3
"""Track A Aggregator & Experiment 4 Error-Taxonomy / Coordinate-Bias Analyzer.

Reads:
  - results/v2_tests/bottleneck_analysis/track_a_base_runs.json
  - results/v2_tests/bottleneck_analysis/track_a_tb256_runs.json
  - results/v2_tests/bf16_100_ref.json
  - results/v2_tests/sm8850_e2e_100_lpbq_bos_legacy.json
  - results/v2_tests/got10k_val_init_only/got10k_bf16_init_only_report.json
  - results/v2_tests/got10k_val_init_only/bf16_frame0_init.json
  - results/v2_tests/got10k_val_init_only/got10k_sm8850_lpbq_bos_init_only_report.json
  - results/referring_finetune/eval_report_tb256.json
  - artifacts/e2e_vlm_sm8850_v2/test_cases_100_legacy/manifest.json
  - GOT-10k val meta_info.ini

Writes:
  - results/v2_tests/bottleneck_analysis/track_a_base_vlm_report.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.evaluation import GOT10K_VAL_ROOT, WORKSPACE_ROOT

PARENT = WORKSPACE_ROOT

from src.qnn_deploy.run_sm8850_e2e_benchmark import (
    bootstrap_mean_ci,
    wilson_score_interval,
)
from src.referring_sot.vlm_sot_pipeline import (
    _GOT10K_INVALID_TOKENS,
    load_got10k_val_sequences,
)

OUT_DIR = PARENT / "results" / "v2_tests" / "bottleneck_analysis"
LASOT_MANIFEST = PARENT / "artifacts" / "e2e_vlm_sm8850_v2" / "test_cases_100_legacy" / "manifest.json"
GOT10K_VAL_DIR = GOT10K_VAL_ROOT

BF16_100_REF = PARENT / "results" / "v2_tests" / "bf16_100_ref.json"
SM8850_100_REF = PARENT / "results" / "v2_tests" / "sm8850_e2e_100_lpbq_bos_legacy.json"
GOT_BF16_REPORT = PARENT / "results" / "v2_tests" / "got10k_val_init_only" / "got10k_bf16_init_only_report.json"
GOT_BF16_F0 = PARENT / "results" / "v2_tests" / "got10k_val_init_only" / "bf16_frame0_init.json"
GOT_SM8850_REPORT = PARENT / "results" / "v2_tests" / "got10k_val_init_only" / "got10k_sm8850_lpbq_bos_init_only_report.json"
HIST_EVAL_TB256 = PARENT / "results" / "referring_finetune" / "eval_report_tb256.json"


def summarize_vec(vals: list[float], ndigits: int = 2) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": None, "median": None, "std": None, "p10": None, "p90": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), ndigits),
        "median": round(float(np.median(arr)), ndigits),
        "std": round(float(np.std(arr)), ndigits),
        "p10": round(float(np.percentile(arr, 10)), ndigits),
        "p90": round(float(np.percentile(arr, 90)), ndigits),
    }


def area_bucket(rel_area: float) -> str:
    if rel_area < 0.01:
        return "<1%"
    if rel_area < 0.03:
        return "1-3%"
    if rel_area < 0.10:
        return "3-10%"
    return ">10%"


AREA_BUCKETS = ["<1%", "1-3%", "3-10%", ">10%"]


def ar_bucket(ar: float) -> str:
    if ar < 1.0:
        return "<1.0 (portrait)"
    if ar < 1.45:
        return "1.0-1.45 (square/4:3)"
    if ar < 1.85:
        return "1.45-1.85 (16:9)"
    return ">1.85 (ultrawide)"


AR_BUCKETS = ["<1.0 (portrait)", "1.0-1.45 (square/4:3)", "1.45-1.85 (16:9)", ">1.85 (ultrawide)"]


def load_lasot_meta() -> list[dict[str, Any]]:
    manifest = json.loads(LASOT_MANIFEST.read_text(encoding="utf-8"))
    out = []
    for m in manifest:
        with Image.open(m["image_path"]) as im:
            w, h = im.size
        gx1, gy1, gx2, gy2 = [float(v) for v in m["gt_box"]]
        rel_area = max(0.0, (gx2 - gx1) / 1000.0) * max(0.0, (gy2 - gy1) / 1000.0)
        out.append({
            "id": int(m["case_id"]),
            "sequence": m["sequence"],
            "query": m["query"],
            "image_path": m["image_path"],
            "img_w": int(w),
            "img_h": int(h),
            "aspect_ratio": round(w / h, 4),
            "gt_box_norm1000": [gx1, gy1, gx2, gy2],
            "gt_rel_area": rel_area,
            "area_bucket": area_bucket(rel_area),
            "ar_bucket": ar_bucket(w / h),
        })
    return out


def load_got10k_meta() -> list[dict[str, Any]]:
    seqs = load_got10k_val_sequences(GOT10K_VAL_DIR, query_style="object_motion")
    out = []
    for idx, s in enumerate(seqs):
        f0 = s["frames"][0]
        res = s["resolution"]
        if res is None:
            with Image.open(f0["image_path"]) as im:
                w, h = im.size
        else:
            w, h = int(res[0]), int(res[1])
        gx, gy, gw, gh = f0["gt_xywh"]
        gt_norm = [
            round(max(0.0, min(1000.0, gx / w * 1000.0)), 2),
            round(max(0.0, min(1000.0, gy / h * 1000.0)), 2),
            round(max(0.0, min(1000.0, (gx + gw) / w * 1000.0)), 2),
            round(max(0.0, min(1000.0, (gy + gh) / h * 1000.0)), 2),
        ]
        rel_area = max(0.0, gw / w) * max(0.0, gh / h)
        mi = s["meta_info"]
        obj = str(mi.get("object_class", "")).strip()
        maj = str(mi.get("major_class", "")).strip()
        mot = str(mi.get("motion_class", "")).strip()
        root = str(mi.get("root_class", "")).strip()
        obj_valid = obj if obj.lower() not in _GOT10K_INVALID_TOKENS else maj
        maj_valid = maj if maj.lower() not in _GOT10K_INVALID_TOKENS else obj_valid
        is_fine_species = obj_valid.lower() != maj_valid.lower()
        out.append({
            "id": idx,
            "sequence": s["sequence"],
            "query": s["query"],
            "image_path": f0["image_path"],
            "img_w": w,
            "img_h": h,
            "aspect_ratio": round(w / h, 4),
            "gt_xywh": f0["gt_xywh"],
            "gt_box_norm1000": gt_norm,
            "gt_rel_area": rel_area,
            "area_bucket": area_bucket(rel_area),
            "ar_bucket": ar_bucket(w / h),
            "object_class": obj,
            "major_class": maj,
            "motion_class": mot,
            "root_class": root,
            "is_fine_species": is_fine_species,
        })
    return out


def normalize_existing_bf16_lasot(bf16_ref: dict[str, Any], meta: list[dict[str, Any]]) -> dict[str, Any]:
    leg = bf16_ref["legacy"]
    rows = []
    for c, m in zip(leg["cases"], meta):
        assert int(c["case_id"]) == m["id"] and c["sequence"] == m["sequence"]
        pred = [float(v) for v in c["bf16_ref_box"]] if c["bf16_ref_box"] is not None else None
        rows.append({
            "id": m["id"],
            "sequence": m["sequence"],
            "query": m["query"],
            "img_w": m["img_w"],
            "img_h": m["img_h"],
            "num_tiles": 1,
            "visual_tokens": 256,
            "gt_box_norm1000": m["gt_box_norm1000"],
            "pred_box_norm1000": pred,
            "iou": float(c["bf16_ref_iou"]),
            "parsed": pred is not None,
            "strict_valid": bool(c.get("parse_strict_valid", pred is not None)),
            "clamped": bool(c.get("parse_clamped", False)),
            "has_think": "<think>" in str(c.get("bf16_ref_text", "")),
            "raw_text": str(c.get("bf16_ref_text", "")),
            "latency_ms": float(c.get("latency_ms", 0.0)),
        })
    ious = [r["iou"] for r in rows]
    sr75 = sum(1 for x in ious if x > 0.75)
    return {
        "tag": "tb256_lasot_our_1tile_ref_mnt36",
        "source": str(BF16_100_REF),
        "dataset": "lasot",
        "prompt_style": "our_legacy",
        "max_num": 1,
        "use_model_chat": False,
        "max_new_tokens": int(leg["max_new_tokens"]),
        "stop_string": str(leg["stop_string"]),
        "num_samples": len(rows),
        "acc_at_0_5": float(leg["acc_at_0_5"]),
        "acc_at_0_5_ci": leg["acc_at_0_5_ci"],
        "sr75": round(sr75 / len(rows), 4),
        "mean_iou": float(leg["mean_iou"]),
        "mean_iou_ci": leg["mean_iou_ci"],
        "parse_rate": float(leg["parse_rate"]),
        "parse_rate_ci": leg["parse_rate_ci"],
        "strict_parse_rate": float(leg["strict_parse_rate"]),
        "think_mode_rate": round(sum(1 for r in rows if r["has_think"]) / len(rows), 4),
        "avg_tiles": 1.0,
        "avg_visual_tokens": 256.0,
        "cases": rows,
    }


def normalize_existing_bf16_got10k(got_f0: dict[str, Any], got_rep: dict[str, Any], meta: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for r, m in zip(got_f0["results"], meta):
        assert r["sequence"] == m["sequence"]
        pred = [float(v) for v in r["bbox_norm1000"]] if r.get("bbox_norm1000") is not None else None
        rows.append({
            "id": m["id"],
            "sequence": m["sequence"],
            "query": r["query"],
            "img_w": m["img_w"],
            "img_h": m["img_h"],
            "num_tiles": 1,
            "visual_tokens": 256,
            "gt_box_norm1000": m["gt_box_norm1000"],
            "pred_box_norm1000": pred,
            "iou": float(r["frame0_iou"]),
            "parsed": bool(r["parsed"]),
            "strict_valid": bool(r.get("strict_valid", r["parsed"])),
            "clamped": False,
            "has_think": "<think>" in str(r.get("raw_text", "")),
            "raw_text": str(r.get("raw_text", "")),
            "latency_ms": float(r.get("latency_ms", 0.0)),
        })
    f0m = got_rep["got10k_metrics"]["frame0_vlm_grounding"]
    return {
        "tag": "tb256_got10k_qstyle_object_motion_1tile_ref",
        "source": str(GOT_BF16_F0),
        "dataset": "got10k",
        "prompt_style": "our_legacy",
        "max_num": 1,
        "use_model_chat": False,
        "max_new_tokens": 40,
        "stop_string": "</box>",
        "num_samples": len(rows),
        "acc_at_0_5": float(f0m["acc_at_0_5"]),
        "acc_at_0_5_ci": f0m["acc_at_0_5_ci"],
        "sr75": float(f0m["sr75"]),
        "mean_iou": float(f0m["mean_iou"]),
        "mean_iou_ci": f0m["mean_iou_ci"],
        "parse_rate": float(f0m["parse_rate"]),
        "parse_rate_ci": f0m["parse_rate_ci"],
        "strict_parse_rate": round(sum(1 for r in rows if r["strict_valid"]) / len(rows), 4),
        "think_mode_rate": round(sum(1 for r in rows if r["has_think"]) / len(rows), 4),
        "avg_tiles": 1.0,
        "avg_visual_tokens": 256.0,
        "cases": rows,
    }


def compact_run_summary(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "tag": run["tag"],
        "dataset": run["dataset"],
        "prompt_style": run["prompt_style"],
        "max_num": run["max_num"],
        "use_model_chat": run["use_model_chat"],
        "max_new_tokens": run["max_new_tokens"],
        "stop_string": run["stop_string"],
        "num_samples": run["num_samples"],
        "acc_at_0_5": run["acc_at_0_5"],
        "acc_at_0_5_ci": run["acc_at_0_5_ci"],
        "sr75": run["sr75"],
        "mean_iou": run["mean_iou"],
        "mean_iou_ci": run["mean_iou_ci"],
        "parse_rate": run["parse_rate"],
        "strict_parse_rate": run["strict_parse_rate"],
        "think_mode_rate": run["think_mode_rate"],
        "avg_tiles": run["avg_tiles"],
        "avg_visual_tokens": run["avg_visual_tokens"],
    }


def paired_comparison(run_a: dict[str, Any], run_b: dict[str, Any]) -> dict[str, Any]:
    """Compare B vs A on paired samples (same sequence order)."""
    ca = run_a["cases"]
    cb = run_b["cases"]
    assert len(ca) == len(cb)
    both_pass = b_only = a_only = both_fail = 0
    iou_diffs = []
    for ra, rb in zip(ca, cb):
        assert ra["sequence"] == rb["sequence"]
        pa = ra["iou"] >= 0.5
        pb = rb["iou"] >= 0.5
        if pa and pb:
            both_pass += 1
        elif pb and not pa:
            b_only += 1
        elif pa and not pb:
            a_only += 1
        else:
            both_fail += 1
        iou_diffs.append(rb["iou"] - ra["iou"])
    n = len(ca)
    return {
        "run_a": run_a["tag"],
        "run_b": run_b["tag"],
        "num_samples": n,
        "delta_acc_at_0_5": round(run_b["acc_at_0_5"] - run_a["acc_at_0_5"], 4),
        "delta_mean_iou": round(run_b["mean_iou"] - run_a["mean_iou"], 4),
        "both_pass": both_pass,
        "b_wins_a_fails": b_only,
        "a_wins_b_fails": a_only,
        "both_fail": both_fail,
        "mean_paired_iou_diff": round(float(np.mean(iou_diffs)), 4),
        "median_paired_iou_diff": round(float(np.median(iou_diffs)), 4),
    }


def analyze_error_taxonomy_and_bias(run: dict[str, Any], meta: list[dict[str, Any]]) -> dict[str, Any]:
    cases = run["cases"]
    assert len(cases) == len(meta)
    n = len(cases)

    # 1. Error taxonomy (5 mutually exclusive buckets)
    buckets = {
        "pass_iou_ge_0_5": [],
        "near_miss_0_3_to_0_5": [],
        "coarse_partial_0_1_to_0_3": [],
        "wrong_object_lt_0_1": [],
        "parse_truncation_fail": [],
    }
    for r, m in zip(cases, meta):
        assert r["sequence"] == m["sequence"]
        rec = {
            "id": m["id"],
            "sequence": m["sequence"],
            "query": r["query"],
            "iou": round(float(r["iou"]), 4),
            "gt_box": m["gt_box_norm1000"],
            "pred_box": r["pred_box_norm1000"],
            "gt_rel_area_pct": round(m["gt_rel_area"] * 100.0, 3),
            "img_wh": [m["img_w"], m["img_h"]],
            "aspect_ratio": m["aspect_ratio"],
            "raw_text": r["raw_text"],
        }
        if not r["parsed"] or r["pred_box_norm1000"] is None:
            buckets["parse_truncation_fail"].append(rec)
        elif r["iou"] >= 0.5:
            buckets["pass_iou_ge_0_5"].append(rec)
        elif r["iou"] >= 0.3:
            buckets["near_miss_0_3_to_0_5"].append(rec)
        elif r["iou"] >= 0.1:
            buckets["coarse_partial_0_1_to_0_3"].append(rec)
        else:
            buckets["wrong_object_lt_0_1"].append(rec)

    assert sum(len(v) for v in buckets.values()) == n
    taxonomy_counts = {
        k: {"count": len(v), "pct": round(len(v) / n * 100.0, 2)}
        for k, v in buckets.items()
    }
    n_fails = n - len(buckets["pass_iou_ge_0_5"])
    failure_share = {
        k: {
            "count": len(buckets[k]),
            "pct_of_all": round(len(buckets[k]) / n * 100.0, 2),
            "pct_of_failures": round(len(buckets[k]) / n_fails * 100.0, 2) if n_fails > 0 else 0.0,
        }
        for k in ("parse_truncation_fail", "wrong_object_lt_0_1", "coarse_partial_0_1_to_0_3", "near_miss_0_3_to_0_5")
    }

    # 2. Stratified by GT relative area & image aspect ratio
    def stratify(key_name: str, order: list[str]) -> dict[str, Any]:
        out = {}
        total_chk = 0
        for bname in order:
            sub = [(r, m) for r, m in zip(cases, meta) if m[key_name] == bname]
            cnt = len(sub)
            total_chk += cnt
            if cnt == 0:
                out[bname] = {"count": 0, "pct_of_dataset": 0.0, "acc_at_0_5": None, "mean_iou": None, "parse_rate": None}
                continue
            ious = [float(r["iou"]) for r, _ in sub]
            acc = sum(1 for x in ious if x >= 0.5) / cnt
            pr = sum(1 for r, _ in sub if r["parsed"]) / cnt
            out[bname] = {
                "count": cnt,
                "pct_of_dataset": round(cnt / n * 100.0, 2),
                "acc_at_0_5": round(acc, 4),
                "mean_iou": round(float(np.mean(ious)), 4),
                "parse_rate": round(pr, 4),
            }
        assert total_chk == n
        return out

    by_gt_area = stratify("area_bucket", AREA_BUCKETS)
    by_aspect_ratio = stratify("ar_bucket", AR_BUCKETS)

    # 3. Coordinate bias stats (norm1000) across subsets
    def coord_stats(subset_pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        dx_c, dy_c, adx_c, ady_c = [], [], [], []
        dw_rel, dh_rel, area_rat = [], [], []
        dx1_l, dy1_l, dx2_l, dy2_l = [], [], [], []
        for r, m in subset_pairs:
            pb = r["pred_box_norm1000"]
            if not r["parsed"] or pb is None:
                continue
            px1, py1, px2, py2 = [float(v) for v in pb]
            gx1, gy1, gx2, gy2 = [float(v) for v in m["gt_box_norm1000"]]
            pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
            gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
            pw, ph = max(0.0, px2 - px1), max(0.0, py2 - py1)
            gw, gh = max(1e-6, gx2 - gx1), max(1e-6, gy2 - gy1)
            dx = pcx - gcx
            dy = pcy - gcy
            dx_c.append(dx)
            dy_c.append(dy)
            adx_c.append(abs(dx))
            ady_c.append(abs(dy))
            dw_rel.append((pw - gw) / gw)
            dh_rel.append((ph - gh) / gh)
            area_rat.append((pw * ph) / max(1e-6, gw * gh))
            dx1_l.append(px1 - gx1)
            dy1_l.append(py1 - gy1)
            dx2_l.append(px2 - gx2)
            dy2_l.append(py2 - gy2)
        return {
            "count": len(dx_c),
            "dx_center_norm1000": summarize_vec(dx_c, 2),
            "dy_center_norm1000": summarize_vec(dy_c, 2),
            "abs_dx_center_norm1000": summarize_vec(adx_c, 2),
            "abs_dy_center_norm1000": summarize_vec(ady_c, 2),
            "dw_over_w": summarize_vec(dw_rel, 3),
            "dh_over_h": summarize_vec(dh_rel, 3),
            "area_ratio_pred_over_gt": summarize_vec(area_rat, 3),
            "dx1_norm1000": summarize_vec(dx1_l, 2),
            "dy1_norm1000": summarize_vec(dy1_l, 2),
            "dx2_norm1000": summarize_vec(dx2_l, 2),
            "dy2_norm1000": summarize_vec(dy2_l, 2),
        }

    pairs = list(zip(cases, meta))
    coord_bias = {
        "all_parsed": coord_stats([(r, m) for r, m in pairs if r["parsed"]]),
        "matched_iou_ge_0_3": coord_stats([(r, m) for r, m in pairs if r["parsed"] and r["iou"] >= 0.3]),
        "pass_iou_ge_0_5": coord_stats([(r, m) for r, m in pairs if r["parsed"] and r["iou"] >= 0.5]),
        "near_miss_0_3_to_0_5": coord_stats([(r, m) for r, m in pairs if r["parsed"] and 0.3 <= r["iou"] < 0.5]),
        "wrong_or_coarse_lt_0_3": coord_stats([(r, m) for r, m in pairs if r["parsed"] and r["iou"] < 0.3]),
    }

    return {
        "tag": run["tag"],
        "num_samples": n,
        "acc_at_0_5": run["acc_at_0_5"],
        "mean_iou": run["mean_iou"],
        "parse_rate": run["parse_rate"],
        "error_taxonomy_counts": taxonomy_counts,
        "failure_breakdown": failure_share,
        "by_gt_rel_area": by_gt_area,
        "by_image_aspect_ratio": by_aspect_ratio,
        "coordinate_bias": coord_bias,
        "examples": {
            "parse_truncation_fail": buckets["parse_truncation_fail"][:10],
            "wrong_object_sample": sorted(buckets["wrong_object_lt_0_1"], key=lambda x: x["iou"])[:8],
            "near_miss_sample": sorted(buckets["near_miss_0_3_to_0_5"], key=lambda x: -x["iou"])[:8],
        },
    }


def analyze_resolution_by_bucket(
    run_1tile: dict[str, Any],
    run_tile6: dict[str, Any],
    run_tile12: dict[str, Any],
    meta: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare 1-tile vs tile6 vs tile12 stratified by GT relative area and image aspect ratio."""
    t1 = analyze_error_taxonomy_and_bias(run_1tile, meta)
    t6 = analyze_error_taxonomy_and_bias(run_tile6, meta)
    t12 = analyze_error_taxonomy_and_bias(run_tile12, meta)

    by_area = {}
    for b in AREA_BUCKETS:
        a1 = t1["by_gt_rel_area"][b]
        a6 = t6["by_gt_rel_area"][b]
        a12 = t12["by_gt_rel_area"][b]
        by_area[b] = {
            "count": a1["count"],
            "tile1_acc": a1["acc_at_0_5"],
            "tile6_acc": a6["acc_at_0_5"],
            "tile12_acc": a12["acc_at_0_5"],
            "delta_tile12_vs_tile1_acc": round(a12["acc_at_0_5"] - a1["acc_at_0_5"], 4) if a1["count"] > 0 else None,
            "tile1_miou": a1["mean_iou"],
            "tile6_miou": a6["mean_iou"],
            "tile12_miou": a12["mean_iou"],
            "delta_tile12_vs_tile1_miou": round(a12["mean_iou"] - a1["mean_iou"], 4) if a1["count"] > 0 else None,
        }

    by_ar = {}
    for b in AR_BUCKETS:
        a1 = t1["by_image_aspect_ratio"][b]
        a6 = t6["by_image_aspect_ratio"][b]
        a12 = t12["by_image_aspect_ratio"][b]
        by_ar[b] = {
            "count": a1["count"],
            "tile1_acc": a1["acc_at_0_5"],
            "tile6_acc": a6["acc_at_0_5"],
            "tile12_acc": a12["acc_at_0_5"],
            "delta_tile12_vs_tile1_acc": round(a12["acc_at_0_5"] - a1["acc_at_0_5"], 4) if a1["count"] > 0 else None,
            "tile1_miou": a1["mean_iou"],
            "tile6_miou": a6["mean_iou"],
            "tile12_miou": a12["mean_iou"],
            "delta_tile12_vs_tile1_miou": round(a12["mean_iou"] - a1["mean_iou"], 4) if a1["count"] > 0 else None,
        }

    return {
        "overall_1tile": compact_run_summary(run_1tile),
        "overall_tile6": compact_run_summary(run_tile6),
        "overall_tile12": compact_run_summary(run_tile12),
        "paired_tile12_vs_1tile": paired_comparison(run_1tile, run_tile12),
        "paired_tile6_vs_1tile": paired_comparison(run_1tile, run_tile6),
        "by_gt_rel_area": by_area,
        "by_image_aspect_ratio": by_ar,
    }


def analyze_got10k_query_styles(
    qstyle_runs: dict[str, dict[str, Any]],
    got_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    summary_table = {}
    subgroup_rare_vs_common = {}
    for style, run in qstyle_runs.items():
        summary_table[style] = compact_run_summary(run)
        rare = [(r, m) for r, m in zip(run["cases"], got_meta) if m["is_fine_species"]]
        common = [(r, m) for r, m in zip(run["cases"], got_meta) if not m["is_fine_species"]]
        def sub_metrics(pairs):
            ious = [float(r["iou"]) for r, _ in pairs]
            acc = sum(1 for x in ious if x >= 0.5) / len(pairs)
            return {
                "count": len(pairs),
                "acc_at_0_5": round(acc, 4),
                "mean_iou": round(float(np.mean(ious)), 4),
                "parse_rate": round(sum(1 for r, _ in pairs if r["parsed"]) / len(pairs), 4),
            }
        subgroup_rare_vs_common[style] = {
            "fine_grained_species_ne_major": sub_metrics(rare),
            "common_object_eq_major": sub_metrics(common),
        }

    # Concrete examples comparing object_motion vs major_class & major_motion
    om_cases = qstyle_runs["object_motion"]["cases"]
    mc_cases = qstyle_runs["major_class"]["cases"]
    mm_cases = qstyle_runs["major_motion"]["cases"]
    om_vs_mc_wins = []
    om_vs_mc_losses = []
    for r_om, r_mc, m in zip(om_cases, mc_cases, got_meta):
        diff = r_mc["iou"] - r_om["iou"]
        item = {
            "sequence": m["sequence"],
            "object_class": m["object_class"],
            "major_class": m["major_class"],
            "motion_class": m["motion_class"],
            "query_object_motion": r_om["query"],
            "query_major_class": r_mc["query"],
            "iou_object_motion": round(float(r_om["iou"]), 4),
            "iou_major_class": round(float(r_mc["iou"]), 4),
            "delta_iou": round(float(diff), 4),
        }
        if r_mc["iou"] >= 0.5 and r_om["iou"] < 0.5:
            om_vs_mc_wins.append(item)
        elif r_om["iou"] >= 0.5 and r_mc["iou"] < 0.5:
            om_vs_mc_losses.append(item)
    om_vs_mc_wins.sort(key=lambda x: -x["delta_iou"])
    om_vs_mc_losses.sort(key=lambda x: x["delta_iou"])

    return {
        "summary_by_style": summary_table,
        "subgroup_fine_vs_common": subgroup_rare_vs_common,
        "paired_vs_object_motion": {
            style: paired_comparison(qstyle_runs["object_motion"], run)
            for style, run in qstyle_runs.items()
            if style != "object_motion"
        },
        "major_class_fixes_over_object_motion": {
            "count": len(om_vs_mc_wins),
            "top_examples": om_vs_mc_wins[:12],
        },
        "major_class_regressions_vs_object_motion": {
            "count": len(om_vs_mc_losses),
            "top_examples": om_vs_mc_losses[:12],
        },
    }


def main():
    base_runs = json.loads((OUT_DIR / "track_a_base_runs.json").read_text(encoding="utf-8"))
    tb256_runs = json.loads((OUT_DIR / "track_a_tb256_runs.json").read_text(encoding="utf-8"))

    bf16_100 = json.loads(BF16_100_REF.read_text(encoding="utf-8"))
    sm8850_100 = json.loads(SM8850_100_REF.read_text(encoding="utf-8"))
    got_bf16_rep = json.loads(GOT_BF16_REPORT.read_text(encoding="utf-8"))
    got_bf16_f0 = json.loads(GOT_BF16_F0.read_text(encoding="utf-8"))
    got_sm8850_rep = json.loads(GOT_SM8850_REPORT.read_text(encoding="utf-8"))
    hist_tb256 = json.loads(HIST_EVAL_TB256.read_text(encoding="utf-8"))

    lasot_meta = load_lasot_meta()
    got_meta = load_got10k_meta()

    tb256_lasot_1tile_ref = normalize_existing_bf16_lasot(bf16_100, lasot_meta)
    tb256_got_om_1tile_ref = normalize_existing_bf16_got10k(got_bf16_f0, got_bf16_rep, got_meta)

    # Experiment 1: Base VLM vs Finetuned tb256 (fair prompts + <think> artifact diagnosis + SM8850 ref)
    exp1 = {
        "historical_baseline_think_bug_diagnosis": {
            "historical_eval_report_tb256": {
                "source": str(HIST_EVAL_TB256),
                "acc_at_0_5": hist_tb256["baseline_eval"]["acc_at_0_5"],
                "mean_iou": hist_tb256["baseline_eval"]["mean_iou"],
                "parse_rate": hist_tb256["baseline_eval"]["parse_rate"],
            },
            "reproduced_base_no_sys_prompt_lasot100": compact_run_summary(base_runs["base_lasot_no_sys_our_1tile"]),
            "explanation": (
                "Without InternVL3.5's internvl2_5 system_message (model.system_message), the Qwen3 backbone in "
                "InternVL3_5-2B defaults into <think>...</think> Chain-of-Thought mode and exhausts max_new_tokens "
                "before emitting any bounding box. Evaluating Base InternVL3_5-2B via official model.chat() "
                "(with internvl2_5 system prompt) disables <think> and reveals the true zero-shot grounding strength."
            ),
        },
        "lasot_100_comparison": {
            "base_no_sys_our_1tile": compact_run_summary(base_runs["base_lasot_no_sys_our_1tile"]),
            "base_chat_our_1tile": compact_run_summary(base_runs["base_lasot_chat_our_1tile"]),
            "base_chat_native_1tile": compact_run_summary(base_runs["base_lasot_chat_native_1tile"]),
            "base_chat_native_tile6": compact_run_summary(base_runs["base_lasot_chat_native_tile6"]),
            "base_chat_native_tile12": compact_run_summary(base_runs["base_lasot_chat_native_tile12"]),
            "tb256_our_1tile_ref_mnt36": compact_run_summary(tb256_lasot_1tile_ref),
            "tb256_our_1tile_mnt64": compact_run_summary(tb256_runs["tb256_lasot_our_1tile_mnt64"]),
            "tb256_our_tile6": compact_run_summary(tb256_runs["tb256_lasot_our_tile6"]),
            "tb256_our_tile12": compact_run_summary(tb256_runs["tb256_lasot_our_tile12"]),
            "sm8850_lpbq_bos_1tile_ref": {
                "source": str(SM8850_100_REF),
                "acc_at_0_5": sm8850_100["sm8850_device_acc_at_0_5"],
                "acc_at_0_5_ci": sm8850_100["sm8850_acc_at_0_5_ci"],
                "mean_iou": sm8850_100["sm8850_mean_iou_vs_gt"],
                "mean_iou_ci": sm8850_100["sm8850_mean_iou_vs_gt_ci"],
                "parse_rate": sm8850_100["sm8850_parse_rate"],
                "strict_parse_rate": sm8850_100["sm8850_strict_parse_rate"],
                "clamped_count": sm8850_100["sm8850_clamped_count"],
                "mean_iou_vs_bf16": sm8850_100["sm8850_mean_iou_vs_bf16"],
            },
            "paired_comparisons": {
                "tb256_1tile_mnt64_vs_base_native_1tile": paired_comparison(
                    base_runs["base_lasot_chat_native_1tile"], tb256_runs["tb256_lasot_our_1tile_mnt64"]
                ),
                "tb256_1tile_mnt64_vs_base_our_1tile": paired_comparison(
                    base_runs["base_lasot_chat_our_1tile"], tb256_runs["tb256_lasot_our_1tile_mnt64"]
                ),
                "tb256_1tile_mnt64_vs_base_native_tile12": paired_comparison(
                    base_runs["base_lasot_chat_native_tile12"], tb256_runs["tb256_lasot_our_1tile_mnt64"]
                ),
                "tb256_1tile_mnt64_vs_tb256_1tile_ref_mnt36": paired_comparison(
                    tb256_lasot_1tile_ref, tb256_runs["tb256_lasot_our_1tile_mnt64"]
                ),
            },
        },
        "got10k_180_comparison": {
            "base_chat_our_1tile": compact_run_summary(base_runs["base_got10k_chat_our_1tile"]),
            "base_chat_native_1tile": compact_run_summary(base_runs["base_got10k_chat_native_1tile"]),
            "base_chat_native_tile6": compact_run_summary(base_runs["base_got10k_chat_native_tile6"]),
            "base_chat_native_tile12": compact_run_summary(base_runs["base_got10k_chat_native_tile12"]),
            "tb256_our_1tile_ref": compact_run_summary(tb256_got_om_1tile_ref),
            "tb256_our_tile6": compact_run_summary(tb256_runs["tb256_got10k_our_tile6"]),
            "tb256_our_tile12": compact_run_summary(tb256_runs["tb256_got10k_our_tile12"]),
            "sm8850_lpbq_bos_1tile_ref": {
                "source": str(GOT_SM8850_REPORT),
                "acc_at_0_5": got_sm8850_rep["got10k_metrics"]["frame0_vlm_grounding"]["acc_at_0_5"],
                "acc_at_0_5_ci": got_sm8850_rep["got10k_metrics"]["frame0_vlm_grounding"]["acc_at_0_5_ci"],
                "sr75": got_sm8850_rep["got10k_metrics"]["frame0_vlm_grounding"]["sr75"],
                "mean_iou": got_sm8850_rep["got10k_metrics"]["frame0_vlm_grounding"]["mean_iou"],
                "mean_iou_ci": got_sm8850_rep["got10k_metrics"]["frame0_vlm_grounding"]["mean_iou_ci"],
                "parse_rate": got_sm8850_rep["got10k_metrics"]["frame0_vlm_grounding"]["parse_rate"],
            },
            "paired_comparisons": {
                "tb256_1tile_vs_base_native_1tile": paired_comparison(
                    base_runs["base_got10k_chat_native_1tile"], tb256_got_om_1tile_ref
                ),
                "tb256_1tile_vs_base_our_1tile": paired_comparison(
                    base_runs["base_got10k_chat_our_1tile"], tb256_got_om_1tile_ref
                ),
                "tb256_1tile_vs_base_native_tile12": paired_comparison(
                    base_runs["base_got10k_chat_native_tile12"], tb256_got_om_1tile_ref
                ),
            },
        },
    }

    # Experiment 2: Resolution & Aspect-Ratio Squashing Ablation (1-tile vs tile6 vs tile12)
    exp2 = {
        "base_lasot_100": analyze_resolution_by_bucket(
            base_runs["base_lasot_chat_native_1tile"],
            base_runs["base_lasot_chat_native_tile6"],
            base_runs["base_lasot_chat_native_tile12"],
            lasot_meta,
        ),
        "base_got10k_180": analyze_resolution_by_bucket(
            base_runs["base_got10k_chat_native_1tile"],
            base_runs["base_got10k_chat_native_tile6"],
            base_runs["base_got10k_chat_native_tile12"],
            got_meta,
        ),
        "tb256_lasot_100": analyze_resolution_by_bucket(
            tb256_runs["tb256_lasot_our_1tile_mnt64"],
            tb256_runs["tb256_lasot_our_tile6"],
            tb256_runs["tb256_lasot_our_tile12"],
            lasot_meta,
        ),
        "tb256_got10k_180": analyze_resolution_by_bucket(
            tb256_got_om_1tile_ref,
            tb256_runs["tb256_got10k_our_tile6"],
            tb256_runs["tb256_got10k_our_tile12"],
            got_meta,
        ),
    }

    # Experiment 3: GOT-10k Query Style Ablation (tb256 1-tile, 180 seqs)
    qstyle_runs = {
        "object_motion": tb256_got_om_1tile_ref,
        "object_only": tb256_runs["tb256_got10k_qstyle_object_only_1tile"],
        "major_class": tb256_runs["tb256_got10k_qstyle_major_class_1tile"],
        "major_motion": tb256_runs["tb256_got10k_qstyle_major_motion_1tile"],
        "object_major_motion": tb256_runs["tb256_got10k_qstyle_object_major_motion_1tile"],
    }
    exp3 = analyze_got10k_query_styles(qstyle_runs, got_meta)

    # Experiment 4: BF16 Error Taxonomy & Coordinate Bias Analysis
    exp4 = {
        "tb256_lasot_100_ref_mnt36": analyze_error_taxonomy_and_bias(tb256_lasot_1tile_ref, lasot_meta),
        "tb256_lasot_100_mnt64": analyze_error_taxonomy_and_bias(tb256_runs["tb256_lasot_our_1tile_mnt64"], lasot_meta),
        "base_lasot_100_native_1tile": analyze_error_taxonomy_and_bias(base_runs["base_lasot_chat_native_1tile"], lasot_meta),
        "base_lasot_100_native_tile12": analyze_error_taxonomy_and_bias(base_runs["base_lasot_chat_native_tile12"], lasot_meta),
        "tb256_got10k_180_object_motion_1tile": analyze_error_taxonomy_and_bias(tb256_got_om_1tile_ref, got_meta),
        "base_got10k_180_native_1tile": analyze_error_taxonomy_and_bias(base_runs["base_got10k_chat_native_1tile"], got_meta),
        "base_got10k_180_native_tile12": analyze_error_taxonomy_and_bias(base_runs["base_got10k_chat_native_tile12"], got_meta),
    }

    # Waterfall summary (quantitative bottleneck attribution)
    b_l_t12 = base_runs["base_lasot_chat_native_tile12"]["acc_at_0_5"]
    b_l_t1 = base_runs["base_lasot_chat_native_1tile"]["acc_at_0_5"]
    s_l_t1_64 = tb256_runs["tb256_lasot_our_1tile_mnt64"]["acc_at_0_5"]
    s_l_t1_36 = tb256_lasot_1tile_ref["acc_at_0_5"]
    q_l = sm8850_100["sm8850_device_acc_at_0_5"]

    b_g_t12 = base_runs["base_got10k_chat_native_tile12"]["acc_at_0_5"]
    b_g_t1 = base_runs["base_got10k_chat_native_1tile"]["acc_at_0_5"]
    s_g_t1 = tb256_got_om_1tile_ref["acc_at_0_5"]
    q_g = got_sm8850_rep["got10k_metrics"]["frame0_vlm_grounding"]["acc_at_0_5"]
    best_qstyle = max(qstyle_runs.items(), key=lambda kv: kv[1]["acc_at_0_5"])

    waterfall = {
        "lasot_100_acc_waterfall": {
            "ideal_100pct": 1.0,
            "base_native_tile12_bf16": b_l_t12,
            "base_native_1tile_bf16": b_l_t1,
            "tb256_1tile_bf16_mnt64": s_l_t1_64,
            "tb256_1tile_bf16_mnt36_ref": s_l_t1_36,
            "sm8850_lpbq_bos_1tile": q_l,
            "total_error_from_100pct": round(1.0 - q_l, 4),
            "component_1_base_vlm_tile12_ceiling_gap": round(1.0 - b_l_t12, 4),
            "component_2_single_tile_448_squashing_drop_on_base": round(b_l_t12 - b_l_t1, 4),
            "component_3_sft_600_samples_delta_on_1tile": round(s_l_t1_64 - b_l_t1, 4),
            "component_4_max_new_tokens_36_truncation_drop": round(s_l_t1_64 - s_l_t1_36, 4),
            "component_5_sm8850_quantization_drop_vs_bf16_ref": round(s_l_t1_36 - q_l, 4),
            "component_5_sm8850_quantization_drop_vs_bf16_mnt64": round(s_l_t1_64 - q_l, 4),
        },
        "got10k_180_frame0_acc_waterfall": {
            "ideal_100pct": 1.0,
            "base_native_tile12_bf16": b_g_t12,
            "base_native_1tile_bf16": b_g_t1,
            "tb256_1tile_bf16_object_motion": s_g_t1,
            "tb256_1tile_bf16_best_qstyle": {
                "style": best_qstyle[0],
                "acc_at_0_5": best_qstyle[1]["acc_at_0_5"],
                "mean_iou": best_qstyle[1]["mean_iou"],
                "delta_vs_object_motion": round(best_qstyle[1]["acc_at_0_5"] - s_g_t1, 4),
            },
            "sm8850_lpbq_bos_1tile": q_g,
            "total_error_from_100pct": round(1.0 - q_g, 4),
            "component_1_base_vlm_tile12_ceiling_gap": round(1.0 - b_g_t12, 4),
            "component_2_single_tile_448_squashing_drop_on_base": round(b_g_t12 - b_g_t1, 4),
            "component_3_sft_600_samples_delta_on_1tile": round(s_g_t1 - b_g_t1, 4),
            "component_4_sm8850_quantization_drop_vs_bf16": round(s_g_t1 - q_g, 4),
        },
    }

    report = {
        "title": "Track A: Base VLM vs SFT vs Input Resolution vs Query Style & BF16 Error Decomposition",
        "artifacts": {
            "base_runs_json": str(OUT_DIR / "track_a_base_runs.json"),
            "tb256_runs_json": str(OUT_DIR / "track_a_tb256_runs.json"),
            "bf16_100_ref_json": str(BF16_100_REF),
            "sm8850_100_ref_json": str(SM8850_100_REF),
            "got10k_bf16_report_json": str(GOT_BF16_REPORT),
            "got10k_sm8850_report_json": str(GOT_SM8850_REPORT),
        },
        "dataset_profiles": {
            "lasot_100": {
                "num_samples": len(lasot_meta),
                "gt_rel_area_pct_stats": summarize_vec([m["gt_rel_area"] * 100.0 for m in lasot_meta], 3),
                "aspect_ratio_stats": summarize_vec([m["aspect_ratio"] for m in lasot_meta], 3),
            },
            "got10k_180": {
                "num_samples": len(got_meta),
                "gt_rel_area_pct_stats": summarize_vec([m["gt_rel_area"] * 100.0 for m in got_meta], 3),
                "aspect_ratio_stats": summarize_vec([m["aspect_ratio"] for m in got_meta], 3),
                "fine_grained_species_count": sum(1 for m in got_meta if m["is_fine_species"]),
                "common_eq_major_count": sum(1 for m in got_meta if not m["is_fine_species"]),
            },
        },
        "bottleneck_waterfall": waterfall,
        "experiment_1_base_vs_sft": exp1,
        "experiment_2_resolution_ablation": exp2,
        "experiment_3_got10k_query_style": exp3,
        "experiment_4_bf16_error_taxonomy_and_bias": exp4,
    }

    out_path = OUT_DIR / "track_a_base_vlm_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"WROTE {out_path}", flush=True)

    # Print crisp human-readable tables
    print("\n=== WATERFALL (LaSOT-100) ===", flush=True)
    for k, v in waterfall["lasot_100_acc_waterfall"].items():
        print(f"  {k:52s}: {v}", flush=True)
    print("\n=== WATERFALL (GOT-10k-180 Frame-0) ===", flush=True)
    for k, v in waterfall["got10k_180_frame0_acc_waterfall"].items():
        print(f"  {k:52s}: {v}", flush=True)

    print("\n=== EXP 1 & 2 SUMMARY TABLE ===", flush=True)
    for ds_key, label in (("lasot_100_comparison", "LaSOT-100"), ("got10k_180_comparison", "GOT-10k-180")):
        print(f"-- {label} --", flush=True)
        for k, v in exp1[ds_key].items():
            if k == "paired_comparisons":
                continue
            tiles = v.get("avg_tiles", 1.0)
            think = v.get("think_mode_rate", 0.0)
            print(
                f"  {k:30s}: Acc@0.5={v['acc_at_0_5']*100:5.2f}% | mIoU={v['mean_iou']:.4f} | "
                f"Parse={v['parse_rate']*100:5.1f}% | tiles={tiles:4.2f} | think={think*100:4.1f}%",
                flush=True,
            )

    print("\n=== EXP 3 GOT-10k QUERY STYLE (tb256 1-tile) ===", flush=True)
    for st, v in exp3["summary_by_style"].items():
        sg = exp3["subgroup_fine_vs_common"][st]
        print(
            f"  {st:22s}: All={v['acc_at_0_5']*100:5.2f}% (mIoU={v['mean_iou']:.4f}) | "
            f"FineSpecies({sg['fine_grained_species_ne_major']['count']})={sg['fine_grained_species_ne_major']['acc_at_0_5']*100:5.2f}% | "
            f"Common({sg['common_object_eq_major']['count']})={sg['common_object_eq_major']['acc_at_0_5']*100:5.2f}%",
            flush=True,
        )

    print("\n=== EXP 4 ERROR TAXONOMY & AREA BUCKETS ===", flush=True)
    for k in ("tb256_lasot_100_ref_mnt36", "tb256_lasot_100_mnt64", "base_lasot_100_native_tile12", "tb256_got10k_180_object_motion_1tile", "base_got10k_180_native_tile12"):
        d = exp4[k]
        tc = d["error_taxonomy_counts"]
        print(
            f"  {k:38s}: Pass={tc['pass_iou_ge_0_5']['count']:3d} | Near(0.3-0.5)={tc['near_miss_0_3_to_0_5']['count']:2d} | "
            f"Coarse(0.1-0.3)={tc['coarse_partial_0_1_to_0_3']['count']:2d} | Wrong(<0.1)={tc['wrong_object_lt_0_1']['count']:2d} | "
            f"Unparsed={tc['parse_truncation_fail']['count']:2d}",
            flush=True,
        )
        ab = d["by_gt_rel_area"]
        parts = [f"{b}(n={ab[b]['count']}):{ab[b]['acc_at_0_5']*100:4.1f}%" for b in AREA_BUCKETS if ab[b]["count"] > 0]
        print(f"    By GT Area: {' | '.join(parts)}", flush=True)
        cb = d["coordinate_bias"]["all_parsed"]
        print(
            f"    CoordBias(parsed n={cb['count']}): dx_c={cb['dx_center_norm1000']['mean']:+.1f} (|dx|={cb['abs_dx_center_norm1000']['mean']:.1f}, med={cb['abs_dx_center_norm1000']['median']:.1f}), "
            f"dy_c={cb['dy_center_norm1000']['mean']:+.1f} (|dy|={cb['abs_dy_center_norm1000']['mean']:.1f}, med={cb['abs_dy_center_norm1000']['median']:.1f}), "
            f"dw/w={cb['dw_over_w']['median']:+.3f}, dh/h={cb['dh_over_h']['median']:+.3f}, area_ratio_med={cb['area_ratio_pred_over_gt']['median']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
