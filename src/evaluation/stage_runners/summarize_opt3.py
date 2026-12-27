#!/usr/bin/env python3
"""Aggregate Optimization #3 (16-Row FP32 Compact Sub-Head) SM8850 benchmark results and parity/thermal analyses."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from src.common.referring_utils import compute_iou
from src.evaluation import WORKSPACE_ROOT

PARENT = WORKSPACE_ROOT

V3_DIR = PARENT / "results" / "v3_opt" / "v3_sm8850"
OPT3_DIR = PARENT / "results" / "v3_opt" / "opt3_sub_lm_head"


def lasot_parity(ref_q8: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    c_ref = ref_q8["cases"]
    c_new = cand["cases"]
    assert len(c_ref) == len(c_new)
    exact_text = 0
    exact_box = 0
    ious_vs_q8 = []
    diffs = []
    for a, b in zip(c_ref, c_new):
        assert a["case_id"] == b["case_id"]
        if a["decoded_text"] == b["decoded_text"]:
            exact_text += 1
        if a["device_box"] == b["device_box"]:
            exact_box += 1
        iou_ab = compute_iou(a["device_box"], b["device_box"]) if (a["device_box"] and b["device_box"]) else 0.0
        ious_vs_q8.append(iou_ab)
        if a["decoded_text"] != b["decoded_text"]:
            diffs.append({
                "case_id": a["case_id"],
                "sequence": a["sequence"],
                "q8_text": a["decoded_text"],
                "new_text": b["decoded_text"],
                "q8_iou_gt": a["device_iou_vs_gt"],
                "new_iou_gt": b["device_iou_vs_gt"],
                "iou_new_vs_q8": round(iou_ab, 4),
            })
    return {
        "num_cases": len(c_ref),
        "exact_text_match_count": exact_text,
        "exact_box_match_count": exact_box,
        "mean_iou_vs_full_q8": round(float(np.mean(ious_vs_q8)), 4),
        "num_diff_cases": len(diffs),
        "diff_cases": diffs,
    }


def got10k_parity_and_thermal(ref_f0: dict[str, Any], sub_f0: dict[str, Any]) -> dict[str, Any]:
    r_ref = ref_f0["results"]
    r_sub = sub_f0["results"]
    assert len(r_ref) == len(r_sub)
    exact_text = 0
    exact_box = 0
    ious_vs_q8 = []
    diffs = []
    for a, b in zip(r_ref, r_sub):
        assert a["sequence"] == b["sequence"]
        if a["raw_text"] == b["raw_text"]:
            exact_text += 1
        if a["bbox_norm1000"] == b["bbox_norm1000"]:
            exact_box += 1
        iou_ab = compute_iou(a["bbox_norm1000"], b["bbox_norm1000"]) if (a["bbox_norm1000"] and b["bbox_norm1000"]) else 0.0
        ious_vs_q8.append(iou_ab)
        if a["raw_text"] != b["raw_text"]:
            diffs.append({
                "sequence": a["sequence"],
                "q8_text": a["raw_text"],
                "sub_text": b["raw_text"],
                "q8_iou": a["frame0_iou"],
                "sub_iou": b["frame0_iou"],
                "iou_sub_vs_q8": round(iou_ab, 4),
            })

    def thermal_slices(rows: list[dict[str, Any]]) -> dict[str, Any]:
        slices = {}
        for label, lo, hi in (("batch1_cases_1_59", 1, 60), ("batch2_cases_60_119", 60, 120), ("batch3_cases_120_179", 120, 180)):
            sub = rows[lo:hi]
            slices[label] = {
                "count": len(sub),
                "mean_e2e_ms": round(float(np.mean([float(x["metrics"]["e2e_ms"]) for x in sub])), 2),
                "mean_lm_head_ms": round(float(np.mean([float(x["metrics"]["lm_head_avg_ms"]) for x in sub])), 4),
                "mean_decode_tps": round(float(np.mean([float(x["metrics"]["decode_tps"]) for x in sub])), 2),
                "mean_htp_decode_tps": round(float(np.mean([float(x["metrics"]["htp_only_decode_tps"]) for x in sub])), 2),
            }
        return slices

    return {
        "parity_vs_full_q8": {
            "num_sequences": len(r_ref),
            "exact_text_match_count": exact_text,
            "exact_box_match_count": exact_box,
            "mean_iou_vs_full_q8": round(float(np.mean(ious_vs_q8)), 4),
            "num_diff_cases": len(diffs),
            "diff_cases_sample": diffs[:15],
        },
        "thermal_progression_full_q8": thermal_slices(r_ref),
        "thermal_progression_sub_compact": thermal_slices(r_sub),
    }


def pick_lasot(d: dict[str, Any]) -> dict[str, Any]:
    raw_lms = [float(c.get("lm_head_avg_ms", 0.0)) for c in d.get("cases", [])[1:]]
    exact_lm = round(float(np.mean(raw_lms)), 4) if raw_lms else d["avg_lm_head_ms"]
    return {
        "lm_head_mode_reported": d["cases"][0].get("lm_head_mode") if d.get("cases") else None,
        "coord_fsm_reported": d["cases"][0].get("coord_fsm") if d.get("cases") else None,
        "embed_mode_reported": d["cases"][0].get("embed_mode") if d.get("cases") else None,
        "bf16_ref_acc_at_0_5": d["bf16_ref_acc_at_0_5"],
        "sm8850_acc_at_0_5": d["sm8850_device_acc_at_0_5"],
        "sm8850_acc_ci": d["sm8850_acc_at_0_5_ci"],
        "sm8850_mean_iou_vs_gt": d["sm8850_mean_iou_vs_gt"],
        "sm8850_mean_iou_vs_bf16": d["sm8850_mean_iou_vs_bf16"],
        "parse_rate": d["sm8850_parse_rate"],
        "strict_parse_rate": d["sm8850_strict_parse_rate"],
        "clamped_count": d["sm8850_clamped_count"],
        "avg_vit_ms": d["avg_vit_ms"],
        "avg_prefill_ms": d["avg_prefill_ms"],
        "avg_ttft_ms": d["avg_ttft_ms"],
        "avg_lm_head_ms": exact_lm,
        "avg_decode_tps": d["avg_decode_tps"],
        "avg_htp_only_decode_tps": d["avg_htp_only_decode_tps"],
        "avg_e2e_ms": d["avg_e2e_ms"],
        "p50_e2e_ms": d["p50_e2e_ms"],
        "p90_e2e_ms": d["p90_e2e_ms"],
        "avg_generated_tokens": d["avg_generated_tokens"],
        "peak_rss_mb": d["peak_rss_mb"],
    }


def pick_got(d: dict[str, Any]) -> dict[str, Any]:
    gm = d["got10k_metrics"]
    f0 = gm["frame0_vlm_grounding"]
    ht = f0.get("hardware_telemetry") or {}
    return {
        "official_t1_seq_avg_ao": gm["official_t1_seq_avg"]["ao"],
        "official_t1_seq_avg_ao_ci": gm["official_t1_seq_avg"]["ao_ci"],
        "official_t1_seq_avg_sr50": gm["official_t1_seq_avg"]["sr50"],
        "official_t1_seq_avg_sr75": gm["official_t1_seq_avg"]["sr75"],
        "official_t1_frame_pooled_ao": gm["official_t1_frame_pooled"]["ao"],
        "got10k_toolkit_cover_pooled_ao": gm["got10k_toolkit_t1_cover_pooled"]["ao"],
        "frame0_acc_at_0_5": f0["acc_at_0_5"],
        "frame0_sr75": f0["sr75"],
        "frame0_mean_iou": f0["mean_iou"],
        "frame0_parse_rate": f0["parse_rate"],
        "frame0_strict_parse_rate": f0["strict_parse_rate"],
        "frame0_clamped_count": f0["clamped_count"],
        "avg_vit_ms": ht.get("vit_ms", {}).get("mean"),
        "avg_prefill_ms": ht.get("prefill_ms", {}).get("mean"),
        "avg_ttft_ms": ht.get("ttft_ms", {}).get("mean"),
        "avg_lm_head_ms": ht.get("lm_head_avg_ms", {}).get("mean"),
        "avg_decode_tps": ht.get("decode_tps", {}).get("mean"),
        "avg_htp_only_decode_tps": ht.get("htp_only_decode_tps", {}).get("mean"),
        "avg_e2e_ms": ht.get("e2e_ms", {}).get("mean"),
        "p50_e2e_ms": ht.get("e2e_ms", {}).get("p50"),
        "p90_e2e_ms": ht.get("e2e_ms", {}).get("p90"),
        "avg_generated_tokens": ht.get("generated_tokens", {}).get("mean"),
        "peak_rss_mb": ht.get("peak_rss_mb"),
        "lm_head_mode": ht.get("lm_head_mode"),
        "embed_mode": ht.get("embed_mode"),
    }


def pick_cl(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "overall_acc_at_0_5": d["overall_acc_at_0_5"],
        "overall_mean_iou": d["overall_mean_iou"],
        "total_frames": d["total_frames"],
        "total_vlm_calls": d["total_vlm_calls"],
        "vlm_avg_latency_ms": d["vlm_avg_latency_ms"],
        "sot_avg_fps": d["sot_avg_fps"],
        "effective_tracking_fps": d["effective_tracking_fps"],
        "max_frame_stall_ms": d["max_frame_stall_ms"],
    }


def main() -> None:
    q8_lasot = json.loads((V3_DIR / "sm8850_v3_lasot_100_compact.json").read_text())
    sub_lasot = json.loads((OPT3_DIR / "sm8850_v3_lasot_100_compact_sub_head.json").read_text())
    fsm_lasot = json.loads((OPT3_DIR / "sm8850_v3_lasot_100_compact_sub_head_fsm.json").read_text())

    q8_got_f0 = json.loads((V3_DIR / "sm8850_v3_got10k_frame0_compact.json").read_text())
    sub_got_f0 = json.loads((OPT3_DIR / "sm8850_v3_got10k_frame0_compact_sub_head.json").read_text())
    q8_got = json.loads((V3_DIR / "got10k_v3_sm8850_compact_init_only_report.json").read_text())
    sub_got = json.loads((OPT3_DIR / "got10k_v3_sm8850_compact_sub_head_init_only_report.json").read_text())

    q8_cl = json.loads((V3_DIR / "lasot_8seq_v3_sm8850_compact_adaptive_async.json").read_text())
    sub_cl = json.loads((OPT3_DIR / "lasot_8seq_v3_sm8850_compact_sub_head_adaptive_async.json").read_text())

    q8_lasot_lm = pick_lasot(q8_lasot)["avg_lm_head_ms"]
    sub_lasot_lm = pick_lasot(sub_lasot)["avg_lm_head_ms"]
    q8_got_lm = round(float(np.mean([float(x["metrics"]["lm_head_avg_ms"]) for x in q8_got_f0["results"][1:]])), 4)
    sub_got_lm = round(float(np.mean([float(x["metrics"]["lm_head_avg_ms"]) for x in sub_got_f0["results"][1:]])), 4)

    summary = {
        "title": "Optimization #3: Task-Pruned 16-Row FP32 Compact Sub-Head (--lm-head-mode sub_compact) SM8850 Evaluation",
        "device": "SM8850 (canoe, HTP v81, soc_id=87, <SM8850_DEVICE_SERIAL>)",
        "lasot_100_compact": {
            "full_q8_baseline": pick_lasot(q8_lasot),
            "sub_compact": pick_lasot(sub_lasot),
            "sub_compact_coord_fsm": pick_lasot(fsm_lasot),
            "delta_sub_vs_q8": {
                "acc_pp": round((sub_lasot["sm8850_device_acc_at_0_5"] - q8_lasot["sm8850_device_acc_at_0_5"]) * 100.0, 2),
                "miou_delta": round(sub_lasot["sm8850_mean_iou_vs_gt"] - q8_lasot["sm8850_mean_iou_vs_gt"], 4),
                "e2e_ms_delta": round(sub_lasot["avg_e2e_ms"] - q8_lasot["avg_e2e_ms"], 2),
                "e2e_speedup_pct": round((1.0 - sub_lasot["avg_e2e_ms"] / q8_lasot["avg_e2e_ms"]) * 100.0, 2),
                "decode_tps_delta": round(sub_lasot["avg_decode_tps"] - q8_lasot["avg_decode_tps"], 2),
                "decode_tps_speedup_x": round(sub_lasot["avg_decode_tps"] / q8_lasot["avg_decode_tps"], 3),
                "lm_head_ms_delta": round(sub_lasot_lm - q8_lasot_lm, 4),
                "lm_head_speedup_x": round(q8_lasot_lm / max(1e-6, sub_lasot_lm), 1),
                "rss_mb_delta": round(sub_lasot["peak_rss_mb"] - q8_lasot["peak_rss_mb"], 2),
            },
            "parity_sub_vs_q8": lasot_parity(q8_lasot, sub_lasot),
            "parity_fsm_vs_sub": lasot_parity(sub_lasot, fsm_lasot),
        },
        "got10k_val_180_compact": {
            "full_q8_baseline": pick_got(q8_got),
            "sub_compact": pick_got(sub_got),
            "delta_sub_vs_q8": {
                "frame0_acc_pp": round((sub_got["got10k_metrics"]["frame0_vlm_grounding"]["acc_at_0_5"] - q8_got["got10k_metrics"]["frame0_vlm_grounding"]["acc_at_0_5"]) * 100.0, 2),
                "ao_delta": round(sub_got["got10k_metrics"]["official_t1_seq_avg"]["ao"] - q8_got["got10k_metrics"]["official_t1_seq_avg"]["ao"], 4),
                "sr50_pp": round((sub_got["got10k_metrics"]["official_t1_seq_avg"]["sr50"] - q8_got["got10k_metrics"]["official_t1_seq_avg"]["sr50"]) * 100.0, 2),
                "e2e_ms_delta": round(
                    sub_got["got10k_metrics"]["frame0_vlm_grounding"]["hardware_telemetry"]["e2e_ms"]["mean"]
                    - q8_got["got10k_metrics"]["frame0_vlm_grounding"]["hardware_telemetry"]["e2e_ms"]["mean"],
                    2,
                ),
                "e2e_speedup_pct": round(
                    (1.0 - sub_got["got10k_metrics"]["frame0_vlm_grounding"]["hardware_telemetry"]["e2e_ms"]["mean"]
                     / q8_got["got10k_metrics"]["frame0_vlm_grounding"]["hardware_telemetry"]["e2e_ms"]["mean"]) * 100.0,
                    2,
                ),
                "decode_tps_delta": round(
                    sub_got["got10k_metrics"]["frame0_vlm_grounding"]["hardware_telemetry"]["decode_tps"]["mean"]
                    - q8_got["got10k_metrics"]["frame0_vlm_grounding"]["hardware_telemetry"]["decode_tps"]["mean"],
                    2,
                ),
                "decode_tps_speedup_x": round(
                    sub_got["got10k_metrics"]["frame0_vlm_grounding"]["hardware_telemetry"]["decode_tps"]["mean"]
                    / q8_got["got10k_metrics"]["frame0_vlm_grounding"]["hardware_telemetry"]["decode_tps"]["mean"],
                    3,
                ),
                "lm_head_ms_delta": round(sub_got_lm - q8_got_lm, 4),
                "lm_head_speedup_x": round(q8_got_lm / max(1e-6, sub_got_lm), 1),
                "lm_head_ms_q8_exact": q8_got_lm,
                "lm_head_ms_sub_exact": sub_got_lm,
                "rss_mb_delta": round(
                    sub_got["got10k_metrics"]["frame0_vlm_grounding"]["hardware_telemetry"]["peak_rss_mb"]
                    - q8_got["got10k_metrics"]["frame0_vlm_grounding"]["hardware_telemetry"]["peak_rss_mb"],
                    2,
                ),
            },
            **got10k_parity_and_thermal(q8_got_f0, sub_got_f0),
        },
        "lasot_8seq_closed_loop_compact": {
            "full_q8_baseline": pick_cl(q8_cl),
            "sub_compact": pick_cl(sub_cl),
            "delta_sub_vs_q8": {
                "acc_pp": round((sub_cl["overall_acc_at_0_5"] - q8_cl["overall_acc_at_0_5"]) * 100.0, 2),
                "miou_delta": round(sub_cl["overall_mean_iou"] - q8_cl["overall_mean_iou"], 4),
                "vlm_ms_delta": round(sub_cl["vlm_avg_latency_ms"] - q8_cl["vlm_avg_latency_ms"], 2),
                "eff_fps_delta": round(sub_cl["effective_tracking_fps"] - q8_cl["effective_tracking_fps"], 2),
            },
        },
        "report_files": {
            "lasot_100_sub_head": str(OPT3_DIR / "sm8850_v3_lasot_100_compact_sub_head.json"),
            "lasot_100_sub_head_fsm": str(OPT3_DIR / "sm8850_v3_lasot_100_compact_sub_head_fsm.json"),
            "got10k_180_frame0_sub_head": str(OPT3_DIR / "sm8850_v3_got10k_frame0_compact_sub_head.json"),
            "got10k_180_init_only_sub_head": str(OPT3_DIR / "got10k_v3_sm8850_compact_sub_head_init_only_report.json"),
            "lasot_8seq_sub_head": str(OPT3_DIR / "lasot_8seq_v3_sm8850_compact_sub_head_adaptive_async.json"),
        },
    }
    out = OPT3_DIR / "opt3_sub_lm_head_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"WROTE {out}")
    print(json.dumps({
        "lasot_delta": summary["lasot_100_compact"]["delta_sub_vs_q8"],
        "lasot_parity_sub_vs_q8": {k: v for k, v in summary["lasot_100_compact"]["parity_sub_vs_q8"].items() if k != "diff_cases"},
        "lasot_parity_fsm_vs_sub": {k: v for k, v in summary["lasot_100_compact"]["parity_fsm_vs_sub"].items() if k != "diff_cases"},
        "got10k_delta": summary["got10k_val_180_compact"]["delta_sub_vs_q8"],
        "got10k_parity": {k: v for k, v in summary["got10k_val_180_compact"]["parity_vs_full_q8"].items() if k != "diff_cases_sample"},
        "got10k_thermal_q8": summary["got10k_val_180_compact"]["thermal_progression_full_q8"],
        "got10k_thermal_sub": summary["got10k_val_180_compact"]["thermal_progression_sub_compact"],
        "closed_loop_delta": summary["lasot_8seq_closed_loop_compact"]["delta_sub_vs_q8"],
    }, indent=2))


if __name__ == "__main__":
    main()
