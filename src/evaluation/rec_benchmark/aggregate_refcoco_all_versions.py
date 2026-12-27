#!/usr/bin/env python3
"""Aggregate Stage 1 (all BF16 models on RefCOCO/+/g & Flickr30k) and Stage 2 (all 5 SM8850 versions on RefCOCO val 200)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.evaluation import WORKSPACE_ROOT

PARENT = WORKSPACE_ROOT
from src.common.referring_utils import compute_iou

OUT_DIR = PARENT / "results" / "v3_opt" / "refcoco_eval"
DATA_DIR = PARENT / "data" / "refcoco_eval"


def crowding_breakdown(cases: list[dict[str, Any]], iou_key: str = "iou_pixel") -> dict[str, Any]:
    low = [c for c in cases if int(c.get("same_cat_count", 1)) <= 3]
    high = [c for c in cases if int(c.get("same_cat_count", 1)) >= 4]
    def stats(sub):
        if not sub:
            return {"count": 0, "acc_at_0_5": None, "mean_iou": None}
        return {
            "count": len(sub),
            "acc_at_0_5": round(sum(1 for c in sub if float(c[iou_key]) >= 0.5) / len(sub), 4),
            "mean_iou": round(float(np.mean([float(c[iou_key]) for c in sub])), 4),
        }
    return {
        "moderate_crowding_le3": stats(low),
        "heavy_crowding_ge4": stats(high),
    }


def compact_bf16_entry(run: dict[str, Any]) -> dict[str, Any]:
    out = {
        "tag": run["tag"],
        "dataset": run["dataset"],
        "mode": run["mode"],
        "max_num": run["max_num"],
        "num_samples": run["num_samples"],
        "acc_at_0_5": run["acc_at_0_5"],
        "acc_at_0_5_ci": run["acc_at_0_5_ci"],
        "sr75": run["sr75"],
        "mean_iou": run["mean_iou"],
        "mean_iou_ci": run["mean_iou_ci"],
        "parse_rate": run["parse_rate"],
        "strict_parse_rate": run["strict_parse_rate"],
        "clamped_count": run["clamped_count"],
        "avg_tiles": run["avg_tiles"],
        "avg_generated_tokens": run["avg_generated_tokens"],
        "by_gt_rel_area": run["by_gt_rel_area"],
        "by_crowding_tier": crowding_breakdown(run["cases"], "iou_pixel"),
    }
    if "refcoco_val_200_subset" in run:
        sub = run["refcoco_val_200_subset"]
        out["refcoco_val_200_subset"] = {
            "acc_at_0_5": sub["acc_at_0_5"],
            "acc_at_0_5_ci": sub["acc_at_0_5_ci"],
            "sr75": sub["sr75"],
            "mean_iou": sub["mean_iou"],
            "mean_iou_ci": sub["mean_iou_ci"],
            "parse_rate": sub["parse_rate"],
            "strict_parse_rate": sub["strict_parse_rate"],
            "clamped_count": sub["clamped_count"],
        }
    return out


def paired_iou_vs_ref(sm_cases: list[dict[str, Any]], bf16_cases: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(sm_cases) == len(bf16_cases)
    ious = []
    both_pass = reg = rec = both_fail = 0
    for s, b in zip(sm_cases, bf16_cases):
        sb = s.get("device_box")
        bb = b.get("pred_box_norm1000")
        if sb is not None and bb is not None:
            ious.append(compute_iou(sb, bb))
        sp = float(s["device_iou_pixel"]) >= 0.5
        bp = float(b["iou_pixel"]) >= 0.5
        if sp and bp:
            both_pass += 1
        elif bp and not sp:
            reg += 1
        elif sp and not bp:
            rec += 1
        else:
            both_fail += 1
    return {
        "mean_iou_vs_bf16": round(float(np.mean(ious)), 4) if ious else None,
        "paired_count": len(ious),
        "both_pass": both_pass,
        "bf16_pass_sm_fail": reg,
        "bf16_fail_sm_pass": rec,
        "both_fail": both_fail,
    }


def paired_sm_parity(a_cases: list[dict[str, Any]], b_cases: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(a_cases) == len(b_cases)
    exact_text = exact_box = 0
    ious = []
    for a, b in zip(a_cases, b_cases):
        if a["decoded_text"] == b["decoded_text"]:
            exact_text += 1
        if a["device_box"] == b["device_box"]:
            exact_box += 1
        if a["device_box"] and b["device_box"]:
            ious.append(compute_iou(a["device_box"], b["device_box"]))
        else:
            ious.append(0.0)
    return {
        "num_cases": len(a_cases),
        "exact_text_match": exact_text,
        "exact_box_match": exact_box,
        "mean_iou_between": round(float(np.mean(ious)), 4),
    }


def main() -> None:
    b1 = json.loads((OUT_DIR / "bf16_rec_base_1tile.json").read_text())
    b12 = json.loads((OUT_DIR / "bf16_rec_base_tile12.json").read_text())
    tb = json.loads((OUT_DIR / "bf16_rec_tb256.json").read_text())
    v3 = json.loads((OUT_DIR / "bf16_rec_v3.json").read_text())
    audit = json.loads((DATA_DIR / "splits_verification_audit.json").read_text())

    # 1. Stage 1 BF16 Cross-Domain Matrix
    bf16_by_ds: dict[str, Any] = {}
    for ds in ("refcoco", "refcocoplus", "refcocog", "flickr30k"):
        entries = {
            "base_1tile_native": compact_bf16_entry(b1[f"base_1tile_{ds}"]),
            "base_tile12_native": compact_bf16_entry(b12[f"base_tile12_{ds}"]),
            "tb256_1tile_legacy": compact_bf16_entry(tb[f"tb256_legacy_{ds}"]),
            "v3_1tile_legacy": compact_bf16_entry(v3[f"v3_legacy_{ds}"]),
            "v3_1tile_compact": compact_bf16_entry(v3[f"v3_compact_{ds}"]),
        }
        if ds == "refcoco" and "tb256_compact_refcoco" in tb:
            entries["tb256_1tile_compact_0shot"] = compact_bf16_entry(tb["tb256_compact_refcoco"])

        entries["transfer_vs_forgetting_deltas_pp"] = {
            "tb256_legacy_vs_base_1tile": round((entries["tb256_1tile_legacy"]["acc_at_0_5"] - entries["base_1tile_native"]["acc_at_0_5"]) * 100.0, 2),
            "v3_legacy_vs_base_1tile": round((entries["v3_1tile_legacy"]["acc_at_0_5"] - entries["base_1tile_native"]["acc_at_0_5"]) * 100.0, 2),
            "v3_compact_vs_base_1tile": round((entries["v3_1tile_compact"]["acc_at_0_5"] - entries["base_1tile_native"]["acc_at_0_5"]) * 100.0, 2),
            "v3_legacy_vs_tb256_legacy": round((entries["v3_1tile_legacy"]["acc_at_0_5"] - entries["tb256_1tile_legacy"]["acc_at_0_5"]) * 100.0, 2),
            "v3_legacy_vs_base_tile12": round((entries["v3_1tile_legacy"]["acc_at_0_5"] - entries["base_tile12_native"]["acc_at_0_5"]) * 100.0, 2),
            "base_1tile_vs_base_tile12": round((entries["base_1tile_native"]["acc_at_0_5"] - entries["base_tile12_native"]["acc_at_0_5"]) * 100.0, 2),
        }
        bf16_by_ds[ds] = entries

    # 2. Stage 2 SM8850 All-5-Versions on RefCOCO val 200
    hw_names = [
        ("sm8850_v1_plkv_legacy", tb["tb256_legacy_refcoco"]),
        ("sm8850_v2_lpbq_bos_legacy", tb["tb256_legacy_refcoco"]),
        ("sm8850_v2_lpbq_bos_compact", tb["tb256_compact_refcoco"]),
        ("sm8850_opt1_tb256_qkeq_fp16q8_legacy", tb["tb256_legacy_refcoco"]),
        ("sm8850_opt1_tb256_qkeq_q8q4_legacy", tb["tb256_legacy_refcoco"]),
        ("sm8850_v3_q8_legacy", v3["v3_legacy_refcoco"]),
        ("sm8850_v3_q8_compact", v3["v3_compact_refcoco"]),
        ("sm8850_v3_opt3_sub_compact", v3["v3_compact_refcoco"]),
        ("sm8850_v3_opt3_sub_compact_fsm", v3["v3_compact_refcoco"]),
    ]
    hw_loaded: dict[str, dict[str, Any]] = {}
    hw_summary: dict[str, Any] = {}
    for name, bf16_ref_run in hw_names:
        d = json.loads((OUT_DIR / f"{name}.json").read_text())
        hw_loaded[name] = d
        bf16_200_cases = bf16_ref_run["cases"][:200]
        bf16_200_acc = bf16_ref_run["refcoco_val_200_subset"]["acc_at_0_5"]
        bf16_200_miou = bf16_ref_run["refcoco_val_200_subset"]["mean_iou"]
        p_ref = paired_iou_vs_ref(d["cases"], bf16_200_cases)
        hw_summary[name] = {
            "label": d["label"],
            "bins_subdir": d["bins_subdir"],
            "assets_subdir": d["assets_subdir"],
            "output_format": d["output_format"],
            "embed_mode": d["embed_mode"],
            "lm_head_mode_reported": d["lm_head_mode_reported"],
            "coord_fsm": d["coord_fsm"],
            "decoupled_bos_reported": d["decoupled_bos_reported"],
            "mem_mode_reported": d["mem_mode_reported"],
            "num_cases": d["num_cases"],
            "bf16_200_ref_acc_at_0_5": bf16_200_acc,
            "bf16_200_ref_mean_iou": bf16_200_miou,
            "sm8850_acc_at_0_5": d["acc_at_0_5"],
            "sm8850_acc_at_0_5_ci": d["acc_at_0_5_ci"],
            "sm8850_acc_at_0_5_norm1000": d["acc_at_0_5_norm1000"],
            "quant_drop_pp_vs_bf16": round((d["acc_at_0_5"] - bf16_200_acc) * 100.0, 2),
            "sr75": d["sr75"],
            "mean_iou": d["mean_iou"],
            "mean_iou_ci": d["mean_iou_ci"],
            "parse_rate": d["parse_rate"],
            "strict_parse_rate": d["strict_parse_rate"],
            "clamped_count": d["clamped_count"],
            "paired_vs_bf16": p_ref,
            "avg_vit_ms": d["avg_vit_ms"],
            "avg_prefill_ms": d["avg_prefill_ms"],
            "avg_ttft_ms": d["avg_ttft_ms"],
            "avg_lm_head_ms": d["avg_lm_head_ms"],
            "avg_decode_tps": d["avg_decode_tps"],
            "avg_htp_only_decode_tps": d["avg_htp_only_decode_tps"],
            "avg_e2e_ms": d["avg_e2e_ms"],
            "p50_e2e_ms": d["p50_e2e_ms"],
            "p90_e2e_ms": d["p90_e2e_ms"],
            "avg_generated_tokens": d["avg_generated_tokens"],
            "peak_rss_mb": d["peak_rss_mb"],
            "by_crowding_tier": crowding_breakdown(d["cases"], "device_iou_pixel"),
        }

    # Exact BF16 200-sample reference block
    bf16_200_refs = {
        "base_1tile_native": b1["base_1tile_refcoco"]["refcoco_val_200_subset"],
        "base_tile12_native": b12["base_tile12_refcoco"]["refcoco_val_200_subset"],
        "tb256_1tile_legacy": tb["tb256_legacy_refcoco"]["refcoco_val_200_subset"],
        "tb256_1tile_compact_0shot": tb["tb256_compact_refcoco"]["refcoco_val_200_subset"],
        "v3_1tile_legacy": v3["v3_legacy_refcoco"]["refcoco_val_200_subset"],
        "v3_1tile_compact": v3["v3_compact_refcoco"]["refcoco_val_200_subset"],
    }

    master = {
        "title": "All-Versions Benchmark on RefCOCO / RefCOCO+ / RefCOCOg / Flickr30k Entities (BF16 + All 5 SM8850 Hardware Versions)",
        "dataset_audit": audit,
        "stage1_bf16_500_per_dataset": bf16_by_ds,
        "stage2_refcoco_val_200_bf16_refs": bf16_200_refs,
        "stage2_refcoco_val_200_sm8850_all5": hw_summary,
        "stage2_opt3_parity": {
            "sub_compact_vs_v3_q8_compact": paired_sm_parity(
                hw_loaded["sm8850_v3_q8_compact"]["cases"],
                hw_loaded["sm8850_v3_opt3_sub_compact"]["cases"],
            ),
            "sub_compact_fsm_vs_plain": paired_sm_parity(
                hw_loaded["sm8850_v3_opt3_sub_compact"]["cases"],
                hw_loaded["sm8850_v3_opt3_sub_compact_fsm"]["cases"],
            ),
        },
        "total_sm8850_inferences": sum(d["num_cases"] for d in hw_loaded.values()),
    }
    out_path = OUT_DIR / "refcoco_all_versions_summary.json"
    out_path.write_text(json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"WROTE {out_path}\n")

    print("=== STAGE 1 BF16 (500/dataset) ===")
    for ds in ("refcoco", "refcocoplus", "refcocog", "flickr30k"):
        print(f"-- {ds} --")
        for k, v in bf16_by_ds[ds].items():
            if k == "transfer_vs_forgetting_deltas_pp":
                print(f"  DELTAS(pp): {v}")
                continue
            print(f"  {k:28s}: Acc={v['acc_at_0_5']*100:5.2f}% mIoU={v['mean_iou']:.4f} Parse={v['parse_rate']*100:5.1f}% tiles={v['avg_tiles']:.2f}")

    print("\n=== STAGE 2 REFCOCO VAL 200 (BF16 REFS + ALL 5 SM8850 VERSIONS) ===")
    for k, v in bf16_200_refs.items():
        print(f"  [BF16] {k:34s}: Acc={v['acc_at_0_5']*100:5.2f}% mIoU={v['mean_iou']:.4f} Parse={v['parse_rate']*100:5.1f}%")
    for k, v in hw_summary.items():
        print(
            f"  [SM88] {k:34s}: Acc={v['sm8850_acc_at_0_5']*100:5.2f}% (dBF16={v['quant_drop_pp_vs_bf16']:+5.2f}pp) "
            f"mIoU={v['mean_iou']:.4f} Parse={v['parse_rate']*100:5.1f}% Strict={v['strict_parse_rate']*100:5.1f}% Clmp={v['clamped_count']:2d} "
            f"E2E={v['avg_e2e_ms']:6.1f}ms Dec={v['avg_decode_tps']:5.2f}tok/s lm={v['avg_lm_head_ms']:.4f}ms RSS={v['peak_rss_mb']:.1f}MB"
        )
    print("\nOpt #3 Parity:", json.dumps(master["stage2_opt3_parity"], indent=2))


if __name__ == "__main__":
    main()
