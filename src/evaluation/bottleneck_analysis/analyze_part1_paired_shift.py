#!/usr/bin/env python3
"""Track B Part 1: Paired BF16 vs SM8850 error & coordinate-shift decomposition (LaSOT-100 & GOT-10k-180)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from PIL import Image

PROJ = Path(__file__).resolve().parents[3]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
from src.common.referring_utils import compute_iou, parse_bbox_norm1000_detailed
from src.evaluation import WORKSPACE_ROOT

BASE = WORKSPACE_ROOT / "results" / "v2_tests"
OUT_DIR = BASE / "bottleneck_analysis"


def extract_prefix_before_box(text: str | None) -> str:
    if not text:
        return ""
    s = text.strip()
    # Strip <ref> / </ref> tags and split before <box> or [[
    m = re.split(r"<box>|\[\[", s, maxsplit=1)
    pref = m[0]
    pref = re.sub(r"</?ref>", "", pref, flags=re.IGNORECASE).strip()
    return pref


def box_geom(box: list[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    return cx, cy, w, h


def summarize_vec(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / np.sqrt(n) if n > 1 else 0.0
    t_stat = mean / se if se > 1e-12 else 0.0
    return {
        "n": n,
        "mean": round(mean, 2),
        "median": round(float(np.median(arr)), 2),
        "std": round(std, 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "t_stat_vs_zero": round(t_stat, 2),
    }


def compute_coord_drift_stats(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [p for p in pairs if p["bf16_box"] is not None and p["dev_box"] is not None]
    dxs, dys, adxs, adys = [], [], [], []
    dws, dhs, adws, adhs = [], [], [], []
    rel_dws, rel_dhs = [], []
    ious_vs_bf16 = []
    exact_box_match = 0
    for p in valid:
        bcx, bcy, bw, bh = box_geom(p["bf16_box"])
        dcx, dcy, dw, dh = box_geom(p["dev_box"])
        dx, dy = dcx - bcx, dcy - bcy
        ddw, ddh = dw - bw, dh - bh
        dxs.append(dx)
        dys.append(dy)
        adxs.append(abs(dx))
        adys.append(abs(dy))
        dws.append(ddw)
        dhs.append(ddh)
        adws.append(abs(ddw))
        adhs.append(abs(ddh))
        if bw > 1.0:
            rel_dws.append(ddw / bw)
        if bh > 1.0:
            rel_dhs.append(ddh / bh)
        iou_b = compute_iou(p["dev_box"], p["bf16_box"])
        ious_vs_bf16.append(iou_b)
        if p["dev_box"] == p["bf16_box"]:
            exact_box_match += 1
    return {
        "num_both_parsed": len(valid),
        "exact_box_match_count": exact_box_match,
        "iou_sm8850_vs_bf16": summarize_vec(ious_vs_bf16),
        "dx_center_signed": summarize_vec(dxs),
        "dy_center_signed": summarize_vec(dys),
        "abs_dx_center": summarize_vec(adxs),
        "abs_dy_center": summarize_vec(adys),
        "dw_signed": summarize_vec(dws),
        "dh_signed": summarize_vec(dhs),
        "abs_dw": summarize_vec(adws),
        "abs_dh": summarize_vec(adhs),
        "rel_dw_frac": summarize_vec(rel_dws),
        "rel_dh_frac": summarize_vec(rel_dhs),
    }


def analyze_paired(label: str, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    both_pass = []
    bf16_pass_dev_fail = []
    bf16_fail_dev_pass = []
    both_fail = []

    for p in pairs:
        bp = p["bf16_iou"] >= 0.5
        dp = p["dev_iou"] >= 0.5
        if bp and dp:
            both_pass.append(p)
        elif bp and not dp:
            bf16_pass_dev_fail.append(p)
        elif not bp and dp:
            bf16_fail_dev_pass.append(p)
        else:
            both_fail.append(p)

    # Categorize pure quantization regressions (BF16 Pass -> SM8850 Fail)
    reg_cats = {
        "parse_or_truncation_fail": [],
        "clamped_digit_corruption": [],
        "near_miss_boundary_shift_0.3_to_0.5": [],
        "coarse_shift_0.1_to_0.3": [],
        "wrong_object_flip_lt_0.1": [],
    }
    prefix_match_in_reg = 0
    prefix_diverge_in_reg = 0

    for p in bf16_pass_dev_fail:
        b_pref = extract_prefix_before_box(p["bf16_text"])
        d_pref = extract_prefix_before_box(p["dev_text"])
        pref_same = (b_pref.lower() == d_pref.lower()) if (b_pref or d_pref) else True
        if pref_same:
            prefix_match_in_reg += 1
        else:
            prefix_diverge_in_reg += 1

        if p["dev_box"] is None:
            reg_cats["parse_or_truncation_fail"].append(p)
        elif p.get("parse_clamped") and p["dev_iou"] < 0.3:
            reg_cats["clamped_digit_corruption"].append(p)
        elif p["dev_iou"] >= 0.3:
            reg_cats["near_miss_boundary_shift_0.3_to_0.5"].append(p)
        elif p["dev_iou"] >= 0.1:
            reg_cats["coarse_shift_0.1_to_0.3"].append(p)
        else:
            reg_cats["wrong_object_flip_lt_0.1"].append(p)

    # Also check prefix match across ALL pairs and Both Pass
    all_pref_same = sum(
        1 for p in pairs
        if extract_prefix_before_box(p["bf16_text"]).lower() == extract_prefix_before_box(p["dev_text"]).lower()
    )
    bp_pref_same = sum(
        1 for p in both_pass
        if extract_prefix_before_box(p["bf16_text"]).lower() == extract_prefix_before_box(p["dev_text"]).lower()
    )

    n = len(pairs)
    bf16_acc = (len(both_pass) + len(bf16_pass_dev_fail)) / max(1, n)
    dev_acc = (len(both_pass) + len(bf16_fail_dev_pass)) / max(1, n)
    bf16_miou = float(np.mean([p["bf16_iou"] for p in pairs]))
    dev_miou = float(np.mean([p["dev_iou"] for p in pairs]))

    # Representative examples from each regression category
    examples = {}
    for cat, items in reg_cats.items():
        examples[cat] = [
            {
                "id": it["id"],
                "query": it["query"],
                "gt_box": it["gt_box"],
                "bf16_box": it["bf16_box"],
                "dev_box": it["dev_box"],
                "bf16_iou": round(it["bf16_iou"], 4),
                "dev_iou": round(it["dev_iou"], 4),
                "iou_dev_vs_bf16": round(compute_iou(it["dev_box"], it["bf16_box"]), 4) if (it["dev_box"] and it["bf16_box"]) else 0.0,
                "bf16_text": it["bf16_text"],
                "dev_text": it["dev_text"],
                "stopped_by": it.get("stopped_by"),
                "parse_clamped": it.get("parse_clamped"),
                "prefix_same": extract_prefix_before_box(it["bf16_text"]).lower() == extract_prefix_before_box(it["dev_text"]).lower(),
            }
            for it in items[:5]
        ]

    # Breakdown of regressions by GT box area
    area_buckets = {"<1%": [], "1-3%": [], "3-10%": [], ">10%": []}
    for p in pairs:
        _, _, gw, gh = box_geom(p["gt_box"])
        area_pct = (gw * gh) / 10000.0  # out of 1000*1000 = 1e6 -> %
        if area_pct < 1.0:
            bk = "<1%"
        elif area_pct < 3.0:
            bk = "1-3%"
        elif area_pct < 10.0:
            bk = "3-10%"
        else:
            bk = ">10%"
        area_buckets[bk].append(p)
    by_gt_area = {}
    for bk, items in area_buckets.items():
        if not items:
            continue
        b_acc = sum(1 for x in items if x["bf16_iou"] >= 0.5) / len(items)
        d_acc = sum(1 for x in items if x["dev_iou"] >= 0.5) / len(items)
        by_gt_area[bk] = {
            "n": len(items),
            "bf16_acc": round(b_acc, 4),
            "sm8850_acc": round(d_acc, 4),
            "quant_drop": round(b_acc - d_acc, 4),
            "bf16_miou": round(float(np.mean([x["bf16_iou"] for x in items])), 4),
            "sm8850_miou": round(float(np.mean([x["dev_iou"] for x in items])), 4),
        }

    return {
        "label": label,
        "num_samples": n,
        "bf16_acc_at_0_5": round(bf16_acc, 4),
        "sm8850_acc_at_0_5": round(dev_acc, 4),
        "net_acc_drop": round(bf16_acc - dev_acc, 4),
        "bf16_mean_iou": round(bf16_miou, 4),
        "sm8850_mean_iou": round(dev_miou, 4),
        "net_miou_drop": round(bf16_miou - dev_miou, 4),
        "confusion_matrix": {
            "both_pass": len(both_pass),
            "bf16_pass_sm8850_fail": len(bf16_pass_dev_fail),
            "bf16_fail_sm8850_pass": len(bf16_fail_dev_pass),
            "both_fail": len(both_fail),
        },
        "regression_breakdown_counts": {k: len(v) for k, v in reg_cats.items()},
        "regression_prefix_analysis": {
            "total_regressions": len(bf16_pass_dev_fail),
            "ref_prefix_identical_only_coords_changed": prefix_match_in_reg,
            "ref_prefix_diverged_before_box": prefix_diverge_in_reg,
            "all_samples_prefix_identical": all_pref_same,
            "both_pass_prefix_identical": bp_pref_same,
        },
        "coord_drift_all_both_parsed": compute_coord_drift_stats(pairs),
        "coord_drift_both_pass": compute_coord_drift_stats(both_pass),
        "coord_drift_regressions": compute_coord_drift_stats(bf16_pass_dev_fail),
        "accuracy_by_gt_area": by_gt_area,
        "regression_case_ids": [p["id"] for p in bf16_pass_dev_fail],
        "recovery_case_ids": [p["id"] for p in bf16_fail_dev_pass],
        "regression_examples": examples,
    }


def load_lasot_pairs(sm8850_json: Path, bf16_cases: list[dict]) -> list[dict[str, Any]]:
    sm = json.loads(sm8850_json.read_text())["cases"]
    bf_by_id = {c["case_id"]: c for c in bf16_cases}
    pairs = []
    for c in sm:
        cid = c["case_id"]
        b = bf_by_id[cid]
        pairs.append({
            "id": cid,
            "sequence": c["sequence"],
            "query": c["query"],
            "gt_box": b["gt_box"],
            "bf16_box": b["bf16_ref_box"],
            "bf16_iou": float(b["bf16_ref_iou"]),
            "bf16_text": b["bf16_ref_text"],
            "dev_box": c["device_box"],
            "dev_iou": float(c["device_iou_vs_gt"]),
            "dev_text": c["decoded_text"],
            "stopped_by": c.get("stopped_by"),
            "parse_clamped": c.get("parse_clamped", False),
        })
    return pairs


def load_got10k_pairs() -> list[dict[str, Any]]:
    bf = json.loads((BASE / "got10k_val_init_only/bf16_frame0_init.json").read_text())["results"]
    sm = json.loads((BASE / "got10k_val_init_only/sm8850_lpbq_bos_frame0_init.json").read_text())["results"]
    sm_rep = json.loads((BASE / "got10k_val_init_only/got10k_sm8850_lpbq_bos_init_only_report.json").read_text())
    bf_rep = json.loads((BASE / "got10k_val_init_only/got10k_bf16_init_only_report.json").read_text())
    # Get exact GT frame0 box in norm1000 from got10k_val_cases/manifest.json (gt_xywh + image W,H)
    got_cases_root = WORKSPACE_ROOT / "artifacts" / "e2e_vlm_sm8850_v2" / "got10k_val_cases"
    gt_by_seq: dict[str, list[float]] = {}
    for row in json.loads((got_cases_root / "manifest.json").read_text()):
        x, y, w, h = [float(v) for v in row["gt_xywh"]]
        with Image.open(row["image_path"]) as im:
            iw, ih = im.size
        gt_by_seq[row["sequence"]] = [
            round(x / iw * 1000.0, 2),
            round(y / ih * 1000.0, 2),
            round((x + w) / iw * 1000.0, 2),
            round((y + h) / ih * 1000.0, 2),
        ]

    # Map seq -> frame0 IoU from reports
    def seq_f0_iou(rep: dict) -> dict[str, float]:
        out = {}
        for s in rep.get("sequences", []):
            seq = s.get("sequence") or s.get("name")
            if "frame0_iou" in s:
                out[seq] = float(s["frame0_iou"])
            elif "init_iou" in s:
                out[seq] = float(s["init_iou"])
        return out

    bf_iou_map = seq_f0_iou(bf_rep)
    sm_iou_map = seq_f0_iou(sm_rep)
    bf_by_seq = {r["sequence"]: r for r in bf}
    pairs = []
    for r in sm:
        seq = r["sequence"]
        b = bf_by_seq[seq]
        gt = gt_by_seq[seq]
        b_box = b.get("bbox_norm1000")
        d_box = r.get("bbox_norm1000")
        d_raw = r.get("raw_text", "")
        parsed_det = parse_bbox_norm1000_detailed(d_raw)
        b_iou = float(b.get("frame0_iou", bf_iou_map.get(seq, compute_iou(b_box, gt) if b_box else 0.0)))
        d_iou = float(sm_iou_map.get(seq, compute_iou(d_box, gt) if d_box else 0.0))
        pairs.append({
            "id": seq,
            "sequence": seq,
            "query": r["query"],
            "gt_box": gt,
            "bf16_box": b_box,
            "bf16_iou": b_iou,
            "bf16_text": b.get("raw_text", ""),
            "dev_box": d_box,
            "dev_iou": d_iou,
            "dev_text": d_raw,
            "stopped_by": (r.get("metrics") or {}).get("stopped_by"),
            "parse_clamped": bool(parsed_det.get("clamped", False)),
            "parse_strict_valid": bool(parsed_det.get("strict_valid", False)),
            "raw_box_before_clamp": parsed_det.get("raw_box"),
        })
    return pairs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bf16_lasot = json.loads((BASE / "bf16_100_ref.json").read_text())["legacy"]["cases"]

    out = {
        "lasot100_lpbq_bos_q4lm": analyze_paired(
            "LaSOT-100: BF16 vs SM8850 lpbq_bos (Q4 lm_head, Q8 embed)",
            load_lasot_pairs(BASE / "sm8850_e2e_100_lpbq_bos_legacy.json", bf16_lasot),
        ),
        "lasot100_lpbq_bos_q8lm": analyze_paired(
            "LaSOT-100: BF16 vs SM8850 lpbq_bos (Q8 lm_head, Q8 embed)",
            load_lasot_pairs(BASE / "sm8850_e2e_100_lpbq_bos_legacy_q8lm.json", bf16_lasot),
        ),
        "lasot100_plkv_q4lm": analyze_paired(
            "LaSOT-100: BF16 vs SM8850 plkv (168 W8 / 28 W4 per-row, Q4 lm_head, Q8 embed)",
            load_lasot_pairs(BASE / "sm8850_e2e_100_plkv_legacy.json", bf16_lasot),
        ),
        "got10k180_lpbq_bos_q4lm": analyze_paired(
            "GOT-10k-180 Frame-0: BF16 vs SM8850 lpbq_bos (Q4 lm_head, Q8 embed)",
            load_got10k_pairs(),
        ),
    }

    (OUT_DIR / "part1_paired_shift.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    for k, v in out.items():
        cm = v["confusion_matrix"]
        rb = v["regression_breakdown_counts"]
        pa = v["regression_prefix_analysis"]
        cd_all = v["coord_drift_all_both_parsed"]
        cd_bp = v["coord_drift_both_pass"]
        cd_reg = v["coord_drift_regressions"]
        print(f"\n=== {v['label']} ===")
        print(f"  Acc@0.5: BF16={v['bf16_acc_at_0_5']:.4f} -> SM8850={v['sm8850_acc_at_0_5']:.4f} (net drop={v['net_acc_drop']:+.4f}) | "
              f"mIoU: {v['bf16_mean_iou']:.4f} -> {v['sm8850_mean_iou']:.4f} (drop={v['net_miou_drop']:+.4f})")
        print(f"  Confusion: BothPass={cm['both_pass']}, BF16Pass->SMFail={cm['bf16_pass_sm8850_fail']}, "
              f"BF16Fail->SMPass={cm['bf16_fail_sm8850_pass']}, BothFail={cm['both_fail']}")
        print(f"  Regression breakdown ({cm['bf16_pass_sm8850_fail']} cases): {rb}")
        print(f"  Prefix match in regressions: identical_prefix_only_coords={pa['ref_prefix_identical_only_coords_changed']}, "
              f"prefix_diverged={pa['ref_prefix_diverged_before_box']} (all_samples_prefix_same={pa['all_samples_prefix_identical']}/{v['num_samples']})")
        print(f"  Coord drift (BothPass n={cd_bp['num_both_parsed']}): "
              f"IoU_vs_BF16={cd_bp['iou_sm8850_vs_bf16']['mean']:.3f} (med {cd_bp['iou_sm8850_vs_bf16']['median']:.3f}), "
              f"dx={cd_bp['dx_center_signed']['mean']:+.1f} (t={cd_bp['dx_center_signed']['t_stat_vs_zero']:+.2f}, |dx| med={cd_bp['abs_dx_center']['median']:.1f}), "
              f"dy={cd_bp['dy_center_signed']['mean']:+.1f} (t={cd_bp['dy_center_signed']['t_stat_vs_zero']:+.2f}, |dy| med={cd_bp['abs_dy_center']['median']:.1f}), "
              f"dw={cd_bp['dw_signed']['mean']:+.1f}, dh={cd_bp['dh_signed']['mean']:+.1f}")
        print(f"  Coord drift (Regressions n={cd_reg['num_both_parsed']}): "
              f"IoU_vs_BF16={cd_reg['iou_sm8850_vs_bf16']['mean']:.3f} (med {cd_reg['iou_sm8850_vs_bf16']['median']:.3f}), "
              f"|dx| med={cd_reg['abs_dx_center']['median']:.1f} (p90={cd_reg['abs_dx_center']['p90']:.1f}), "
              f"|dy| med={cd_reg['abs_dy_center']['median']:.1f} (p90={cd_reg['abs_dy_center']['p90']:.1f}), "
              f"dw={cd_reg['dw_signed']['mean']:+.1f}, dh={cd_reg['dh_signed']['mean']:+.1f}")
        print(f"  By GT area: {v['accuracy_by_gt_area']}")


if __name__ == "__main__":
    main()
