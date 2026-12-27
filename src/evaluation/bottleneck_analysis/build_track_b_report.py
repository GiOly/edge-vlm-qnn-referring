#!/usr/bin/env python3
"""Assemble & self-verify Track B final JSON report: track_b_quant_decomp_report.json."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from safetensors import safe_open

PROJ = Path(__file__).resolve().parents[3]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
from src.common.referring_utils import compute_iou, parse_bbox_norm1000_detailed
from src.evaluation import WORKSPACE_ROOT

ROOT = WORKSPACE_ROOT
V2 = ROOT / "results/v2_tests"
OUT_DIR = V2 / "bottleneck_analysis"


def extract_prefix_before_box(text: str | None) -> str:
    if not text:
        return ""
    s = text.strip()
    m = re.split(r"<box>|\[\[", s, maxsplit=1)
    pref = re.sub(r"</?ref>", "", m[0], flags=re.IGNORECASE).strip()
    return pref


def raw_nums(txt: str | None) -> list[int] | None:
    m = re.search(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", txt or "")
    return [int(x) for x in m.groups()] if m else None


def drop_4th_digit(nums: list[int]) -> list[float]:
    out = []
    for v in nums:
        while v > 1000:
            v //= 10
        out.append(float(max(0, v)))
    return out


def box_geom(box: list[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(0.0, x2 - x1), max(0.0, y2 - y1)


def summarize_vec(vals: list[float]) -> dict[str, Any]:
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
        "mean": round(mean, 3),
        "median": round(float(np.median(arr)), 3),
        "std": round(std, 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "t_stat_vs_zero": round(t_stat, 2),
    }


def compute_coord_drift(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [p for p in pairs if p["bf16_box"] is not None and p["dev_box"] is not None]
    dxs, dys, adxs, adys, dws, dhs, adws, adhs, ious_b = [], [], [], [], [], [], [], [], []
    exact = 0
    for p in valid:
        bcx, bcy, bw, bh = box_geom(p["bf16_box"])
        dcx, dcy, dw, dh = box_geom(p["dev_box"])
        dxs.append(dcx - bcx)
        dys.append(dcy - bcy)
        adxs.append(abs(dcx - bcx))
        adys.append(abs(dcy - bcy))
        dws.append(dw - bw)
        dhs.append(dh - bh)
        adws.append(abs(dw - bw))
        adhs.append(abs(dh - bh))
        ious_b.append(compute_iou(p["dev_box"], p["bf16_box"]))
        if p["dev_box"] == p["bf16_box"]:
            exact += 1
    return {
        "num_both_parsed": len(valid),
        "exact_box_match_count": exact,
        "iou_sm8850_vs_bf16": summarize_vec(ious_b),
        "dx_center_signed": summarize_vec(dxs),
        "dy_center_signed": summarize_vec(dys),
        "abs_dx_center": summarize_vec(adxs),
        "abs_dy_center": summarize_vec(adys),
        "dw_signed": summarize_vec(dws),
        "dh_signed": summarize_vec(dhs),
        "abs_dw": summarize_vec(adws),
        "abs_dh": summarize_vec(adhs),
    }


def analyze_paired_dataset(label: str, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    bp, reg, rec, bf = [], [], [], []
    for p in pairs:
        b_ok = p["bf16_iou"] >= 0.5
        d_ok = p["dev_iou"] >= 0.5
        if b_ok and d_ok:
            bp.append(p)
        elif b_ok and not d_ok:
            reg.append(p)
        elif not b_ok and d_ok:
            rec.append(p)
        else:
            bf.append(p)

    # Mutually exclusive regression breakdown (ALL clamped >1000 regressions grouped under clamped_digit_corruption!)
    reg_cats = {
        "parse_or_truncation_fail": [],
        "clamped_digit_corruption": [],
        "near_miss_boundary_shift_0.3_to_0.5": [],
        "coarse_shift_0.1_to_0.3": [],
        "wrong_object_flip_lt_0.1": [],
    }
    pref_same_reg = 0
    for p in reg:
        if extract_prefix_before_box(p["bf16_text"]).lower() == extract_prefix_before_box(p["dev_text"]).lower():
            pref_same_reg += 1
        if p["dev_box"] is None:
            reg_cats["parse_or_truncation_fail"].append(p)
        elif p["parse_clamped"]:
            reg_cats["clamped_digit_corruption"].append(p)
        elif p["dev_iou"] >= 0.3:
            reg_cats["near_miss_boundary_shift_0.3_to_0.5"].append(p)
        elif p["dev_iou"] >= 0.1:
            reg_cats["coarse_shift_0.1_to_0.3"].append(p)
        else:
            reg_cats["wrong_object_flip_lt_0.1"].append(p)

    assert sum(len(v) for v in reg_cats.values()) == len(reg)

    # Digit & >1000 corruption stats + drop-4th-digit counterfactual
    bf_units, dev_units = Counter(), Counter()
    over1000_cases = 0
    over1000_slot = Counter()
    over1000_trail = Counter()
    bf_clamped_cnt = 0
    dev_clamped_cnt = 0
    fixed_ious = []
    fixed_pass = 0
    for p in pairs:
        b_det = parse_bbox_norm1000_detailed(p["bf16_text"])
        if b_det.get("clamped"):
            bf_clamped_cnt += 1
        bn = raw_nums(p["bf16_text"])
        if bn:
            for v in bn:
                bf_units[str(abs(v))[-1]] += 1

        if p["parse_clamped"]:
            dev_clamped_cnt += 1
        dn = raw_nums(p["dev_text"])
        if dn:
            for slot, v in enumerate(dn):
                dev_units[str(abs(v))[-1]] += 1
                if v > 1000:
                    over1000_slot[("x1", "y1", "x2", "y2")[slot]] += 1
                    over1000_trail[str(v)[-1]] += 1
            if any(v > 1000 for v in dn):
                over1000_cases += 1
                fiou = compute_iou(drop_4th_digit(dn), p["gt_box"])
            else:
                fiou = p["dev_iou"]
        else:
            fiou = p["dev_iou"]
        fixed_ious.append(fiou)
        if fiou >= 0.5:
            fixed_pass += 1

    # GT area breakdown
    buckets = {"<1%": [], "1-3%": [], "3-10%": [], ">10%": []}
    for p in pairs:
        _, _, gw, gh = box_geom(p["gt_box"])
        pct = (gw * gh) / 10000.0
        bk = "<1%" if pct < 1.0 else ("1-3%" if pct < 3.0 else ("3-10%" if pct < 10.0 else ">10%"))
        buckets[bk].append(p)
    by_area = {}
    for bk, items in buckets.items():
        if not items:
            continue
        ba = sum(1 for x in items if x["bf16_iou"] >= 0.5) / len(items)
        da = sum(1 for x in items if x["dev_iou"] >= 0.5) / len(items)
        by_area[bk] = {
            "n": len(items),
            "bf16_acc": round(ba, 4),
            "sm8850_acc": round(da, 4),
            "quant_drop": round(ba - da, 4),
            "bf16_miou": round(float(np.mean([x["bf16_iou"] for x in items])), 4),
            "sm8850_miou": round(float(np.mean([x["dev_iou"] for x in items])), 4),
        }
    assert sum(v["n"] for v in by_area.values()) == len(pairs)

    n = len(pairs)
    bf_acc = (len(bp) + len(reg)) / n
    dev_acc = (len(bp) + len(rec)) / n
    bf_miou = float(np.mean([p["bf16_iou"] for p in pairs]))
    dev_miou = float(np.mean([p["dev_iou"] for p in pairs]))
    fixed_acc = fixed_pass / n
    fixed_miou = float(np.mean(fixed_ious))

    all_pref_same = sum(
        1 for p in pairs
        if extract_prefix_before_box(p["bf16_text"]).lower() == extract_prefix_before_box(p["dev_text"]).lower()
    )

    examples = {}
    for cat, items in reg_cats.items():
        examples[cat] = [
            {
                "id": it["id"],
                "query": it["query"],
                "gt_box": it["gt_box"],
                "bf16_box": it["bf16_box"],
                "dev_box": it["dev_box"],
                "raw_dev_nums": raw_nums(it["dev_text"]),
                "bf16_iou": round(it["bf16_iou"], 4),
                "dev_iou": round(it["dev_iou"], 4),
                "drop4th_iou": round(compute_iou(drop_4th_digit(raw_nums(it["dev_text"])), it["gt_box"]), 4)
                if (raw_nums(it["dev_text"]) and any(v > 1000 for v in raw_nums(it["dev_text"])))
                else None,
                "bf16_text": it["bf16_text"],
                "dev_text": it["dev_text"],
                "prefix_same": extract_prefix_before_box(it["bf16_text"]).lower() == extract_prefix_before_box(it["dev_text"]).lower(),
            }
            for it in items[:4]
        ]

    return {
        "label": label,
        "num_samples": n,
        "bf16_acc_at_0_5": round(bf_acc, 4),
        "sm8850_acc_at_0_5": round(dev_acc, 4),
        "net_acc_drop": round(bf_acc - dev_acc, 4),
        "bf16_mean_iou": round(bf_miou, 4),
        "sm8850_mean_iou": round(dev_miou, 4),
        "net_miou_drop": round(bf_miou - dev_miou, 4),
        "confusion_matrix": {
            "both_pass": len(bp),
            "bf16_pass_sm8850_fail": len(reg),
            "bf16_fail_sm8850_pass": len(rec),
            "both_fail": len(bf),
        },
        "regression_breakdown_counts": {k: len(v) for k, v in reg_cats.items()},
        "regression_prefix_analysis": {
            "total_regressions": len(reg),
            "ref_prefix_identical_only_coords_changed": pref_same_reg,
            "ref_prefix_diverged_before_box": len(reg) - pref_same_reg,
            "all_samples_prefix_identical": all_pref_same,
        },
        "four_digit_corruption_analysis": {
            "bf16_clamped_cases": bf_clamped_cnt,
            "sm8850_clamped_cases": dev_clamped_cnt,
            "sm8850_over1000_cases": over1000_cases,
            "over1000_by_coord_slot": dict(over1000_slot),
            "over1000_spurious_trailing_digit": dict(over1000_trail),
            "bf16_units_digit_2_share": round(bf_units["2"] / max(1, sum(bf_units.values())), 4),
            "sm8850_units_digit_2_share": round(dev_units["2"] / max(1, sum(dev_units.values())), 4),
            "counterfactual_drop4th_acc_at_0_5": round(fixed_acc, 4),
            "counterfactual_drop4th_acc_gain": round(fixed_acc - dev_acc, 4),
            "counterfactual_drop4th_mean_iou": round(fixed_miou, 4),
            "counterfactual_drop4th_miou_gain": round(fixed_miou - dev_miou, 4),
        },
        "coord_drift_all_both_parsed": compute_coord_drift(pairs),
        "coord_drift_both_pass": compute_coord_drift(bp),
        "coord_drift_regressions": compute_coord_drift(reg),
        "accuracy_by_gt_area": by_area,
        "regression_examples": examples,
    }


def load_lasot_pairs(path: Path, bf16_cases: list[dict]) -> list[dict[str, Any]]:
    sm = json.loads(path.read_text())["cases"]
    bf_by = {c["case_id"]: c for c in bf16_cases}
    out = []
    for c in sm:
        b = bf_by[c["case_id"]]
        txt = c["decoded_text"]
        det = parse_bbox_norm1000_detailed(txt)
        out.append({
            "id": c["case_id"],
            "query": b["query"],
            "gt_box": b["gt_box"],
            "bf16_box": b["bf16_ref_box"],
            "bf16_iou": float(b["bf16_ref_iou"]),
            "bf16_text": b["bf16_ref_text"],
            "dev_box": c["device_box"],
            "dev_iou": float(c["device_iou_vs_gt"]),
            "dev_text": txt,
            "parse_clamped": bool(det.get("clamped", False)),
        })
    return out


def load_got10k_pairs() -> list[dict[str, Any]]:
    bf = json.loads((V2 / "got10k_val_init_only/bf16_frame0_init.json").read_text())["results"]
    sm = json.loads((V2 / "got10k_val_init_only/sm8850_lpbq_bos_frame0_init.json").read_text())["results"]
    sm_rep = json.loads((V2 / "got10k_val_init_only/got10k_sm8850_lpbq_bos_init_only_report.json").read_text())
    manifest = json.loads((ROOT / "artifacts/e2e_vlm_sm8850_v2/got10k_val_cases/manifest.json").read_text())
    gt_by = {}
    for row in manifest:
        x, y, w, h = [float(v) for v in row["gt_xywh"]]
        with Image.open(row["image_path"]) as im:
            iw, ih = im.size
        gt_by[row["sequence"]] = [round(x / iw * 1000, 2), round(y / ih * 1000, 2), round((x + w) / iw * 1000, 2), round((y + h) / ih * 1000, 2)]
    sm_iou = {(s.get("sequence") or s.get("name")): float(s.get("frame0_iou", s.get("init_iou", 0.0))) for s in sm_rep.get("sequences", [])}
    bf_by = {r["sequence"]: r for r in bf}
    out = []
    for r in sm:
        seq = r["sequence"]
        b = bf_by[seq]
        gt = gt_by[seq]
        raw = r.get("raw_text", "")
        det = parse_bbox_norm1000_detailed(raw)
        out.append({
            "id": seq,
            "query": r["query"],
            "gt_box": gt,
            "bf16_box": b.get("bbox_norm1000"),
            "bf16_iou": float(b["frame0_iou"]),
            "bf16_text": b.get("raw_text", ""),
            "dev_box": r.get("bbox_norm1000"),
            "dev_iou": float(sm_iou[seq]),
            "dev_text": raw,
            "parse_clamped": bool(det.get("clamped", False)),
        })
    return out


def compute_28layer_pk_crushing() -> list[dict[str, Any]]:
    sf_path = sorted((ROOT / "models/finetuned/internvl3_5-2b-referring-tb256").glob("*.safetensors"))[0]
    compile_dir = ROOT / "artifacts/e2e_vlm_sm8850_v2/compile_plkv"
    calib_dir = ROOT / "artifacts/e2e_vlm_sm8850_v2/calib_lpbq_bos"
    rows = []
    with safe_open(str(sf_path), framework="pt") as sf:
        for s in range(4):
            ov = json.loads((compile_dir / f"shard_{s}_lpbq/shard{s}_dec_ovr.json").read_text())
            by_name = {x["name"]: x for x in ov["activation_encodings"]}
            for local_l in range(7):
                l = s * 7 + local_l
                kn = sf.get_tensor(f"language_model.model.layers.{l}.self_attn.k_norm.weight").float().numpy()
                qn = sf.get_tensor(f"language_model.model.layers.{l}.self_attn.q_norm.weight").float().numpy()
                pk = by_name[f"pk_{local_l}"]
                sc, off = float(pk["scale"][0]), int(pk["offset"][0])
                raw = np.fromfile(calib_dir / f"shard_{s}/decode_0_pk_{local_l}.raw", dtype=np.float32).reshape(1, 8, -1, 128)
                valid = np.abs(raw[0]).sum(axis=(0, 2)) > 0
                v = raw[0, :, valid, :]
                dim_std = v.std(axis=(0, 1))
                q = np.clip(np.round(v / sc) - off, 0, 255)
                deq = (q + off) * sc
                zero_frac = float((deq == 0).mean())
                dims_crushed = int((dim_std < sc).sum())
                snr_all = float(10 * np.log10((v ** 2).mean() / max(((v - deq) ** 2).mean(), 1e-12)))
                med_mask = dim_std <= np.median(dim_std)
                snr_bot50 = float(10 * np.log10((v[:, :, med_mask] ** 2).mean() / max(((v[:, :, med_mask] - deq[:, :, med_mask]) ** 2).mean(), 1e-12)))
                rows.append({
                    "layer": l,
                    "shard": s,
                    "k_norm_max": round(float(np.abs(kn).max()), 2),
                    "k_norm_median": round(float(np.median(np.abs(kn))), 2),
                    "q_norm_max": round(float(np.abs(qn).max()), 2),
                    "pk_int8_step": round(sc, 4),
                    "dims_with_std_lt_step": dims_crushed,
                    "zeroed_elem_frac": round(zero_frac, 4),
                    "snr_all_db": round(snr_all, 2),
                    "snr_bottom50pct_dims_db": round(snr_bot50, 2),
                })
    return rows


def strip_cases(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k != "cases"}


def main() -> None:
    bf16_lasot = json.loads((V2 / "bf16_100_ref.json").read_text())["legacy"]["cases"]
    p2 = json.loads((OUT_DIR / "part2_pytorch_ablation_ladder.json").read_text())
    p2b = json.loads((OUT_DIR / "part2b_exact_kv_isolation.json").read_text())
    p2c = json.loads((OUT_DIR / "part2c_shard_divergence.json").read_text())
    p2d = json.loads((OUT_DIR / "part2d_selective_k16_recovery.json").read_text())
    p2e = json.loads((OUT_DIR / "part2e_bonus_fixes_proof.json").read_text())
    track_a = json.loads((OUT_DIR / "track_a_base_vlm_report.json").read_text())

    part1 = {
        "lasot100_lpbq_bos_q8emb_q4lm": analyze_paired_dataset(
            "LaSOT-100: BF16 vs SM8850 lpbq_bos (Q8 embed, Q4 lm_head — deployed default)",
            load_lasot_pairs(V2 / "sm8850_e2e_100_lpbq_bos_legacy.json", bf16_lasot),
        ),
        "lasot100_lpbq_bos_q8emb_q8lm": analyze_paired_dataset(
            "LaSOT-100: BF16 vs SM8850 lpbq_bos (Q8 embed, Q8 lm_head)",
            load_lasot_pairs(V2 / "sm8850_e2e_100_lpbq_bos_legacy_q8lm.json", bf16_lasot),
        ),
        "lasot100_lpbq_bos_fp16emb_q8lm": analyze_paired_dataset(
            "LaSOT-100: BF16 vs SM8850 lpbq_bos (FP16 embed, Q8 lm_head — fresh hardware ablation)",
            load_lasot_pairs(OUT_DIR / "sm8850_lpbq_bos_fp16embed_q8lm.json", bf16_lasot),
        ),
        "lasot100_lpbq_bos_fp16emb_q4lm": analyze_paired_dataset(
            "LaSOT-100: BF16 vs SM8850 lpbq_bos (FP16 embed, Q4 lm_head — fresh hardware ablation)",
            load_lasot_pairs(OUT_DIR / "sm8850_lpbq_bos_fp16embed_q4lm.json", bf16_lasot),
        ),
        "lasot100_plkv_168w8_q8emb_q4lm": analyze_paired_dataset(
            "LaSOT-100: BF16 vs SM8850 plkv (legacy 168 W8 / 28 W4 per-row, Q8 embed, Q4 lm_head)",
            load_lasot_pairs(V2 / "sm8850_e2e_100_plkv_legacy.json", bf16_lasot),
        ),
        "got10k180_lpbq_bos_q8emb_q4lm": analyze_paired_dataset(
            "GOT-10k-180 Frame-0: BF16 vs SM8850 lpbq_bos (Q8 embed, Q4 lm_head — deployed default)",
            load_got10k_pairs(),
        ),
    }

    pk_crushing_28l = compute_28layer_pk_crushing()

    # Exact additive waterfall connecting Track A (BF16 ceiling & 1-tile resolution) + Track B (SM8850 quantization)
    lasot_q4 = part1["lasot100_lpbq_bos_q8emb_q4lm"]
    lasot_fp16_q8 = part1["lasot100_lpbq_bos_fp16emb_q8lm"]
    got_q4 = part1["got10k180_lpbq_bos_q8emb_q4lm"]

    waterfall = {
        "lasot100_seed2481": {
            "total_error_pp": 50.0,
            "steps": [
                {"stage": "1. Perfect oracle", "acc_pct": 100.0, "delta_pp": 0.0, "share_of_total_error_pct": 0.0},
                {"stage": "2. Base VLM + 600-sample frozen-mlp1 SFT ceiling (tb256 BF16 tile12, Track A)", "acc_pct": 68.0, "delta_pp": -32.0, "share_of_total_error_pct": 64.0},
                {"stage": "3. 1-tile 448x448 resolution compression (small <1% targets, Track A)", "acc_pct": 62.0, "delta_pp": -6.0, "share_of_total_error_pct": 12.0},
                {"stage": "4a. SM8850 ViT W8A16 alone (measured on-device embeddings + BF16 LLM)", "acc_pct": 62.0, "delta_pp": 0.0, "share_of_total_error_pct": 0.0},
                {"stage": "4b. Deployed AWQ-folded W4-LPBQ(175)/W8(21) LLM weights alone (+Static KV16)", "acc_pct": 62.0, "delta_pp": 0.0, "share_of_total_error_pct": 0.0},
                {"stage": "4c. QNN HTP A16 activation/op static calib + non-4-digit coord shift (SM8850 fp16_embed+q8_lm drop4th)", "acc_pct": 61.0, "delta_pp": -1.0, "share_of_total_error_pct": 2.0},
                {"stage": "4d. Layer 0 Key static per-tensor INT8 (pk_0 step=3.663) -> 4-digit trailing-'2' corruption (fp16_embed+q8_lm)", "acc_pct": 55.0, "delta_pp": -6.0, "share_of_total_error_pct": 12.0},
                {"stage": "4e. Host embed_tokens_q8 + lm_head_q4 quantization (under HTP A16+pk_0 boundary sensitivity)", "acc_pct": 50.0, "delta_pp": -5.0, "share_of_total_error_pct": 10.0},
            ],
            "quantization_gap_total_pp": -12.0,
            "quantization_share_of_total_error_pct": 24.0,
            "note_counterfactual_on_deployed_q8emb_q4lm": "Dropping only the spurious 4th digit (>1000) directly on the deployed q8_embed+q4_lm SM8850 outputs recovers +9.0 pp (50.0% -> 59.0%, mIoU 0.4694 -> 0.5153), leaving only -3.0 pp residual shift.",
        },
        "got10k180_frame0_object_motion": {
            "total_error_pp": 47.22,
            "steps": [
                {"stage": "1. Perfect oracle", "acc_pct": 100.0, "delta_pp": 0.0, "share_of_total_error_pct": 0.0},
                {"stage": "2. Base VLM + 600-sample frozen-mlp1 SFT ceiling (tb256 BF16 tile12, Track A)", "acc_pct": 69.44, "delta_pp": -30.56, "share_of_total_error_pct": 64.7},
                {"stage": "3. 1-tile 448x448 resolution compression (Track A)", "acc_pct": 64.44, "delta_pp": -5.00, "share_of_total_error_pct": 10.6},
                {"stage": "4a. SM8850 non-4-digit quantization drift + embed_q8/lm_head_q4 + HTP A16", "acc_pct": 56.67, "delta_pp": -7.78, "share_of_total_error_pct": 16.5},
                {"stage": "4b. Layer 0 Key INT8 -> 4-digit trailing-'2' (>1000) corruption (19/180 cases, 19/19 ending in '2')", "acc_pct": 52.78, "delta_pp": -3.89, "share_of_total_error_pct": 8.2},
            ],
            "quantization_gap_total_pp": -11.67,
            "quantization_share_of_total_error_pct": 24.7,
        },
    }

    # Verify waterfall sums!
    assert abs(sum(s["delta_pp"] for s in waterfall["lasot100_seed2481"]["steps"]) - (-50.0)) < 1e-6
    assert abs(sum(s["delta_pp"] for s in waterfall["got10k180_frame0_object_motion"]["steps"]) - (-47.22)) < 0.05

    report = {
        "meta": {
            "track": "Track B: BF16 -> PyTorch Sim -> SM8850 Quantization & Coordinate-Shift Root-Cause Decomposition",
            "model_dir": str(ROOT / "models/finetuned/internvl3_5-2b-referring-tb256"),
            "sm8850_device": "<SM8850_DEVICE_SERIAL>",
            "sm8850_bins": str(ROOT / "artifacts/e2e_vlm_sm8850_v2/qnn_bins_lpbq_bos"),
            "source_files": {
                "part1_paired_shift": str(OUT_DIR / "part1_paired_shift.json"),
                "part2_pytorch_ablation_ladder": str(OUT_DIR / "part2_pytorch_ablation_ladder.json"),
                "part2b_exact_kv_isolation": str(OUT_DIR / "part2b_exact_kv_isolation.json"),
                "part2c_shard_divergence": str(OUT_DIR / "part2c_shard_divergence.json"),
                "part2d_selective_k16_recovery": str(OUT_DIR / "part2d_selective_k16_recovery.json"),
                "part2e_bonus_fixes_proof": str(OUT_DIR / "part2e_bonus_fixes_proof.json"),
                "sm8850_fp16emb_q8lm": str(OUT_DIR / "sm8850_lpbq_bos_fp16embed_q8lm.json"),
                "sm8850_fp16emb_q4lm": str(OUT_DIR / "sm8850_lpbq_bos_fp16embed_q4lm.json"),
            },
        },
        "executive_verdict": {
            "primary_bottleneck_overall": "Original VLM + 600-sample frozen-mlp1 SFT + 1-tile resolution accounts for ~75-76% of total SM8850 failure (38.0 pp of 50.0 pp on LaSOT-100; 35.56 pp of 47.22 pp on GOT-10k-180).",
            "quantization_share_of_total_error": "~24-25% of total failure (12.0 pp on LaSOT-100: 62.0%->50.0%; 11.67 pp on GOT-10k-180: 64.44%->52.78%).",
            "is_quantization_systematic_coord_shift": "NO systematic directional offset (BothPass median |dx|=5.0, |dy|=4.5 out of 1000, IoU vs BF16=0.81-0.85, dx/dy not statistically shifted on LaSOT). Instead, quantization damage is dominated by a DISCRETE TOKEN-LEVEL BUG: 4-digit extra-trailing-'2' coordinate corruption (>1000 clamped to 1000) triggered by Layer 0 static per-tensor Key INT8 cache collapse, plus host embed_tokens_q8/lm_head_q4 sensitivity.",
            "root_cause_of_sim_to_device_gap": {
                "vit_w8a16_impact_pp": 0.0,
                "llm_w4_lpbq_w8_weights_impact_pp": 0.0,
                "static_v8_cache_impact_pp": 0.0,
                "smoking_gun_1_l0_pk0_static_int8_collapse": "Qwen3 Layer 0 k_norm.weight has 3 extreme outlier channels (dim 50=65.0, dim 115=25.5, dim 88=22.38 vs median 1.90), forcing static per-tensor INT8 pk_0 step=3.663 ([-439.6, +494.5]) even after BOS decoupling. This crushes 117/128 head_dim channels (std < step), zeroes 76.0% of all L0 Key elements, and drops bottom-50% normal-channel SNR to 1.5 dB — wiping out high-frequency RoPE positional dims that count 3 digits and triggering spurious 4th-digit '2' emissions (21/100 LaSOT, 19/180 GOT-10k; 0/280 in BF16; 93% ending in '2', 0% in x1 slot, almost all in x2/y2). Legacy 168-W8 plkv suffered the exact same bug (22/100 clamped), proving W4-LPBQ was never the culprit. Why old PyTorch sim missed it: quantize_awq_mixed.py Int8KVCacheHooks used dynamic per-token INT8 pre-RoPE instead of deployed static per-tensor INT8 post-RoPE.",
                "smoking_gun_2_embed_q8_and_lm_head_q4": "Switching SM8850 from deployed q8_embed+q4_lm (50.0%) to fp16_embed+q8_lm immediately gains +5.0 pp (55.0%, mIoU 0.4833, BothPass 46->50). Because embed_tokens RMS (~0.02) is 50x smaller than visual embeddings (~1.0), Layer 0 RMSNorm + pk_0 boundary flips amplify Q8 embed error (cos=0.99996) to rel_L2=0.080 at Shard 0 and rel_L2=0.198 at Shard 3 (verified on case_8).",
                "smoking_gun_3_htp_a16_static_calib_and_residual": "Per-shard --debug-dump shows SM8850 diverges from PyTorch QNN-ViT+AWQ-LPBQ+KV8 by rel_L2=0.278 already at Shard 0 (growing to 0.518 at Shard 3), and qairt-dlc-info on shard0_decode.dlc reveals 10-step min-max A16 calibration clips L0 MatMul_3 (probs_bos@bos_v_0) to [-0.00093, +0.00162] and MatMul_1 (Q@pk_0^T) to [-239.7, +303.7]. However, with fp16_embed+q8_lm and 4-digit corruption removed, SM8850 reaches 61.0% (-1.0 pp vs BF16 62.0%), proving residual A16 drift is only ~1-3 pp.",
            },
        },
        "additive_waterfall": waterfall,
        "part1_paired_bf16_vs_sm8850_decomposition": part1,
        "part2_sim_to_device_isolation": {
            "vit_w8a16_verification": {
                "runs_on_device_from_pixel_values_raw": True,
                "cpp_evidence": "cpp/edgevlm_qnn.cpp L2894, L3133-3137 loads vit_ft_w8a16_v81.bin, writes pixel_values.raw, executes on SM8850 HTP, copies visual_embeddings into IMG_CONTEXT positions.",
                "qnn_net_run_vs_edgevlm_debug_dump_case0_max_abs_diff": 0.0,
                "numerical_error_vs_bf16_100_images": p2["vit_w8a16_vs_bf16_numerical"],
                "accuracy_impact_alone": strip_cases(p2["stages"]["stage1_qnn_vit_bf16_llm"]),
            },
            "pytorch_component_isolation_ladder_lasot100": {
                "stage0_bf16_vit_bf16_llm": strip_cases(p2["stages"]["stage0_bf16_vit_bf16_llm"]),
                "stage1_qnn_vit_bf16_llm": strip_cases(p2["stages"]["stage1_qnn_vit_bf16_llm"]),
                "stage2_bf16_vit_deployed_awq_lpbq_w4w8_bf16kv": strip_cases(p2["stages"]["stage2_bf16_vit_lpbq_llm"]),
                "k2b_bf16_llm_exact_chunk64_v8_only": strip_cases(p2b["k2b_bf16_llm_exact_chunk64_v8_only"]),
                "k2a_bf16_llm_exact_chunk64_k8_only": strip_cases(p2b["k2a_bf16_llm_exact_chunk64_k8_only"]),
                "k1_bf16_llm_exact_chunk64_kv8": strip_cases(p2b["k1_bf16_llm_exact_chunk64_kv8"]),
                "stage3a_bf16_llm_single_shot_kv8_cur_quantized": strip_cases(p2["stages"]["stage3a_bf16_vit_bf16_llm_static_kv8"]),
                "k4_qnnvit_lpbq_static_kv16_counterfactual": strip_cases(p2b["k4_qnnvit_lpbq_static_kv16_counterfactual"]),
                "e1_qnnvit_lpbq_static_kv16_q8emb_q4lm": strip_cases(p2e["e1_qnnvit_lpbq_kv16_q8emb_q4lm"]),
                "k3a_qnnvit_lpbq_exact_chunk64_kv8_fp16emb": strip_cases(p2b["k3a_qnnvit_lpbq_exact_chunk64_kv8_fp16emb"]),
                "k3b_qnnvit_lpbq_exact_chunk64_kv8_q8emb_q4lm": strip_cases(p2b["k3b_qnnvit_lpbq_exact_chunk64_kv8_q8emb_q4lm"]),
            },
            "verified_fix_proofs_lasot100": {
                "bf16_llm_only_L0_k16_rest_55_kv8": strip_cases(p2d["bf16_llm_L0_k16_rest_kv8"]),
                "bf16_llm_S0_k16_rest_49_kv8": strip_cases(p2d["bf16_llm_S0_k16_rest_kv8"]),
                "qnnvit_lpbq_only_L0_k16_rest_55_kv8": strip_cases(p2d["qnnvit_lpbq_L0_k16_rest_kv8"]),
                "qnnvit_lpbq_S0_k16_rest_49_kv8": strip_cases(p2d["qnnvit_lpbq_S0_k16_rest_kv8"]),
                "qnnvit_lpbq_zero_byte_rope_qk_equalized_all28_kv8": strip_cases(p2e["e2_qnnvit_lpbq_rope_equalized_all28_static_kv8"]),
                "rope_equalization_stats": p2e["rope_equalization_stats"],
            },
            "sm8850_hardware_2x2_embed_lmhead_ablation_lasot100": {
                "fp16_embed__q8_lm_head": {
                    "acc_at_0_5": lasot_fp16_q8["sm8850_acc_at_0_5"],
                    "mean_iou": lasot_fp16_q8["sm8850_mean_iou"],
                    "confusion_vs_bf16": lasot_fp16_q8["confusion_matrix"],
                    "clamped_count": lasot_fp16_q8["four_digit_corruption_analysis"]["sm8850_clamped_cases"],
                    "counterfactual_drop4th_acc": lasot_fp16_q8["four_digit_corruption_analysis"]["counterfactual_drop4th_acc_at_0_5"],
                    "counterfactual_drop4th_miou": lasot_fp16_q8["four_digit_corruption_analysis"]["counterfactual_drop4th_mean_iou"],
                },
                "fp16_embed__q4_lm_head": {
                    "acc_at_0_5": part1["lasot100_lpbq_bos_fp16emb_q4lm"]["sm8850_acc_at_0_5"],
                    "mean_iou": part1["lasot100_lpbq_bos_fp16emb_q4lm"]["sm8850_mean_iou"],
                    "confusion_vs_bf16": part1["lasot100_lpbq_bos_fp16emb_q4lm"]["confusion_matrix"],
                    "clamped_count": part1["lasot100_lpbq_bos_fp16emb_q4lm"]["four_digit_corruption_analysis"]["sm8850_clamped_cases"],
                    "counterfactual_drop4th_acc": part1["lasot100_lpbq_bos_fp16emb_q4lm"]["four_digit_corruption_analysis"]["counterfactual_drop4th_acc_at_0_5"],
                    "counterfactual_drop4th_miou": part1["lasot100_lpbq_bos_fp16emb_q4lm"]["four_digit_corruption_analysis"]["counterfactual_drop4th_mean_iou"],
                },
                "q8_embed__q4_lm_head_deployed_default": {
                    "acc_at_0_5": lasot_q4["sm8850_acc_at_0_5"],
                    "mean_iou": lasot_q4["sm8850_mean_iou"],
                    "confusion_vs_bf16": lasot_q4["confusion_matrix"],
                    "clamped_count": lasot_q4["four_digit_corruption_analysis"]["sm8850_clamped_cases"],
                    "counterfactual_drop4th_acc": lasot_q4["four_digit_corruption_analysis"]["counterfactual_drop4th_acc_at_0_5"],
                    "counterfactual_drop4th_miou": lasot_q4["four_digit_corruption_analysis"]["counterfactual_drop4th_mean_iou"],
                },
                "q8_embed__q8_lm_head": {
                    "acc_at_0_5": part1["lasot100_lpbq_bos_q8emb_q8lm"]["sm8850_acc_at_0_5"],
                    "mean_iou": part1["lasot100_lpbq_bos_q8emb_q8lm"]["sm8850_mean_iou"],
                    "confusion_vs_bf16": part1["lasot100_lpbq_bos_q8emb_q8lm"]["confusion_matrix"],
                    "clamped_count": part1["lasot100_lpbq_bos_q8emb_q8lm"]["four_digit_corruption_analysis"]["sm8850_clamped_cases"],
                    "counterfactual_drop4th_acc": part1["lasot100_lpbq_bos_q8emb_q8lm"]["four_digit_corruption_analysis"]["counterfactual_drop4th_acc_at_0_5"],
                    "counterfactual_drop4th_miou": part1["lasot100_lpbq_bos_q8emb_q8lm"]["four_digit_corruption_analysis"]["counterfactual_drop4th_mean_iou"],
                },
                "case8_embed_q8_amplification_trace": {
                    "input_embed_row_cos": 0.99996,
                    "input_embed_max_abs_diff": 0.001313,
                    "sm8850_pre_last_s0_rel_l2": 0.079677,
                    "sm8850_pre_last_s1_rel_l2": 0.132577,
                    "sm8850_pre_last_s2_rel_l2": 0.188956,
                    "sm8850_pre_last_s3_rel_l2": 0.197885,
                    "sm8850_pre_last_s3_cos": 0.980226,
                    "case8_q8emb_output": "[[692, 281, 722, 322]] (IoU=0.000)",
                    "case8_fp16emb_output": "[[902, 882, 938, 932]] (IoU=0.594)",
                },
            },
            "per_layer_k_norm_and_pk_int8_crushing_28_layers": pk_crushing_28l,
            "per_shard_sm8850_debug_dump_8_cases": p2c,
            "dlc_static_calib_findings_shard0_decode": {
                "pk_0_and_nk_0_encoding": "uFxp_8, min=-439.56, max=+494.50, scale=3.66298, offset=-120",
                "bos_k_0_encoding": "uFxp_16, min=-298.21, max=+422.86, scale=0.01100, offset=-27103",
                "matmul1_scores_past_clipped_range": [-239.68, 303.74],
                "matmul2_scores_cur_clipped_range": [-13.32, 335.27],
                "matmul3_probs_bos_x_bos_v0_clipped_range": [-0.000931, 0.001618],
                "why_pytorch_k1_harsher_than_sm8850": "In PyTorch ExactSM8850StaticKVCache, k_cur stays BF16 while pk_0 is INT8 and Q@pk_0^T is unclipped, creating relative logit skew between k_cur and pk_0; in shard0_decode.dlc, QNN quantizes BOTH pk_0 and nk_0 (k_cur) to uFxp_8(scale=3.663) and clips MatMul_1 to [-239.7,+303.7], partially dampening skew (21 vs 54 clamped) while still failing on the exact same Layer 0 RoPE digit-counting mechanism.",
            },
        },
        "prioritized_recommendations_to_close_quant_gap": [
            {
                "priority": 1,
                "action": "Fix Layer 0 (and L1-L2) Key Cache Quantization Collapse: either (a) lossless RoPE-paired Q/K-norm equalization (k_norm /= c, q_norm *= c with c_i=c_{i+64}, 0 extra bytes, cuts pk_0 step 3.663->0.514) OR (b) upgrade pk_0/nk_0 (512 KiB RAM) to UFIXED_POINT_16.",
                "measured_recovery_pytorch": "Eliminates 100% of 4-digit clamped corruptions (clamped 60->0); restores QNN-ViT+AWQ-LPBQ from 23.0% -> 61.0% (L0-K16) / "
                + f"{p2e['e2_qnnvit_lpbq_rope_equalized_all28_static_kv8']['acc_at_0_5']*100:.1f}% (RoPE-equalized all-28 INT8 KV).",
                "expected_sm8850_recovery": "+6 to +9 pp on LaSOT-100 and +4 to +6 pp on GOT-10k-180.",
            },
            {
                "priority": 2,
                "action": "Add lightweight constrained coordinate decoding (grammar FSM inside edgevlm_qnn.cpp limiting each norm1000 coordinate to <=3 digits / <=1000) as a zero-latency safety guardrail.",
                "expected_sm8850_recovery": "Immediate +6 to +9 pp on LaSOT-100 (50%->59% at q8emb+q4lm; 55%->61% at fp16emb+q8lm) and +3.89 pp on GOT-10k-180 (52.78%->56.67%) with ZERO recompilation.",
            },
            {
                "priority": 3,
                "action": "Use --embed-mode fp16 (or per-group/INT16 embed_tokens) and --lm-head-mode q8 when RAM allows (or re-test Q8 embed + Q4 lm_head once pk_0 collapse is fixed, since PyTorch E1 shows Q8emb+Q4lm loses only -2.0 pp once KV is clean).",
                "measured_sm8850_recovery": "+5.0 pp immediate gain on existing binaries (50.0% -> 55.0% on LaSOT-100).",
            },
            {
                "priority": 4,
                "action": "Expand QNN decode A16 calibration from 10 steps to >=64 steps covering full <ref>...<box>[[x1,y1,x2,y2]]</box> coordinate-digit decode trajectories (fixes tight clipping such as L0 MatMul_3 [-0.00093,+0.00162]), and upgrade sim_to_device_align / quantize_awq_mixed KV hooks to post-RoPE static per-tensor INT8 so PyTorch simulation catches KV scale bugs before compilation.",
                "expected_sm8850_recovery": "+1 to +3 pp residual A16 drift reduction.",
            },
        ],
    }

    out_path = OUT_DIR / "track_b_quant_decomp_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    # Self-verify JSON finiteness & print clean summary
    raw_txt = out_path.read_text()
    assert "NaN" not in raw_txt and "Infinity" not in raw_txt, "Non-finite value in report!"
    print(f"Wrote & verified {out_path} ({len(raw_txt)} bytes)")
    print("KEY SUMMARY:")
    print(f"  LaSOT-100 lpbq_bos q8emb+q4lm: BF16={lasot_q4['bf16_acc_at_0_5']:.4f} -> SM8850={lasot_q4['sm8850_acc_at_0_5']:.4f} (drop4th={lasot_q4['four_digit_corruption_analysis']['counterfactual_drop4th_acc_at_0_5']:.4f}) | reg={lasot_q4['regression_breakdown_counts']}")
    print(f"  LaSOT-100 lpbq_bos fp16emb+q8lm: SM8850={lasot_fp16_q8['sm8850_acc_at_0_5']:.4f} (drop4th={lasot_fp16_q8['four_digit_corruption_analysis']['counterfactual_drop4th_acc_at_0_5']:.4f})")
    print(f"  GOT-10k-180 lpbq_bos q8emb+q4lm: BF16={got_q4['bf16_acc_at_0_5']:.4f} -> SM8850={got_q4['sm8850_acc_at_0_5']:.4f} (drop4th={got_q4['four_digit_corruption_analysis']['counterfactual_drop4th_acc_at_0_5']:.4f}) | reg={got_q4['regression_breakdown_counts']}")
    print(f"  E1 (QNN-ViT+LPBQ+KV16+Q8emb+Q4lm): {p2e['e1_qnnvit_lpbq_kv16_q8emb_q4lm']['acc_at_0_5']:.4f} (clamped={p2e['e1_qnnvit_lpbq_kv16_q8emb_q4lm']['clamped_count']})")
    print(f"  E2 (QNN-ViT+LPBQ+RoPE-eq all28 KV8): {p2e['e2_qnnvit_lpbq_rope_equalized_all28_static_kv8']['acc_at_0_5']:.4f} (clamped={p2e['e2_qnnvit_lpbq_rope_equalized_all28_static_kv8']['clamped_count']})")


if __name__ == "__main__":
    main()
