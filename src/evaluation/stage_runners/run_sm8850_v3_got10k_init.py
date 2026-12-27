#!/usr/bin/env python3
"""Run batched SM8850 v3 Frame-0 grounding on GOT-10k val 180 sequences (legacy & compact) and save precomputed JSONs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.evaluation import GOT10K_VAL_ROOT, WORKSPACE_ROOT

PARENT = WORKSPACE_ROOT

from src.common.referring_utils import OUTPUT_FORMAT_COMPACT, OUTPUT_FORMAT_LEGACY, parse_bbox_norm1000_detailed
from src.referring_sot.vlm_sot_pipeline import (
    QnnDeviceVLMBackend,
    compute_bounded_rect_iou,
    load_got10k_val_sequences,
    norm1000_to_xywh_pixel,
)

MODEL_V3 = PARENT / "models" / "finetuned" / "internvl3_5-2b-referring-v3-mlp1"
GOT10K_VAL = GOT10K_VAL_ROOT
ART_V3 = PARENT / "artifacts" / "e2e_vlm_sm8850_v3"
OUT_DIR = PARENT / "results" / "v3_opt" / "v3_sm8850"


def run_format(fmt: str, max_new_tokens: int, stop_string: str, cases_subdir: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seqs = load_got10k_val_sequences(GOT10K_VAL, query_style="object_motion")
    qnn = QnnDeviceVLMBackend(
        runtime_dir="/data/local/tmp/edgevlm_e2e_v3",
        tokenizer_dir=MODEL_V3,
        execution_mode="adb",
        token_budget=256,
        output_format=fmt,
        bins_subdir="qnn_bins_v3",
        max_new_tokens=max_new_tokens,
        stop_string=stop_string,
        threads=4,
        shared_buffer=True,
        lm_head_mode="q8",
        embed_mode="fp16",
        adb_serial=os.environ.get("ADB_SERIAL", ""),
    )
    cases_dir = ART_V3 / cases_subdir
    stdout_log = OUT_DIR / f"sm8850_v3_got10k_init_{fmt}.stdout.log"
    print(f"[got10k_init:{fmt}] Running 180-seq SM8850 batched Frame-0 (cases={cases_dir})...", flush=True)
    results_by_seq = qnn.ground_batch(
        sequences=seqs,
        cases_dir=cases_dir,
        remote_subdir=cases_subdir,
        batch_size=60,
        stdout_log_path=stdout_log,
        skip_push=True,
    )
    qnn.close()

    rows = []
    ious = []
    parsed_cnt = 0
    strict_cnt = 0
    clamped_cnt = 0
    for s in seqs:
        seq = s["sequence"]
        res = results_by_seq[seq]
        f0 = s["frames"][0]
        w, h = s["resolution"]
        p = parse_bbox_norm1000_detailed(res.raw_text)
        bbox = p["bbox"]
        if bbox is not None:
            parsed_cnt += 1
            if p["strict_valid"]:
                strict_cnt += 1
            if p["clamped"]:
                clamped_cnt += 1
            box_xywh = list(norm1000_to_xywh_pixel(bbox, w, h))
            iou = compute_bounded_rect_iou(box_xywh, f0["gt_xywh"], bound_wh=(w, h))
        else:
            box_xywh = [0.0, 0.0, 0.0, 0.0]
            iou = 0.0
        ious.append(iou)
        rows.append({
            "sequence": seq,
            "query": s["query"],
            "bbox_norm1000": bbox,
            "box_xywh": box_xywh,
            "raw_text": res.raw_text,
            "parsed": bbox is not None,
            "strict_valid": p["strict_valid"],
            "clamped": p["clamped"],
            "frame0_iou": round(iou, 4),
            "latency_ms": round(res.latency_ms, 2),
            "metrics": res.metrics,
        })

    n = len(rows)
    acc50 = sum(1 for x in ious if x >= 0.5) / n
    sr75 = sum(1 for x in ious if x > 0.75) / n
    miou = sum(ious) / n
    e2es = [r["latency_ms"] for r in rows[1:]]
    out_json = OUT_DIR / f"sm8850_v3_got10k_frame0_{fmt}.json"
    out_json.write_text(
        json.dumps(
            {
                "backend": "qnn:adb:qnn_bins_v3:fp16_embed+q8_lm_head:batched",
                "dataset": str(GOT10K_VAL),
                "query_style": "object_motion",
                "output_format": fmt,
                "max_new_tokens": max_new_tokens,
                "stop_string": stop_string,
                "num_sequences": n,
                "frame0_acc_at_0_5": round(acc50, 4),
                "frame0_sr75": round(sr75, 4),
                "frame0_mean_iou": round(miou, 4),
                "parse_rate": round(parsed_cnt / n, 4),
                "strict_parse_rate": round(strict_cnt / n, 4),
                "clamped_count": clamped_cnt,
                "avg_e2e_ms": round(sum(e2es) / len(e2es), 2),
                "results": rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[got10k_init:{fmt}] DONE: Acc@0.5={acc50*100:.2f}% | SR75={sr75*100:.2f}% | mIoU={miou:.4f} | "
        f"Parse={parsed_cnt}/{n} | Strict={strict_cnt}/{n} | Clamped={clamped_cnt} | "
        f"AvgE2E={sum(e2es)/len(e2es):.1f}ms -> {out_json}",
        flush=True,
    )


def main() -> None:
    run_format(OUTPUT_FORMAT_LEGACY, 40, "</box>", "got10k_val_cases_legacy")
    run_format(OUTPUT_FORMAT_COMPACT, 22, "]", "got10k_val_cases_compact")


if __name__ == "__main__":
    main()
