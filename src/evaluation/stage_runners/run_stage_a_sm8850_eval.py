#!/usr/bin/env python3
"""Stage A Opt #1 SM8850 Hardware A/B Evaluator for tb256 LPBQ+BOS+RoPE-QKEq."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

PROJ = Path(__file__).resolve().parents[3]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
from src.common.referring_utils import compute_iou, parse_bbox_norm1000_detailed
from src.evaluation import GOT10K_VAL_ROOT, WORKSPACE_ROOT

ROOT = WORKSPACE_ROOT
V2_RES = ROOT / "results/v2_tests"
OUT_DIR = ROOT / "results/v3_opt/opt1_tb256_qkeq"
ADB_SERIAL = os.environ.get("ADB_SERIAL", "")
REMOTE_RT = "/data/local/tmp/edgevlm_e2e_v3"
BINS_SUBDIR = "qnn_bins_tb256_qkeq"


def raw_nums(txt: str) -> list[int] | None:
    m = re.search(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", txt or "")
    return [int(x) for x in m.groups()] if m else None


def run_adb_batch(
    remote_case_paths: list[str],
    embed_mode: str,
    lm_head_mode: str,
    max_new_tokens: int = 36,
    stop_string: str = "</box>",
    batch_size: int = 100,
) -> tuple[list[dict[str, Any]], float]:
    all_rows: list[dict[str, Any]] = []
    t0 = time.time()
    for start in range(0, len(remote_case_paths), batch_size):
        chunk = remote_case_paths[start : start + batch_size]
        cases_str = " ".join(chunk)
        cmd = [
            "adb", "-s", ADB_SERIAL, "shell",
            f'cd {REMOTE_RT} && LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. ./edgevlm_qnn . {cases_str} '
            f'--bins-subdir {BINS_SUBDIR} --embed-mode {embed_mode} --lm-head-mode {lm_head_mode} '
            f'--max-new-tokens {max_new_tokens} --stop-string "{stop_string}" --no-prompt-cache'
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise RuntimeError(f"adb failed ({p.returncode}): {p.stderr[-1500:]}")
        chunk_rows = []
        for line in p.stdout.splitlines():
            if line.startswith("E2E_CASE_RESULT:"):
                chunk_rows.append(json.loads(line.split("E2E_CASE_RESULT:", 1)[1].strip()))
        if len(chunk_rows) != len(chunk):
            raise RuntimeError(f"Expected {len(chunk)} rows, got {len(chunk_rows)}; stderr={p.stderr[-800:]}")
        all_rows.extend(chunk_rows)
    return all_rows, time.time() - t0


def eval_lasot100(embed_mode: str, lm_head_mode: str) -> dict[str, Any]:
    bf16 = {c["case_id"]: c for c in json.loads((V2_RES / "bf16_100_ref.json").read_text())["legacy"]["cases"]}
    remote_cases = [f"/data/local/tmp/edgevlm_e2e_v2/test_cases_100_legacy/case_{i}" for i in range(100)]
    rows, elapsed = run_adb_batch(remote_cases, embed_mode=embed_mode, lm_head_mode=lm_head_mode, max_new_tokens=36)

    bp = reg = rec = bf = clamped = over1000 = parsed = strict = 0
    trailing: dict[str, int] = {}
    ious_gt, ious_bf = [], []
    e2e_ms, tps, htp_tps, ttft_ms = [], [], [], []
    peak_rss = 0.0
    out_cases = []
    for idx, r in enumerate(rows):
        m = re.search(r"case_(\d+)$", r["case_dir"])
        cid = int(m.group(1))
        b = bf16[cid]
        txt = r.get("decoded_text", "")
        det = parse_bbox_norm1000_detailed(txt)
        box = det["bbox"]
        iou = compute_iou(box, b["gt_box"]) if box is not None else 0.0
        iou_b = compute_iou(box, b["bf16_ref_box"]) if (box is not None and b["bf16_ref_box"] is not None) else 0.0
        ious_gt.append(iou)
        if box is not None:
            parsed += 1
            ious_bf.append(iou_b)
        if det["strict_valid"]:
            strict += 1
        if det["clamped"]:
            clamped += 1
        rn = raw_nums(txt)
        if rn and any(v > 1000 for v in rn):
            over1000 += 1
            for v in rn:
                if v > 1000:
                    d = str(v)[-1]
                    trailing[d] = trailing.get(d, 0) + 1
        b_ok, d_ok = b["bf16_ref_iou"] >= 0.5, iou >= 0.5
        if b_ok and d_ok: bp += 1
        elif b_ok and not d_ok: reg += 1
        elif not b_ok and d_ok: rec += 1
        else: bf += 1
        if idx > 0:  # exclude warmup case_0 from latency averages
            e2e_ms.append(float(r.get("e2e_ms", 0.0)))
            tps.append(float(r.get("decode_tps", 0.0)))
            htp_tps.append(float(r.get("htp_only_decode_tps", 0.0)))
            ttft_ms.append(float(r.get("ttft_ms", 0.0)))
        peak_rss = max(peak_rss, float(r.get("peak_rss_mb", 0.0)))
        out_cases.append({
            "case_id": cid,
            "sequence": b["sequence"],
            "query": b["query"],
            "gt_box": b["gt_box"],
            "bf16_ref_box": b["bf16_ref_box"],
            "bf16_ref_iou": b["bf16_ref_iou"],
            "decoded_text": txt,
            "device_box": box,
            "device_iou_vs_gt": round(iou, 4),
            "device_iou_vs_bf16": round(iou_b, 4),
            "parse_clamped": bool(det["clamped"]),
            "parse_strict_valid": bool(det["strict_valid"]),
            "stopped_by": r.get("stopped_by"),
            "embed_mode": r.get("embed_mode"),
            "lm_head_mode": r.get("lm_head_mode"),
            "e2e_ms": r.get("e2e_ms"),
            "ttft_ms": r.get("ttft_ms"),
            "decode_tps": r.get("decode_tps"),
            "htp_only_decode_tps": r.get("htp_only_decode_tps"),
        })

    tag = f"lasot100_tb256_qkeq_{embed_mode}emb_{lm_head_mode}lm"
    res = {
        "config": tag,
        "bins_subdir": BINS_SUBDIR,
        "embed_mode": embed_mode,
        "lm_head_mode": lm_head_mode,
        "num_cases": 100,
        "elapsed_s": round(elapsed, 2),
        "acc_at_0_5": round((bp + rec) / 100.0, 4),
        "mean_iou_vs_gt": round(sum(ious_gt) / 100.0, 4),
        "mean_iou_vs_bf16": round(sum(ious_bf) / max(1, len(ious_bf)), 4),
        "parse_rate": round(parsed / 100.0, 4),
        "strict_parse_rate": round(strict / 100.0, 4),
        "clamped_count": clamped,
        "over1000_count": over1000,
        "spurious_trailing_digits": trailing,
        "confusion_vs_bf16": {"both_pass": bp, "bf16_pass_dev_fail": reg, "bf16_fail_dev_pass": rec, "both_fail": bf},
        "avg_e2e_ms": round(sum(e2e_ms) / max(1, len(e2e_ms)), 2),
        "avg_ttft_ms": round(sum(ttft_ms) / max(1, len(ttft_ms)), 2),
        "avg_decode_tps": round(sum(tps) / max(1, len(tps)), 2),
        "avg_htp_only_decode_tps": round(sum(htp_tps) / max(1, len(htp_tps)), 2),
        "peak_rss_mb": round(peak_rss, 2),
        "cases": out_cases,
    }
    (OUT_DIR / f"{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[{tag}] Acc@0.5={res['acc_at_0_5']:.4f} | mIoU={res['mean_iou_vs_gt']:.4f} | "
        f"parse={parsed}/100 (strict={strict}) | clamped={clamped} (>1000={over1000}, trail={trailing}) | "
        f"vsBF16={res['confusion_vs_bf16']} | e2e={res['avg_e2e_ms']:.0f}ms tps={res['avg_decode_tps']:.1f} rss={peak_rss:.1f}MB",
        flush=True,
    )
    return {k: v for k, v in res.items() if k != "cases"}


def eval_got10k180_frame0(embed_mode: str, lm_head_mode: str) -> tuple[dict[str, Any], Path]:
    manifest = json.loads((ROOT / "artifacts/e2e_vlm_sm8850_v2/got10k_val_cases/manifest.json").read_text())
    bf16_by = {r["sequence"]: r for r in json.loads((V2_RES / "got10k_val_init_only/bf16_frame0_init.json").read_text())["results"]}
    remote_cases = [f"/data/local/tmp/edgevlm_e2e_v2/got10k_val_cases/case_{i}" for i in range(len(manifest))]
    rows, elapsed = run_adb_batch(remote_cases, embed_mode=embed_mode, lm_head_mode=lm_head_mode, max_new_tokens=40, batch_size=90)

    bp = reg = rec = bf = clamped = over1000 = parsed = strict = 0
    trailing: dict[str, int] = {}
    ious_gt = []
    precomp_results = []
    e2e_ms, tps = [], []
    peak_rss = 0.0

    for idx, r in enumerate(rows):
        m = re.search(r"case_(\d+)$", r["case_dir"])
        cid = int(m.group(1))
        meta = manifest[cid]
        seq = meta["sequence"]
        x, y, w, h = [float(v) for v in meta["gt_xywh"]]
        with Image.open(meta["image_path"]) as im:
            iw, ih = im.size
        gt_norm = [x / iw * 1000.0, y / ih * 1000.0, (x + w) / iw * 1000.0, (y + h) / ih * 1000.0]

        txt = r.get("decoded_text", "")
        det = parse_bbox_norm1000_detailed(txt)
        box = det["bbox"]
        iou = compute_iou(box, gt_norm) if box is not None else 0.0
        ious_gt.append(iou)
        if box is not None: parsed += 1
        if det["strict_valid"]: strict += 1
        if det["clamped"]: clamped += 1
        rn = raw_nums(txt)
        if rn and any(v > 1000 for v in rn):
            over1000 += 1
            for v in rn:
                if v > 1000:
                    d = str(v)[-1]
                    trailing[d] = trailing.get(d, 0) + 1
        b_ok = float(bf16_by[seq]["frame0_iou"]) >= 0.5
        d_ok = iou >= 0.5
        if b_ok and d_ok: bp += 1
        elif b_ok and not d_ok: reg += 1
        elif not b_ok and d_ok: rec += 1
        else: bf += 1
        if idx > 0:
            e2e_ms.append(float(r.get("e2e_ms", 0.0)))
            tps.append(float(r.get("decode_tps", 0.0)))
        peak_rss = max(peak_rss, float(r.get("peak_rss_mb", 0.0)))

        r_metrics = dict(r)
        r_metrics["backend"] = "qnn:adb:batched"
        precomp_results.append({
            "sequence": seq,
            "query": meta["query"],
            "bbox_norm1000": box,
            "raw_text": txt,
            "latency_ms": float(r.get("e2e_ms", 0.0)),
            "metrics": r_metrics,
        })

    tag = f"got10k180_tb256_qkeq_{embed_mode}emb_{lm_head_mode}lm"
    init_json_path = OUT_DIR / f"{tag}_frame0_init.json"
    init_payload = {
        "backend": f"qnn:adb:{BINS_SUBDIR}:{lm_head_mode}_{embed_mode}_memhandle",
        "dataset": str(GOT10K_VAL_ROOT),
        "query_style": "object_motion",
        "bins_subdir": BINS_SUBDIR,
        "elapsed_seconds": round(elapsed, 2),
        "num_sequences": len(manifest),
        "parsed_count": parsed,
        "results": precomp_results,
    }
    init_json_path.write_text(json.dumps(init_payload, indent=2, ensure_ascii=False) + "\n")

    summary = {
        "config": tag,
        "embed_mode": embed_mode,
        "lm_head_mode": lm_head_mode,
        "num_sequences": len(manifest),
        "elapsed_s": round(elapsed, 2),
        "frame0_acc_at_0_5": round((bp + rec) / len(manifest), 4),
        "frame0_mean_iou": round(sum(ious_gt) / len(manifest), 4),
        "parse_rate": round(parsed / len(manifest), 4),
        "strict_parse_rate": round(strict / len(manifest), 4),
        "clamped_count": clamped,
        "over1000_count": over1000,
        "spurious_trailing_digits": trailing,
        "confusion_vs_bf16": {"both_pass": bp, "bf16_pass_dev_fail": reg, "bf16_fail_dev_pass": rec, "both_fail": bf},
        "avg_e2e_ms": round(sum(e2e_ms) / max(1, len(e2e_ms)), 2),
        "avg_decode_tps": round(sum(tps) / max(1, len(tps)), 2),
        "peak_rss_mb": round(peak_rss, 2),
        "init_json": str(init_json_path),
    }
    print(
        f"[{tag}] Frame0 Acc@0.5={summary['frame0_acc_at_0_5']:.4f} | mIoU={summary['frame0_mean_iou']:.4f} | "
        f"parse={parsed}/180 (strict={strict}) | clamped={clamped} (>1000={over1000}, trail={trailing}) | "
        f"vsBF16={summary['confusion_vs_bf16']} | e2e={summary['avg_e2e_ms']:.0f}ms tps={summary['avg_decode_tps']:.1f}",
        flush=True,
    )
    return summary, init_json_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lasot_res = {
        "fp16_embed__q8_lm_head": eval_lasot100("fp16", "q8"),
        "fp16_embed__q4_lm_head": eval_lasot100("fp16", "q4"),
        "q8_embed__q4_lm_head": eval_lasot100("q8", "q4"),
    }
    got_fp16_q8, _ = eval_got10k180_frame0("fp16", "q8")
    got_q8_q4, _ = eval_got10k180_frame0("q8", "q4")
    summary = {
        "stage": "Stage A: Controlled Opt #1 Proof on tb256 (Lossless RoPE Q/K-Norm Equalization + 8-Prompt/36-Step A16/KV Calib)",
        "bins_dir": str(ROOT / "artifacts/e2e_vlm_sm8850_v3/qnn_bins_tb256_qkeq"),
        "baseline_v2_ref": {
            "lasot100_bf16": {"acc_at_0_5": 0.62, "mean_iou": 0.5582, "clamped": 0},
            "lasot100_v2_lpbq_bos_q8emb_q4lm": {"acc_at_0_5": 0.50, "mean_iou": 0.4694, "clamped": 21},
            "lasot100_v2_lpbq_bos_fp16emb_q8lm": {"acc_at_0_5": 0.55, "mean_iou": 0.4833, "clamped": 18},
            "got10k180_bf16_frame0": {"acc_at_0_5": 0.6444, "mean_iou": 0.5935, "clamped": 0},
            "got10k180_v2_lpbq_bos_q8emb_q4lm_frame0": {"acc_at_0_5": 0.5278, "mean_iou": 0.4727, "clamped": 19, "ao_t1": 0.4975, "sr50_t1": 0.5642, "sr75_t1": 0.37},
        },
        "lasot100_tb256_qkeq": lasot_res,
        "got10k180_tb256_qkeq": {
            "fp16_embed__q8_lm_head": got_fp16_q8,
            "q8_embed__q4_lm_head": got_q8_q4,
        },
    }
    out_p = OUT_DIR / "opt1_tb256_qkeq_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSaved Stage A Opt #1 hardware A/B summary to {out_p}", flush=True)


if __name__ == "__main__":
    main()
