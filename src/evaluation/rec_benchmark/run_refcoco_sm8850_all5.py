#!/usr/bin/env python3
"""Stage & run all 5 deployed SM8850 hardware versions on exact RefCOCO val 200 samples."""

from __future__ import annotations

import collections
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.evaluation import WORKSPACE_ROOT

PARENT = WORKSPACE_ROOT

from src.common.paths import QAIRT_ROOT
from src.common.referring_utils import (
    OUTPUT_FORMAT_COMPACT,
    OUTPUT_FORMAT_LEGACY,
    compute_iou,
    load_jsonl,
    parse_bbox_norm1000_detailed,
)
from src.qnn_deploy.run_sm8850_e2e_benchmark import (
    bootstrap_mean_ci,
    parse_e2e_stdout_lines,
    prepare_benchmark_cases,
    summarize_distribution,
    wilson_score_interval,
)

ADB_SERIAL = "<SM8850_DEVICE_SERIAL_2>"
DEVICE_DIR = "/data/local/tmp/edgevlm_refcoco_v3"
DATA_200 = PARENT / "data" / "refcoco_eval" / "refcoco_val_200.jsonl"
ART_V1 = PARENT / "artifacts" / "e2e_vlm_sm8850"
ART_V2 = PARENT / "artifacts" / "e2e_vlm_sm8850_v2"
ART_V3 = PARENT / "artifacts" / "e2e_vlm_sm8850_v3"
OUT_DIR = PARENT / "results" / "v3_opt" / "refcoco_eval"
TOKENIZER_DIR = PARENT / "models" / "finetuned" / "internvl3_5-2b-referring-v3-mlp1"


def run_cmd(cmd: list[str], timeout: int = 1200) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )
    return proc


def adb(*args: str, timeout: int = 1200) -> subprocess.CompletedProcess:
    return run_cmd(["adb", "-s", ADB_SERIAL, *args], timeout=timeout)


def export_cases() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = load_jsonl(DATA_200)
    assert len(rows) == 200
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=True, use_fast=False, local_files_only=True)
    m_leg = prepare_benchmark_cases(
        dataset_path=DATA_200,
        cases_dir=ART_V3 / "refcoco_val_200_legacy",
        tokenizer_dir=TOKENIZER_DIR,
        output_format=OUTPUT_FORMAT_LEGACY,
        num_samples=200,
        seed=2481,
        sample_strategy="prefix",
        token_budget=256,
        tokenizer=tok,
    )
    m_cmp = prepare_benchmark_cases(
        dataset_path=DATA_200,
        cases_dir=ART_V3 / "refcoco_val_200_compact",
        tokenizer_dir=TOKENIZER_DIR,
        output_format=OUTPUT_FORMAT_COMPACT,
        num_samples=200,
        seed=2481,
        sample_strategy="prefix",
        token_budget=256,
        tokenizer=tok,
    )
    # Enrich manifest with exact pixel bbox + img_wh + area/crowding metadata
    for m_list, cdir in ((m_leg, ART_V3 / "refcoco_val_200_legacy"), (m_cmp, ART_V3 / "refcoco_val_200_compact")):
        for m, r in zip(m_list, rows):
            m["width"] = r["width"]
            m["height"] = r["height"]
            m["gt_box_pixel"] = r["bbox_xyxy_pixel"]
            m["gt_rel_area"] = r["gt_rel_area"]
            m["area_bucket"] = r["area_bucket"]
            m["same_cat_count"] = r["same_cat_count"]
            m["category"] = r["category"]
            m["image_id"] = r["image_id"]
        (cdir / "manifest.json").write_text(json.dumps(m_list, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[stage2] Exported 200 legacy + 200 compact RefCOCO cases into {ART_V3}", flush=True)
    return m_leg, m_cmp


def stage_device() -> None:
    print(f"[stage2] Staging QNN libs, runner, assets, 4 bin sets, and RefCOCO cases to {ADB_SERIAL}:{DEVICE_DIR}...", flush=True)
    adb("shell", f"mkdir -p {DEVICE_DIR}")

    # 1. Push QNN libs + runner
    qnn_libs = [
        QAIRT_ROOT / "lib" / "aarch64-android" / "libQnnHtp.so",
        QAIRT_ROOT / "lib" / "aarch64-android" / "libQnnHtpPrepare.so",
        QAIRT_ROOT / "lib" / "aarch64-android" / "libQnnHtpV81Stub.so",
        QAIRT_ROOT / "lib" / "aarch64-android" / "libQnnSystem.so",
        QAIRT_ROOT / "lib" / "hexagon-v81" / "unsigned" / "libQnnHtpV81Skel.so",
        ART_V3 / "bin" / "edgevlm_qnn",
    ]
    for p in qnn_libs:
        adb("push", str(p), f"{DEVICE_DIR}/{p.name}")
    adb("shell", f"chmod +x {DEVICE_DIR}/edgevlm_qnn")

    # 2. Fast tar-push bundles (each extracted cleanly and tar deleted immediately)
    bundles = [
        ("assets_tb256", ART_V2, "assets", "assets_tb256"),
        ("assets_v3", ART_V3, "assets", "assets_v3"),
        ("qnn_bins_plkv", ART_V1, "qnn_bins_plkv", "qnn_bins_plkv"),
        ("qnn_bins_lpbq_bos", ART_V2, "qnn_bins_lpbq_bos", "qnn_bins_lpbq_bos"),
        ("qnn_bins_tb256_qkeq", ART_V3, "qnn_bins_tb256_qkeq", "qnn_bins_tb256_qkeq"),
        ("qnn_bins_v3", ART_V3, "qnn_bins_v3", "qnn_bins_v3"),
        ("refcoco_val_200_legacy", ART_V3, "refcoco_val_200_legacy", "refcoco_val_200_legacy"),
        ("refcoco_val_200_compact", ART_V3, "refcoco_val_200_compact", "refcoco_val_200_compact"),
    ]
    for tag, src_parent, src_name, dst_name in bundles:
        # Check if dst_name already exists and is non-empty on device
        chk = adb("shell", f"ls {DEVICE_DIR}/{dst_name} 2>/dev/null | wc -l").stdout.strip()
        if chk.isdigit() and int(chk) >= 5:
            print(f"  [skip] {dst_name} already staged ({chk} entries)", flush=True)
            continue
        t0 = time.perf_counter()
        tar_host = Path(f"/tmp/refcoco_stage_{tag}.tar")
        run_cmd(["tar", "-cf", str(tar_host), "-C", str(src_parent), src_name], timeout=600)
        adb("push", str(tar_host), f"{DEVICE_DIR}/{tar_host.name}", timeout=600)
        tar_host.unlink(missing_ok=True)
        if src_name == dst_name:
            adb("shell", f"cd {DEVICE_DIR} && tar -xf {tar_host.name} && rm -f {tar_host.name}", timeout=600)
        else:
            adb("shell", f"cd {DEVICE_DIR} && rm -rf {dst_name} && tar -xf {tar_host.name} && mv {src_name} {dst_name} && rm -f {tar_host.name}", timeout=600)
        print(f"  [staged] {dst_name} in {time.perf_counter()-t0:.1f}s", flush=True)


def compute_pixel_iou(pred_norm1000: list[float] | None, gt_xyxy_pixel: list[float], img_w: int, img_h: int) -> float:
    if pred_norm1000 is None:
        return 0.0
    px1 = pred_norm1000[0] / 1000.0 * img_w
    py1 = pred_norm1000[1] / 1000.0 * img_h
    px2 = pred_norm1000[2] / 1000.0 * img_w
    py2 = pred_norm1000[3] / 1000.0 * img_h
    return compute_iou([px1, py1, px2, py2], gt_xyxy_pixel)


def run_hw_config(cfg: dict[str, Any], manifest: list[dict[str, Any]]) -> dict[str, Any]:
    name = cfg["name"]
    out_json = OUT_DIR / f"{name}.json"
    out_log = OUT_DIR / f"{name}.stdout.log"
    cases_subdir = cfg["cases_subdir"]
    batch_size = int(cfg.get("batch_size", 50))

    if out_json.exists():
        print(f"[stage2:{name}] [skip] {out_json} already exists", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    if out_log.exists():
        cached = parse_e2e_stdout_lines(out_log.read_text(encoding="utf-8"))
        if len(cached) == len(manifest):
            print(f"[stage2:{name}] [resume] Scoring {len(cached)} cases from existing {out_log.name}", flush=True)
            raw_items = cached
        else:
            raw_items = []
    else:
        raw_items = []

    if not raw_items:
        print(f"\n[stage2:{name}] Running {len(manifest)} RefCOCO cases on SM8850 ({ADB_SERIAL})...", flush=True)
        t0 = time.perf_counter()
        all_stdout: list[str] = []
        all_stderr: list[str] = []

        for start in range(0, len(manifest), batch_size):
            batch = manifest[start : start + batch_size]
            remote_dirs = [f"{DEVICE_DIR}/{cases_subdir}/case_{m['case_id']}" for m in batch]
            engine_args = [
                "./edgevlm_qnn",
                DEVICE_DIR,
                *remote_dirs,
                "--bins-subdir", cfg["bins_subdir"],
                "--assets-subdir", cfg["assets_subdir"],
                "--max-tokens", str(cfg["max_new_tokens"]),
                "--threads", str(cfg.get("threads", 4)),
                "--embed-mode", cfg["embed_mode"],
                "--lm-head-mode", cfg["lm_head_mode"],
            ]
            if cfg.get("bos_kv"):
                engine_args.extend(["--bos-kv", f"{DEVICE_DIR}/{cfg['bos_kv']}"])
            if cfg.get("stop_string"):
                engine_args.extend(["--stop-string", cfg["stop_string"]])
            if cfg.get("legacy_mode"):
                engine_args.append("--legacy-mode")
            if cfg.get("shared_buffer") is True:
                engine_args.append("--shared-buffer")
            elif cfg.get("shared_buffer") is False:
                engine_args.append("--no-shared-buffer")
            if cfg.get("coord_fsm"):
                engine_args.append("--coord-fsm")

            quoted = " ".join(shlex.quote(a) for a in engine_args)
            shell_cmd = (
                f"cd {shlex.quote(DEVICE_DIR)} && "
                f"LD_LIBRARY_PATH={shlex.quote(DEVICE_DIR)}:/system/lib64:/vendor/lib64 "
                f"ADSP_LIBRARY_PATH='{DEVICE_DIR};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp' "
                f"{quoted}"
            )
            proc = adb("shell", shell_cmd, timeout=900)
            all_stdout.append(proc.stdout)
            all_stderr.append(proc.stderr)
            items = parse_e2e_stdout_lines(proc.stdout)
            assert len(items) == len(batch), f"Expected {len(batch)} items, got {len(items)}"
            raw_items.extend(items)
            print(f"  [{name}] batch {start}..{start+len(batch)-1} done ({time.perf_counter()-t0:.1f}s)", flush=True)

        out_log.write_text("\n".join(all_stdout) + "\n--- STDERR ---\n" + "\n".join(all_stderr), encoding="utf-8")

    # Score all 200 items
    cases = []
    ious_px = []
    ious_n1000 = []
    parsed_cnt = strict_cnt = clamped_cnt = 0
    fmt_counts: collections.Counter[str] = collections.Counter()
    for m, item in zip(manifest, raw_items):
        text = str(item.get("decoded_text", ""))
        p = parse_bbox_norm1000_detailed(text)
        pred = p["bbox"]
        fmt_counts[str(p["format"] or "unparsed")] += 1
        if pred is not None:
            parsed_cnt += 1
            if p["strict_valid"]:
                strict_cnt += 1
            if p["clamped"]:
                clamped_cnt += 1
        iou_px = compute_pixel_iou(pred, m["gt_box_pixel"], m["width"], m["height"])
        iou_n = compute_iou(pred, m["gt_box"]) if pred is not None else 0.0
        ious_px.append(iou_px)
        ious_n1000.append(iou_n)
        cases.append({
            **item,
            "case_id": m["case_id"],
            "sequence": m["sequence"],
            "image_id": m["image_id"],
            "query": m["query"],
            "category": m["category"],
            "same_cat_count": m["same_cat_count"],
            "area_bucket": m["area_bucket"],
            "gt_box": m["gt_box"],
            "gt_box_pixel": m["gt_box_pixel"],
            "device_box": pred,
            "parse_format": p["format"],
            "parse_strict_valid": p["strict_valid"],
            "parse_clamped": p["clamped"],
            "device_iou_pixel": round(iou_px, 4),
            "device_iou_norm1000": round(iou_n, 4),
        })

    n = len(cases)
    acc50_px = sum(1 for x in ious_px if x >= 0.5)
    sr75_px = sum(1 for x in ious_px if x > 0.75)
    acc50_n = sum(1 for x in ious_n1000 if x >= 0.5)
    warm = cases[1:] if n > 1 else cases
    lms = [float(c.get("lm_head_avg_ms", 0.0)) for c in warm]
    e2es = [float(c.get("e2e_ms", 0.0)) for c in warm]
    decs = [float(c.get("decode_tps", 0.0)) for c in warm]
    htps = [float(c.get("htp_only_decode_tps", 0.0)) for c in warm]
    vits = [float(c.get("vit_ms", 0.0)) for c in warm]
    pres = [float(c.get("prefill_ms", 0.0)) for c in warm]
    ttfts = [float(c.get("ttft_ms", 0.0)) for c in warm]
    gtoks = [int(c.get("generated_tokens", 0)) for c in cases]
    rss_max = max(float(c.get("peak_rss_mb", 0.0)) for c in cases)

    summary = {
        "name": name,
        "label": cfg["label"],
        "device": f"SM8850 (canoe, HTP v81, soc_id=87, {ADB_SERIAL})",
        "bins_subdir": cfg["bins_subdir"],
        "assets_subdir": cfg["assets_subdir"],
        "bos_kv": cfg.get("bos_kv"),
        "output_format": cfg["output_format"],
        "max_new_tokens": cfg["max_new_tokens"],
        "stop_string": cfg.get("stop_string", ""),
        "embed_mode": cfg["embed_mode"],
        "lm_head_mode_arg": cfg["lm_head_mode"],
        "lm_head_mode_reported": cases[0].get("lm_head_mode"),
        "coord_fsm": bool(cfg.get("coord_fsm", False)),
        "legacy_mode": bool(cfg.get("legacy_mode", False)),
        "decoupled_bos_reported": cases[0].get("decoupled_bos"),
        "mem_mode_reported": cases[0].get("mem_mode"),
        "num_cases": n,
        "acc_at_0_5": round(acc50_px / n, 4),
        "acc_at_0_5_ci": wilson_score_interval(acc50_px, n, 0.95),
        "acc_at_0_5_norm1000": round(acc50_n / n, 4),
        "sr75": round(sr75_px / n, 4),
        "mean_iou": round(float(np.mean(ious_px)), 4),
        "mean_iou_ci": bootstrap_mean_ci(ious_px, 0.95, 2000, 2481),
        "parse_rate": round(parsed_cnt / n, 4),
        "strict_parse_rate": round(strict_cnt / n, 4),
        "clamped_count": clamped_cnt,
        "parse_format_counts": dict(sorted(fmt_counts.items())),
        "avg_vit_ms": round(float(np.mean(vits)), 2),
        "avg_prefill_ms": round(float(np.mean(pres)), 2),
        "avg_ttft_ms": round(float(np.mean(ttfts)), 2),
        "avg_lm_head_ms": round(float(np.mean(lms)), 4),
        "avg_decode_tps": round(float(np.mean(decs)), 2),
        "avg_htp_only_decode_tps": round(float(np.mean(htps)), 2),
        "avg_e2e_ms": round(float(np.mean(e2es)), 2),
        "p50_e2e_ms": round(float(np.percentile(e2es, 50)), 2),
        "p90_e2e_ms": round(float(np.percentile(e2es, 90)), 2),
        "avg_generated_tokens": round(float(np.mean(gtoks)), 2),
        "peak_rss_mb": round(rss_max, 2),
        "latency_breakdown": {
            "e2e_ms": summarize_distribution(e2es, 2),
            "decode_tps": summarize_distribution(decs, 2),
            "htp_only_decode_tps": summarize_distribution(htps, 2),
        },
        "cases": cases,
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[stage2:{name}] DONE: Acc@0.5={summary['acc_at_0_5']*100:.2f}% | mIoU={summary['mean_iou']:.4f} | "
        f"Parse={parsed_cnt}/{n} Strict={strict_cnt}/{n} Clamped={clamped_cnt} | "
        f"E2E={summary['avg_e2e_ms']:.1f}ms (p50={summary['p50_e2e_ms']:.1f}) | "
        f"Dec={summary['avg_decode_tps']:.2f} tok/s (HTP={summary['avg_htp_only_decode_tps']:.2f}) | "
        f"lm_head={summary['avg_lm_head_ms']:.4f}ms | RSS={rss_max:.1f}MB",
        flush=True,
    )
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_leg, m_cmp = export_cases()
    stage_device()

    configs = [
        {
            "name": "sm8850_v1_plkv_legacy",
            "label": "v1 plkv (168 W8, no decoupled BOS, legacy-mode, fp16+q8, Legacy)",
            "bins_subdir": "qnn_bins_plkv",
            "assets_subdir": "assets_tb256",
            "bos_kv": None,
            "cases_subdir": "refcoco_val_200_legacy",
            "output_format": OUTPUT_FORMAT_LEGACY,
            "max_new_tokens": 40,
            "stop_string": "</box>",
            "embed_mode": "fp16",
            "lm_head_mode": "q8",
            "legacy_mode": True,
            "shared_buffer": False,
        },
        {
            "name": "sm8850_v2_lpbq_bos_legacy",
            "label": "v2 lpbq_bos (175 W4-LPBQ/21 W8 + BOS, q8+q4, Legacy)",
            "bins_subdir": "qnn_bins_lpbq_bos",
            "assets_subdir": "assets_tb256",
            "bos_kv": "qnn_bins_lpbq_bos/bos_kv_fp32.bin",
            "cases_subdir": "refcoco_val_200_legacy",
            "output_format": OUTPUT_FORMAT_LEGACY,
            "max_new_tokens": 40,
            "stop_string": "</box>",
            "embed_mode": "q8",
            "lm_head_mode": "q4",
            "shared_buffer": True,
        },
        {
            "name": "sm8850_v2_lpbq_bos_compact",
            "label": "v2 lpbq_bos (175 W4-LPBQ/21 W8 + BOS, q8+q4, Compact 0-shot)",
            "bins_subdir": "qnn_bins_lpbq_bos",
            "assets_subdir": "assets_tb256",
            "bos_kv": "qnn_bins_lpbq_bos/bos_kv_fp32.bin",
            "cases_subdir": "refcoco_val_200_compact",
            "output_format": OUTPUT_FORMAT_COMPACT,
            "max_new_tokens": 22,
            "stop_string": "]",
            "embed_mode": "q8",
            "lm_head_mode": "q4",
            "shared_buffer": True,
        },
        {
            "name": "sm8850_opt1_tb256_qkeq_fp16q8_legacy",
            "label": "v2 + Opt#1 tb256_qkeq (RoPE Q/K-Eq, fp16+q8, Legacy)",
            "bins_subdir": "qnn_bins_tb256_qkeq",
            "assets_subdir": "assets_tb256",
            "bos_kv": "qnn_bins_tb256_qkeq/bos_kv_fp32.bin",
            "cases_subdir": "refcoco_val_200_legacy",
            "output_format": OUTPUT_FORMAT_LEGACY,
            "max_new_tokens": 40,
            "stop_string": "</box>",
            "embed_mode": "fp16",
            "lm_head_mode": "q8",
            "shared_buffer": True,
        },
        {
            "name": "sm8850_opt1_tb256_qkeq_q8q4_legacy",
            "label": "v2 + Opt#1 tb256_qkeq (RoPE Q/K-Eq, q8+q4, Legacy)",
            "bins_subdir": "qnn_bins_tb256_qkeq",
            "assets_subdir": "assets_tb256",
            "bos_kv": "qnn_bins_tb256_qkeq/bos_kv_fp32.bin",
            "cases_subdir": "refcoco_val_200_legacy",
            "output_format": OUTPUT_FORMAT_LEGACY,
            "max_new_tokens": 40,
            "stop_string": "</box>",
            "embed_mode": "q8",
            "lm_head_mode": "q4",
            "shared_buffer": True,
        },
        {
            "name": "sm8850_v3_q8_legacy",
            "label": "v3 (10k SFT + mlp1 + Q/K-Eq, fp16+q8, Legacy)",
            "bins_subdir": "qnn_bins_v3",
            "assets_subdir": "assets_v3",
            "bos_kv": "qnn_bins_v3/bos_kv_fp32.bin",
            "cases_subdir": "refcoco_val_200_legacy",
            "output_format": OUTPUT_FORMAT_LEGACY,
            "max_new_tokens": 40,
            "stop_string": "</box>",
            "embed_mode": "fp16",
            "lm_head_mode": "q8",
            "shared_buffer": True,
        },
        {
            "name": "sm8850_v3_q8_compact",
            "label": "v3 (10k SFT + mlp1 + Q/K-Eq, fp16+q8, Compact)",
            "bins_subdir": "qnn_bins_v3",
            "assets_subdir": "assets_v3",
            "bos_kv": "qnn_bins_v3/bos_kv_fp32.bin",
            "cases_subdir": "refcoco_val_200_compact",
            "output_format": OUTPUT_FORMAT_COMPACT,
            "max_new_tokens": 22,
            "stop_string": "]",
            "embed_mode": "fp16",
            "lm_head_mode": "q8",
            "shared_buffer": True,
        },
        {
            "name": "sm8850_v3_opt3_sub_compact",
            "label": "v3 + Opt#3 (16-row FP32 sub_compact, fp16_embed, Compact)",
            "bins_subdir": "qnn_bins_v3",
            "assets_subdir": "assets_v3",
            "bos_kv": "qnn_bins_v3/bos_kv_fp32.bin",
            "cases_subdir": "refcoco_val_200_compact",
            "output_format": OUTPUT_FORMAT_COMPACT,
            "max_new_tokens": 22,
            "stop_string": "]",
            "embed_mode": "fp16",
            "lm_head_mode": "sub_compact",
            "shared_buffer": True,
        },
        {
            "name": "sm8850_v3_opt3_sub_compact_fsm",
            "label": "v3 + Opt#3 (16-row FP32 sub_compact + --coord-fsm, fp16_embed, Compact)",
            "bins_subdir": "qnn_bins_v3",
            "assets_subdir": "assets_v3",
            "bos_kv": "qnn_bins_v3/bos_kv_fp32.bin",
            "cases_subdir": "refcoco_val_200_compact",
            "output_format": OUTPUT_FORMAT_COMPACT,
            "max_new_tokens": 22,
            "stop_string": "]",
            "embed_mode": "fp16",
            "lm_head_mode": "sub_compact",
            "coord_fsm": True,
            "shared_buffer": True,
        },
    ]

    for cfg in configs:
        manifest = m_leg if cfg["output_format"] == OUTPUT_FORMAT_LEGACY else m_cmp
        run_hw_config(cfg, manifest)

    print("\n[stage2] ALL 9 SM8850 HARDWARE CONFIGS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
