#!/usr/bin/env python3
"""Deploy and run the full 28-layer fine-tuned InternVL3.5-2B C++ QNN runner on SM8850 and evaluate Acc@0.5.

Upgraded for Issue #12 with:
  (a) Configurable `--num-samples` (default 100 from `data/referring/test.jsonl` with deterministic `--seed`,
      `0` = full test split, or `--num-samples 10` for quick smoke runs), plus statistical 95% confidence
      intervals (Wilson score for Acc@0.5 / parse rates, percentile bootstrap for Mean IoU) and full
      latency distributions (mean / std / p50 / p90 / p95).
  (b) Compact coordinate output mode (`--output-format compact` vs `legacy`): concise system/user prompt
      requesting `[x1,y1,x2,y2]`, tighter `--max-new-tokens` default (20 vs 36), and `--stop-string` early
      stopping coordinated with `cpp/edgevlm_qnn.cpp`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import shlex
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.paths import (
    ARTIFACTS_DIR,
    FINETUNED_MODEL_DIR,
    PROJECT_ROOT as ROOT,
    QAIRT_ROOT,
    RESULTS_DIR,
)
from src.common.referring_utils import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_STOP_STRINGS,
    OUTPUT_FORMAT_COMPACT,
    OUTPUT_FORMAT_LEGACY,
    VALID_OUTPUT_FORMATS,
    build_chat_prompt,
    build_referring_prompt,
    compute_iou,
    get_system_prompt,
    load_jsonl,
    parse_bbox_norm1000_detailed,
    preprocess_image,
)

OUT_ROOT = ARTIFACTS_DIR / "e2e_vlm_sm8850"
RES_DIR = RESULTS_DIR / "e2e_sm8850"
DEVICE_DIR = "/data/local/tmp/edgevlm_e2e_vlm"
DEFAULT_TOKEN_BUDGET = 256


# ---------------------------------------------------------------------------
# Statistical Confidence Intervals & Latency Distribution Helpers
# ---------------------------------------------------------------------------

def normal_z_value(confidence: float = 0.95) -> float:
    """Return two-sided standard normal z-quantile for the requested confidence level."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return float(statistics.NormalDist().inv_cdf(0.5 + confidence / 2.0))


def wilson_score_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute exact Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return {
            "estimate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "half_width": 0.0,
            "successes": 0,
            "total": 0,
            "confidence": confidence,
            "method": "wilson",
        }
    p_hat = successes / total
    z = normal_z_value(confidence)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat)) / total + z2 / (4.0 * total * total))
    ci_low = max(0.0, center - margin)
    ci_high = min(1.0, center + margin)
    return {
        "estimate": round(p_hat, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "half_width": round((ci_high - ci_low) * 0.5, 4),
        "successes": int(successes),
        "total": int(total),
        "confidence": confidence,
        "method": "wilson",
    }


def bootstrap_mean_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 2481,
) -> dict[str, Any]:
    """Compute deterministic percentile bootstrap confidence interval for a sample mean."""
    arr = np.asarray(list(values), dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "count": 0,
            "confidence": confidence,
            "n_bootstrap": n_bootstrap,
            "method": "bootstrap_percentile",
        }
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n == 1:
        return {
            "mean": round(mean_val, 4),
            "std": 0.0,
            "ci_low": round(mean_val, 4),
            "ci_high": round(mean_val, 4),
            "count": 1,
            "confidence": confidence,
            "n_bootstrap": n_bootstrap,
            "method": "bootstrap_percentile",
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) * 0.5
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    return {
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "count": int(n),
        "confidence": confidence,
        "n_bootstrap": int(n_bootstrap),
        "method": "bootstrap_percentile",
    }


def summarize_distribution(values: Sequence[float], decimals: int = 2) -> dict[str, float | int]:
    """Compute mean, std, min, p50, p90, p95, max summary for latency or token counts."""
    arr = np.asarray(list(values), dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    return {
        "count": int(n),
        "mean": round(float(np.mean(arr)), decimals),
        "std": round(float(np.std(arr, ddof=1)) if n > 1 else 0.0, decimals),
        "min": round(float(np.min(arr)), decimals),
        "p50": round(float(np.percentile(arr, 50)), decimals),
        "p90": round(float(np.percentile(arr, 90)), decimals),
        "p95": round(float(np.percentile(arr, 95)), decimals),
        "max": round(float(np.max(arr)), decimals),
    }


# ---------------------------------------------------------------------------
# Dataset / Test-Case Preparation & Device Deployment
# ---------------------------------------------------------------------------

def select_benchmark_rows(
    dataset_rows: list[dict[str, Any]],
    num_samples: int,
    seed: int = 2481,
    strategy: str = "shuffle",
) -> list[dict[str, Any]]:
    """Deterministically select `num_samples` rows (`0` = all) from dataset."""
    if num_samples <= 0 or num_samples >= len(dataset_rows):
        return list(dataset_rows)
    if strategy == "prefix":
        return list(dataset_rows[:num_samples])
    indices = list(range(len(dataset_rows)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    picked_indices = sorted(indices[:num_samples])
    return [dataset_rows[i] for i in picked_indices]


def prepare_benchmark_cases(
    dataset_path: Path,
    cases_dir: Path,
    tokenizer_dir: Path,
    output_format: str = OUTPUT_FORMAT_LEGACY,
    num_samples: int = 100,
    seed: int = 2481,
    sample_strategy: str = "shuffle",
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    legacy_ref_manifest: Path | None = None,
    tokenizer: Any | None = None,
) -> list[dict[str, Any]]:
    """Prepare `pixel_values.raw`, `prompt_ids.bin`, and `manifest.json` for `num_samples` cases."""
    rows = load_jsonl(dataset_path)
    selected = select_benchmark_rows(rows, num_samples=num_samples, seed=seed, strategy=sample_strategy)

    ref_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    if legacy_ref_manifest is not None and legacy_ref_manifest.exists():
        for m in json.loads(legacy_ref_manifest.read_text(encoding="utf-8")):
            ref_lookup[(str(m.get("sequence", "")), str(m.get("image_path", "")))] = m

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), trust_remote_code=True, use_fast=False, local_files_only=True
        )

    cases_dir.mkdir(parents=True, exist_ok=True)
    sys_prompt = get_system_prompt(output_format)
    manifest: list[dict[str, Any]] = []

    for idx, row in enumerate(selected):
        prompt_raw = (
            row["prompt"]
            if (output_format == OUTPUT_FORMAT_LEGACY and "prompt" in row)
            else build_referring_prompt(row["query"], output_format=output_format)
        )
        chat_prompt = build_chat_prompt(tokenizer, prompt_raw, token_budget, system_prompt=sys_prompt)
        prompt_ids = tokenizer(chat_prompt, return_tensors="pt").input_ids[0].tolist()
        px = preprocess_image(row["image_path"]).numpy().astype(np.float32)

        cdir = cases_dir / f"case_{idx}"
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "pixel_values.raw").write_bytes(px.tobytes())
        (cdir / "prompt_ids.bin").write_bytes(np.asarray(prompt_ids, dtype=np.int32).tobytes())

        ref = ref_lookup.get((str(row.get("sequence", "")), str(row.get("image_path", ""))))
        info = {
            "case_id": idx,
            "sequence": row["sequence"],
            "image_path": row["image_path"],
            "query": row["query"],
            "gt_box": row["bbox_xyxy_norm1000"],
            "prompt_len": len(prompt_ids),
            "output_format": output_format,
            "bf16_ref_text": ref.get("bf16_ref_text") if ref else None,
            "bf16_ref_box": ref.get("bf16_ref_box") if ref else None,
            "bf16_ref_iou": ref.get("bf16_ref_iou") if ref else None,
        }
        (cdir / "meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest.append(info)

    (cases_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def run_cmd(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
        )
    return proc


def _adb_prefix(adb_serial: str | None = None) -> list[str]:
    return ["adb", "-s", adb_serial] if adb_serial else ["adb"]


def push_if_needed(local_path: Path, remote_path: str, adb_serial: str | None = None) -> None:
    local_sz = local_path.stat().st_size
    chk = subprocess.run(
        _adb_prefix(adb_serial) + ["shell", f"stat -c %s {shlex.quote(remote_path)} 2>/dev/null || echo -1"],
        text=True,
        capture_output=True,
    )
    remote_sz = chk.stdout.strip()
    if remote_sz == str(local_sz):
        return
    run_cmd(_adb_prefix(adb_serial) + ["push", str(local_path), remote_path], timeout=300)


def deploy_to_device(
    push_qnn_bins: bool = True,
    skip_assets: bool = False,
    bins_subdir: str = "qnn_bins_plkv",
    cases_dir: Path | None = None,
    remote_cases_subdir: str = "test_cases",
    case_ids: Sequence[int] | None = None,
    adb_serial: str | None = None,
    out_root: Path | None = None,
    device_dir: str | None = None,
    runner_path: Path | None = None,
    bos_kv_path: Path | None = None,
    skip_runner: bool = False,
    skip_push_cases: bool = False,
) -> None:
    """Push runner, libs, assets, test cases, and QNN bins cleanly to SM8850 (safe on clean device)."""
    adb = _adb_prefix(adb_serial)
    active_out_root = out_root if out_root is not None else OUT_ROOT
    active_dev_dir = (device_dir or DEVICE_DIR).rstrip("/")

    # Fix clean-device bug: always create assets/ and cases/ dirs BEFORE pushing bos_kv_fp32.bin!
    run_cmd(
        adb
        + [
            "shell",
            f"mkdir -p {shlex.quote(active_dev_dir)}/{shlex.quote(bins_subdir)} "
            f"{shlex.quote(active_dev_dir)}/assets "
            f"{shlex.quote(active_dev_dir)}/{shlex.quote(remote_cases_subdir)}",
        ]
    )
    if not skip_runner:
        runner = runner_path if runner_path is not None else (active_out_root / "edgevlm_qnn")
        if not runner.exists() and (active_out_root / "bin" / "edgevlm_qnn").exists():
            runner = active_out_root / "bin" / "edgevlm_qnn"
        run_cmd(adb + ["push", str(runner), f"{active_dev_dir}/edgevlm_qnn"])
        run_cmd(adb + ["shell", f"chmod +x {shlex.quote(active_dev_dir)}/edgevlm_qnn"])

    bos_kv = bos_kv_path if bos_kv_path is not None else (active_out_root / "assets" / "bos_kv_fp32.bin")
    if bos_kv.exists():
        push_if_needed(bos_kv, f"{active_dev_dir}/assets/bos_kv_fp32.bin", adb_serial=adb_serial)

    if not skip_assets:
        lib_arm = QAIRT_ROOT / "lib" / "aarch64-android"
        dsp_v81 = QAIRT_ROOT / "lib" / "hexagon-v81" / "unsigned"
        for f in [
            lib_arm / "libQnnHtp.so",
            lib_arm / "libQnnHtpV81Stub.so",
            lib_arm / "libQnnHtpPrepare.so",
            lib_arm / "libQnnSystem.so",
            dsp_v81 / "libQnnHtpV81Skel.so",
        ]:
            if f.exists():
                push_if_needed(f, f"{active_dev_dir}/{f.name}", adb_serial=adb_serial)

        assets_dir = active_out_root / "assets"
        if assets_dir.is_dir():
            for f in sorted(assets_dir.iterdir()):
                if f.is_file():
                    if f.name == "bos_kv_fp32.bin" and bos_kv_path is not None:
                        continue
                    push_if_needed(f, f"{active_dev_dir}/assets/{f.name}", adb_serial=adb_serial)

    # Push active benchmark cases (using size check to avoid redundant pushes)
    if not skip_push_cases:
        src_cases = cases_dir if cases_dir is not None else (active_out_root / "test_cases")
        if case_ids is not None:
            cdirs = [src_cases / f"case_{cid}" for cid in case_ids]
        else:
            cdirs = sorted(src_cases.glob("case_*"))
        for cdir in cdirs:
            if not cdir.is_dir():
                continue
            remote_cdir = f"{active_dev_dir}/{remote_cases_subdir}/{cdir.name}"
            run_cmd(adb + ["shell", f"mkdir -p {shlex.quote(remote_cdir)}"])
            for fname in ("pixel_values.raw", "prompt_ids.bin"):
                fpath = cdir / fname
                if fpath.exists():
                    push_if_needed(fpath, f"{remote_cdir}/{fname}", adb_serial=adb_serial)

    if push_qnn_bins:
        run_cmd(
            adb
            + [
                "shell",
                f"if [ -f {active_dev_dir}/qnn_bins/vit_ft_w8a16_v81.bin ] && "
                f"[ ! -f {active_dev_dir}/{bins_subdir}/vit_ft_w8a16_v81.bin ]; "
                f"then cp {active_dev_dir}/qnn_bins/vit_ft_w8a16_v81.bin "
                f"{active_dev_dir}/{bins_subdir}/vit_ft_w8a16_v81.bin; fi",
            ]
        )
        for f in sorted((active_out_root / bins_subdir).glob("*.bin")):
            if f.name == "vit_ft_w8a16_v81.bin":
                push_if_needed(f, f"{active_dev_dir}/{bins_subdir}/{f.name}", adb_serial=adb_serial)
            else:
                print(f"Pushing {f.name} ({f.stat().st_size / (1024 * 1024):.1f} MB)...", flush=True)
                push_if_needed(f, f"{active_dev_dir}/{bins_subdir}/{f.name}", adb_serial=adb_serial)


def build_device_benchmark_cmd(
    device_dir: str,
    remote_case_dirs: Sequence[str],
    bins_subdir: str,
    max_new_tokens: int,
    threads: int = 6,
    stop_string: str | None = None,
    legacy_mode: bool = False,
    shared_buffer: bool | None = None,
    lm_head_mode: str | None = None,
    embed_mode: str | None = None,
    unified_vocab: bool = False,
    max_kv_len: int | None = None,
    prompt_cache: bool | None = None,
    prompt_cache_dir: str | None = None,
    coord_fsm: bool = False,
) -> str:
    """Build SM8850 `adb shell` command for `edgevlm_qnn` (aligned with C++ CLI contract)."""
    engine_args = [
        "./edgevlm_qnn",
        device_dir,
        *remote_case_dirs,
        "--bins-subdir",
        bins_subdir,
        "--max-tokens",
        str(int(max_new_tokens)),
        "--threads",
        str(int(threads)),
    ]
    if stop_string:
        engine_args.extend(["--stop-string", stop_string])
    if legacy_mode:
        engine_args.append("--legacy-mode")
    if shared_buffer is True:
        engine_args.append("--shared-buffer")
    elif shared_buffer is False:
        engine_args.append("--no-shared-buffer")
    if lm_head_mode:
        engine_args.extend(["--lm-head-mode", lm_head_mode])
    if embed_mode:
        engine_args.extend(["--embed-mode", embed_mode])
    if unified_vocab:
        engine_args.append("--unified-vocab")
    if max_kv_len is not None:
        engine_args.extend(["--max-kv-len", str(int(max_kv_len))])
    if prompt_cache is True:
        engine_args.append("--prompt-cache")
    elif prompt_cache is False:
        engine_args.append("--no-prompt-cache")
    if prompt_cache_dir:
        engine_args.extend(["--prompt-cache-dir", prompt_cache_dir])
    if coord_fsm:
        engine_args.append("--coord-fsm")

    quoted = " ".join(shlex.quote(a) for a in engine_args)
    return (
        f"cd {shlex.quote(device_dir)} && "
        f"LD_LIBRARY_PATH={shlex.quote(device_dir)}:/system/lib64:/vendor/lib64 "
        f"ADSP_LIBRARY_PATH='{device_dir};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp' "
        f"{quoted}"
    )


def parse_e2e_stdout_lines(stdout: str) -> list[dict[str, Any]]:
    """Parse all `E2E_CASE_RESULT:` JSON lines from `edgevlm_qnn` stdout."""
    items = []
    for line in stdout.splitlines():
        if line.startswith("E2E_CASE_RESULT:"):
            items.append(json.loads(line.split("E2E_CASE_RESULT:", 1)[1].strip()))
    return items


def infer_default_model_label(out_root: Path, output_format: str) -> str:
    """Build an honest model label reflecting the actual compiled QNN quantization metadata."""
    compile_summary = out_root / "compile_plkv_summary.json"
    quant_desc = "28L 4-shard Mixed W4/W8 + INT8 KV"
    if compile_summary.exists():
        try:
            data = json.loads(compile_summary.read_text(encoding="utf-8"))
            shards = data.get("shards", [])
            w8_cnt = sum(int(s.get("overrides", {}).get("w8_matmul_overrides", 0)) for s in shards)
            total_linears = len(shards) * 7 * 7
            w4_cnt = max(0, total_linears - w8_cnt)
            if total_linears > 0:
                quant_desc = f"28L 4-shard Mixed ({w4_cnt} W4 / {w8_cnt} W8) + INT8 KV"
        except Exception:
            pass
    return f"InternVL3.5-2B Referring Fine-Tuned (256-Token, {quant_desc}, format={output_format})"


def evaluate_benchmark_results(
    raw_items: Sequence[dict[str, Any]],
    manifest: Sequence[dict[str, Any]],
    output_format: str = OUTPUT_FORMAT_LEGACY,
    max_new_tokens: int = 36,
    stop_string: str | None = None,
    seed: int = 2481,
    ci_level: float = 0.95,
    bootstrap_iters: int = 2000,
    model_label: str | None = None,
    exclude_warmup_first: bool = True,
) -> dict[str, Any]:
    """Evaluate SM8850 C++ runner outputs against ground truth with Wilson/bootstrap CIs & percentiles."""
    manifest_by_id = {int(m["case_id"]): m for m in manifest}
    rows: list[dict[str, Any]] = []
    format_counts: dict[str, int] = collections.defaultdict(int)

    for raw in raw_items:
        item = dict(raw)
        cid = int(Path(str(item["case_dir"])).name.split("_")[-1])
        ref = manifest_by_id[cid]
        parsed = parse_bbox_norm1000_detailed(item.get("decoded_text", ""))
        pred_box = parsed["bbox"]
        iou_gt = compute_iou(pred_box, ref["gt_box"]) if pred_box is not None else 0.0
        bf16_box = ref.get("bf16_ref_box")
        iou_ref = compute_iou(pred_box, bf16_box) if (pred_box is not None and bf16_box is not None) else None

        if parsed["format"] is not None:
            format_counts[str(parsed["format"])] += 1
        else:
            format_counts["unparsed"] += 1

        item["case_id"] = cid
        item["sequence"] = ref["sequence"]
        item["query"] = ref["query"]
        item["gt_box"] = ref["gt_box"]
        item["bf16_ref_box"] = bf16_box
        item["bf16_ref_iou"] = ref.get("bf16_ref_iou")
        item["device_box"] = pred_box
        item["parse_format"] = parsed["format"]
        item["parse_strict_valid"] = parsed["strict_valid"]
        item["parse_clamped"] = parsed["clamped"]
        item["device_iou_vs_gt"] = round(iou_gt, 4)
        item["device_iou_vs_bf16"] = round(iou_ref, 4) if iou_ref is not None else None
        rows.append(item)

    if not rows:
        raise RuntimeError("No E2E_CASE_RESULT items supplied to evaluate_benchmark_results!")

    n = len(rows)
    perf_rows = rows[1:] if (exclude_warmup_first and n > 1) else rows

    acc_hits = sum(1 for r in rows if r["device_iou_vs_gt"] >= 0.5)
    parse_hits = sum(1 for r in rows if r["device_box"] is not None)
    strict_hits = sum(1 for r in rows if r["parse_strict_valid"])
    clamped_hits = sum(1 for r in rows if r["parse_clamped"])

    gt_ious = [float(r["device_iou_vs_gt"]) for r in rows]
    bf16_ref_ious = [float(r["bf16_ref_iou"]) for r in rows if r["bf16_ref_iou"] is not None]
    vs_bf16_ious = [float(r["device_iou_vs_bf16"]) for r in rows if r["device_iou_vs_bf16"] is not None]

    decode_shares = [
        float(r["decode_total_ms"]) / max(float(r["e2e_ms"]), 1e-6)
        for r in perf_rows
        if "decode_total_ms" in r and "e2e_ms" in r
    ]
    gen_tokens = [int(r.get("generated_tokens", 0)) for r in rows]
    prompt_lens = [int(r.get("prompt_len", 0)) for r in rows]

    acc_ci = wilson_score_interval(acc_hits, n, confidence=ci_level)
    parse_ci = wilson_score_interval(parse_hits, n, confidence=ci_level)
    strict_parse_ci = wilson_score_interval(strict_hits, n, confidence=ci_level)
    iou_gt_ci = bootstrap_mean_ci(gt_ious, confidence=ci_level, n_bootstrap=bootstrap_iters, seed=seed)
    iou_bf16_ci = (
        bootstrap_mean_ci(vs_bf16_ious, confidence=ci_level, n_bootstrap=bootstrap_iters, seed=seed)
        if vs_bf16_ious
        else None
    )

    latency_breakdown = {
        "warmup_excluded": bool(exclude_warmup_first and n > 1),
        "vit_ms": summarize_distribution([float(r["vit_ms"]) for r in perf_rows]),
        "prefill_ms": summarize_distribution([float(r["prefill_ms"]) for r in perf_rows]),
        "ttft_ms": summarize_distribution([float(r["ttft_ms"]) for r in perf_rows]),
        "decode_total_ms": summarize_distribution([float(r.get("decode_total_ms", 0.0)) for r in perf_rows]),
        "lm_head_avg_ms": summarize_distribution([float(r["lm_head_avg_ms"]) for r in perf_rows]),
        "e2e_ms": summarize_distribution([float(r["e2e_ms"]) for r in perf_rows]),
        "decode_tps": summarize_distribution([float(r["decode_tps"]) for r in perf_rows]),
        "htp_only_decode_tps": summarize_distribution([float(r["htp_only_decode_tps"]) for r in perf_rows]),
    }

    token_stats = {
        "prompt_len": summarize_distribution(prompt_lens, decimals=2),
        "generated_tokens": summarize_distribution(gen_tokens, decimals=2),
        "avg_decode_latency_share": round(float(np.mean(decode_shares)), 4) if decode_shares else 0.0,
    }

    summary = {
        "device": "SM8850 (canoe, HTP v81, soc_id=87)",
        "model": model_label or infer_default_model_label(OUT_ROOT, output_format),
        "output_format": output_format,
        "max_new_tokens": int(max_new_tokens),
        "stop_string": stop_string or "",
        "seed": int(seed),
        "num_cases": n,
        "bf16_ref_num_cases": len(bf16_ref_ious),
        "bf16_ref_acc_at_0_5": (
            round(sum(1 for x in bf16_ref_ious if x >= 0.5) / len(bf16_ref_ious), 4)
            if bf16_ref_ious
            else None
        ),
        "sm8850_device_acc_at_0_5": acc_ci["estimate"],
        "sm8850_acc_at_0_5_ci": acc_ci,
        "sm8850_parse_rate": parse_ci["estimate"],
        "sm8850_parse_rate_ci": parse_ci,
        "sm8850_strict_parse_rate": strict_parse_ci["estimate"],
        "sm8850_strict_parse_rate_ci": strict_parse_ci,
        "sm8850_clamped_count": int(clamped_hits),
        "parse_format_counts": dict(format_counts),
        "sm8850_mean_iou_vs_gt": iou_gt_ci["mean"],
        "sm8850_mean_iou_vs_gt_ci": iou_gt_ci,
        "sm8850_mean_iou_vs_bf16": iou_bf16_ci["mean"] if iou_bf16_ci else None,
        "sm8850_mean_iou_vs_bf16_ci": iou_bf16_ci,
        "avg_vit_ms": latency_breakdown["vit_ms"]["mean"],
        "avg_prefill_ms": latency_breakdown["prefill_ms"]["mean"],
        "avg_ttft_ms": latency_breakdown["ttft_ms"]["mean"],
        "avg_decode_tps": latency_breakdown["decode_tps"]["mean"],
        "avg_htp_only_decode_tps": latency_breakdown["htp_only_decode_tps"]["mean"],
        "avg_lm_head_ms": latency_breakdown["lm_head_avg_ms"]["mean"],
        "avg_e2e_ms": latency_breakdown["e2e_ms"]["mean"],
        "p50_e2e_ms": latency_breakdown["e2e_ms"]["p50"],
        "p90_e2e_ms": latency_breakdown["e2e_ms"]["p90"],
        "avg_generated_tokens": token_stats["generated_tokens"]["mean"],
        "avg_decode_latency_share": token_stats["avg_decode_latency_share"],
        "peak_rss_mb": max(float(r["peak_rss_mb"]) for r in rows),
        "peak_rss_gb": round(max(float(r["peak_rss_mb"]) for r in rows) / 1024.0, 3),
        "latency_breakdown": latency_breakdown,
        "token_stats": token_stats,
        "cases": rows,
    }
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deploy and benchmark 28-layer InternVL3.5-2B C++ QNN runner on SM8850 "
        "with configurable sample size, compact/legacy output modes, and 95% CI statistics."
    )
    parser.add_argument("--prep-only", action="store_true", help="Pre-push libs, runner, assets, and cases only.")
    parser.add_argument("--skip-assets", action="store_true", help="Skip pushing QNN shared libs and CPU assets.")
    parser.add_argument("--skip-qnn-bins", action="store_true", help="Skip pushing QNN HTP context binaries.")
    parser.add_argument("--skip-runner", action="store_true", help="Skip pushing edgevlm_qnn binary.")
    parser.add_argument("--skip-push-cases", action="store_true", help="Skip pushing test_cases (already staged on device).")
    parser.add_argument("--out-root", type=str, default=str(OUT_ROOT), help="Host artifacts root directory.")
    parser.add_argument("--device-dir", type=str, default=DEVICE_DIR, help="On-device runtime directory.")
    parser.add_argument("--results-dir", type=str, default=str(RES_DIR), help="Host output directory for logs/reports.")
    parser.add_argument("--runner-path", type=str, default="", help="Optional explicit path to edgevlm_qnn binary.")
    parser.add_argument("--bos-kv-path", type=str, default="", help="Optional explicit path to bos_kv_fp32.bin.")
    parser.add_argument("--cases-dir", type=str, default="", help="Optional pre-prepared host test cases directory containing manifest.json.")
    parser.add_argument("--remote-cases-subdir", type=str, default="", help="Optional remote subdir under --device-dir for test cases.")
    parser.add_argument("--bins-subdir", type=str, default="qnn_bins_plkv")
    parser.add_argument(
        "--output-format",
        type=str,
        default=OUTPUT_FORMAT_LEGACY,
        choices=list(VALID_OUTPUT_FORMATS),
        help="Prompt/output format: 'legacy' (<ref>...</ref><box>[[...]]</box>) or 'compact' ([x1,y1,x2,y2]).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of test samples to benchmark (default 100; 0 = all in test.jsonl; 10 = quick smoke mode).",
    )
    parser.add_argument("--seed", type=int, default=2481, help="Deterministic sampling & bootstrap RNG seed.")
    parser.add_argument(
        "--sample-strategy",
        type=str,
        default="shuffle",
        choices=["shuffle", "prefix"],
        help="How to subsample test.jsonl when 0 < num-samples < len(test.jsonl).",
    )
    parser.add_argument(
        "--reuse-existing-manifest",
        action="store_true",
        default=False,
        help="Reuse existing artifacts/e2e_vlm_sm8850/test_cases/manifest.json without regenerating cases.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(ROOT / "data" / "referring" / "test.jsonl"),
        help="Path to referring test JSONL (default: data/referring/test.jsonl, 120 samples).",
    )
    parser.add_argument("--tokenizer-dir", type=str, default=str(FINETUNED_MODEL_DIR))
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument(
        "--max-new-tokens",
        "--max-tokens",
        dest="max_new_tokens",
        type=int,
        default=None,
        help="Max generated tokens (default: 20 for compact, 36 for legacy).",
    )
    parser.add_argument(
        "--stop-string",
        type=str,
        default=None,
        help="Early stop substring passed to edgevlm_qnn (default: ']' in compact mode, disabled in legacy; pass '' to disable).",
    )
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=50, help="Cases per adb edgevlm_qnn invocation.")
    parser.add_argument("--ci-level", type=float, default=0.95)
    parser.add_argument("--bootstrap-iters", type=int, default=2000)
    parser.add_argument("--model-label", type=str, default=None)
    parser.add_argument("--adb-serial", type=str, default=None)

    # Pass-through C++ engine optimization flags (Issue #5–#9)
    parser.add_argument("--legacy-mode", action="store_true", default=False)
    parser.add_argument("--shared-buffer", dest="shared_buffer", action="store_true", default=None)
    parser.add_argument("--no-shared-buffer", dest="shared_buffer", action="store_false")
    parser.add_argument("--lm-head-mode", type=str, default=None, choices=["auto", "q8", "q4", "sub_compact"])
    parser.add_argument("--coord-fsm", action="store_true", default=False, help="Enable compact coordinate grammar FSM in sub_compact mode.")
    parser.add_argument("--embed-mode", type=str, default=None, choices=["auto", "fp16", "q8", "unified"])
    parser.add_argument("--unified-vocab", action="store_true", default=False)
    parser.add_argument("--max-kv-len", type=int, default=None)
    parser.add_argument("--prompt-cache", dest="prompt_cache", action="store_true", default=None)
    parser.add_argument("--no-prompt-cache", dest="prompt_cache", action="store_false")
    parser.add_argument("--prompt-cache-dir", type=str, default=None)

    # Offline evaluation mode (no adb needed)
    parser.add_argument(
        "--offline-eval-log",
        type=str,
        default="",
        help="Optional path to saved edgevlm_qnn stdout log to score offline without running adb.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="",
        help="Optional manifest.json path for --offline-eval-log.",
    )
    parser.add_argument("--report-path", type=str, default="")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    max_new_tokens = (
        int(args.max_new_tokens)
        if args.max_new_tokens is not None
        else DEFAULT_MAX_NEW_TOKENS[args.output_format]
    )
    if args.stop_string is None:
        stop_string = DEFAULT_STOP_STRINGS[OUTPUT_FORMAT_COMPACT] if args.output_format == OUTPUT_FORMAT_COMPACT else ""
    else:
        stop_string = args.stop_string

    out_root = Path(args.out_root)
    device_dir = args.device_dir.rstrip("/")
    res_dir = Path(args.results_dir)
    runner_path = Path(args.runner_path) if args.runner_path else None
    bos_kv_path = Path(args.bos_kv_path) if args.bos_kv_path else None

    res_dir.mkdir(parents=True, exist_ok=True)

    # Offline log analysis path (zero adb dependency)
    if args.offline_eval_log:
        manifest_path = Path(args.manifest) if args.manifest else (out_root / "test_cases" / "manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_items = parse_e2e_stdout_lines(Path(args.offline_eval_log).read_text(encoding="utf-8"))
        summary = evaluate_benchmark_results(
            raw_items=raw_items,
            manifest=manifest,
            output_format=args.output_format,
            max_new_tokens=max_new_tokens,
            stop_string=stop_string,
            seed=args.seed,
            ci_level=args.ci_level,
            bootstrap_iters=args.bootstrap_iters,
            model_label=args.model_label,
        )
        out_report = Path(args.report_path) if args.report_path else (res_dir / f"sm8850_e2e_report_{args.output_format}_offline.json")
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("SM8850_E2E_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2), flush=True)
        return

    # Resolve or prepare test cases for the requested --output-format and --num-samples
    default_manifest_path = out_root / "test_cases" / "manifest.json"
    if args.cases_dir:
        cases_dir = Path(args.cases_dir)
        remote_cases_subdir = args.remote_cases_subdir or cases_dir.name
        manifest_file = cases_dir / "manifest.json"
        if not manifest_file.exists():
            raise FileNotFoundError(f"Expected manifest.json in --cases-dir: {manifest_file}")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if args.num_samples > 0:
            manifest = manifest[: args.num_samples]
    else:
        use_existing = (
            args.reuse_existing_manifest
            or (
                args.output_format == OUTPUT_FORMAT_LEGACY
                and default_manifest_path.exists()
                and args.num_samples > 0
                and args.num_samples <= len(json.loads(default_manifest_path.read_text(encoding="utf-8")))
                and args.sample_strategy == "prefix"
            )
        )

        if use_existing and default_manifest_path.exists():
            cases_dir = out_root / "test_cases"
            remote_cases_subdir = args.remote_cases_subdir or "test_cases"
            manifest = json.loads(default_manifest_path.read_text(encoding="utf-8"))
            if args.num_samples > 0:
                manifest = manifest[: args.num_samples]
        else:
            n_tag = f"n{args.num_samples}" if args.num_samples > 0 else "all"
            remote_cases_subdir = args.remote_cases_subdir or f"test_cases_{args.output_format}_{n_tag}_s{args.seed}"
            cases_dir = out_root / remote_cases_subdir
            print(
                f"Preparing {args.num_samples or 'all'} referring test cases "
                f"(format={args.output_format}, seed={args.seed}, dir={cases_dir})...",
                flush=True,
            )
            manifest = prepare_benchmark_cases(
                dataset_path=Path(args.dataset),
                cases_dir=cases_dir,
                tokenizer_dir=Path(args.tokenizer_dir),
                output_format=args.output_format,
                num_samples=args.num_samples,
                seed=args.seed,
                sample_strategy=args.sample_strategy,
                token_budget=args.token_budget,
                legacy_ref_manifest=default_manifest_path if default_manifest_path.exists() else None,
            )

    case_ids = [int(m["case_id"]) for m in manifest]

    if args.prep_only:
        print(f"Pre-pushing QNN libs, C++ runner, CPU assets, and {len(manifest)} cases to SM8850 ({device_dir})...", flush=True)
        deploy_to_device(
            push_qnn_bins=False,
            skip_assets=args.skip_assets,
            bins_subdir=args.bins_subdir,
            cases_dir=cases_dir,
            remote_cases_subdir=remote_cases_subdir,
            case_ids=case_ids,
            adb_serial=args.adb_serial,
            out_root=out_root,
            device_dir=device_dir,
            runner_path=runner_path,
            bos_kv_path=bos_kv_path,
            skip_runner=args.skip_runner,
            skip_push_cases=args.skip_push_cases,
        )
        print("PRE_PUSH_DONE", flush=True)
        return

    print(
        f"Deploying SM8850 E2E HTP binaries ({args.bins_subdir}) & {len(manifest)} cases "
        f"(device_dir={device_dir}, format={args.output_format}, max_new_tokens={max_new_tokens}, stop={stop_string!r})...",
        flush=True,
    )
    deploy_to_device(
        push_qnn_bins=not args.skip_qnn_bins,
        skip_assets=args.skip_assets,
        bins_subdir=args.bins_subdir,
        cases_dir=cases_dir,
        remote_cases_subdir=remote_cases_subdir,
        case_ids=case_ids,
        adb_serial=args.adb_serial,
        out_root=out_root,
        device_dir=device_dir,
        runner_path=runner_path,
        bos_kv_path=bos_kv_path,
        skip_runner=args.skip_runner,
        skip_push_cases=args.skip_push_cases,
    )

    batch_size = max(1, int(args.batch_size))
    all_stdout: list[str] = []
    all_stderr: list[str] = []
    raw_items: list[dict[str, Any]] = []

    print(
        f"Running native C++ 28-layer VLM on SM8850 across {len(manifest)} referring cases "
        f"(batch_size={batch_size})...",
        flush=True,
    )
    for start in range(0, len(manifest), batch_size):
        batch = manifest[start : start + batch_size]
        remote_dirs = [f"{device_dir}/{remote_cases_subdir}/case_{m['case_id']}" for m in batch]
        cmd = build_device_benchmark_cmd(
            device_dir=device_dir,
            remote_case_dirs=remote_dirs,
            bins_subdir=args.bins_subdir,
            max_new_tokens=max_new_tokens,
            threads=args.threads,
            stop_string=stop_string,
            legacy_mode=args.legacy_mode,
            shared_buffer=args.shared_buffer,
            lm_head_mode=args.lm_head_mode,
            embed_mode=args.embed_mode,
            unified_vocab=args.unified_vocab,
            max_kv_len=args.max_kv_len,
            prompt_cache=args.prompt_cache,
            prompt_cache_dir=args.prompt_cache_dir,
            coord_fsm=args.coord_fsm,
        )
        proc = run_cmd(_adb_prefix(args.adb_serial) + ["shell", cmd], timeout=max(600, len(batch) * 30))
        all_stdout.append(proc.stdout)
        all_stderr.append(proc.stderr)
        print(proc.stderr, flush=True)
        raw_items.extend(parse_e2e_stdout_lines(proc.stdout))

    log_suffix = f"_{args.output_format}_n{len(manifest)}"
    out_report = (
        Path(args.report_path)
        if args.report_path
        else (res_dir / f"sm8850_e2e_report{log_suffix}.json")
    )
    out_report.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_report.with_suffix(".stdout.log") if args.report_path else (res_dir / f"device_stdout{log_suffix}.log")
    log_path.write_text(
        "\n".join(all_stdout) + "\n--- STDERR ---\n" + "\n".join(all_stderr),
        encoding="utf-8",
    )

    summary = evaluate_benchmark_results(
        raw_items=raw_items,
        manifest=manifest,
        output_format=args.output_format,
        max_new_tokens=max_new_tokens,
        stop_string=stop_string,
        seed=args.seed,
        ci_level=args.ci_level,
        bootstrap_iters=args.bootstrap_iters,
        model_label=args.model_label,
    )
    for item in summary["cases"]:
        print("SM8850_E2E_CASE:", json.dumps(item, ensure_ascii=False), flush=True)

    out_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SM8850_E2E_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
