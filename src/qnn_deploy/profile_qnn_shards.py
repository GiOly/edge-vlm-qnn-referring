#!/usr/bin/env python3
"""QNN static graph split compilation (ViT + real-weight LLM Prefill/Decode shards), INT8 KV cache, and SM8850 profiling."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.paths import (
    ANDROID_NDK_HOME,
    ARTIFACTS_DIR,
    BASE_MODEL_DIR,
    PROJECT_ROOT as ROOT,
    QAIRT_ROOT,
    RESULTS_DIR,
    materialize_htp_context_configs,
)
from src.common.qwen3_static_block import StaticQwen3Shard, compute_rope_cos_sin

NDK_CLANG = ANDROID_NDK_HOME / "toolchains" / "llvm" / "prebuilt" / "linux-x86_64" / "bin" / "aarch64-linux-android34-clang"
VISION_ONNX = ARTIFACTS_DIR / "e2e_vlm_sm8850" / "onnx" / "vision_ft" / "vision_encoder_ft.onnx"
SAFETENSORS = BASE_MODEL_DIR / "model.safetensors"
CONTEXT_CFG = ARTIFACTS_DIR / "qnn_profile" / "configs" / "ctx_v81_std.json"
DEVICE_DIR = "/data/local/tmp/edgevlm_qnn_profile"

MEASURE_RSS_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    struct timeval t0, t1;
    gettimeofday(&t0, NULL);
    pid_t pid = fork();
    if (pid == 0) {
        execvp(argv[1], &argv[1]);
        perror("execvp");
        _exit(127);
    }
    int status = 0;
    struct rusage ru;
    wait4(pid, &status, 0, &ru);
    gettimeofday(&t1, NULL);
    double wall_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_usec - t0.tv_usec) / 1000.0;
    fprintf(stderr, "MEASURE_RSS_RESULT wall_ms=%.2f maxrss_kb=%ld exit_code=%d\n",
            wall_ms, ru.ru_maxrss, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
"""


def which_tool(name: str) -> str:
    p = shutil.which(name)
    if not p:
        raise FileNotFoundError(f"Tool '{name}' not found in PATH.")
    return p


def run_cmd(cmd: list[str], cwd: Path | None = None, timeout: int = 300) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def build_and_push_measure_rss(work_root: Path) -> None:
    c_file = work_root / "measure_rss.c"
    bin_file = work_root / "measure_rss"
    c_file.write_text(MEASURE_RSS_C)
    run_cmd([str(NDK_CLANG), "-O2", str(c_file), "-o", str(bin_file)])
    run_cmd(["adb", "push", str(bin_file), f"{DEVICE_DIR}/measure_rss"])
    run_cmd(["adb", "shell", f"chmod +x {DEVICE_DIR}/measure_rss"])


def setup_device(work_root: Path) -> None:
    src_dir = QAIRT_ROOT / "lib" / "aarch64-android"
    bin_dir = QAIRT_ROOT / "bin" / "aarch64-android"
    dsp_dir = QAIRT_ROOT / "lib" / "hexagon-v81" / "unsigned"
    run_cmd(["adb", "shell", f"mkdir -p {DEVICE_DIR}"])
    for f in [
        bin_dir / "qnn-net-run",
        src_dir / "libQnnHtp.so",
        src_dir / "libQnnHtpV81Stub.so",
        src_dir / "libQnnHtpPrepare.so",
        src_dir / "libQnnSystem.so",
        dsp_dir / "libQnnHtpV81Skel.so",
    ]:
        if f.exists():
            run_cmd(["adb", "push", str(f), f"{DEVICE_DIR}/"])
    run_cmd(["adb", "shell", f"chmod +x {DEVICE_DIR}/qnn-net-run"])
    build_and_push_measure_rss(work_root)


def build_kv_int8_and_rmsnorm_overrides(
    onnx_path: Path, out_json: Path, tensor_ranges: dict[str, tuple[float, float]]
) -> Path:
    model = onnx.load(str(onnx_path), load_external_data=True)
    param_enc = {}
    for init in model.graph.initializer:
        if any(kw in init.name for kw in ("layernorm", "q_norm", "k_norm")):
            arr = onnx.numpy_helper.to_array(init).astype(np.float64)
            mn, mx = float(np.min(arr)), float(np.max(arr))
            if mx <= mn:
                mx = mn + 1e-5
            param_enc[init.name] = [
                {
                    "bitwidth": 16,
                    "dtype": "int",
                    "is_symmetric": "False",
                    "min": mn,
                    "max": mx,
                }
            ]
    act_enc = {}
    for name, (mn, mx) in tensor_ranges.items():
        if mx <= mn:
            mx = mn + 1e-4
        act_enc[name] = [
            {
                "bitwidth": 8,
                "dtype": "int",
                "is_symmetric": "False",
                "min": float(mn),
                "max": float(mx),
            }
        ]
    payload = {"activation_encodings": act_enc, "param_encodings": param_enc, "version": "0.6.1"}
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    return out_json


def compile_onnx_to_htp(
    onnx_path: Path,
    work_dir: Path,
    name: str,
    calib_list: Path,
    weights_bw: int,
    act_bw: int,
    layout_args: list[str],
    extra_conv_args: list[str] | None = None,
) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    cpp_path = work_dir / f"{name}.cpp"
    conv_cmd = [
        which_tool("qnn-onnx-converter"),
        "--input_network",
        str(onnx_path),
        "--output_path",
        str(cpp_path),
        "--input_list",
        str(calib_list),
        "--weights_bitwidth",
        str(weights_bw),
        "--act_bitwidth",
        str(act_bw),
        "--bias_bitwidth",
        "8",
        "--preserve_io",
        "layout",
    ]
    if weights_bw == 4:
        conv_cmd += [
            "--param_quantizer_schema",
            "symmetric",
            "--use_per_row_quantization",
            "--use_dynamic_16_bit_weights",
        ]
    conv_cmd += layout_args + (extra_conv_args or [])
    run_cmd(conv_cmd)

    lib_dir = work_dir / "model_libs"
    run_cmd([
        which_tool("qnn-model-lib-generator"),
        "-c",
        str(cpp_path),
        "-b",
        str(work_dir / f"{name}.bin"),
        "-o",
        str(lib_dir),
        "-t",
        "x86_64-linux-clang",
    ])

    ctx_dir = work_dir / "context"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    ctx_name = f"{name}_v81"
    run_cmd([
        which_tool("qnn-context-binary-generator"),
        "--backend",
        str(QAIRT_ROOT / "lib" / "x86_64-linux-clang" / "libQnnHtp.so"),
        "--model",
        str(lib_dir / "x86_64-linux-clang" / f"lib{name}.so"),
        "--binary_file",
        ctx_name,
        "--output_dir",
        str(ctx_dir),
        "--config_file",
        str(CONTEXT_CFG),
    ])
    return ctx_dir / f"{ctx_name}.bin"


def profile_on_sm8850(
    ctx_bin: Path,
    dev_input_list_lines: list[str],
    raw_files: list[Path],
    tag: str,
    work_dir: Path,
    use_shared_buffer: bool = True,
) -> dict:
    run_cmd(["adb", "push", str(ctx_bin), f"{DEVICE_DIR}/{ctx_bin.name}"])
    for rf in raw_files:
        run_cmd(["adb", "push", str(rf), f"{DEVICE_DIR}/{rf.name}"])
    local_list = work_dir / f"dev_list_{tag}.txt"
    local_list.write_text("\n".join(dev_input_list_lines) + "\n")
    run_cmd(["adb", "push", str(local_list), f"{DEVICE_DIR}/list_{tag}.txt"])

    shared_flag = "--shared_buffer" if use_shared_buffer else ""
    cmd = (
        f"cd {DEVICE_DIR} && rm -rf out_{tag} && "
        f"LD_LIBRARY_PATH={DEVICE_DIR}:/system/lib64:/vendor/lib64 "
        f"ADSP_LIBRARY_PATH='{DEVICE_DIR};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp' "
        f"./measure_rss ./qnn-net-run --backend ./libQnnHtp.so --retrieve_context ./{ctx_bin.name} "
        f"--input_list list_{tag}.txt --output_dir out_{tag} --profiling_level basic {shared_flag} --perf_profile burst"
    )
    proc = run_cmd(["adb", "shell", cmd])
    combined_out = proc.stdout + "\n" + proc.stderr
    m_rss = re.search(r"wall_ms=([0-9.]+)\s+maxrss_kb=(\d+)", combined_out)
    wall_ms = float(m_rss.group(1)) if m_rss else None
    maxrss_mb = round(int(m_rss.group(2)) / 1024.0, 2) if m_rss else None

    local_out = work_dir / f"device_out_{tag}"
    if local_out.exists():
        run_cmd(["rm", "-rf", str(local_out)])
    run_cmd(["adb", "pull", f"{DEVICE_DIR}/out_{tag}", str(local_out)])

    prof_log = local_out / "qnn-profiling-data_0.log"
    prof_txt = work_dir / f"profile_{tag}.txt"
    text = ""
    if prof_log.exists():
        pv = run_cmd([
            which_tool("qnn-profile-viewer"),
            "--input_log",
            str(prof_log),
        ])
        text = pv.stdout
        prof_txt.write_text(text)

    def extract_section_metric(txt: str, section_header: str, key_pattern: str) -> int | None:
        idx = txt.find(section_header)
        if idx < 0:
            return None
        sub = txt[idx : idx + 800]
        m = re.search(key_pattern, sub)
        return int(m.group(1)) if m else None

    avg_netrun_us = extract_section_metric(text, "Execute Stats (Average):", r"NetRun:\s*(\d+)\s*us")
    avg_accel_us = extract_section_metric(text, "Execute Stats (Average):", r"Backend \(Accelerator \(execute\) time\):\s*(\d+)\s*us")
    min_accel_us = extract_section_metric(text, "Execute Stats (Min):", r"Backend \(Accelerator \(execute\) time\):\s*(\d+)\s*us")
    init_us = extract_section_metric(text, "Init Stats:", r"NetRun:\s*(\d+)\s*us")
    chosen_us = avg_accel_us if avg_accel_us is not None else avg_netrun_us
    return {
        "tag": tag,
        "shared_buffer_enabled": use_shared_buffer,
        "context_binary_mb": round(ctx_bin.stat().st_size / (1024 * 1024), 2),
        "process_peak_rss_mb": maxrss_mb,
        "process_wall_ms": wall_ms,
        "htp_init_ms": round(init_us / 1000.0, 2) if init_us is not None else None,
        "htp_netrun_avg_ms": round(avg_netrun_us / 1000.0, 2) if avg_netrun_us is not None else None,
        "htp_execute_avg_us": chosen_us,
        "htp_execute_avg_ms": round(chosen_us / 1000.0, 2) if chosen_us is not None else None,
        "htp_execute_min_ms": round(min_accel_us / 1000.0, 2) if min_accel_us is not None else None,
        "profile_text_path": str(prof_txt),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compile & profile ViT + 7-layer Qwen3 QNN HTP shards on SM8850.")
    ap.add_argument("--max-kv-len", type=int, default=512, help="Static KV cache length for LLM shard profiling (default 512).")
    ap.add_argument("--no-shared-buffer", action="store_true", help="Disable qnn-net-run --shared_buffer for A/B profiling.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    global CONTEXT_CFG
    args = parse_args(argv)
    max_kv_len = args.max_kv_len
    use_shared_buffer = not args.no_shared_buffer
    work_root = ARTIFACTS_DIR / "qnn_profile"
    out_dir = RESULTS_DIR / "qnn_profile"
    work_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    CONTEXT_CFG, _ = materialize_htp_context_configs(work_root / "configs")
    setup_device(work_root)

    report = {
        "device": "SM8850 (canoe, HTP v81, soc_id=87)",
        "max_kv_len": max_kv_len,
        "shared_buffer_enabled": use_shared_buffer,
        "note": "Real on-device measurements on connected SM8850 Android device using QAIRT 2.48.1 HTP v81.",
        "modules": {},
    }

    # 1. Compile & profile full InternVL3.5-2B Vision Encoder (316M params, W8A16)
    if VISION_ONNX.exists():
        print("Compiling & profiling InternVL3.5-2B Vision Encoder (W8A16) on SM8850...", flush=True)
        vit_work = work_root / "vit_w8a16"
        vit_work.mkdir(parents=True, exist_ok=True)
        pix_npy = ROOT / "results" / "baseline" / "pixel_values_float32.npy"
        pix = (
            np.load(pix_npy).astype(np.float32)
            if pix_npy.exists()
            else np.random.default_rng(2481).normal(0.0, 1.0, size=(1, 3, 448, 448)).astype(np.float32)
        )
        pix_raw = vit_work / "pixel_values.raw"
        pix_raw.write_bytes(pix.tobytes())
        vit_calib = vit_work / "calib.txt"
        vit_calib.write_text(f"pixel_values:={pix_raw}\n")
        vit_ctx = vit_work / "context" / "internvl_vit_w8a16_v81.bin"
        if not vit_ctx.exists():
            vit_ctx = compile_onnx_to_htp(
                VISION_ONNX,
                vit_work,
                "internvl_vit_w8a16",
                vit_calib,
                weights_bw=8,
                act_bw=16,
                layout_args=["--input_layout", "pixel_values", "NCHW"],
            )
        vit_prof = profile_on_sm8850(
            vit_ctx,
            ["pixel_values:=pixel_values.raw"] * 4,
            [pix_raw],
            "vit_w8a16",
            vit_work,
            use_shared_buffer=use_shared_buffer,
        )
        report["modules"]["vision_encoder_w8a16"] = vit_prof
        print("VIT_W8A16_PROFILE:", json.dumps(vit_prof), flush=True)

        # Also compile & profile Vision Encoder W8A8 for TTFT optimization comparison
        print("Compiling & profiling InternVL3.5-2B Vision Encoder (W8A8) on SM8850...", flush=True)
        vit8_work = work_root / "vit_w8a8"
        vit8_work.mkdir(parents=True, exist_ok=True)
        vit8_ctx = vit8_work / "context" / "internvl_vit_w8a8_v81.bin"
        if not vit8_ctx.exists():
            vit8_ctx = compile_onnx_to_htp(
                VISION_ONNX,
                vit8_work,
                "internvl_vit_w8a8",
                vit_calib,
                weights_bw=8,
                act_bw=8,
                layout_args=["--input_layout", "pixel_values", "NCHW"],
            )
        vit8_prof = profile_on_sm8850(
            vit8_ctx,
            ["pixel_values:=pixel_values.raw"] * 4,
            [pix_raw],
            "vit_w8a8",
            vit8_work,
            use_shared_buffer=use_shared_buffer,
        )
        report["modules"]["vision_encoder_w8a8"] = vit8_prof
        print("VIT_W8A8_PROFILE:", json.dumps(vit8_prof), flush=True)

    # 2. Export, compile & profile REAL-WEIGHT 7-layer Qwen3 LLM Prefill (seq=64, max_kv=512) & Decode (seq=1, max_kv=512)
    # 7 layers = 1/4 of 28-layer InternVL3.5-2B LLM; uses W4A16 + INT8 KV Cache overrides + shared_buffer memory reuse
    embeds_npy = ROOT / "results" / "language-interface" / "prefill_inputs_embeds_float32.npy"
    k0_npy = ROOT / "results" / "language-interface" / "prefill_layer0_key_float32.npy"
    v0_npy = ROOT / "results" / "language-interface" / "prefill_layer0_value_float32.npy"
    if embeds_npy.exists() and k0_npy.exists() and v0_npy.exists():
        real_embeds = np.load(embeds_npy).astype(np.float32)
        real_k0 = np.load(k0_npy).astype(np.float32)
        real_v0 = np.load(v0_npy).astype(np.float32)
    else:
        rng = np.random.default_rng(2481)
        real_embeds = rng.normal(0.0, 0.5, size=(1, 316, 2048)).astype(np.float32)
        real_k0 = rng.normal(0.0, 1.0, size=(1, 8, 316, 128)).astype(np.float32)
        real_v0 = rng.normal(0.0, 1.0, size=(1, 8, 316, 128)).astype(np.float32)
    shard_layers = list(range(7))
    shard = StaticQwen3Shard(SAFETENSORS, shard_layers).eval()

    for stage, seq_len in [("prefill_7L_seq64", 64), ("decode_7L_seq1", 1)]:
        print(f"Exporting & compiling real-weight {stage} (W4A16 + INT8 KV Cache)...", flush=True)
        st_work = work_root / stage
        st_work.mkdir(parents=True, exist_ok=True)
        past_len = max_kv_len - seq_len
        h_in = torch.from_numpy(real_embeds[:, :seq_len, :].copy())
        # Pad real KV to past_len
        pad_len = max(0, past_len - real_k0.shape[2])
        k_base = np.concatenate([real_k0, np.zeros((1, 8, pad_len, 128), dtype=np.float32)], axis=2)[:, :, :past_len, :]
        v_base = np.concatenate([real_v0, np.zeros((1, 8, pad_len, 128), dtype=np.float32)], axis=2)[:, :, :past_len, :]
        pk_in = torch.from_numpy(np.stack([k_base] * len(shard_layers), axis=0))
        pv_in = torch.from_numpy(np.stack([v_base] * len(shard_layers), axis=0))
        mask_in = torch.zeros(1, 1, seq_len, max_kv_len, dtype=torch.float32)
        rope_cos, rope_sin = compute_rope_cos_sin(torch.arange(past_len, past_len + seq_len))

        onnx_p = st_work / f"{stage}.onnx"
        torch.onnx.export(
            shard,
            (h_in, pk_in, pv_in, mask_in, rope_cos, rope_sin),
            str(onnx_p),
            input_names=["hidden_states", "past_keys", "past_values", "attention_mask", "rope_cos", "rope_sin"],
            output_names=["hidden_out", "present_keys", "present_values"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        onnx.checker.check_model(str(onnx_p))

        raw_map = {
            "hidden_states": h_in.numpy(),
            "past_keys": pk_in.numpy(),
            "past_values": pv_in.numpy(),
            "attention_mask": mask_in.numpy(),
            "rope_cos": rope_cos.numpy(),
            "rope_sin": rope_sin.numpy(),
        }
        raws = []
        for nm, arr in raw_map.items():
            rf = st_work / f"{nm}.raw"
            rf.write_bytes(arr.astype(np.float32).tobytes())
            raws.append(rf)
        calib_txt = st_work / "calib.txt"
        calib_txt.write_text(
            " ".join(f"{nm}:={st_work / (nm + '.raw')}" for nm in raw_map.keys()) + "\n"
        )

        # Build INT8 KV Cache + RmsNorm U16 overrides
        k_mn, k_mx = float(pk_in.min()), float(pk_in.max())
        v_mn, v_mx = float(pv_in.min()), float(pv_in.max())
        kv_ovr = build_kv_int8_and_rmsnorm_overrides(
            onnx_p,
            st_work / "kv_int8_overrides.json",
            {
                "past_keys": (k_mn, k_mx),
                "present_keys": (k_mn, k_mx),
                "past_values": (v_mn, v_mx),
                "present_values": (v_mn, v_mx),
            },
        )
        layout = []
        for nm in raw_map.keys():
            layout.extend(["--input_layout", nm, "NONTRIVIAL"])

        ctx_bin = st_work / "context" / f"llm_{stage}_w4a16_kv8_v81.bin"
        if stage == "decode_7L_seq1" or not ctx_bin.exists():
            ctx_bin = compile_onnx_to_htp(
                onnx_p,
                st_work,
                f"llm_{stage}_w4a16_kv8",
                calib_txt,
                weights_bw=4,
                act_bw=16,
                layout_args=layout,
                extra_conv_args=["--quantization_overrides", str(kv_ovr)],
            )
        dev_line = " ".join(f"{nm}:={nm}.raw" for nm in raw_map.keys())
        prof = profile_on_sm8850(
            ctx_bin, [dev_line] * 6, raws, stage, st_work, use_shared_buffer=use_shared_buffer
        )
        report["modules"][stage] = prof
        print(f"{stage.upper()}_PROFILE:", json.dumps(prof), flush=True)

    # Aggregate 28-layer (4x7L) metrics from measured SM8850 HTP shard profiles
    vit = report["modules"].get("vision_encoder_w8a16", {})
    pre = report["modules"].get("prefill_7L_seq64", {})
    dec = report["modules"].get("decode_7L_seq1", {})
    vit_ms = vit.get("htp_execute_avg_ms")
    pre_ms = pre.get("htp_execute_avg_ms")
    dec_ms = dec.get("htp_execute_avg_ms")
    if vit_ms is not None and pre_ms is not None and dec_ms is not None:
        # With 64 visual tokens + ~40 prompt tokens = ~104 prefill tokens (~2 chunks of 64)
        prefill_28L_1chunk_ms = round(pre_ms * 4.0, 2)
        prefill_28L_128tok_ms = round(pre_ms * 4.0 * 2.0, 2)
        decode_28L_ms = round(dec_ms * 4.0, 2)
        decode_tps = round(1000.0 / max(decode_28L_ms, 1e-6), 2)
        ttft_ms = round(vit_ms + prefill_28L_128tok_ms + decode_28L_ms, 2)
        # End-to-end bounding box output (~16 output tokens: <box>[[x1, y1, x2, y2]]</box>)
        e2e_box_s = round((ttft_ms + 15 * decode_28L_ms) / 1000.0, 3)

        # Memory budget calculation (4x7L context binaries + ViT context binary + INT8 KV cache + shared buffer)
        vit_bin_mb = vit.get("context_binary_mb", 0.0)
        llm_4shard_bin_mb = round(dec.get("context_binary_mb", 0.0) * 4.0, 2)
        kv_fp16_mb = round(2 * 28 * 8 * 128 * max_kv_len * 2 / (1024 * 1024), 2)
        kv_int8_mb = round(2 * 28 * 8 * 128 * max_kv_len * 1 / (1024 * 1024), 2)
        # With sequential ViT -> LLM execution & shared buffer reuse: peak ≈ max(ViT RSS, LLM 4-shard weights + KV INT8 + runtime overhead)
        est_peak_mem_gb = round((llm_4shard_bin_mb + vit_bin_mb + kv_int8_mb + 180.0) / 1024.0, 3)
        report["derived_28L_sm8850_metrics"] = {
            "vit_ms": vit_ms,
            "llm_prefill_28L_64tok_ms": prefill_28L_1chunk_ms,
            "llm_prefill_28L_128tok_ms": prefill_28L_128tok_ms,
            "llm_decode_28L_ms_per_tok": decode_28L_ms,
            "ttft_128tok_ms": ttft_ms,
            "decode_tokens_per_s": decode_tps,
            "e2e_bbox_16tok_s": e2e_box_s,
            "vit_context_mb": vit_bin_mb,
            "llm_28L_w4a16_context_est_mb": llm_4shard_bin_mb,
            "kv_cache_512_fp16_mb": kv_fp16_mb,
            "kv_cache_512_int8_mb": kv_int8_mb,
            "kv_cache_memory_reduction": "50.0%",
            "estimated_peak_memory_gb": est_peak_mem_gb,
        }

    (out_dir / "qnn_sm8850_profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print("QNN_SM8850_SUMMARY:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
