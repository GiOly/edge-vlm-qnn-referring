#!/usr/bin/env python3
"""Compile fine-tuned InternVL3.5-2B ViT (W8A16) + 4 weight-shared Per-Layer INT8 KV LLM shards for SM8850 HTP v81.

Supports aligned Sim-to-Device quantization granularities (Issue #1) and decoupled A16 BOS KV (Issue #4):
  - `--quant-granularity lpbq`: Generates QAIRT v1.0.0 LPBQ (`QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION`)
    overrides for W4 MatMul weights (FP32/FP16 per-channel scale x 4-bit integer block sub-scale 1..16,
    default block_size=128) + per-row symmetric W8 overrides for sensitive layers, converting via
    `qnn-onnx-converter --export_format dlc` and `qnn-context-binary-generator --model libQnnModelDlc.so --dlc_path ...`.
  - `--quant-granularity per_row`: Whole-row W4 quantization via `qnn-onnx-converter --use_per_row_quantization`
    (100% aligned with `quantize_awq_mixed.py --quant-granularity per_row`).
  - `--decoupled-bos-kv`: Binds separate A16 (`UFIXED_POINT_16`) `bos_k_0..6` / `bos_v_0..6` inputs while keeping
    normal-token `pk_0..6` / `pv_0..6` / `nk_0..6` / `nv_0..6` on tight BOS-free INT8 scales.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.paths import ARTIFACTS_DIR, QAIRT_ROOT, materialize_htp_context_configs
from src.quantization.quantize_awq_mixed import compute_lpbq_encoding

OUT_ROOT = ARTIFACTS_DIR / "e2e_vlm_sm8850"
BIN_DIR = OUT_ROOT / "qnn_bins_plkv"
LAYERS_PER_SHARD = 7
VALID_COMPILE_GRANULARITIES = ("lpbq", "per_row")

_PYTHON_QNN_TOOLS = {
    "qnn-onnx-converter",
    "qnn-pytorch-converter",
    "qnn-tensorflow-converter",
    "qnn-tflite-converter",
    "qnn-model-lib-generator",
    "qairt-converter",
    "qairt-quantizer",
}


def resolve_tool_cmd(name: str) -> list[str]:
    """Resolve QAIRT CLI tool command, handling non-executable Python entrypoints in QAIRT SDK bins."""
    p = shutil.which(name)
    if p:
        return [p]
    sdk_tool = QAIRT_ROOT / "bin" / "x86_64-linux-clang" / name
    if sdk_tool.exists():
        if os.access(sdk_tool, os.X_OK):
            return [str(sdk_tool)]
        is_py_script = name in _PYTHON_QNN_TOOLS
        if not is_py_script:
            try:
                head = sdk_tool.read_bytes()[:128]
                is_py_script = head.startswith(b"#!") and b"python" in head.lower()
            except OSError:
                is_py_script = False
        if is_py_script:
            return [sys.executable, str(sdk_tool)]
        raise PermissionError(
            f"Native QAIRT tool '{name}' exists at {sdk_tool} but is not executable (missing +x). "
            f"Run `chmod +x {sdk_tool}` or restore executable permissions in {sdk_tool.parent}."
        )
    raise FileNotFoundError(
        f"Tool '{name}' not found in PATH or {sdk_tool}. Source configs/project_env.sh (with QAIRT SDK) first."
    )


def which_tool(name: str) -> str:
    cmd = resolve_tool_cmd(name)
    return cmd[-1]


def _qairt_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("QNN_SDK_ROOT", str(QAIRT_ROOT))
    env.setdefault("QAIRT_SDK_ROOT", str(QAIRT_ROOT))
    py_path = str(QAIRT_ROOT / "lib" / "python")
    cur_py = env.get("PYTHONPATH", "")
    if py_path not in cur_py.split(":"):
        env["PYTHONPATH"] = f"{py_path}:{cur_py}" if cur_py else py_path

    extra_ld_dirs: list[str] = [
        str(QAIRT_ROOT / "lib" / "x86_64-linux-clang"),
        str(Path(sys.executable).resolve().parent.parent / "lib"),
    ]
    cfg_libdir = sysconfig.get_config_var("LIBDIR")
    if cfg_libdir:
        extra_ld_dirs.append(str(cfg_libdir))

    cur_ld_parts = [d for d in env.get("LD_LIBRARY_PATH", "").split(":") if d]
    to_prepend: list[str] = []
    for d in extra_ld_dirs:
        if d and Path(d).is_dir() and d not in cur_ld_parts and d not in to_prepend:
            to_prepend.append(d)
    if to_prepend:
        env["LD_LIBRARY_PATH"] = ":".join(to_prepend + cur_ld_parts)
    return env


def run_cmd(cmd: list[str], timeout: int = 1200) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, env=_qairt_subprocess_env())
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )
    return proc


def _make_asym_v1_encoding(name: str, mn: float, mx: float, bw: int) -> dict[str, Any]:
    """Build QAIRT v1.0.0 PER_TENSOR unsigned affine encoding matching float=(q+offset)*scale."""
    lo = min(float(mn), 0.0)
    hi = max(float(mx), 0.0)
    if hi <= lo:
        hi = lo + 1e-5
    qmax = (1 << bw) - 1
    scale = (hi - lo) / float(qmax)
    offset = int(round(lo / scale))
    offset = max(-qmax, min(0, offset))
    return {
        "name": name,
        "enc_type": "PER_TENSOR",
        "dtype": "INT",
        "bw": bw,
        "is_sym": False,
        "scale": [scale],
        "offset": [offset],
    }


def _make_per_row_sym_v1_encoding(name: str, w_arr: np.ndarray, bw: int, is_conv: bool = False) -> dict[str, Any]:
    """Build QAIRT v1.0.0 PER_CHANNEL symmetric encoding for MatMul [in_f, out_f] or 1x1 Conv [out_f, in_f, 1, 1]."""
    arr = np.asarray(w_arr, dtype=np.float64)
    w_t = arr.reshape(arr.shape[0], -1) if is_conv else arr.T  # [out_f, in_f]
    out_f = w_t.shape[0]
    qmax = float((1 << (bw - 1)) - 1)
    scales = np.maximum(np.max(np.abs(w_t), axis=-1), 1e-8) / qmax
    sym_off = -(1 << (bw - 1))
    return {
        "name": name,
        "enc_type": "PER_CHANNEL",
        "dtype": "INT",
        "bw": bw,
        "is_sym": True,
        "scale": [float(s) for s in scales],
        "offset": [sym_off] * out_f,
    }


def _make_lpbq_v1_encoding(
    name: str,
    w_arr: np.ndarray,
    block_size: int = 128,
    compressed_bw: int = 4,
    expanded_bw: int = 8,
    is_conv: bool = False,
) -> dict[str, Any]:
    """Build QAIRT v1.0.0 LPBQ (`QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION`) encoding for MatMul or 1x1 Conv."""
    arr = np.asarray(w_arr, dtype=np.float32)
    if is_conv:
        out_f, in_f = arr.shape[0], arr.shape[1]
        w_t = torch.from_numpy(arr.reshape(out_f, in_f).copy())
    else:
        in_f, out_f = arr.shape
        w_t = torch.from_numpy(arr.T.copy())  # [out_f, in_f]
    if in_f % block_size != 0:
        return _make_per_row_sym_v1_encoding(name, arr, bw=compressed_bw, is_conv=is_conv)
    enc = compute_lpbq_encoding(w_t, bits=compressed_bw, group_size=block_size, expanded_bits=expanded_bw)
    ch_scale = enc["ch_scale"].numpy()
    pb_int = enc["per_block_int_scale"].numpy()  # [out_f, num_blocks]
    sym_off = -(1 << (compressed_bw - 1))
    return {
        "name": name,
        "enc_type": "LPBQ",
        "dtype": "INT",
        "bw": expanded_bw,
        "compressed_bw": compressed_bw,
        "is_sym": True,
        "block_size": int(block_size),
        "scale": [float(s) for s in ch_scale],
        "offset": [sym_off] * out_f,
        "per_block_int_scale": [int(v) for v in pb_int.reshape(-1)],
    }


def _is_sensitive_matmul(
    node_name: str,
    shard_idx: int,
    layer_indices: list[int] | None,
    sensitive_layer_names: set[str] | None,
) -> bool:
    """Decide whether a MatMul node gets W8 protection (from sensitive_layers.json or shard default policy)."""
    if sensitive_layer_names is not None and layer_indices is not None:
        # Match `/layers.<local_idx>/<proj>/MatMul` -> `model.layers.<global_idx>.{self_attn,mlp}.<proj>`
        for local_i, global_i in enumerate(layer_indices):
            if f"layers.{local_i}/" in node_name or f"layers.{local_i}." in node_name:
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                    if proj in node_name:
                        sub = "self_attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                        full_name = f"model.layers.{global_i}.{sub}.{proj}"
                        return full_name in sensitive_layer_names
    sensitive_kws = (
        ("down_proj", "o_proj", "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
        if shard_idx in (2, 3)
        else ("down_proj", "o_proj", "q_proj", "k_proj", "v_proj")
    )
    return any(kw in node_name for kw in sensitive_kws)


def compile_vit(
    vit_onnx: Path,
    vit_calib: Path,
    ctx_std: Path,
    out_root: Path = OUT_ROOT,
    bin_dir: Path = BIN_DIR,
    out_bin: Path | None = None,
    compile_subdir: str = "compile_plkv",
) -> dict:
    """Compile fine-tuned InternViT-300M + projector (W8A16) to SM8850 HTP v81 context binary."""
    t0 = time.perf_counter()
    work = out_root / compile_subdir / "vit_ft"
    work.mkdir(parents=True, exist_ok=True)
    if out_bin is None:
        out_bin = bin_dir / "vit_ft_w8a16_v81.bin"
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    bin_stem = out_bin.stem
    if not out_bin.exists():
        cpp = work / "vit_ft.cpp"
        run_cmd(
            resolve_tool_cmd("qnn-onnx-converter")
            + [
                "--input_network", str(vit_onnx),
                "--output_path", str(cpp),
                "--input_list", str(vit_calib),
                "--weights_bitwidth", "8",
                "--act_bitwidth", "16",
                "--bias_bitwidth", "8",
                "--preserve_io", "layout",
                "--input_layout", "pixel_values", "NCHW",
            ]
        )
        lib_dir = work / "model_libs"
        run_cmd(
            resolve_tool_cmd("qnn-model-lib-generator")
            + [
                "-c", str(cpp),
                "-b", str(work / "vit_ft.bin"),
                "-o", str(lib_dir),
                "-t", "x86_64-linux-clang",
            ]
        )
        run_cmd(
            resolve_tool_cmd("qnn-context-binary-generator")
            + [
                "--backend", str(QAIRT_ROOT / "lib" / "x86_64-linux-clang" / "libQnnHtp.so"),
                "--model", str(lib_dir / "x86_64-linux-clang" / "libvit_ft.so"),
                "--binary_file", bin_stem,
                "--output_dir", str(out_bin.parent),
                "--config_file", str(ctx_std),
            ]
        )
    return {
        "module": "vit_ft_w8a16",
        "onnx_path": str(vit_onnx),
        "calib_list": str(vit_calib),
        "binary_path": str(out_bin),
        "size_mb": round(out_bin.stat().st_size / (1024 * 1024), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def build_plkv_overrides(
    onnx_path: Path,
    out_json: Path,
    shard_idx: int,
    layer_kv_ranges: list[dict],
    embed_range: list[float],
    is_decode: bool,
    kv_bits: int = 8,
    quant_granularity: str = "lpbq",
    block_size: int = 128,
    decoupled_bos_kv: bool = False,
    layer_bos_kv_ranges: list[dict] | None = None,
    layer_indices: list[int] | None = None,
    sensitive_layer_names: set[str] | None = None,
    k16_layers: set[int] | None = None,
) -> dict[str, Any]:
    """Build QNN mixed-precision (W4-LPBQ or W4-per-row + W8) + per-layer INT8 KV (+ optional A16 BOS KV) overrides."""
    if quant_granularity not in VALID_COMPILE_GRANULARITIES:
        raise ValueError(f"Unsupported quant_granularity '{quant_granularity}'. Choose from {VALID_COMPILE_GRANULARITIES}.")

    model = onnx.load(str(onnx_path), load_external_data=True)
    init_map = {init.name: init for init in model.graph.initializer}
    num_layers = len(layer_kv_ranges)

    if quant_granularity == "lpbq":
        # QAIRT v1.0.0 schema natively supports LPBQ (QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION)
        # + per-row W8 + UFIXED_POINT_16 RmsNorm + INT8/A16 KV overrides!
        param_encs: list[dict[str, Any]] = []
        seen_params: set[str] = set()

        # 1. RmsNorm gamma -> UFIXED_POINT_16
        for name, init in init_map.items():
            if any(kw in name for kw in ("layernorm", "q_norm", "k_norm")):
                arr = onnx.numpy_helper.to_array(init).astype(np.float64)
                param_encs.append(_make_asym_v1_encoding(name, float(arr.min()), float(arr.max()), bw=16))
                seen_params.add(name)

        # 2. MatMul / 1x1 Conv projection weights -> W8 PER_CHANNEL (sensitive) or W4 LPBQ (block_size=128)
        w8_count = 0
        w4_lpbq_count = 0
        for node in model.graph.node:
            if node.op_type not in ("MatMul", "Conv"):
                continue
            is_conv = node.op_type == "Conv"
            for inp in node.input:
                if inp in init_map and inp not in seen_params:
                    arr = onnx.numpy_helper.to_array(init_map[inp]).astype(np.float32)
                    if is_conv and arr.ndim != 4:
                        continue
                    if (not is_conv) and arr.ndim != 2:
                        continue
                    if _is_sensitive_matmul(node.name, shard_idx, layer_indices, sensitive_layer_names):
                        param_encs.append(_make_per_row_sym_v1_encoding(inp, arr, bw=8, is_conv=is_conv))
                        w8_count += 1
                    else:
                        param_encs.append(_make_lpbq_v1_encoding(inp, arr, block_size=block_size, is_conv=is_conv))
                        w4_lpbq_count += 1
                    seen_params.add(inp)

        # 3. Activations: per-layer INT8 KV (+ optional per-layer INT16 Key override + decoupled A16 BOS KV) + fixed-range graph inputs
        act_encs: list[dict[str, Any]] = []
        k16_in_shard: list[int] = []
        for l in range(num_layers):
            g_l = layer_indices[l] if (layer_indices and l < len(layer_indices)) else (shard_idx * LAYERS_PER_SHARD + l)
            k_bw = 16 if (k16_layers and g_l in k16_layers) else kv_bits
            if k_bw == 16 and kv_bits != 16:
                k16_in_shard.append(g_l)
            kr = layer_kv_ranges[l]["k"]
            vr = layer_kv_ranges[l]["v"]
            act_encs.append(_make_asym_v1_encoding(f"pk_{l}", kr[0], kr[1], bw=k_bw))
            act_encs.append(_make_asym_v1_encoding(f"nk_{l}", kr[0], kr[1], bw=k_bw))
            act_encs.append(_make_asym_v1_encoding(f"pv_{l}", vr[0], vr[1], bw=kv_bits))
            act_encs.append(_make_asym_v1_encoding(f"nv_{l}", vr[0], vr[1], bw=kv_bits))
            if decoupled_bos_kv:
                bkr = layer_bos_kv_ranges[l]["k"] if layer_bos_kv_ranges else kr
                bvr = layer_bos_kv_ranges[l]["v"] if layer_bos_kv_ranges else vr
                act_encs.append(_make_asym_v1_encoding(f"bos_k_{l}", bkr[0], bkr[1], bw=16))
                act_encs.append(_make_asym_v1_encoding(f"bos_v_{l}", bvr[0], bvr[1], bw=16))

        if shard_idx == 0 and is_decode:
            act_encs.append(_make_asym_v1_encoding("hidden_states", embed_range[0], embed_range[1], bw=16))
        act_encs.append(_make_asym_v1_encoding("attention_mask", -100.0, 0.0, bw=16))
        act_encs.append(_make_asym_v1_encoding("rope_cos", -1.0, 1.0, bw=16))
        act_encs.append(_make_asym_v1_encoding("rope_sin", -1.0, 1.0, bw=16))

        payload = {
            "version": "1.0.0",
            "activation_encodings": act_encs,
            "param_encodings": param_encs,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return {
            "schema_version": "1.0.0",
            "quant_granularity": "lpbq",
            "block_size": block_size,
            "w4_lpbq_overrides": w4_lpbq_count,
            "w8_matmul_overrides": w8_count,
            "total_param_overrides": len(param_encs),
            "kv_bits": kv_bits,
            "k16_layers_in_shard": k16_in_shard,
            "decoupled_bos_kv": decoupled_bos_kv,
            "bos_kv_bits": 16 if decoupled_bos_kv else kv_bits,
        }

    # --- `per_row` mode (v0.6.1, matches `--use_per_row_quantization` whole-row W4) ---
    param_enc: dict[str, Any] = {}
    for name, init in init_map.items():
        if any(kw in name for kw in ("layernorm", "q_norm", "k_norm")):
            arr = onnx.numpy_helper.to_array(init).astype(np.float64)
            mn, mx = float(arr.min()), float(arr.max())
            if mx <= mn:
                mx = mn + 1e-5
            param_enc[name] = [
                {"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": mn, "max": mx}
            ]

    w8_count = 0
    w4_per_row_count = 0
    for node in model.graph.node:
        if node.op_type != "MatMul":
            continue
        for inp in node.input:
            if inp in init_map and inp not in param_enc:
                arr = onnx.numpy_helper.to_array(init_map[inp]).astype(np.float64)
                if arr.ndim != 2:
                    continue
                if _is_sensitive_matmul(node.name, shard_idx, layer_indices, sensitive_layer_names):
                    absmax = max(float(np.max(np.abs(arr))), 1e-5)
                    param_enc[inp] = [
                        {"bitwidth": 8, "dtype": "int", "is_symmetric": "True", "min": -absmax, "max": absmax}
                    ]
                    w8_count += 1
                else:
                    w4_per_row_count += 1

    act_enc: dict[str, Any] = {}
    k16_in_shard_pr: list[int] = []
    for l in range(num_layers):
        g_l = layer_indices[l] if (layer_indices and l < len(layer_indices)) else (shard_idx * LAYERS_PER_SHARD + l)
        k_bw = 16 if (k16_layers and g_l in k16_layers) else kv_bits
        if k_bw == 16 and kv_bits != 16:
            k16_in_shard_pr.append(g_l)
        kr = layer_kv_ranges[l]["k"]
        vr = layer_kv_ranges[l]["v"]
        act_enc[f"pk_{l}"] = [{"bitwidth": k_bw, "dtype": "int", "is_symmetric": "False", "min": kr[0], "max": kr[1]}]
        act_enc[f"nk_{l}"] = [{"bitwidth": k_bw, "dtype": "int", "is_symmetric": "False", "min": kr[0], "max": kr[1]}]
        act_enc[f"pv_{l}"] = [{"bitwidth": kv_bits, "dtype": "int", "is_symmetric": "False", "min": vr[0], "max": vr[1]}]
        act_enc[f"nv_{l}"] = [{"bitwidth": kv_bits, "dtype": "int", "is_symmetric": "False", "min": vr[0], "max": vr[1]}]
        if decoupled_bos_kv:
            bkr = layer_bos_kv_ranges[l]["k"] if layer_bos_kv_ranges else kr
            bvr = layer_bos_kv_ranges[l]["v"] if layer_bos_kv_ranges else vr
            act_enc[f"bos_k_{l}"] = [{"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": bkr[0], "max": bkr[1]}]
            act_enc[f"bos_v_{l}"] = [{"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": bvr[0], "max": bvr[1]}]

    if shard_idx == 0 and is_decode:
        act_enc["hidden_states"] = [
            {"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": embed_range[0], "max": embed_range[1]}
        ]
    act_enc["attention_mask"] = [
        {"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": -100.0, "max": 0.0}
    ]
    act_enc["rope_cos"] = [{"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": -1.0, "max": 1.0}]
    act_enc["rope_sin"] = [{"bitwidth": 16, "dtype": "int", "is_symmetric": "False", "min": -1.0, "max": 1.0}]

    payload = {"activation_encodings": act_enc, "param_encodings": param_enc, "version": "0.6.1"}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "schema_version": "0.6.1",
        "quant_granularity": "per_row",
        "block_size": None,
        "w4_per_row_layers": w4_per_row_count,
        "w8_matmul_overrides": w8_count,
        "total_param_overrides": len(param_enc),
        "kv_bits": kv_bits,
        "k16_layers_in_shard": k16_in_shard_pr,
        "decoupled_bos_kv": decoupled_bos_kv,
        "bos_kv_bits": 16 if decoupled_bos_kv else kv_bits,
    }


def build_shard_input_layout_args(layers_per_shard: int = LAYERS_PER_SHARD, decoupled_bos_kv: bool = False) -> list[str]:
    in_names = ["hidden_states", "attention_mask", "rope_cos", "rope_sin"]
    if decoupled_bos_kv:
        in_names += [f"bos_k_{i}" for i in range(layers_per_shard)]
        in_names += [f"bos_v_{i}" for i in range(layers_per_shard)]
    in_names += [f"pk_{i}" for i in range(layers_per_shard)]
    in_names += [f"pv_{i}" for i in range(layers_per_shard)]
    layout: list[str] = []
    for nm in in_names:
        layout += ["--input_layout", nm, "NONTRIVIAL"]
    return layout


def build_converter_command(
    onnx_path: Path,
    output_path: Path,
    calib_path: Path,
    override_path: Path,
    quant_granularity: str = "lpbq",
    decoupled_bos_kv: bool = False,
    layers_per_shard: int = LAYERS_PER_SHARD,
) -> list[str]:
    """Construct verified QAIRT 2.48.1 `qnn-onnx-converter` CLI command for LPBQ (DLC) or per-row (CPP)."""
    cmd = resolve_tool_cmd("qnn-onnx-converter") + [
        "--input_network", str(onnx_path),
        "--output_path", str(output_path),
        "--input_list", str(calib_path),
        "--weights_bitwidth", "4",
        "--act_bitwidth", "16",
        "--bias_bitwidth", "8",
        "--param_quantizer_schema", "symmetric",
        "--use_per_row_quantization",
        "--quantization_overrides", str(override_path),
        "--preserve_io", "layout",
    ]
    if quant_granularity == "lpbq":
        # QAIRT 2.48.1 natively serializes BLOCKWISE_EXPANSION (LPBQ) to DLC; Conv1x1 weights use per-channel/LPBQ.
        cmd += ["--use_per_channel_quantization", "--export_format", "dlc"]
    else:
        cmd += ["--use_dynamic_16_bit_weights"]
    cmd += build_shard_input_layout_args(layers_per_shard=layers_per_shard, decoupled_bos_kv=decoupled_bos_kv)
    return cmd


def build_context_binary_command(
    model_or_dlc_paths: list[Path],
    binary_file: str,
    output_dir: Path,
    config_file: Path,
    is_dlc: bool = False,
    io_mem_type: str = "raw",
) -> list[str]:
    """Construct `qnn-context-binary-generator` CLI command (supports both DLC LPBQ and compiled .so flows)."""
    backend_so = QAIRT_ROOT / "lib" / "x86_64-linux-clang" / "libQnnHtp.so"
    cmd = resolve_tool_cmd("qnn-context-binary-generator") + [
        "--backend", str(backend_so),
    ]
    if is_dlc:
        dlc_loader = QAIRT_ROOT / "lib" / "x86_64-linux-clang" / "libQnnModelDlc.so"
        cmd += [
            "--model", str(dlc_loader),
            "--dlc_path", ",".join(str(p) for p in model_or_dlc_paths),
        ]
    else:
        cmd += ["--model", ",".join(str(p) for p in model_or_dlc_paths)]
    cmd += [
        "--binary_file", binary_file,
        "--output_dir", str(output_dir),
        "--config_file", str(config_file),
    ]
    if io_mem_type == "memhandle":
        cmd += ["--input_output_tensor_mem_type", "memhandle"]
    return cmd


def compile_shard(
    shard_info: dict,
    embed_range: list[float],
    ctx_std: Path,
    ctx_ws: Path,
    out_root: Path = OUT_ROOT,
    bin_dir: Path = BIN_DIR,
    quant_granularity: str = "lpbq",
    block_size: int = 128,
    decoupled_bos_kv: bool = False,
    io_mem_type: str = "raw",
    sensitive_layer_names: set[str] | None = None,
    dry_run_overrides: bool = False,
    k16_layers: set[int] | None = None,
    compile_subdir: str = "compile_plkv",
) -> dict[str, Any]:
    """Compile one 7-layer Qwen3 shard with Prefill + Decode weight sharing."""
    t0 = time.perf_counter()
    s_idx = shard_info["shard"]
    work = out_root / compile_subdir / f"shard_{s_idx}_{quant_granularity}"
    work.mkdir(parents=True, exist_ok=True)

    pre_onnx = Path(shard_info["prefill_onnx"])
    dec_onnx = Path(shard_info["decode_onnx"])
    pre_calib = Path(shard_info["prefill_calib"])
    dec_calib = Path(shard_info["decode_calib"])
    layer_kv = shard_info["per_layer_kv_ranges"]
    layer_bos_kv = shard_info.get("per_layer_bos_kv_ranges")
    layer_indices = shard_info.get("layers")

    ovr_pre = work / f"shard{s_idx}_pre_ovr.json"
    ovr_dec = work / f"shard{s_idx}_dec_ovr.json"
    ovr_meta = build_plkv_overrides(
        pre_onnx,
        ovr_pre,
        s_idx,
        layer_kv,
        embed_range,
        is_decode=False,
        kv_bits=8,
        quant_granularity=quant_granularity,
        block_size=block_size,
        decoupled_bos_kv=decoupled_bos_kv,
        layer_bos_kv_ranges=layer_bos_kv,
        layer_indices=layer_indices,
        sensitive_layer_names=sensitive_layer_names,
        k16_layers=k16_layers,
    )
    build_plkv_overrides(
        dec_onnx,
        ovr_dec,
        s_idx,
        layer_kv,
        embed_range,
        is_decode=True,
        kv_bits=8,
        quant_granularity=quant_granularity,
        block_size=block_size,
        decoupled_bos_kv=decoupled_bos_kv,
        layer_bos_kv_ranges=layer_bos_kv,
        layer_indices=layer_indices,
        sensitive_layer_names=sensitive_layer_names,
        k16_layers=k16_layers,
    )

    use_dlc_flow = quant_granularity == "lpbq"
    if dry_run_overrides:
        return {
            "shard": s_idx,
            "layers": layer_indices,
            "dry_run": True,
            "quant_granularity": quant_granularity,
            "decoupled_bos_kv": decoupled_bos_kv,
            "overrides_pre": str(ovr_pre),
            "overrides_dec": str(ovr_dec),
            "overrides": ovr_meta,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }

    artifact_paths: dict[str, Path] = {}
    for kind, onnx_p, calib_p, ovr_p in [
        ("prefill", pre_onnx, pre_calib, ovr_pre),
        ("decode", dec_onnx, dec_calib, ovr_dec),
    ]:
        gname = f"shard{s_idx}_{kind}"
        if use_dlc_flow:
            dlc_path = work / f"{gname}.dlc"
            if not dlc_path.exists():
                run_cmd(
                    build_converter_command(
                        onnx_p,
                        dlc_path,
                        calib_p,
                        ovr_p,
                        quant_granularity=quant_granularity,
                        decoupled_bos_kv=decoupled_bos_kv,
                    )
                )
            artifact_paths[kind] = dlc_path
        else:
            cpp = work / f"{gname}.cpp"
            lib_dir = work / f"libs_{kind}"
            so_file = lib_dir / "x86_64-linux-clang" / f"lib{gname}.so"
            if not so_file.exists():
                run_cmd(
                    build_converter_command(
                        onnx_p,
                        cpp,
                        calib_p,
                        ovr_p,
                        quant_granularity=quant_granularity,
                        decoupled_bos_kv=decoupled_bos_kv,
                    )
                )
                run_cmd(
                    resolve_tool_cmd("qnn-model-lib-generator")
                    + [
                        "-c", str(cpp),
                        "-b", str(work / f"{gname}.bin"),
                        "-o", str(lib_dir),
                        "-t", "x86_64-linux-clang",
                    ]
                )
            artifact_paths[kind] = so_file

    ws_bin = bin_dir / f"shard{s_idx}_ws_v81.bin"
    weight_shared = False
    if ws_bin.exists():
        weight_shared = True
    else:
        try:
            run_cmd(
                build_context_binary_command(
                    [artifact_paths["prefill"], artifact_paths["decode"]],
                    binary_file=f"shard{s_idx}_ws_v81",
                    output_dir=bin_dir,
                    config_file=ctx_ws,
                    is_dlc=use_dlc_flow,
                    io_mem_type=io_mem_type,
                )
            )
            weight_shared = True
        except RuntimeError as e:
            print(f"[WARN] Weight-sharing failed for shard {s_idx}, falling back to split binaries: {e}", flush=True)
            for kind in ("prefill", "decode"):
                run_cmd(
                    build_context_binary_command(
                        [artifact_paths[kind]],
                        binary_file=f"shard{s_idx}_{kind}_v81",
                        output_dir=bin_dir,
                        config_file=ctx_std,
                        is_dlc=use_dlc_flow,
                        io_mem_type=io_mem_type,
                    )
                )

    size_mb = (
        round(ws_bin.stat().st_size / (1024 * 1024), 2)
        if weight_shared
        else round(
            (
                (bin_dir / f"shard{s_idx}_prefill_v81.bin").stat().st_size
                + (bin_dir / f"shard{s_idx}_decode_v81.bin").stat().st_size
            )
            / (1024 * 1024),
            2,
        )
    )
    return {
        "shard": s_idx,
        "layers": layer_indices,
        "quant_granularity": quant_granularity,
        "decoupled_bos_kv": decoupled_bos_kv,
        "io_mem_type": io_mem_type,
        "weight_shared": weight_shared,
        "overrides": ovr_meta,
        "size_mb": size_mb,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile ViT + 4 weight-shared Qwen3 shards for SM8850 HTP v81 (LPBQ or per-row)."
    )
    parser.add_argument("--out-root", type=str, default=str(OUT_ROOT))
    parser.add_argument("--bin-dir", type=str, default="")
    parser.add_argument(
        "--quant-granularity",
        type=str,
        choices=("auto", *VALID_COMPILE_GRANULARITIES),
        default="auto",
        help="Weight quantization granularity (`lpbq` or `per_row`; `auto` inherits export_plkv_summary.json or defaults to `lpbq`).",
    )
    parser.add_argument("--block-size", type=int, default=128, help="LPBQ block size (must match quantize_awq_mixed.py).")
    parser.add_argument(
        "--decoupled-bos-kv",
        action="store_true",
        help="Enable A16 `bos_k_0..6`/`bos_v_0..6` overrides & layout (also auto-detected from export_plkv_summary.json).",
    )
    parser.add_argument(
        "--io-mem-type",
        type=str,
        choices=("raw", "memhandle"),
        default="raw",
        help="QNN context binary IO tensor mem_type (`raw` for universal compat; `memhandle` for pure Qmem/shared_buffer).",
    )
    parser.add_argument(
        "--sensitive-layers-json",
        type=str,
        default="",
        help="Optional sensitive_layers.json from quantize_awq_mixed.py to align W8 layer protection.",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--skip-vit", action="store_true")
    parser.add_argument("--vit-only", action="store_true", help="Compile ViT W8A16 binary only (skip LLM shards).")
    parser.add_argument("--vit-onnx-path", type=str, default="", help="Optional explicit path to ViT ONNX (for fresh v3 mlp1 ViT compilation).")
    parser.add_argument("--vit-calib-list", type=str, default="", help="Optional explicit path to ViT calibration input_list txt.")
    parser.add_argument("--vit-out-bin", type=str, default="", help="Optional explicit output path for ViT context binary (.bin).")
    parser.add_argument("--k0-int16", action="store_true", help="Upgrade Layer 0 Key cache (pk_0/nk_0, 512 KiB) to UFIXED_POINT_16.")
    parser.add_argument("--k16-layers", type=str, default="", help="Comma-separated global layer indices to upgrade Key cache (pk/nk) to UFIXED_POINT_16.")
    parser.add_argument("--compile-subdir", type=str, default="compile_plkv", help="Work subdir under --out-root for DLC/overrides.")
    parser.add_argument("--plkv-summary", type=str, default="", help="Optional explicit path to export_plkv_summary.json.")
    parser.add_argument("--summary-out", type=str, default="", help="Optional explicit output path for compile summary json.")
    parser.add_argument("--dry-run-overrides", action="store_true", help="Generate override JSONs only without compiling.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_root = Path(args.out_root)
    bin_dir = Path(args.bin_dir) if args.bin_dir else (out_root / "qnn_bins_plkv")
    bin_dir.mkdir(parents=True, exist_ok=True)
    ctx_std, ctx_ws = materialize_htp_context_configs(out_root / args.compile_subdir / "configs")

    k16_layers: set[int] = set()
    if args.k0_int16:
        k16_layers.add(0)
    if args.k16_layers.strip():
        for tok in args.k16_layers.split(","):
            tok = tok.strip()
            if tok:
                k16_layers.add(int(tok))

    # 1. Compile fine-tuned ViT (W8A16)
    vit_res: dict[str, Any] = {"size_mb": 0.0, "skipped": True}
    if not args.skip_vit and not args.dry_run_overrides:
        if args.vit_onnx_path:
            vit_onnx_p = Path(args.vit_onnx_path)
            if args.vit_calib_list:
                vit_calib_p = Path(args.vit_calib_list)
            else:
                exp_sum_p = out_root / "export_summary.json"
                if exp_sum_p.exists():
                    vit_calib_p = Path(json.loads(exp_sum_p.read_text(encoding="utf-8"))["vit_export"]["calib_list"])
                else:
                    raise FileNotFoundError("Pass --vit-calib-list alongside --vit-onnx-path when export_summary.json is absent.")
        else:
            export_summary = json.loads((out_root / "export_summary.json").read_text(encoding="utf-8"))
            vit_info = export_summary["vit_export"]
            vit_onnx_p = Path(vit_info["onnx_path"])
            vit_calib_p = Path(vit_info["calib_list"])
        vit_out_bin_p = Path(args.vit_out_bin) if args.vit_out_bin else (bin_dir / "vit_ft_w8a16_v81.bin")
        print(f"Compiling fine-tuned ViT (W8A16) from {vit_onnx_p} -> {vit_out_bin_p}...", flush=True)
        vit_res = compile_vit(
            vit_onnx_p,
            vit_calib_p,
            ctx_std,
            out_root=out_root,
            bin_dir=bin_dir,
            out_bin=vit_out_bin_p,
            compile_subdir=args.compile_subdir,
        )
        print("COMPILED_VIT:", json.dumps(vit_res), flush=True)
        if args.vit_only:
            out_vit_only = {
                "vit_only": True,
                "vit": vit_res,
                "vit_mb": vit_res.get("size_mb", 0.0),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            sum_path = Path(args.summary_out) if args.summary_out else (out_root / "compile_vit_summary.json")
            sum_path.write_text(json.dumps(out_vit_only, indent=2) + "\n", encoding="utf-8")
            print("VIT_BINARY_READY:", json.dumps(out_vit_only, indent=2), flush=True)
            return

    plkv_summary_path = Path(args.plkv_summary) if args.plkv_summary else (out_root / "export_plkv_summary.json")
    plkv_summary = json.loads(plkv_summary_path.read_text(encoding="utf-8"))
    if args.quant_granularity == "auto":
        summary_gran = plkv_summary.get("quant_granularity", "lpbq")
        quant_granularity = summary_gran if summary_gran in VALID_COMPILE_GRANULARITIES else "lpbq"
    else:
        quant_granularity = args.quant_granularity
    decoupled_bos_kv = bool(args.decoupled_bos_kv or plkv_summary.get("decoupled_bos_kv", False))
    rope_qk_eq_enabled = bool((plkv_summary.get("rope_qk_equalization") or {}).get("enabled", False))

    sensitive_layer_names: set[str] | None = None
    if args.sensitive_layers_json:
        sens_data = json.loads(Path(args.sensitive_layers_json).read_text(encoding="utf-8"))
        sensitive_layer_names = set(sens_data.get("protected_w8a16", []))
        print(f"Loaded {len(sensitive_layer_names)} W8-protected layers from {args.sensitive_layers_json}", flush=True)

    # 2. Compile 4 weight-shared Per-Layer INT8 KV LLM shards
    embed_range = plkv_summary["embed_tokens_range"]
    print(
        f"Compiling 4 Per-Layer INT8 KV shards (granularity={quant_granularity}, "
        f"block_size={args.block_size}, decoupled_bos_kv={decoupled_bos_kv}, "
        f"rope_qk_eq={rope_qk_eq_enabled}, k16_layers={sorted(k16_layers)}, "
        f"io_mem_type={args.io_mem_type}, workers={args.workers})...",
        flush=True,
    )
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(
                compile_shard,
                s,
                embed_range,
                ctx_std,
                ctx_ws,
                out_root,
                bin_dir,
                quant_granularity,
                args.block_size,
                decoupled_bos_kv,
                args.io_mem_type,
                sensitive_layer_names,
                args.dry_run_overrides,
                k16_layers if k16_layers else None,
                args.compile_subdir,
            )
            for s in plkv_summary["shard_exports"]
        ]
        for f in futs:
            r = f.result()
            results.append(r)
            print("COMPILED_PLKV_SHARD:", json.dumps(r), flush=True)

    results.sort(key=lambda x: x["shard"])
    out = {
        "quant_granularity": quant_granularity,
        "block_size": args.block_size if quant_granularity == "lpbq" else None,
        "decoupled_bos_kv": decoupled_bos_kv,
        "rope_qk_equalization_enabled": rope_qk_eq_enabled,
        "k16_layers": sorted(k16_layers),
        "io_mem_type": args.io_mem_type,
        "vit": vit_res,
        "vit_mb": vit_res.get("size_mb", 0.0),
        "shards": results,
        "total_llm_mb": round(sum(r.get("size_mb", 0.0) for r in results), 2),
        "total_vlm_mb": round(vit_res.get("size_mb", 0.0) + sum(r.get("size_mb", 0.0) for r in results), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    sum_path = Path(args.summary_out) if args.summary_out else (out_root / "compile_plkv_summary.json")
    sum_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("ALL_SM8850_BINARIES_READY:", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
