#!/usr/bin/env python3
"""Collaborative VLM (low-frequency semantic localization) + LightTrackM SOT (high-frequency tracking).

Upgraded for Issue #11 with:
  (a) Pluggable VLM backends: `PyTorchVLMBackend` (PC GPU BF16) and `QnnDeviceVLMBackend`
      (SM8850 native C++ `edgevlm_qnn` over `adb shell` or local execution).
  (b) Event-driven adaptive re-anchoring (`--reanchor-mode adaptive` alongside backward-compatible
      `periodic`): triggers on SOT confidence drop, rolling confidence drop, bbox area/aspect/velocity
      anomalies, plus a configurable safety max-interval fallback.
  (c) Asynchronous non-blocking VLM grounding (`--async-vlm`): runs VLM in a background worker thread
      on frame `t0` while SOT continues tracking frames `t0..t1` at full FPS, then propagates `B_vlm(t0)`
      forward to `t1` using SOT's accumulated displacement/scale delta with IoU sanity gating.
"""

from __future__ import annotations

import abc
import argparse
import ast
import collections
import collections.abc
import concurrent.futures
import configparser
import json
import math
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

# Compatibility shim for LightTrack on PyTorch 2.x
if "torch._six" not in sys.modules:
    _six = types.ModuleType("torch._six")
    _six.container_abcs = collections.abc
    sys.modules["torch._six"] = _six

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.paths import LIGHTTRACK_ROOT, PROJECT_ROOT as ROOT  # noqa: E402
from src.common.referring_utils import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_STOP_STRINGS,
    OUTPUT_FORMAT_COMPACT,
    OUTPUT_FORMAT_LEGACY,
    VALID_OUTPUT_FORMATS,
    build_chat_prompt,
    build_referring_prompt,
    compute_iou,
    generate_bbox_from_vlm,
    get_system_prompt,
    parse_bbox_norm1000,
    parse_bbox_norm1000_detailed,
    preprocess_image,
)
from src.qnn_deploy.run_sm8850_e2e_benchmark import (  # noqa: E402
    bootstrap_mean_ci,
    summarize_distribution,
    wilson_score_interval,
)

LIGHTTRACK_CKPT = LIGHTTRACK_ROOT / "snapshot" / "LightTrackM" / "LightTrackM.pth"
LIGHTTRACK_PATH = "back_04502514044521042540+cls_211000022+reg_100000111_ops_32"
DEFAULT_DEVICE_RUNTIME_DIR = "/data/local/tmp/edgevlm_e2e_vlm"


# ---------------------------------------------------------------------------
# Geometry & Motion-Compensation Helpers
# ---------------------------------------------------------------------------

def norm1000_to_xywh_pixel(box_norm: Sequence[float], img_w: int, img_h: int) -> tuple[float, float, float, float]:
    x1 = float(box_norm[0]) / 1000.0 * img_w
    y1 = float(box_norm[1]) / 1000.0 * img_h
    x2 = float(box_norm[2]) / 1000.0 * img_w
    y2 = float(box_norm[3]) / 1000.0 * img_h
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return x1, y1, max(4.0, x2 - x1), max(4.0, y2 - y1)


def xywh_to_xyxy(box_xywh: Sequence[float]) -> list[float]:
    x, y, w, h = [float(v) for v in box_xywh]
    return [x, y, x + w, y + h]


def compute_bounded_rect_iou(
    pred_xywh: Sequence[float],
    gt_xywh: Sequence[float],
    bound_wh: tuple[int, int] | None = None,
) -> float:
    """Official GOT-10k `rect_iou` (xywh clipped to image `(W, H)` bounds)."""
    px, py, pw, ph = [float(v) for v in pred_xywh]
    gx, gy, gw, gh = [float(v) for v in gt_xywh]
    if pw <= 0.0 or ph <= 0.0 or gw <= 0.0 or gh <= 0.0:
        return 0.0
    if bound_wh is not None:
        bw, bh = float(bound_wh[0]), float(bound_wh[1])
        px = max(0.0, min(bw, px))
        py = max(0.0, min(bh, py))
        pw = max(0.0, min(bw - px, pw))
        ph = max(0.0, min(bh - py, ph))
        gx = max(0.0, min(bw, gx))
        gy = max(0.0, min(bh, gy))
        gw = max(0.0, min(bw - gx, gw))
        gh = max(0.0, min(bh - gy, gh))
    ix1 = max(px, gx)
    iy1 = max(py, gy)
    ix2 = min(px + pw, gx + gw)
    iy2 = min(py + ph, gy + gh)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = pw * ph + gw * gh - inter
    eps = float(np.finfo(float).eps)
    return float(max(0.0, min(1.0, inter / (union + eps))))


# ---------------------------------------------------------------------------
# GOT-10k Val Loader & Natural Query Builder
# ---------------------------------------------------------------------------

_GOT10K_INVALID_TOKENS = {"", "n/a", "na", "none", "unknown", "other", "others", "no motion"}
_GOT10K_MOTION_REMAP = {
    "active flight": "flying",
    "peristalsis": "crawling",
    "football": "playing football",
}


def build_got10k_query(meta_info: dict[str, str], query_style: str = "object_motion") -> str:
    """Build a concise natural referring query from GOT-10k `meta_info.ini` fields."""
    obj = str(meta_info.get("object_class", "")).strip()
    mot = str(meta_info.get("motion_class", "")).strip()
    maj = str(meta_info.get("major_class", "")).strip()

    if obj.lower() in _GOT10K_INVALID_TOKENS:
        obj = maj if maj.lower() not in _GOT10K_INVALID_TOKENS else "target object"

    mot_clean = ""
    if mot.lower() not in _GOT10K_INVALID_TOKENS:
        mot_mapped = _GOT10K_MOTION_REMAP.get(mot.lower(), mot)
        if mot_mapped.lower() != obj.lower():
            mot_clean = mot_mapped

    if query_style == "object_only":
        return obj
    if query_style == "major_class":
        return maj if maj.lower() not in _GOT10K_INVALID_TOKENS else obj
    if query_style == "major_motion":
        maj_clean = maj if maj.lower() not in _GOT10K_INVALID_TOKENS else obj
        return f"{maj_clean} {mot_clean}".strip() if (mot_clean and mot_clean.lower() != maj_clean.lower()) else maj_clean
    if query_style == "object_major_motion":
        noun = (
            f"{obj} ({maj})"
            if (maj.lower() not in _GOT10K_INVALID_TOKENS and maj.lower() != obj.lower())
            else obj
        )
        return f"{noun} {mot_clean}".strip()
    if query_style == "object_motion":
        return f"{obj} {mot_clean}".strip()
    raise ValueError(f"Unsupported got10k query_style: {query_style!r}")


def load_got10k_val_sequences(
    val_dir: str | Path,
    query_style: str = "object_motion",
) -> list[dict[str, Any]]:
    """Load official GOT-10k `val` split (180 sequences) with groundtruth, absence, cover & meta_info."""
    root = Path(val_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"GOT-10k val directory not found: {root}")

    list_txt = root / "list.txt"
    if list_txt.exists():
        seq_names = [line.strip() for line in list_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        seq_names = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name.startswith("GOT-10k_"))

    sequences: list[dict[str, Any]] = []
    for seq_name in seq_names:
        sdir = root / seq_name
        gt_path = sdir / "groundtruth.txt"
        meta_path = sdir / "meta_info.ini"
        absence_path = sdir / "absence.label"
        cover_path = sdir / "cover.label"
        if not gt_path.exists():
            continue

        gt_boxes = [
            [float(x) for x in line.strip().split(",")]
            for line in gt_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        img_files = sorted(sdir.glob("*.jpg"))
        if len(img_files) != len(gt_boxes):
            raise ValueError(f"GOT-10k {seq_name}: {len(img_files)} images vs {len(gt_boxes)} GT boxes")

        if absence_path.exists():
            absences = [int(line.strip()) for line in absence_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            absences = [0] * len(gt_boxes)
        if cover_path.exists():
            covers = [int(line.strip()) for line in cover_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            covers = [8 if a == 0 else 0 for a in absences]

        meta_info: dict[str, str] = {}
        resolution: tuple[int, int] | None = None
        if meta_path.exists():
            cfg = configparser.ConfigParser()
            cfg.read(meta_path, encoding="utf-8")
            if "METAINFO" in cfg:
                meta_info = {k: v.strip() for k, v in cfg["METAINFO"].items()}
                if "resolution" in meta_info:
                    res_val = ast.literal_eval(meta_info["resolution"])
                    resolution = (int(res_val[0]), int(res_val[1]))

        query = build_got10k_query(meta_info, query_style=query_style)
        frames = [
            {
                "frame_idx": idx,
                "image_path": str(img_files[idx]),
                "gt_xywh": gt_boxes[idx],
                "absent": int(absences[idx]),
                "cover": int(covers[idx]),
            }
            for idx in range(len(gt_boxes))
        ]
        sequences.append(
            {
                "sequence": seq_name,
                "query": query,
                "meta_info": meta_info,
                "resolution": list(resolution) if resolution is not None else None,
                "frames": frames,
            }
        )
    return sequences


def xywh_to_cxcywh(box_xywh: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, w, h = [float(v) for v in box_xywh]
    return x + w * 0.5, y + h * 0.5, max(1.0, w), max(1.0, h)


def cxcywh_to_xywh(
    cx: float,
    cy: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
) -> list[float]:
    w = float(np.clip(w, 4.0, float(img_w)))
    h = float(np.clip(h, 4.0, float(img_h)))
    x1 = float(np.clip(cx - w * 0.5, 0.0, max(0.0, float(img_w) - w)))
    y1 = float(np.clip(cy - h * 0.5, 0.0, max(0.0, float(img_h) - h)))
    return [x1, y1, w, h]


def compensate_vlm_box_motion(
    vlm_box_t0: Sequence[float],
    sot_box_t0: Sequence[float],
    sot_box_t1: Sequence[float],
    img_w: int,
    img_h: int,
    sot_confs_window: Sequence[float] | None = None,
    min_alignment_iou: float = 0.15,
    min_sot_conf: float = 0.35,
    max_scale_ratio: float = 2.0,
) -> tuple[list[float], dict[str, Any]]:
    """Propagate an async VLM bbox from frame `t0` to current frame `t1` using SOT displacement/scale delta.

    If SOT was tracking the same object smoothly during `[t0, t1]` (`IoU(B_vlm(t0), B_sot(t0)) >= min_alignment_iou`
    and mean SOT confidence >= `min_sot_conf`), apply SOT's accumulated center shift `(dx, dy)` and clamped
    scale ratio `(sw, sh)`. Otherwise (SOT had drifted onto background/distractor), return `B_vlm(t0)` directly
    without corrupting it with distractor motion.
    """
    vcx0, vcy0, vw0, vh0 = xywh_to_cxcywh(vlm_box_t0)
    scx0, scy0, sw0, sh0 = xywh_to_cxcywh(sot_box_t0)
    scx1, scy1, sw1, sh1 = xywh_to_cxcywh(sot_box_t1)

    iou_t0 = compute_iou(xywh_to_xyxy(vlm_box_t0), xywh_to_xyxy(sot_box_t0))
    mean_conf = float(np.mean(sot_confs_window)) if sot_confs_window else 1.0

    dx = scx1 - scx0
    dy = scy1 - scy0
    scale_w = float(np.clip(sw1 / max(sw0, 1.0), 1.0 / max_scale_ratio, max_scale_ratio))
    scale_h = float(np.clip(sh1 / max(sh0, 1.0), 1.0 / max_scale_ratio, max_scale_ratio))

    if iou_t0 >= min_alignment_iou and mean_conf >= min_sot_conf:
        prop_box = cxcywh_to_xywh(
            vcx0 + dx,
            vcy0 + dy,
            vw0 * scale_w,
            vh0 * scale_h,
            img_w=img_w,
            img_h=img_h,
        )
        motion_applied = True
    else:
        prop_box = cxcywh_to_xywh(vcx0, vcy0, vw0, vh0, img_w=img_w, img_h=img_h)
        motion_applied = False

    return prop_box, {
        "dx": round(dx, 2),
        "dy": round(dy, 2),
        "scale_w": round(scale_w, 4),
        "scale_h": round(scale_h, 4),
        "iou_t0": round(iou_t0, 4),
        "mean_sot_conf": round(mean_conf, 4),
        "motion_applied": motion_applied,
    }


def should_accept_vlm_update(
    vlm_box_t1: Sequence[float],
    sot_box_t1: Sequence[float] | None,
    trigger_reason: str,
    sot_conf_t1: float,
    img_w: int,
    img_h: int,
    high_conf_guard: float = 0.85,
    gate_iou_min: float = 0.10,
) -> tuple[bool, str]:
    """IoU and geometry sanity gate before re-initializing SOT with a VLM box."""
    _, _, w, h = [float(v) for v in vlm_box_t1]
    img_area = max(1.0, float(img_w * img_h))
    area_frac = (w * h) / img_area
    if w < 4.0 or h < 4.0 or area_frac < 1e-4 or area_frac > 0.99:
        return False, "degenerate_box"

    # Protect ultra-confident SOT from a hallucinated preventive/periodic VLM re-anchor
    if (
        sot_box_t1 is not None
        and trigger_reason in ("max_interval", "periodic")
        and sot_conf_t1 >= high_conf_guard
    ):
        iou_t1 = compute_iou(xywh_to_xyxy(vlm_box_t1), xywh_to_xyxy(sot_box_t1))
        if iou_t1 < gate_iou_min:
            return False, f"iou_gate_rejected(iou={iou_t1:.3f},conf={sot_conf_t1:.3f})"

    return True, "accepted"


# ---------------------------------------------------------------------------
# Pluggable VLM Backends
# ---------------------------------------------------------------------------

@dataclass
class VLMGroundingResult:
    bbox_norm1000: list[float] | None
    raw_text: str
    latency_ms: float
    metrics: dict[str, Any] = field(default_factory=dict)


class BaseVLMBackend(abc.ABC):
    """Abstract VLM grounding backend (local PyTorch GPU, SM8850 QNN C++, GT-init, precomputed, or mock)."""

    name: str = "base"

    @abc.abstractmethod
    def ground(
        self,
        image_path: str | Path | None,
        query: str,
        rgb_frame: np.ndarray | None = None,
    ) -> VLMGroundingResult:
        """Locate `query` in the image and return normalized [0..1000] bbox + telemetry."""

    def ground_for_sequence(
        self,
        sequence: str,
        image_path: str | Path | None,
        query: str,
        rgb_frame: np.ndarray | None = None,
    ) -> VLMGroundingResult:
        return self.ground(image_path, query, rgb_frame=rgb_frame)

    def close(self) -> None:
        return None


class GTInitBackend(BaseVLMBackend):
    """Explicit Ground-Truth Frame-0 upper-bound backend (pure SOT ceiling; never used for VLM runs)."""

    name: str = "gt_init"

    def ground(
        self,
        image_path: str | Path | None,
        query: str,
        rgb_frame: np.ndarray | None = None,
    ) -> VLMGroundingResult:
        raise RuntimeError("GTInitBackend is handled directly via exact Frame-0 GT bbox in run_sequence_tracking.")


class PrecomputedInitVLMBackend(BaseVLMBackend):
    """Serves precomputed Frame-0 VLM results (e.g. from a batched SM8850 QNN session) by sequence name."""

    def __init__(self, results_by_seq: dict[str, VLMGroundingResult], name: str = "precomputed") -> None:
        self.name = name
        self.results_by_seq = dict(results_by_seq)

    @classmethod
    def from_json(cls, path: str | Path) -> "PrecomputedInitVLMBackend":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        name = str(data.get("backend", "precomputed"))
        entries = data.get("results", data)
        mapping: dict[str, VLMGroundingResult] = {}
        if isinstance(entries, list):
            for item in entries:
                seq = str(item["sequence"])
                mapping[seq] = VLMGroundingResult(
                    bbox_norm1000=item.get("bbox_norm1000"),
                    raw_text=str(item.get("raw_text", "")),
                    latency_ms=float(item.get("latency_ms", 0.0)),
                    metrics=dict(item.get("metrics", {})),
                )
        elif isinstance(entries, dict):
            for seq, item in entries.items():
                mapping[str(seq)] = VLMGroundingResult(
                    bbox_norm1000=item.get("bbox_norm1000"),
                    raw_text=str(item.get("raw_text", "")),
                    latency_ms=float(item.get("latency_ms", 0.0)),
                    metrics=dict(item.get("metrics", {})),
                )
        return cls(mapping, name=name)

    def ground(
        self,
        image_path: str | Path | None,
        query: str,
        rgb_frame: np.ndarray | None = None,
    ) -> VLMGroundingResult:
        raise RuntimeError("PrecomputedInitVLMBackend requires ground_for_sequence(sequence, ...)")

    def ground_for_sequence(
        self,
        sequence: str,
        image_path: str | Path | None,
        query: str,
        rgb_frame: np.ndarray | None = None,
    ) -> VLMGroundingResult:
        if sequence not in self.results_by_seq:
            raise KeyError(f"Sequence {sequence!r} not found in PrecomputedInitVLMBackend")
        return self.results_by_seq[sequence]


class PyTorchVLMBackend(BaseVLMBackend):
    """Local PyTorch BF16/FP16 HuggingFace InternVL3.5-2B backend (PC GPU/CPU)."""

    def __init__(
        self,
        model_dir: str | Path,
        token_budget: int = 64,
        device: str = "cuda:0",
        dtype_name: str = "bfloat16",
        output_format: str = OUTPUT_FORMAT_LEGACY,
        max_new_tokens: int | None = None,
        stop_strings: Sequence[str] | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name = f"pytorch:{device}"
        self.model_dir = str(model_dir)
        self.token_budget = int(token_budget)
        self.device = device
        self.dtype = getattr(torch, dtype_name)
        self.output_format = output_format
        self.max_new_tokens = max_new_tokens
        self.stop_strings = list(stop_strings) if stop_strings is not None else None
        self._lock = threading.Lock()
        self._cuda_stream = torch.cuda.Stream(device=device) if str(device).startswith("cuda") and torch.cuda.is_available() else None

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, trust_remote_code=True, use_fast=False, local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            self.model_dir,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=True,
            use_flash_attn=False,
        ).eval().to(self.device)

    def ground(
        self,
        image_path: str | Path | None,
        query: str,
        rgb_frame: np.ndarray | None = None,
    ) -> VLMGroundingResult:
        import torch

        img_input = rgb_frame if rgb_frame is not None else image_path
        if img_input is None:
            raise ValueError("PyTorchVLMBackend.ground requires either image_path or rgb_frame")

        with self._lock:
            t0 = time.perf_counter()
            if self._cuda_stream is not None:
                with torch.cuda.stream(self._cuda_stream):
                    text, pred_norm = generate_bbox_from_vlm(
                        self.model,
                        self.tokenizer,
                        img_input,
                        query,
                        token_budget=self.token_budget,
                        max_new_tokens=self.max_new_tokens,
                        device=self.device,
                        dtype=self.dtype,
                        output_format=self.output_format,
                        stop_strings=self.stop_strings,
                    )
                self._cuda_stream.synchronize()
            else:
                text, pred_norm = generate_bbox_from_vlm(
                    self.model,
                    self.tokenizer,
                    img_input,
                    query,
                    token_budget=self.token_budget,
                    max_new_tokens=self.max_new_tokens,
                    device=self.device,
                    dtype=self.dtype,
                    output_format=self.output_format,
                    stop_strings=self.stop_strings,
                )
            dt_ms = (time.perf_counter() - t0) * 1000.0
        return VLMGroundingResult(
            bbox_norm1000=pred_norm,
            raw_text=text,
            latency_ms=dt_ms,
            metrics={"backend": self.name, "output_format": self.output_format},
        )


def parse_e2e_case_result_stdout(stdout: str) -> dict[str, Any]:
    """Extract the last `E2E_CASE_RESULT: {...}` JSON object from `edgevlm_qnn` stdout."""
    parsed: dict[str, Any] | None = None
    for line in stdout.splitlines():
        if line.startswith("E2E_CASE_RESULT:"):
            parsed = json.loads(line.split("E2E_CASE_RESULT:", 1)[1].strip())
    if parsed is None:
        raise RuntimeError(f"No E2E_CASE_RESULT line found in edgevlm_qnn stdout:\n{stdout[-1500:]}")
    return parsed


class QnnDeviceVLMBackend(BaseVLMBackend):
    """SM8850 C++ QNN engine (`edgevlm_qnn`) backend via `adb shell` or local execution."""

    def __init__(
        self,
        runtime_dir: str | Path = DEFAULT_DEVICE_RUNTIME_DIR,
        tokenizer_dir: str | Path | None = None,
        tokenizer: Any | None = None,
        execution_mode: str = "adb",
        token_budget: int = 256,
        output_format: str = OUTPUT_FORMAT_COMPACT,
        bins_subdir: str = "qnn_bins_plkv",
        max_new_tokens: int | None = None,
        stop_string: str | None = None,
        threads: int = 6,
        shared_buffer: bool | None = None,
        lm_head_mode: str | None = None,
        embed_mode: str | None = None,
        unified_vocab: bool = False,
        max_kv_len: int | None = None,
        prompt_cache: bool | None = None,
        prompt_cache_dir: str | None = None,
        legacy_mode: bool = False,
        coord_fsm: bool = False,
        adb_serial: str | None = None,
        timeout_s: int = 120,
        work_dir: str | Path | None = None,
        command_runner: Callable[[list[str]], subprocess.CompletedProcess] | None = None,
    ) -> None:
        if execution_mode not in ("adb", "local"):
            raise ValueError(f"Unsupported execution_mode={execution_mode!r}; expected 'adb' or 'local'")
        self.name = f"qnn:{execution_mode}"
        self.runtime_dir = str(runtime_dir).rstrip("/")
        self.execution_mode = execution_mode
        self.token_budget = int(token_budget)
        self.output_format = output_format
        self.bins_subdir = bins_subdir
        self.max_new_tokens = (
            int(max_new_tokens) if max_new_tokens is not None else DEFAULT_MAX_NEW_TOKENS[output_format]
        )
        if stop_string is None:
            self.stop_string = DEFAULT_STOP_STRINGS[output_format] if output_format == OUTPUT_FORMAT_COMPACT else ""
        else:
            self.stop_string = stop_string
        self.threads = int(threads)
        self.shared_buffer = shared_buffer
        self.lm_head_mode = lm_head_mode
        self.embed_mode = embed_mode
        self.unified_vocab = bool(unified_vocab)
        self.max_kv_len = max_kv_len
        self.prompt_cache = prompt_cache
        self.prompt_cache_dir = prompt_cache_dir
        self.legacy_mode = bool(legacy_mode)
        self.coord_fsm = bool(coord_fsm)
        self.adb_serial = adb_serial
        self.timeout_s = int(timeout_s)
        self._runner = command_runner or self._default_runner
        self._lock = threading.Lock()
        self._last_prompt_key: tuple[str, str, int] | None = None
        self._remote_case_ready = False

        self._tmp_dir_obj: tempfile.TemporaryDirectory | None = None
        if work_dir is not None:
            self.work_dir = Path(work_dir)
            self.work_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._tmp_dir_obj = tempfile.TemporaryDirectory(prefix="edgevlm_qnn_vlm_")
            self.work_dir = Path(self._tmp_dir_obj.name)

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer

            tok_src = str(tokenizer_dir or (ROOT / "models" / "finetuned" / "internvl3_5-2b-referring-tb256"))
            self.tokenizer = AutoTokenizer.from_pretrained(
                tok_src, trust_remote_code=True, use_fast=False, local_files_only=True
            )

    def _default_runner(self, cmd: list[str]) -> subprocess.CompletedProcess:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=self.timeout_s)
        if proc.returncode != 0:
            raise RuntimeError(
                f"QnnDeviceVLMBackend command failed ({proc.returncode}): {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
            )
        return proc

    def _adb_prefix(self) -> list[str]:
        return ["adb", "-s", self.adb_serial] if self.adb_serial else ["adb"]

    def build_engine_args(self, case_dir: str | Sequence[str]) -> list[str]:
        """Build exact CLI arguments for `edgevlm_qnn` (single-case or batched multi-case)."""
        case_dirs = [case_dir] if isinstance(case_dir, str) else list(case_dir)
        args = [
            f"{self.runtime_dir}/edgevlm_qnn",
            self.runtime_dir,
            *case_dirs,
            "--bins-subdir",
            self.bins_subdir,
            "--max-tokens",
            str(self.max_new_tokens),
            "--threads",
            str(self.threads),
        ]
        if self.stop_string:
            args.extend(["--stop-string", self.stop_string])
        if self.legacy_mode:
            args.append("--legacy-mode")
        if self.shared_buffer is True:
            args.append("--shared-buffer")
        elif self.shared_buffer is False:
            args.append("--no-shared-buffer")
        if self.lm_head_mode:
            args.extend(["--lm-head-mode", self.lm_head_mode])
        if self.embed_mode:
            args.extend(["--embed-mode", self.embed_mode])
        if self.unified_vocab:
            args.append("--unified-vocab")
        if self.max_kv_len is not None:
            args.extend(["--max-kv-len", str(int(self.max_kv_len))])
        if self.prompt_cache is True:
            args.append("--prompt-cache")
        elif self.prompt_cache is False:
            args.append("--no-prompt-cache")
        if self.prompt_cache_dir:
            args.extend(["--prompt-cache-dir", self.prompt_cache_dir])
        if self.coord_fsm:
            args.append("--coord-fsm")
        return args

    def build_shell_command(self, case_dir: str | Sequence[str]) -> list[str]:
        """Build full local or `adb shell` subprocess command list."""
        engine_args = self.build_engine_args(case_dir)
        if self.execution_mode == "local":
            return engine_args
        quoted_args = " ".join(shlex.quote(a) for a in engine_args)
        shell_str = (
            f"cd {shlex.quote(self.runtime_dir)} && "
            f"LD_LIBRARY_PATH={shlex.quote(self.runtime_dir)}:/system/lib64:/vendor/lib64 "
            f"ADSP_LIBRARY_PATH='{self.runtime_dir};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp' "
            f"{quoted_args}"
        )
        return self._adb_prefix() + ["shell", shell_str]

    def ground_batch(
        self,
        sequences: Sequence[dict[str, Any]],
        cases_dir: str | Path,
        remote_subdir: str = "got10k_val_cases",
        batch_size: int = 180,
        stdout_log_path: str | Path | None = None,
        skip_push: bool = False,
    ) -> dict[str, VLMGroundingResult]:
        """Run Frame-0 VLM grounding for all sequences in one (or few) batched `edgevlm_qnn` sessions."""
        host_cases = Path(cases_dir)
        host_cases.mkdir(parents=True, exist_ok=True)
        sys_prompt = get_system_prompt(self.output_format)

        manifest: list[dict[str, Any]] = []
        for idx, seq in enumerate(sequences):
            f0 = seq["frames"][0]
            query = seq["query"]
            cdir = host_cases / f"case_{idx}"
            cdir.mkdir(parents=True, exist_ok=True)
            pix_path = cdir / "pixel_values.raw"
            ids_path = cdir / "prompt_ids.bin"

            px = preprocess_image(f0["image_path"]).numpy().astype(np.float32)
            pix_path.write_bytes(px.tobytes())

            prompt_raw = build_referring_prompt(query, output_format=self.output_format)
            chat_prompt = build_chat_prompt(self.tokenizer, prompt_raw, self.token_budget, system_prompt=sys_prompt)
            prompt_ids = self.tokenizer(chat_prompt, return_tensors="pt").input_ids[0].tolist()
            ids_path.write_bytes(np.asarray(prompt_ids, dtype=np.int32).tobytes())

            info = {
                "case_id": idx,
                "sequence": seq["sequence"],
                "image_path": f0["image_path"],
                "query": query,
                "gt_xywh": f0.get("gt_xywh"),
                "prompt_len": len(prompt_ids),
                "output_format": self.output_format,
            }
            (cdir / "meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            manifest.append(info)

        (host_cases / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        if self.execution_mode == "adb":
            remote_root = f"{self.runtime_dir}/{remote_subdir}"
            if not skip_push:
                # Single fast directory push instead of N individual pushes
                self._runner(self._adb_prefix() + ["shell", f"rm -rf {shlex.quote(remote_root)} && mkdir -p {shlex.quote(remote_root)}"])
                push_proc = subprocess.run(
                    self._adb_prefix() + ["push", f"{str(host_cases)}/.", f"{remote_root}/"],
                    text=True,
                    capture_output=True,
                    timeout=max(600, len(manifest) * 5),
                )
                if push_proc.returncode != 0:
                    raise RuntimeError(f"adb push failed:\n{push_proc.stdout}\n{push_proc.stderr}")
            exec_case_roots = [f"{remote_root}/case_{m['case_id']}" for m in manifest]
        else:
            exec_case_roots = [str(host_cases / f"case_{m['case_id']}") for m in manifest]

        all_stdout: list[str] = []
        all_stderr: list[str] = []
        results_by_seq: dict[str, VLMGroundingResult] = {}
        chunk = max(1, int(batch_size))

        for start in range(0, len(manifest), chunk):
            sub_manifest = manifest[start : start + chunk]
            sub_dirs = exec_case_roots[start : start + chunk]
            cmd = self.build_shell_command(sub_dirs)
            proc = subprocess.run(
                cmd,
                text=True,
                capture_output=True,
                timeout=max(900, len(sub_manifest) * 15),
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Batched edgevlm_qnn failed ({proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
                )
            all_stdout.append(proc.stdout)
            all_stderr.append(proc.stderr)
            for line in proc.stdout.splitlines():
                if line.startswith("E2E_CASE_RESULT:"):
                    item = json.loads(line.split("E2E_CASE_RESULT:", 1)[1].strip())
                    cid = int(Path(str(item["case_dir"])).name.split("_")[-1])
                    seq_name = manifest[cid]["sequence"]
                    text = str(item.get("decoded_text", ""))
                    pred_norm = parse_bbox_norm1000(text)
                    metrics = dict(item)
                    metrics["backend"] = f"{self.name}:batched"
                    results_by_seq[seq_name] = VLMGroundingResult(
                        bbox_norm1000=pred_norm,
                        raw_text=text,
                        latency_ms=float(item.get("e2e_ms", 0.0)),
                        metrics=metrics,
                    )

        if stdout_log_path is not None:
            lp = Path(stdout_log_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(
                "\n".join(all_stdout) + "\n--- STDERR ---\n" + "\n".join(all_stderr),
                encoding="utf-8",
            )

        if len(results_by_seq) != len(manifest):
            raise RuntimeError(
                f"Expected {len(manifest)} E2E_CASE_RESULT items from batched run, got {len(results_by_seq)}"
            )
        return results_by_seq

    def _prepare_case_files(
        self,
        image_path: str | Path | None,
        query: str,
        rgb_frame: np.ndarray | None,
    ) -> tuple[Path, bool]:
        case_dir = self.work_dir / "live_case"
        case_dir.mkdir(parents=True, exist_ok=True)
        img_input = rgb_frame if rgb_frame is not None else image_path
        if img_input is None:
            raise ValueError("QnnDeviceVLMBackend.ground requires either image_path or rgb_frame")

        px = preprocess_image(img_input).numpy().astype(np.float32)
        (case_dir / "pixel_values.raw").write_bytes(px.tobytes())

        prompt_key = (query, self.output_format, self.token_budget)
        prompt_changed = prompt_key != self._last_prompt_key or not (case_dir / "prompt_ids.bin").exists()
        if prompt_changed:
            prompt_raw = build_referring_prompt(query, output_format=self.output_format)
            sys_prompt = get_system_prompt(self.output_format)
            chat_prompt = build_chat_prompt(
                self.tokenizer, prompt_raw, self.token_budget, system_prompt=sys_prompt
            )
            prompt_ids = self.tokenizer(chat_prompt, return_tensors="pt").input_ids[0].tolist()
            (case_dir / "prompt_ids.bin").write_bytes(np.asarray(prompt_ids, dtype=np.int32).tobytes())
            self._last_prompt_key = prompt_key
        return case_dir, prompt_changed

    def ground(
        self,
        image_path: str | Path | None,
        query: str,
        rgb_frame: np.ndarray | None = None,
    ) -> VLMGroundingResult:
        with self._lock:
            t0 = time.perf_counter()
            local_case_dir, prompt_changed = self._prepare_case_files(image_path, query, rgb_frame)

            if self.execution_mode == "adb":
                remote_case_dir = f"{self.runtime_dir}/live_vlm_case"
                if not self._remote_case_ready:
                    self._runner(self._adb_prefix() + ["shell", f"mkdir -p {shlex.quote(remote_case_dir)}"])
                    self._remote_case_ready = True
                self._runner(
                    self._adb_prefix()
                    + ["push", str(local_case_dir / "pixel_values.raw"), f"{remote_case_dir}/pixel_values.raw"]
                )
                if prompt_changed:
                    self._runner(
                        self._adb_prefix()
                        + ["push", str(local_case_dir / "prompt_ids.bin"), f"{remote_case_dir}/prompt_ids.bin"]
                    )
                cmd = self.build_shell_command(remote_case_dir)
            else:
                cmd = self.build_shell_command(str(local_case_dir))

            proc = self._runner(cmd)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            result = parse_e2e_case_result_stdout(proc.stdout)
            text = str(result.get("decoded_text", ""))
            pred_norm = parse_bbox_norm1000(text)
            metrics = dict(result)
            metrics["wall_ms"] = round(wall_ms, 2)
            metrics["backend"] = self.name
            return VLMGroundingResult(
                bbox_norm1000=pred_norm,
                raw_text=text,
                latency_ms=float(result.get("e2e_ms", wall_ms)),
                metrics=metrics,
            )

    def close(self) -> None:
        if self._tmp_dir_obj is not None:
            self._tmp_dir_obj.cleanup()
            self._tmp_dir_obj = None


# ---------------------------------------------------------------------------
# Pluggable SOT Tracker Wrapper
# ---------------------------------------------------------------------------

@dataclass
class SOTStepResult:
    bbox_xywh: list[float]
    confidence: float
    latency_ms: float


class BaseSOTTracker(abc.ABC):
    """Abstract single-object tracker interface."""

    @abc.abstractmethod
    def init(self, rgb_frame: np.ndarray, box_xywh: Sequence[float]) -> Any:
        """Initialize tracker state from `[x, y, w, h]` pixel bbox."""

    @abc.abstractmethod
    def track(self, state: Any, rgb_frame: np.ndarray) -> tuple[Any, SOTStepResult]:
        """Track target on `rgb_frame` and return updated state + bbox & confidence."""


class _AttrDict(dict):
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


class LightTrackMSOTTracker(BaseSOTTracker):
    """LightTrackM (1.97M) high-frequency SOT wrapper exposing peak sigmoid confidence."""

    def __init__(self, device: str = "cuda:0") -> None:
        sys.path.insert(0, str(LIGHTTRACK_ROOT))
        import lib.models.models as lt_models
        from lib.tracker.lighttrack import Lighttrack
        from lib.utils.utils import cxy_wh_2_rect, load_pretrain

        self._cxy_wh_2_rect = cxy_wh_2_rect
        info = _AttrDict(
            arch="LightTrackM_Subnet",
            dataset="VOT2019",
            stride=16,
            even=0,
            path_name=LIGHTTRACK_PATH,
        )
        self.siam_net = lt_models.__dict__["LightTrackM_Subnet"](
            path_name=info.path_name, stride=info.stride
        )
        self.siam_net = load_pretrain(self.siam_net, str(LIGHTTRACK_CKPT)).eval().to(device)
        self.siam_tracker = Lighttrack(info)

    def init(self, rgb_frame: np.ndarray, box_xywh: Sequence[float]) -> Any:
        x, y, w, h = [float(v) for v in box_xywh]
        target_pos = np.array([x + w * 0.5, y + h * 0.5], dtype=np.float64)
        target_sz = np.array([max(4.0, w), max(4.0, h)], dtype=np.float64)
        return self.siam_tracker.init(rgb_frame, target_pos, target_sz, self.siam_net)

    def track(self, state: Any, rgb_frame: np.ndarray) -> tuple[Any, SOTStepResult]:
        t0 = time.perf_counter()
        state = self.siam_tracker.track(state, rgb_frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        pred_xywh = [float(v) for v in self._cxy_wh_2_rect(state["target_pos"], state["target_sz"])]
        cls_score = state.get("cls_score")
        confidence = float(np.max(cls_score)) if cls_score is not None else 1.0
        return state, SOTStepResult(bbox_xywh=pred_xywh, confidence=confidence, latency_ms=dt_ms)


# ---------------------------------------------------------------------------
# Event-Driven Re-Anchoring Controller
# ---------------------------------------------------------------------------

@dataclass
class AdaptiveReanchorConfig:
    mode: str = "adaptive"  # "adaptive" | "periodic" | "init_only"
    reanchor_interval: int = 30  # used in periodic mode
    max_reanchor_interval: int = 90  # safety fallback in adaptive mode (0 disables)
    min_reanchor_gap: int = 5  # cooldown frames between triggers in adaptive mode
    conf_threshold: float = 0.45  # absolute SOT confidence threshold
    conf_drop_delta: float = 0.20  # drop below rolling confident mean
    conf_window: int = 10  # rolling history length
    area_ratio_max: float = 1.80  # trigger if area jumps by >1.8x or shrinks <1/1.8x
    aspect_ratio_max: float = 1.70  # trigger if w/h changes by >1.7x
    velocity_jump_thresh: float = 0.85  # center jump > 0.85 * previous box diagonal
    high_conf_guard: float = 0.85  # IoU sanity gate threshold for preventive re-anchors
    gate_iou_min: float = 0.10  # min IoU to accept a preventive re-anchor during high conf


class AdaptiveReanchorController:
    """Decides when VLM semantic re-anchoring is needed based on SOT confidence & bbox kinematics."""

    def __init__(self, config: AdaptiveReanchorConfig) -> None:
        if config.mode not in ("adaptive", "periodic", "init_only"):
            raise ValueError(f"Unsupported reanchor mode: {config.mode!r}")
        self.cfg = config
        self.reset()

    def reset(self) -> None:
        self.last_vlm_frame: int = -10**9
        self.prev_box: list[float] | None = None
        self.conf_history: collections.deque[float] = collections.deque(maxlen=max(1, self.cfg.conf_window))

    def mark_vlm_triggered(self, frame_idx: int) -> None:
        self.last_vlm_frame = frame_idx

    def mark_reanchored(self, frame_idx: int, new_box: Sequence[float]) -> None:
        self.last_vlm_frame = frame_idx
        self.prev_box = [float(v) for v in new_box]
        self.conf_history.clear()

    def evaluate(
        self,
        frame_idx: int,
        box_xywh: Sequence[float] | None,
        confidence: float,
        has_state: bool,
        vlm_in_flight: bool = False,
    ) -> tuple[bool, str]:
        """Evaluate whether frame `frame_idx` should trigger VLM re-anchoring and update rolling stats."""
        if self.cfg.mode == "init_only":
            return (True, "init") if frame_idx == 0 else (False, "none")

        if frame_idx == 0 or not has_state:
            return True, "init"

        if self.cfg.mode == "periodic":
            if not vlm_in_flight and self.cfg.reanchor_interval > 0 and (frame_idx % self.cfg.reanchor_interval == 0):
                return True, "periodic"
            return False, "none"

        # Adaptive mode
        frames_since_vlm = frame_idx - self.last_vlm_frame
        reason = "none"
        trigger = False

        if not vlm_in_flight and frames_since_vlm >= self.cfg.min_reanchor_gap:
            if confidence < self.cfg.conf_threshold:
                trigger, reason = True, "conf_low"
            elif len(self.conf_history) >= 3 and (float(np.mean(self.conf_history)) - confidence) >= self.cfg.conf_drop_delta:
                trigger, reason = True, "conf_drop"
            elif box_xywh is not None and self.prev_box is not None:
                pcx, pcy, pw, ph = xywh_to_cxcywh(self.prev_box)
                ccx, ccy, cw, ch = xywh_to_cxcywh(box_xywh)
                prev_area = max(1.0, pw * ph)
                cur_area = max(1.0, cw * ch)
                area_ratio = max(cur_area / prev_area, prev_area / cur_area)
                prev_ar = pw / max(ph, 1.0)
                cur_ar = cw / max(ch, 1.0)
                ar_ratio = max(cur_ar / max(prev_ar, 1e-6), prev_ar / max(cur_ar, 1e-6))
                diag = max(1.0, math.hypot(pw, ph))
                vel_norm = math.hypot(ccx - pcx, ccy - pcy) / diag

                if area_ratio >= self.cfg.area_ratio_max:
                    trigger, reason = True, "area_anomaly"
                elif ar_ratio >= self.cfg.aspect_ratio_max:
                    trigger, reason = True, "aspect_anomaly"
                elif vel_norm >= self.cfg.velocity_jump_thresh:
                    trigger, reason = True, "velocity_jump"

            if not trigger and self.cfg.max_reanchor_interval > 0 and frames_since_vlm >= self.cfg.max_reanchor_interval:
                trigger, reason = True, "max_interval"

        # Update rolling stats (only add non-anomalous confidence values so baseline isn't dragged down)
        if box_xywh is not None:
            self.prev_box = [float(v) for v in box_xywh]
        if confidence >= self.cfg.conf_threshold and not trigger:
            self.conf_history.append(float(confidence))
        elif len(self.conf_history) == 0:
            self.conf_history.append(float(confidence))

        return trigger, reason


# ---------------------------------------------------------------------------
# Sequence Tracking Execution Engine (Sync & Async Non-Blocking)
# ---------------------------------------------------------------------------

def _load_rgb_frame(frame: dict[str, Any]) -> np.ndarray:
    if "rgb_frame" in frame and frame["rgb_frame"] is not None:
        return frame["rgb_frame"]
    import cv2

    bgr = cv2.imread(frame["image_path"])
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {frame['image_path']}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _compute_frame_iou(
    pred_xywh: Sequence[float],
    gt_xywh: Sequence[float],
    img_w: int,
    img_h: int,
    use_bounded_iou: bool,
) -> float:
    if use_bounded_iou:
        return compute_bounded_rect_iou(pred_xywh, gt_xywh, bound_wh=(img_w, img_h))
    if pred_xywh[2] <= 0.0 or pred_xywh[3] <= 0.0:
        return 0.0
    return compute_iou(xywh_to_xyxy(pred_xywh), xywh_to_xyxy(gt_xywh))


def run_sequence_tracking(
    seq: dict[str, Any],
    vlm_backend: BaseVLMBackend,
    sot_tracker: BaseSOTTracker,
    reanchor_cfg: AdaptiveReanchorConfig,
    async_vlm: bool = False,
    frame_interval_ms: float = 0.0,
    save_pred_boxes_path: str | Path | None = None,
    use_bounded_iou: bool = False,
) -> tuple[dict[str, Any], list[float]]:
    """Run collaborative VLM+SOT tracking on one sequence in sync, async, or init_only mode."""
    frames = seq["frames"]
    query = seq["query"]
    seq_name = str(seq["sequence"])
    controller = AdaptiveReanchorController(reanchor_cfg)
    init_only_mode = reanchor_cfg.mode == "init_only"
    effective_async = bool(async_vlm) and not init_only_mode

    state = None
    seq_ious: list[float] = []
    ious_t1_vis: list[float] = []
    ious_t1_cover: list[float] = []
    ious_t0_vis: list[float] = []
    absent_count = 0
    pred_boxes_all: list[list[float]] = []

    frame0_iou = 0.0
    frame0_parsed = False
    frame0_strict_valid = False
    frame0_clamped = False
    frame0_raw_text = ""
    frame0_box_xywh: list[float] = [0.0, 0.0, 0.0, 0.0]
    frame0_box_norm1000: list[float] | None = None
    frame0_vlm_metrics: dict[str, Any] = {}

    vlm_dispatched = 0
    vlm_completed = 0
    vlm_applied = 0
    vlm_rejected_by_gate = 0
    vlm_motion_compensated = 0
    sot_calls = 0
    vlm_time_ms = 0.0
    sot_time_ms = 0.0
    vlm_lags: list[int] = []
    trigger_counts: dict[str, int] = collections.defaultdict(int)
    post_init_frame_ms: list[float] = []

    # Trajectory buffers for async motion compensation (t0 -> t1)
    sot_boxes: dict[int, list[float]] = {}
    sot_confs: dict[int, float] = {}

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1) if effective_async else None
    pending_future: concurrent.futures.Future | None = None
    pending_meta: dict[str, Any] | None = None

    t_seq_start = time.perf_counter()
    t_loop_end = t_seq_start
    t_post_init_start: float | None = None

    try:
        for f_idx, frame in enumerate(frames):
            t_frame0 = time.perf_counter()
            rgb = _load_rgb_frame(frame)
            img_path = frame.get("image_path")
            img_h, img_w = rgb.shape[:2]
            is_absent = int(frame.get("absent", 0)) != 0
            cover_val = int(frame.get("cover", 0 if is_absent else 8))
            if is_absent:
                absent_count += 1

            # 1. Frame 0 bootstrap (or uninitialized SOT retry in adaptive/periodic modes ONLY)
            need_bootstrap = (f_idx == 0) or (state is None and not init_only_mode)
            if need_bootstrap:
                trigger_counts["init"] += 1
                if isinstance(vlm_backend, GTInitBackend):
                    gt0 = frame["gt_xywh"]
                    pred_xywh = [float(v) for v in gt0]
                    t1 = time.perf_counter()
                    state = sot_tracker.init(rgb, pred_xywh)
                    sot_time_ms += (time.perf_counter() - t1) * 1000.0
                    controller.mark_reanchored(f_idx, pred_xywh)
                    sot_boxes[f_idx] = pred_xywh
                    sot_confs[f_idx] = 1.0
                    if f_idx == 0:
                        frame0_parsed = True
                        frame0_strict_valid = True
                        frame0_raw_text = "GT_INIT"
                        frame0_box_xywh = list(pred_xywh)
                        frame0_box_norm1000 = [
                            round(pred_xywh[0] / img_w * 1000.0, 2),
                            round(pred_xywh[1] / img_h * 1000.0, 2),
                            round((pred_xywh[0] + pred_xywh[2]) / img_w * 1000.0, 2),
                            round((pred_xywh[1] + pred_xywh[3]) / img_h * 1000.0, 2),
                        ]
                else:
                    vlm_dispatched += 1
                    res = vlm_backend.ground_for_sequence(seq_name, img_path, query, rgb_frame=rgb)
                    vlm_completed += 1
                    vlm_time_ms += res.latency_ms
                    controller.mark_vlm_triggered(f_idx)
                    parsed_detail = parse_bbox_norm1000_detailed(res.raw_text)
                    if res.bbox_norm1000 is not None:
                        x, y, w, h = norm1000_to_xywh_pixel(res.bbox_norm1000, img_w, img_h)
                        pred_xywh = [x, y, w, h]
                        t1 = time.perf_counter()
                        state = sot_tracker.init(rgb, pred_xywh)
                        sot_time_ms += (time.perf_counter() - t1) * 1000.0
                        controller.mark_reanchored(f_idx, pred_xywh)
                        vlm_applied += 1
                        sot_boxes[f_idx] = pred_xywh
                        sot_confs[f_idx] = 1.0
                        if f_idx == 0:
                            frame0_parsed = True
                            frame0_strict_valid = bool(parsed_detail["strict_valid"])
                            frame0_clamped = bool(parsed_detail["clamped"])
                            frame0_raw_text = res.raw_text
                            frame0_box_xywh = list(pred_xywh)
                            frame0_box_norm1000 = list(res.bbox_norm1000)
                            frame0_vlm_metrics = dict(res.metrics)
                    else:
                        # Strict honesty: zero-area box -> 0.0 IoU, NEVER fall back to GT!
                        pred_xywh = [0.0, 0.0, 0.0, 0.0] if init_only_mode else [0.0, 0.0, 4.0, 4.0]
                        sot_boxes[f_idx] = pred_xywh
                        sot_confs[f_idx] = 0.0
                        if f_idx == 0:
                            frame0_parsed = False
                            frame0_strict_valid = False
                            frame0_clamped = False
                            frame0_raw_text = res.raw_text
                            frame0_box_xywh = list(pred_xywh)
                            frame0_box_norm1000 = None
                            frame0_vlm_metrics = dict(res.metrics)

                pred_boxes_all.append([float(v) for v in pred_xywh])
                if "gt_xywh" in frame and frame["gt_xywh"] is not None:
                    iou_val = _compute_frame_iou(pred_xywh, frame["gt_xywh"], img_w, img_h, use_bounded_iou)
                    seq_ious.append(iou_val)
                    if f_idx == 0:
                        frame0_iou = iou_val
                    if not is_absent:
                        ious_t0_vis.append(iou_val)
                        if f_idx >= 1:
                            ious_t1_vis.append(iou_val)
                    if f_idx >= 1 and cover_val > 0:
                        ious_t1_cover.append(iou_val)
                if f_idx == 0:
                    t_post_init_start = time.perf_counter()
                continue

            # 2. Steady-state frames (f_idx > 0)
            if init_only_mode:
                # Zero subsequent VLM calls; if Frame-0 VLM failed to parse, score 0.0 across all frames
                if state is not None:
                    state, step = sot_tracker.track(state, rgb)
                    sot_time_ms += step.latency_ms
                    sot_calls += 1
                    pred_xywh = step.bbox_xywh
                    sot_boxes[f_idx] = pred_xywh
                    sot_confs[f_idx] = step.confidence
                else:
                    pred_xywh = [0.0, 0.0, 0.0, 0.0]
                    sot_boxes[f_idx] = pred_xywh
                    sot_confs[f_idx] = 0.0
            elif not effective_async:
                # Synchronous mode: check periodic pre-track or adaptive post-track
                if reanchor_cfg.mode == "periodic":
                    should_trig, reason = controller.evaluate(
                        f_idx, controller.prev_box, 1.0, has_state=True, vlm_in_flight=False
                    )
                    if should_trig:
                        trigger_counts[reason] += 1
                        vlm_dispatched += 1
                        res = vlm_backend.ground_for_sequence(seq_name, img_path, query, rgb_frame=rgb)
                        vlm_completed += 1
                        vlm_time_ms += res.latency_ms
                        controller.mark_vlm_triggered(f_idx)
                        if res.bbox_norm1000 is not None:
                            x, y, w, h = norm1000_to_xywh_pixel(res.bbox_norm1000, img_w, img_h)
                            pred_xywh = [x, y, w, h]
                            t1 = time.perf_counter()
                            state = sot_tracker.init(rgb, pred_xywh)
                            sot_time_ms += (time.perf_counter() - t1) * 1000.0
                            controller.mark_reanchored(f_idx, pred_xywh)
                            vlm_applied += 1
                            sot_boxes[f_idx] = pred_xywh
                            sot_confs[f_idx] = 1.0
                        else:
                            state, step = sot_tracker.track(state, rgb)
                            sot_time_ms += step.latency_ms
                            sot_calls += 1
                            pred_xywh = step.bbox_xywh
                            sot_boxes[f_idx] = pred_xywh
                            sot_confs[f_idx] = step.confidence
                    else:
                        state, step = sot_tracker.track(state, rgb)
                        sot_time_ms += step.latency_ms
                        sot_calls += 1
                        pred_xywh = step.bbox_xywh
                        sot_boxes[f_idx] = pred_xywh
                        sot_confs[f_idx] = step.confidence
                else:
                    # Adaptive sync: run SOT first to observe confidence & kinematics, then re-anchor if triggered
                    state, step = sot_tracker.track(state, rgb)
                    sot_time_ms += step.latency_ms
                    sot_calls += 1
                    pred_xywh = step.bbox_xywh
                    sot_boxes[f_idx] = pred_xywh
                    sot_confs[f_idx] = step.confidence

                    should_trig, reason = controller.evaluate(
                        f_idx, pred_xywh, step.confidence, has_state=True, vlm_in_flight=False
                    )
                    if should_trig:
                        trigger_counts[reason] += 1
                        vlm_dispatched += 1
                        res = vlm_backend.ground_for_sequence(seq_name, img_path, query, rgb_frame=rgb)
                        vlm_completed += 1
                        vlm_time_ms += res.latency_ms
                        controller.mark_vlm_triggered(f_idx)
                        if res.bbox_norm1000 is not None:
                            vlm_xywh = list(norm1000_to_xywh_pixel(res.bbox_norm1000, img_w, img_h))
                            ok, _ = should_accept_vlm_update(
                                vlm_xywh,
                                pred_xywh,
                                reason,
                                step.confidence,
                                img_w,
                                img_h,
                                high_conf_guard=reanchor_cfg.high_conf_guard,
                                gate_iou_min=reanchor_cfg.gate_iou_min,
                            )
                            if ok:
                                t1 = time.perf_counter()
                                state = sot_tracker.init(rgb, vlm_xywh)
                                sot_time_ms += (time.perf_counter() - t1) * 1000.0
                                controller.mark_reanchored(f_idx, vlm_xywh)
                                pred_xywh = vlm_xywh
                                sot_boxes[f_idx] = pred_xywh
                                vlm_applied += 1
                            else:
                                vlm_rejected_by_gate += 1
            else:
                # ASYNC NON-BLOCKING MODE:
                # (i) Run SOT immediately at full FPS without ever blocking on VLM!
                state, step = sot_tracker.track(state, rgb)
                sot_time_ms += step.latency_ms
                sot_calls += 1
                pred_xywh = step.bbox_xywh
                sot_boxes[f_idx] = pred_xywh
                sot_confs[f_idx] = step.confidence

                # (ii) Poll in-flight background VLM future (non-blocking O(1) check)
                if pending_future is not None and pending_future.done():
                    meta = pending_meta or {}
                    pending_meta = None
                    try:
                        res = pending_future.result()
                    finally:
                        pending_future = None
                    vlm_completed += 1
                    vlm_time_ms += res.latency_ms

                    if res.bbox_norm1000 is not None:
                        t0_idx = int(meta["frame_idx"])
                        trig_reason = str(meta["reason"])
                        vlm_box_t0 = list(norm1000_to_xywh_pixel(res.bbox_norm1000, img_w, img_h))
                        confs_win = [sot_confs[k] for k in range(t0_idx, f_idx + 1) if k in sot_confs]
                        vlm_box_t1, comp_info = compensate_vlm_box_motion(
                            vlm_box_t0=vlm_box_t0,
                            sot_box_t0=sot_boxes[t0_idx],
                            sot_box_t1=pred_xywh,
                            img_w=img_w,
                            img_h=img_h,
                            sot_confs_window=confs_win,
                        )
                        ok, _ = should_accept_vlm_update(
                            vlm_box_t1=vlm_box_t1,
                            sot_box_t1=pred_xywh,
                            trigger_reason=trig_reason,
                            sot_conf_t1=step.confidence,
                            img_w=img_w,
                            img_h=img_h,
                            high_conf_guard=reanchor_cfg.high_conf_guard,
                            gate_iou_min=reanchor_cfg.gate_iou_min,
                        )
                        if ok:
                            t1 = time.perf_counter()
                            state = sot_tracker.init(rgb, vlm_box_t1)
                            sot_time_ms += (time.perf_counter() - t1) * 1000.0
                            controller.mark_reanchored(f_idx, vlm_box_t1)
                            pred_xywh = vlm_box_t1
                            sot_boxes[f_idx] = pred_xywh
                            vlm_applied += 1
                            vlm_lags.append(f_idx - t0_idx)
                            if comp_info["motion_applied"]:
                                vlm_motion_compensated += 1
                        else:
                            vlm_rejected_by_gate += 1

                # (iii) Evaluate event-driven / periodic re-anchoring trigger and dispatch asynchronously
                should_trig, reason = controller.evaluate(
                    f_idx,
                    pred_xywh,
                    step.confidence,
                    has_state=True,
                    vlm_in_flight=(pending_future is not None),
                )
                if should_trig and pending_future is None and executor is not None:
                    trigger_counts[reason] += 1
                    vlm_dispatched += 1
                    controller.mark_vlm_triggered(f_idx)
                    frame_snapshot = rgb.copy()
                    pending_meta = {"frame_idx": f_idx, "reason": reason}
                    pending_future = executor.submit(
                        vlm_backend.ground_for_sequence, seq_name, img_path, query, frame_snapshot
                    )

            pred_boxes_all.append([float(v) for v in pred_xywh])
            if "gt_xywh" in frame and frame["gt_xywh"] is not None:
                iou_val = _compute_frame_iou(pred_xywh, frame["gt_xywh"], img_w, img_h, use_bounded_iou)
                seq_ious.append(iou_val)
                if not is_absent:
                    ious_t0_vis.append(iou_val)
                    ious_t1_vis.append(iou_val)
                if cover_val > 0:
                    ious_t1_cover.append(iou_val)

            frame_ms = (time.perf_counter() - t_frame0) * 1000.0
            post_init_frame_ms.append(frame_ms)

            if frame_interval_ms > 0.0 and frame_ms < frame_interval_ms:
                time.sleep((frame_interval_ms - frame_ms) / 1000.0)
        t_loop_end = time.perf_counter()
    finally:
        if pending_future is not None:
            pending_future.cancel()
            if pending_future.done() and not pending_future.cancelled():
                try:
                    res = pending_future.result()
                    vlm_completed += 1
                    vlm_time_ms += res.latency_ms
                except Exception:
                    pass
        if executor is not None:
            executor.shutdown(wait=True)

    if save_pred_boxes_path is not None:
        out_boxes = Path(save_pred_boxes_path)
        out_boxes.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"{b[0]:.4f},{b[1]:.4f},{b[2]:.4f},{b[3]:.4f}" for b in pred_boxes_all]
        out_boxes.write_text("\n".join(lines) + "\n", encoding="utf-8")

    total_wall_s = max(1e-6, t_loop_end - t_seq_start)
    post_init_wall_s = max(1e-6, t_loop_end - (t_post_init_start or t_seq_start))
    post_init_frames = max(0, len(frames) - 1)
    acc05 = sum(1 for x in seq_ious if x >= 0.5) / max(1, len(seq_ious))

    arr_t1 = np.asarray(ious_t1_vis, dtype=np.float64)
    arr_t0 = np.asarray(ious_t0_vis, dtype=np.float64)

    report = {
        "sequence": seq_name,
        "query": query,
        "frames": len(frames),
        "valid_frames_t1": int(len(arr_t1)),
        "valid_frames_t0": int(len(arr_t0)),
        "absent_frames": int(absent_count),
        "backend": vlm_backend.name,
        "reanchor_mode": reanchor_cfg.mode,
        "async_vlm": bool(effective_async),
        "vlm_calls": vlm_dispatched,
        "vlm_completed_calls": vlm_completed,
        "vlm_applied_updates": vlm_applied,
        "vlm_rejected_by_gate": vlm_rejected_by_gate,
        "vlm_motion_compensated": vlm_motion_compensated,
        "avg_vlm_lag_frames": round(float(np.mean(vlm_lags)), 2) if vlm_lags else 0.0,
        "reanchor_triggers": dict(trigger_counts),
        "sot_calls": sot_calls,
        "acc_at_0_5": round(acc05, 4),
        "mean_iou": round(sum(seq_ious) / max(1, len(seq_ious)), 4),
        "ao_t1": round(float(np.mean(arr_t1)), 4) if len(arr_t1) > 0 else 0.0,
        "sr50_t1": round(float(np.mean(arr_t1 > 0.5)), 4) if len(arr_t1) > 0 else 0.0,
        "sr75_t1": round(float(np.mean(arr_t1 > 0.75)), 4) if len(arr_t1) > 0 else 0.0,
        "ao_t0": round(float(np.mean(arr_t0)), 4) if len(arr_t0) > 0 else 0.0,
        "sr50_t0": round(float(np.mean(arr_t0 > 0.5)), 4) if len(arr_t0) > 0 else 0.0,
        "sr75_t0": round(float(np.mean(arr_t0 > 0.75)), 4) if len(arr_t0) > 0 else 0.0,
        "frame0_iou": round(float(frame0_iou), 4),
        "frame0_parsed": bool(frame0_parsed),
        "frame0_strict_valid": bool(frame0_strict_valid),
        "frame0_clamped": bool(frame0_clamped),
        "frame0_raw_text": frame0_raw_text,
        "frame0_box_xywh": [round(float(v), 2) for v in frame0_box_xywh],
        "frame0_box_norm1000": frame0_box_norm1000,
        "frame0_vlm_metrics": frame0_vlm_metrics,
        "sot_fps": round(sot_calls / max(sot_time_ms / 1000.0, 1e-6), 2),
        "effective_tracking_fps": round(post_init_frames / post_init_wall_s, 2) if post_init_frames > 0 else 0.0,
        "e2e_wall_fps": round(len(frames) / total_wall_s, 2),
        "vlm_avg_ms": round(vlm_time_ms / max(vlm_completed, 1), 2),
        "max_frame_stall_ms": round(max(post_init_frame_ms), 2) if post_init_frame_ms else 0.0,
        "p95_frame_ms": round(float(np.percentile(post_init_frame_ms, 95)), 2) if post_init_frame_ms else 0.0,
        # Keep raw totals for multi-sequence aggregation
        "_vlm_time_ms": vlm_time_ms,
        "_sot_time_ms": sot_time_ms,
        "_post_init_wall_s": post_init_wall_s,
        "_post_init_frames": post_init_frames,
        "_total_wall_s": total_wall_s,
        "_ious_t1_vis": ious_t1_vis,
        "_ious_t1_cover": ious_t1_cover,
        "_ious_t0_vis": ious_t0_vis,
    }
    return report, seq_ious


def compute_got10k_aggregate_metrics(
    seq_reports: Sequence[dict[str, Any]],
    all_ious_t1_vis: Sequence[float],
    all_ious_t1_cover: Sequence[float],
    all_ious_t0_vis: Sequence[float],
    seed: int = 2481,
) -> dict[str, Any]:
    """Compute official GOT-10k `AO`, `SR50`, `SR75` across all standard aggregation conventions."""
    n_seq = len(seq_reports)

    def _pooled(vals: Sequence[float]) -> dict[str, float | int]:
        arr = np.asarray(vals, dtype=np.float64)
        if len(arr) == 0:
            return {"num_frames": 0, "ao": 0.0, "sr50": 0.0, "sr75": 0.0}
        return {
            "num_frames": int(len(arr)),
            "ao": round(float(np.mean(arr)), 4),
            "sr50": round(float(np.mean(arr > 0.5)), 4),
            "sr75": round(float(np.mean(arr > 0.75)), 4),
        }

    def _seq_avg(ao_key: str, sr50_key: str, sr75_key: str) -> dict[str, Any]:
        if n_seq == 0:
            return {"num_sequences": 0, "ao": 0.0, "sr50": 0.0, "sr75": 0.0}
        aos = [float(r[ao_key]) for r in seq_reports]
        s50s = [float(r[sr50_key]) for r in seq_reports]
        s75s = [float(r[sr75_key]) for r in seq_reports]
        return {
            "num_sequences": n_seq,
            "ao": round(float(np.mean(aos)), 4),
            "ao_ci": bootstrap_mean_ci(aos, confidence=0.95, n_bootstrap=2000, seed=seed),
            "sr50": round(float(np.mean(s50s)), 4),
            "sr75": round(float(np.mean(s75s)), 4),
        }

    f0_ious = [float(r["frame0_iou"]) for r in seq_reports]
    f0_acc05 = sum(1 for x in f0_ious if x >= 0.5)
    f0_sr50 = sum(1 for x in f0_ious if x > 0.5)
    f0_sr75 = sum(1 for x in f0_ious if x > 0.75)
    f0_parsed = sum(1 for r in seq_reports if r["frame0_parsed"])
    f0_strict = sum(1 for r in seq_reports if r["frame0_strict_valid"])
    f0_clamped = sum(1 for r in seq_reports if r["frame0_clamped"])

    # Aggregate optional SM8850 hardware telemetry if present in frame0_vlm_metrics
    hw_rows = [r["frame0_vlm_metrics"] for r in seq_reports if "e2e_ms" in r.get("frame0_vlm_metrics", {})]
    hw_perf = hw_rows[1:] if len(hw_rows) > 1 else hw_rows
    hw_telemetry: dict[str, Any] | None = None
    if hw_rows:
        hw_telemetry = {
            "num_cases": len(hw_rows),
            "warmup_excluded": len(hw_rows) > 1,
            "vit_ms": summarize_distribution([float(x["vit_ms"]) for x in hw_perf]),
            "prefill_ms": summarize_distribution([float(x["prefill_ms"]) for x in hw_perf]),
            "ttft_ms": summarize_distribution([float(x["ttft_ms"]) for x in hw_perf]),
            "decode_total_ms": summarize_distribution([float(x["decode_total_ms"]) for x in hw_perf]),
            "lm_head_avg_ms": summarize_distribution([float(x["lm_head_avg_ms"]) for x in hw_perf]),
            "e2e_ms": summarize_distribution([float(x["e2e_ms"]) for x in hw_perf]),
            "decode_tps": summarize_distribution([float(x["decode_tps"]) for x in hw_perf]),
            "htp_only_decode_tps": summarize_distribution([float(x["htp_only_decode_tps"]) for x in hw_perf]),
            "generated_tokens": summarize_distribution([float(x.get("generated_tokens", 0)) for x in hw_rows]),
            "peak_rss_mb": max(float(x["peak_rss_mb"]) for x in hw_rows),
            "mem_mode": hw_rows[0].get("mem_mode"),
            "lm_head_mode": hw_rows[0].get("lm_head_mode"),
            "embed_mode": hw_rows[0].get("embed_mode"),
            "decoupled_bos": hw_rows[0].get("decoupled_bos"),
        }

    return {
        "official_t1_seq_avg": _seq_avg("ao_t1", "sr50_t1", "sr75_t1"),
        "official_t1_frame_pooled": _pooled(all_ious_t1_vis),
        "got10k_toolkit_t1_cover_pooled": _pooled(all_ious_t1_cover),
        "all_frames_t0_seq_avg": _seq_avg("ao_t0", "sr50_t0", "sr75_t0"),
        "all_frames_t0_frame_pooled": _pooled(all_ious_t0_vis),
        "frame0_vlm_grounding": {
            "num_sequences": n_seq,
            "acc_at_0_5": round(f0_acc05 / max(1, n_seq), 4),
            "acc_at_0_5_ci": wilson_score_interval(f0_acc05, n_seq, confidence=0.95),
            "sr50": round(f0_sr50 / max(1, n_seq), 4),
            "sr75": round(f0_sr75 / max(1, n_seq), 4),
            "mean_iou": round(float(np.mean(f0_ious)), 4) if f0_ious else 0.0,
            "mean_iou_ci": bootstrap_mean_ci(f0_ious, confidence=0.95, n_bootstrap=2000, seed=seed),
            "parse_rate": round(f0_parsed / max(1, n_seq), 4),
            "parse_rate_ci": wilson_score_interval(f0_parsed, n_seq, confidence=0.95),
            "strict_parse_rate": round(f0_strict / max(1, n_seq), 4),
            "parse_failures": int(n_seq - f0_parsed),
            "clamped_count": int(f0_clamped),
            "hardware_telemetry": hw_telemetry,
        },
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collaborative VLM + LightTrackM SOT pipeline with pluggable backends, "
        "adaptive re-anchoring, and asynchronous motion-compensated VLM grounding."
    )
    # Backward-compatible core args
    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(ROOT / "models" / "finetuned" / "internvl3_5-2b-referring-tb64"),
    )
    parser.add_argument("--token-budget", type=int, default=64)
    parser.add_argument("--reanchor-interval", type=int, default=30)
    parser.add_argument("--device", type=str, default="cuda:0")

    # Pluggable backend & output format args
    parser.add_argument("--backend", type=str, default="pytorch", choices=["pytorch", "qnn", "gt_init", "precomputed"])
    parser.add_argument(
        "--output-format",
        type=str,
        default=OUTPUT_FORMAT_LEGACY,
        choices=list(VALID_OUTPUT_FORMATS),
    )
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--stop-string", type=str, default=None, help="Optional early stop substring for PyTorch VLM.")

    # Adaptive re-anchoring & async execution args
    parser.add_argument(
        "--reanchor-mode",
        type=str,
        default="adaptive",
        choices=["adaptive", "periodic", "init_only"],
        help="Re-anchoring policy: 'adaptive' (confidence/kinematics-driven + safety interval), "
        "'periodic' (rigid interval), or 'init_only' (Frame-0 VLM initialization only; zero re-anchoring).",
    )
    parser.add_argument("--max-reanchor-interval", type=int, default=90)
    parser.add_argument("--min-reanchor-gap", type=int, default=5)
    parser.add_argument("--conf-threshold", type=float, default=0.45)
    parser.add_argument("--conf-drop-delta", type=float, default=0.20)
    parser.add_argument("--area-ratio-max", type=float, default=1.80)
    parser.add_argument("--aspect-ratio-max", type=float, default=1.70)
    parser.add_argument("--velocity-jump-thresh", type=float, default=0.85)
    parser.add_argument("--high-conf-guard", type=float, default=0.85)
    parser.add_argument("--gate-iou-min", type=float, default=0.10)
    parser.add_argument(
        "--async-vlm",
        action="store_true",
        default=False,
        help="Run VLM grounding asynchronously in a background thread with SOT motion compensation.",
    )
    parser.add_argument(
        "--frame-interval-ms",
        type=float,
        default=0.0,
        help="Optional per-frame pacing in ms (e.g. 33.3 for 30 FPS camera simulation).",
    )

    # QNN on-device backend args (aligned with edgevlm_qnn CLI)
    parser.add_argument("--qnn-mode", type=str, default="adb", choices=["adb", "local"])
    parser.add_argument("--qnn-runtime-dir", type=str, default=DEFAULT_DEVICE_RUNTIME_DIR)
    parser.add_argument("--qnn-bins-subdir", type=str, default="qnn_bins_plkv")
    parser.add_argument("--qnn-threads", type=int, default=6)
    parser.add_argument("--qnn-stop-string", type=str, default=None)
    parser.add_argument("--qnn-lm-head-mode", type=str, default=None, choices=["auto", "q8", "q4", "sub_compact"])
    parser.add_argument("--qnn-coord-fsm", action="store_true", default=False, help="Enable compact coordinate grammar FSM in sub_compact mode.")
    parser.add_argument("--qnn-embed-mode", type=str, default=None, choices=["auto", "fp16", "q8", "unified"])
    parser.add_argument("--qnn-unified-vocab", action="store_true", default=False)
    parser.add_argument("--qnn-max-kv-len", type=int, default=None)
    parser.add_argument("--qnn-shared-buffer", dest="qnn_shared_buffer", action="store_true", default=None)
    parser.add_argument("--no-qnn-shared-buffer", dest="qnn_shared_buffer", action="store_false")
    parser.add_argument("--qnn-prompt-cache", dest="qnn_prompt_cache", action="store_true", default=None)
    parser.add_argument("--no-qnn-prompt-cache", dest="qnn_prompt_cache", action="store_false")
    parser.add_argument("--qnn-prompt-cache-dir", type=str, default=None)
    parser.add_argument("--qnn-legacy-mode", action="store_true", default=False)
    parser.add_argument("--qnn-batched-init", action="store_true", default=False, help="Run all Frame-0 queries in one batched edgevlm_qnn session (for init_only).")
    parser.add_argument("--qnn-batch-cases-dir", type=str, default="", help="Host directory for batched Frame-0 QNN cases.")
    parser.add_argument("--qnn-batch-remote-subdir", type=str, default="got10k_val_cases")
    parser.add_argument("--qnn-batch-size", type=int, default=180)
    parser.add_argument("--qnn-batch-stdout-log", type=str, default="", help="Path to save raw batched SM8850 stdout+stderr log.")
    parser.add_argument("--qnn-skip-push-cases", action="store_true", default=False)
    parser.add_argument("--adb-serial", type=str, default=None)

    # Eval dataset, GOT-10k val & output report path
    parser.add_argument(
        "--eval-json",
        type=str,
        default=str(ROOT / "data" / "referring" / "tracking_eval.json"),
    )
    parser.add_argument(
        "--got10k-val-dir",
        type=str,
        default="",
        help="Optional GOT-10k val directory (e.g. /workspace/.../got10k/val); enables official AO/SR50/SR75 reporting.",
    )
    parser.add_argument(
        "--got10k-query-style",
        type=str,
        default="object_motion",
        choices=["object_motion", "object_only", "major_class", "major_motion", "object_major_motion"],
    )
    parser.add_argument("--precomputed-init-json", type=str, default="", help="Precomputed Frame-0 VLM results JSON for --backend precomputed.")
    parser.add_argument("--save-init-json", type=str, default="", help="Optional path to save Frame-0 grounding results JSON.")
    parser.add_argument("--save-pred-boxes-dir", type=str, default="", help="Optional directory to save per-frame GOT-10k predicted boxes (<dir>/<seq>/<seq>_001.txt).")
    parser.add_argument("--max-sequences", type=int, default=0, help="Limit number of eval sequences (0 = all).")
    parser.add_argument(
        "--report-path",
        type=str,
        default=str(ROOT / "results" / "vlm_sot_pipeline" / "tracking_report.json"),
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    is_got10k = bool(args.got10k_val_dir)
    if is_got10k:
        eval_seqs = load_got10k_val_sequences(args.got10k_val_dir, query_style=args.got10k_query_style)
        print(
            f"Loaded GOT-10k val dataset ({len(eval_seqs)} sequences, query_style={args.got10k_query_style}) "
            f"from {args.got10k_val_dir}",
            flush=True,
        )
    else:
        eval_seqs = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    if args.max_sequences > 0:
        eval_seqs = eval_seqs[: args.max_sequences]

    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    pred_boxes_root = Path(args.save_pred_boxes_dir) if args.save_pred_boxes_dir else None

    if args.backend == "gt_init":
        print("Using explicit GTInitBackend (Frame-0 Ground-Truth upper bound)...", flush=True)
        vlm_backend: BaseVLMBackend = GTInitBackend()
    elif args.backend == "precomputed":
        if not args.precomputed_init_json:
            raise ValueError("--precomputed-init-json is required when --backend precomputed")
        print(f"Loading precomputed Frame-0 init boxes from {args.precomputed_init_json}...", flush=True)
        vlm_backend = PrecomputedInitVLMBackend.from_json(args.precomputed_init_json)
    elif args.backend == "pytorch":
        print(f"Loading PyTorch VLM from {args.model_dir} on {args.device}...", flush=True)
        stop_list = [args.stop_string] if args.stop_string else None
        vlm_backend = PyTorchVLMBackend(
            model_dir=args.model_dir,
            token_budget=args.token_budget,
            device=args.device,
            output_format=args.output_format,
            max_new_tokens=args.max_new_tokens,
            stop_strings=stop_list,
        )
    else:
        print(
            f"Initializing QNN VLM backend (mode={args.qnn_mode}, runtime={args.qnn_runtime_dir}, "
            f"bins={args.qnn_bins_subdir}, format={args.output_format}, batched_init={args.qnn_batched_init})...",
            flush=True,
        )
        qnn_backend = QnnDeviceVLMBackend(
            runtime_dir=args.qnn_runtime_dir,
            tokenizer_dir=args.model_dir,
            execution_mode=args.qnn_mode,
            token_budget=args.token_budget,
            output_format=args.output_format,
            bins_subdir=args.qnn_bins_subdir,
            max_new_tokens=args.max_new_tokens,
            stop_string=args.qnn_stop_string,
            threads=args.qnn_threads,
            shared_buffer=args.qnn_shared_buffer,
            lm_head_mode=args.qnn_lm_head_mode,
            embed_mode=args.qnn_embed_mode,
            unified_vocab=args.qnn_unified_vocab,
            max_kv_len=args.qnn_max_kv_len,
            prompt_cache=args.qnn_prompt_cache,
            prompt_cache_dir=args.qnn_prompt_cache_dir,
            legacy_mode=args.qnn_legacy_mode,
            coord_fsm=args.qnn_coord_fsm,
            adb_serial=args.adb_serial,
        )
        if args.qnn_batched_init:
            if args.reanchor_mode != "init_only":
                raise ValueError("--qnn-batched-init requires --reanchor-mode init_only")
            cases_dir = (
                Path(args.qnn_batch_cases_dir)
                if args.qnn_batch_cases_dir
                else (report_path.parent / "qnn_batch_cases")
            )
            stdout_log = (
                Path(args.qnn_batch_stdout_log)
                if args.qnn_batch_stdout_log
                else report_path.with_suffix(".sm8850_init.stdout.log")
            )
            print(
                f"Running batched SM8850 Frame-0 grounding across {len(eval_seqs)} sequences "
                f"(cases_dir={cases_dir}, batch_size={args.qnn_batch_size})...",
                flush=True,
            )
            batch_results = qnn_backend.ground_batch(
                sequences=eval_seqs,
                cases_dir=cases_dir,
                remote_subdir=args.qnn_batch_remote_subdir,
                batch_size=args.qnn_batch_size,
                stdout_log_path=stdout_log,
                skip_push=args.qnn_skip_push_cases,
            )
            qnn_backend.close()
            vlm_backend = PrecomputedInitVLMBackend(batch_results, name=f"{qnn_backend.name}:batched")
        else:
            vlm_backend = qnn_backend

    print("Loading LightTrackM SOT...", flush=True)
    sot_tracker = LightTrackMSOTTracker(device=args.device)

    reanchor_cfg = AdaptiveReanchorConfig(
        mode=args.reanchor_mode,
        reanchor_interval=args.reanchor_interval,
        max_reanchor_interval=args.max_reanchor_interval,
        min_reanchor_gap=args.min_reanchor_gap,
        conf_threshold=args.conf_threshold,
        conf_drop_delta=args.conf_drop_delta,
        area_ratio_max=args.area_ratio_max,
        aspect_ratio_max=args.aspect_ratio_max,
        velocity_jump_thresh=args.velocity_jump_thresh,
        high_conf_guard=args.high_conf_guard,
        gate_iou_min=args.gate_iou_min,
    )

    seq_reports = []
    all_ious: list[float] = []
    all_ious_t1_vis: list[float] = []
    all_ious_t1_cover: list[float] = []
    all_ious_t0_vis: list[float] = []
    total_vlm_calls = 0
    total_vlm_completed = 0
    total_vlm_applied = 0
    total_vlm_rejected = 0
    total_sot_calls = 0
    total_vlm_time_ms = 0.0
    total_sot_time_ms = 0.0
    total_post_init_wall_s = 0.0
    total_post_init_frames = 0
    total_wall_s = 0.0
    max_stall_ms = 0.0
    agg_triggers: dict[str, int] = collections.defaultdict(int)

    try:
        for seq_idx, seq in enumerate(eval_seqs):
            box_out = (
                (pred_boxes_root / seq["sequence"] / f"{seq['sequence']}_001.txt")
                if pred_boxes_root is not None
                else None
            )
            row, seq_ious = run_sequence_tracking(
                seq=seq,
                vlm_backend=vlm_backend,
                sot_tracker=sot_tracker,
                reanchor_cfg=reanchor_cfg,
                async_vlm=args.async_vlm,
                frame_interval_ms=args.frame_interval_ms,
                save_pred_boxes_path=box_out,
                use_bounded_iou=is_got10k,
            )
            all_ious.extend(seq_ious)
            all_ious_t1_vis.extend(row.pop("_ious_t1_vis"))
            all_ious_t1_cover.extend(row.pop("_ious_t1_cover"))
            all_ious_t0_vis.extend(row.pop("_ious_t0_vis"))
            total_vlm_calls += row["vlm_calls"]
            total_vlm_completed += row["vlm_completed_calls"]
            total_vlm_applied += row["vlm_applied_updates"]
            total_vlm_rejected += row["vlm_rejected_by_gate"]
            total_sot_calls += row["sot_calls"]
            total_vlm_time_ms += row.pop("_vlm_time_ms")
            total_sot_time_ms += row.pop("_sot_time_ms")
            total_post_init_wall_s += row.pop("_post_init_wall_s")
            total_post_init_frames += row.pop("_post_init_frames")
            total_wall_s += row.pop("_total_wall_s")
            max_stall_ms = max(max_stall_ms, row["max_frame_stall_ms"])
            for k, v in row["reanchor_triggers"].items():
                agg_triggers[k] += v
            seq_reports.append(row)
            if not is_got10k or (seq_idx + 1) % 20 == 0 or (seq_idx + 1) == len(eval_seqs):
                print(
                    f"SEQ_TRACK [{seq_idx + 1}/{len(eval_seqs)}]: "
                    + json.dumps({k: v for k, v in row.items() if k != "frame0_vlm_metrics"}),
                    flush=True,
                )
    finally:
        vlm_backend.close()

    if args.save_init_json:
        init_payload = {
            "backend": vlm_backend.name,
            "dataset": args.got10k_val_dir if is_got10k else args.eval_json,
            "query_style": args.got10k_query_style if is_got10k else "dataset",
            "results": [
                {
                    "sequence": r["sequence"],
                    "query": r["query"],
                    "bbox_norm1000": r["frame0_box_norm1000"],
                    "box_xywh": r["frame0_box_xywh"],
                    "raw_text": r["frame0_raw_text"],
                    "parsed": r["frame0_parsed"],
                    "strict_valid": r["frame0_strict_valid"],
                    "frame0_iou": r["frame0_iou"],
                    "latency_ms": r["vlm_avg_ms"],
                    "metrics": r["frame0_vlm_metrics"],
                }
                for r in seq_reports
            ],
        }
        init_p = Path(args.save_init_json)
        init_p.parent.mkdir(parents=True, exist_ok=True)
        init_p.write_text(json.dumps(init_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "model_dir": args.model_dir,
        "dataset": args.got10k_val_dir if is_got10k else args.eval_json,
        "got10k_query_style": args.got10k_query_style if is_got10k else None,
        "backend": vlm_backend.name,
        "output_format": args.output_format,
        "token_budget": args.token_budget,
        "reanchor_mode": args.reanchor_mode,
        "reanchor_interval": args.reanchor_interval,
        "max_reanchor_interval": args.max_reanchor_interval,
        "async_vlm": bool(args.async_vlm and args.reanchor_mode != "init_only"),
        "num_sequences": len(seq_reports),
        "total_frames": len(all_ious),
        "overall_acc_at_0_5": round(sum(1 for x in all_ious if x >= 0.5) / max(1, len(all_ious)), 4),
        "overall_mean_iou": round(sum(all_ious) / max(1, len(all_ious)), 4),
        "total_vlm_calls": total_vlm_calls,
        "total_vlm_completed_calls": total_vlm_completed,
        "total_vlm_applied_updates": total_vlm_applied,
        "total_vlm_rejected_by_gate": total_vlm_rejected,
        "reanchor_triggers": dict(agg_triggers),
        "total_sot_calls": total_sot_calls,
        "vlm_avg_latency_ms": round(total_vlm_time_ms / max(1, total_vlm_completed), 2),
        "sot_avg_fps": round(total_sot_calls / max(1e-6, total_sot_time_ms / 1000.0), 2),
        "effective_tracking_fps": round(total_post_init_frames / max(1e-6, total_post_init_wall_s), 2),
        "e2e_wall_fps": round(len(all_ious) / max(1e-6, total_wall_s), 2),
        "max_frame_stall_ms": round(max_stall_ms, 2),
    }
    if is_got10k:
        summary["got10k_metrics"] = compute_got10k_aggregate_metrics(
            seq_reports=seq_reports,
            all_ious_t1_vis=all_ious_t1_vis,
            all_ious_t1_cover=all_ious_t1_cover,
            all_ious_t0_vis=all_ious_t0_vis,
        )
    summary["sequences"] = seq_reports
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("PIPELINE_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "sequences"}, indent=2))


if __name__ == "__main__":
    main()
