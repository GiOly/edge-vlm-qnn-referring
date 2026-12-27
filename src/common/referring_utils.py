#!/usr/bin/env python3
"""Shared utilities for InternVL3.5-2B referring grounding, visual token budget, and IoU metrics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"

OUTPUT_FORMAT_LEGACY = "legacy"
OUTPUT_FORMAT_COMPACT = "compact"
VALID_OUTPUT_FORMATS = (OUTPUT_FORMAT_LEGACY, OUTPUT_FORMAT_COMPACT)

COMPACT_SYSTEM_PROMPT = "Return only [x1,y1,x2,y2] normalized to 0-1000. No extra text."
DEFAULT_STOP_STRINGS = {
    OUTPUT_FORMAT_LEGACY: "</box>",
    OUTPUT_FORMAT_COMPACT: "]",
}
DEFAULT_MAX_NEW_TOKENS = {
    OUTPUT_FORMAT_LEGACY: 36,
    OUTPUT_FORMAT_COMPACT: 20,
}

_NUM = r"(-?\d+(?:\.\d+)?)"
_SEP = r"\s*(?:,|\s)\s*"

TAGGED_BOX_RE = re.compile(
    rf"<box>\s*\[{{1,2}}\s*{_NUM}{_SEP}{_NUM}{_SEP}{_NUM}{_SEP}{_NUM}\s*\]{{1,2}}\s*</box>",
    re.IGNORECASE,
)
BOX_RE = re.compile(
    rf"\[\[\s*{_NUM}{_SEP}{_NUM}{_SEP}{_NUM}{_SEP}{_NUM}\s*\]\]"
)
FALLBACK_BOX_RE = re.compile(
    rf"\[\s*{_NUM}{_SEP}{_NUM}{_SEP}{_NUM}{_SEP}{_NUM}\s*\]"
)
PAREN_BOX_RE = re.compile(
    rf"\(\s*{_NUM}{_SEP}{_NUM}{_SEP}{_NUM}{_SEP}{_NUM}\s*\)"
)
KV_BOX_RE = re.compile(
    rf"(?:[\"']x1[\"']|\bx1\b)\s*[:=]\s*[\"']?{_NUM}[\"']?.*?"
    rf"(?:[\"']y1[\"']|\by1\b)\s*[:=]\s*[\"']?{_NUM}[\"']?.*?"
    rf"(?:[\"']x2[\"']|\bx2\b)\s*[:=]\s*[\"']?{_NUM}[\"']?.*?"
    rf"(?:[\"']y2[\"']|\by2\b)\s*[:=]\s*[\"']?{_NUM}[\"']?",
    re.IGNORECASE | re.DOTALL,
)
RAW_COORDS_RE = re.compile(
    rf"^\s*{_NUM}{_SEP}{_NUM}{_SEP}{_NUM}{_SEP}{_NUM}\s*$"
)


def preprocess_image(
    image_path: str | Path | Image.Image | np.ndarray,
    image_size: int = 448,
) -> torch.Tensor:
    """Load/convert an image (path, PIL.Image, or RGB ndarray) to [1, 3, image_size, image_size] float32."""
    if isinstance(image_path, Image.Image):
        rgb = image_path.convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    elif isinstance(image_path, np.ndarray):
        arr_in = image_path
        if arr_in.dtype != np.uint8:
            scale = 255.0 if arr_in.max() <= 1.0 else 1.0
            arr_in = np.clip(arr_in * scale, 0, 255).astype(np.uint8)
        rgb = Image.fromarray(arr_in).convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    else:
        with Image.open(image_path) as img:
            rgb = img.convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


def compress_visual_tokens(visual_embeds: torch.Tensor, token_budget: int = 256) -> torch.Tensor:
    """Compress [B, 256, C] visual embeddings to the requested token budget (256 or 64)."""
    bsz, num_tokens, hidden = visual_embeds.shape
    if token_budget == num_tokens:
        return visual_embeds
    if num_tokens == 256 and token_budget == 64:
        grid = visual_embeds.transpose(1, 2).reshape(bsz, hidden, 16, 16)
        pooled = F.avg_pool2d(grid, kernel_size=2, stride=2)
        return pooled.flatten(2).transpose(1, 2).contiguous()
    if num_tokens % token_budget == 0:
        factor = num_tokens // token_budget
        return visual_embeds.reshape(bsz, token_budget, factor, hidden).mean(dim=2)
    raise ValueError(f"Unsupported visual token compression: {num_tokens} -> {token_budget}")


def get_system_prompt(output_format: str = OUTPUT_FORMAT_LEGACY) -> str | None:
    """Return default system prompt for the chosen output format."""
    if output_format == OUTPUT_FORMAT_COMPACT:
        return COMPACT_SYSTEM_PROMPT
    if output_format == OUTPUT_FORMAT_LEGACY:
        return None
    raise ValueError(f"Unsupported output_format: {output_format!r}. Expected one of {VALID_OUTPUT_FORMATS}")


def build_referring_prompt(query: str, output_format: str = OUTPUT_FORMAT_LEGACY) -> str:
    """Build user prompt (with <image> placeholder) for legacy or compact coordinate grounding."""
    if output_format == OUTPUT_FORMAT_LEGACY:
        return (
            f'<image>\nPlease locate the target described as: "{query}". '
            f"Output its bounding box in [x1, y1, x2, y2] format normalized to 0-1000 as <box>[[x1, y1, x2, y2]]</box>."
        )
    if output_format == OUTPUT_FORMAT_COMPACT:
        return f'<image>\nLocate "{query}". Output ONLY [x1,y1,x2,y2] normalized to 0-1000.'
    raise ValueError(f"Unsupported output_format: {output_format!r}. Expected one of {VALID_OUTPUT_FORMATS}")


def build_referring_target(
    query: str,
    bbox_norm1000: Sequence[int | float],
    output_format: str = OUTPUT_FORMAT_LEGACY,
) -> str:
    """Build assistant training target for legacy verbose or compact coordinate output."""
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox_norm1000]
    if output_format == OUTPUT_FORMAT_LEGACY:
        return f"<ref>{query}</ref><box>[[{x1}, {y1}, {x2}, {y2}]]</box>"
    if output_format == OUTPUT_FORMAT_COMPACT:
        return f"[{x1},{y1},{x2},{y2}]"
    raise ValueError(f"Unsupported output_format: {output_format!r}. Expected one of {VALID_OUTPUT_FORMATS}")


def build_chat_prompt(
    tokenizer,
    prompt_with_image_tag: str,
    num_image_tokens: int,
    system_prompt: str | None = None,
) -> str:
    """Format a single-turn InternVL3.5 prompt with exact number of <IMG_CONTEXT> tokens."""
    image_tokens = IMG_START_TOKEN + (IMG_CONTEXT_TOKEN * num_image_tokens) + IMG_END_TOKEN
    user_text = prompt_with_image_tag.replace("<image>", image_tokens, 1)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_text})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_bbox_norm1000_detailed(text: str | None) -> dict[str, Any]:
    """Parse [x1, y1, x2, y2] in 0..1000 coordinates with format & validity diagnostics.

    Supports both legacy verbose outputs (`<ref>...</ref><box>[[x1, y1, x2, y2]]</box>`,
    `[[x1, y1, x2, y2]]`) and compact outputs (`[x1,y1,x2,y2]`, `(x1,y1,x2,y2)`,
    JSON/key-value `x1=...,y1=...,x2=...,y2=...`, raw `x1,y1,x2,y2`, and 0..1 unit floats).
    """
    empty = {
        "bbox": None,
        "format": None,
        "raw_coords": None,
        "clamped": False,
        "strict_valid": False,
        "scaled_from_unit": False,
    }
    if not text or not isinstance(text, str):
        return empty

    match = None
    fmt = None
    candidates = (
        ("tagged_box", TAGGED_BOX_RE),
        ("double_bracket", BOX_RE),
        ("compact_bracket", FALLBACK_BOX_RE),
        ("paren", PAREN_BOX_RE),
        ("key_value", KV_BOX_RE),
        ("raw_4num", RAW_COORDS_RE),
    )
    for name, pattern in candidates:
        m = pattern.search(text)
        if m is not None:
            match = m
            fmt = name
            break
    if match is None:
        return empty

    raw_coords = [float(match.group(i)) for i in range(1, 5)]
    coords = list(raw_coords)
    scaled_from_unit = False
    if all(0.0 <= v <= 1.0 for v in coords) and any(0.0 < v < 1.0 for v in coords):
        coords = [v * 1000.0 for v in coords]
        scaled_from_unit = True

    clamped = any(v < 0.0 or v > 1000.0 for v in coords)
    x1, y1, x2, y2 = coords
    ordered_ok = (x1 < x2) and (y1 < y2)
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    bbox = [
        max(0.0, min(1000.0, x1)),
        max(0.0, min(1000.0, y1)),
        max(0.0, min(1000.0, x2)),
        max(0.0, min(1000.0, y2)),
    ]

    # Strict validity: canonical bracketed format, in-range 0..1000, non-degenerate, no repeated bracket corruption
    has_bracket_corruption = bool(re.search(r"\]\]{2,}|\[\[{2,}", text))
    strict_valid = (
        fmt in ("tagged_box", "double_bracket", "compact_bracket")
        and not clamped
        and ordered_ok
        and (bbox[2] - bbox[0] > 0.0)
        and (bbox[3] - bbox[1] > 0.0)
        and not has_bracket_corruption
    )
    return {
        "bbox": bbox,
        "format": fmt,
        "raw_coords": raw_coords,
        "clamped": clamped,
        "strict_valid": strict_valid,
        "scaled_from_unit": scaled_from_unit,
    }


def parse_bbox_norm1000(text: str | None) -> list[float] | None:
    """Parse [x1, y1, x2, y2] in 0..1000 coordinates from legacy or compact model output."""
    return parse_bbox_norm1000_detailed(text)["bbox"]


def compute_iou(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-9 else 0.0


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _make_stop_string_criteria(tokenizer, stop_strings: Sequence[str]):
    """Build a transformers StoppingCriteriaList for early stop on substring match."""
    try:
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception:
        return None

    clean_stops = [s for s in stop_strings if s]
    if not clean_stops:
        return None

    class _StopOnSubstrings(StoppingCriteria):
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
            text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
            return any(s in text for s in clean_stops)

    return StoppingCriteriaList([_StopOnSubstrings()])


@torch.inference_mode()
def generate_bbox_from_vlm(
    model,
    tokenizer,
    image_path: str | Path | Image.Image | np.ndarray,
    query: str,
    token_budget: int = 256,
    max_new_tokens: int | None = None,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    output_format: str = OUTPUT_FORMAT_LEGACY,
    stop_strings: Sequence[str] | None = None,
    system_prompt: str | None = None,
) -> tuple[str, list[float] | None]:
    """Run single-image referring localization with configurable visual token budget and output format."""
    if max_new_tokens is None:
        max_new_tokens = 48 if output_format == OUTPUT_FORMAT_LEGACY else DEFAULT_MAX_NEW_TOKENS[OUTPUT_FORMAT_COMPACT]
    resolved_system = get_system_prompt(output_format) if system_prompt is None else system_prompt
    prompt_raw = build_referring_prompt(query, output_format=output_format)
    prompt = build_chat_prompt(tokenizer, prompt_raw, token_budget, system_prompt=resolved_system)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    pixel_values = preprocess_image(image_path).to(device=device, dtype=dtype)
    visual_embeds = model.extract_feature(pixel_values)
    visual_embeds = compress_visual_tokens(visual_embeds, token_budget=token_budget).to(dtype=dtype)

    inputs_embeds = model.language_model.get_input_embeddings()(input_ids).clone()
    img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    selected = input_ids == img_ctx_id
    inputs_embeds[selected] = visual_embeds.reshape(-1, inputs_embeds.shape[-1])

    resolved_stops: list[str]
    if stop_strings is not None:
        resolved_stops = [s for s in stop_strings if s]
    elif output_format == OUTPUT_FORMAT_COMPACT:
        resolved_stops = [DEFAULT_STOP_STRINGS[OUTPUT_FORMAT_COMPACT]]
    else:
        resolved_stops = []

    gen_kwargs: dict[str, Any] = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": torch.ones_like(input_ids, device=device),
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    }
    if resolved_stops:
        criteria = _make_stop_string_criteria(tokenizer, resolved_stops)
        if criteria is not None:
            gen_kwargs["stopping_criteria"] = criteria

    out_ids = model.language_model.generate(**gen_kwargs)
    text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
    for s in resolved_stops:
        pos = text.find(s)
        if pos != -1:
            text = text[: pos + len(s)]
            break
    return text, parse_bbox_norm1000(text)
