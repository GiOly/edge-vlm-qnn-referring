#!/usr/bin/env python3
"""LoRA fine-tuning and visual-token-budget evaluation for InternVL3.5-2B referring localization.

Features:
- Issue #10 fix: cleanly separates the frozen vision tower (`vision_model` + `pixel_shuffle`
  under `torch.no_grad()`) from the multimodal projector (`mlp1`):
  * `--train-mlp1` (enabled): gradients flow genuinely through `mlp1` via out-of-place `masked_scatter`,
    and `mlp1` weights are saved/loaded both alongside LoRA adapters (`mlp1.pt`) and in the merged checkpoint,
    with post-training `mlp1` weight delta (`max_abs_diff`, `l2_diff`) verified against base weights.
  * `--train-mlp1` omitted (default False): `mlp1` is explicitly frozen (`requires_grad=False`) and logged
    honestly, avoiding any silent zero-gradient bug while matching the frozen-projector LoRA memory profile.
- Opt #2 scaling upgrades:
  * Supports `--output-format dual` (per-sample `legacy` / `compact` conditioning from JSONL) in addition
    to single-format `legacy` and `compact`.
  * Supports batched `DataLoader` (`--batch-size`, `--num-workers`), cosine LR with warmup, separate
    `--mlp1-lr`, held-out validation loss logging (`--val-jsonl`, `--select-best-val`), and multi-GPU
    DDP via `torchrun --nproc_per_node=N`.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.paths import BASE_MODEL_DIR as MODEL_DIR, PROJECT_ROOT as ROOT
from src.common.referring_utils import (
    DEFAULT_MAX_NEW_TOKENS,
    IMG_CONTEXT_TOKEN,
    OUTPUT_FORMAT_COMPACT,
    OUTPUT_FORMAT_LEGACY,
    VALID_OUTPUT_FORMATS,
    build_chat_prompt,
    build_referring_prompt,
    build_referring_target,
    compress_visual_tokens,
    compute_iou,
    generate_bbox_from_vlm,
    get_system_prompt,
    load_jsonl,
    preprocess_image,
)

OUTPUT_FORMAT_DUAL = "dual"
TRAIN_OUTPUT_FORMATS = (*VALID_OUTPUT_FORMATS, OUTPUT_FORMAT_DUAL)

DEFAULT_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _module_param_stats(module: torch.nn.Module) -> dict[str, int | float | bool]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_pct": round(pct, 4),
        "is_trainable": trainable > 0,
    }


def extract_visual_features_split(
    model,
    pixel_values: torch.Tensor,
    token_budget: int,
    dtype: torch.dtype,
    train_mlp1: bool = False,
) -> torch.Tensor:
    """Run frozen `vision_model` + `pixel_shuffle` under `torch.no_grad()`, then `mlp1` with optional grads.

    Splitting `vision_model` from `mlp1` guarantees:
    - `vision_model` never allocates activation graphs or receives gradients.
    - When `train_mlp1=True`, `mlp1` (and differentiable visual token compression) executes with
      autograd enabled so gradients flow end-to-end into `mlp1`.
    - When `train_mlp1=False`, `mlp1` also runs under `torch.no_grad()` to match the frozen-projector
      memory profile.
    """
    with torch.no_grad():
        select_layer = getattr(model, "select_layer", -1)
        if select_layer == -1:
            vit_out = model.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True,
            )
            vit_embeds = vit_out.last_hidden_state if hasattr(vit_out, "last_hidden_state") else vit_out
        else:
            vit_embeds = model.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True,
            ).hidden_states[select_layer]

        # Drop CLS token and apply InternVL pixel_shuffle downsampling
        vit_embeds = vit_embeds[:, 1:, :]
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = model.pixel_shuffle(vit_embeds, scale_factor=getattr(model, "downsample_ratio", 0.5))
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1]).detach()

    if train_mlp1:
        visual_embeds = model.mlp1(vit_embeds)
        visual_embeds = compress_visual_tokens(visual_embeds, token_budget=token_budget).to(dtype=dtype)
    else:
        with torch.no_grad():
            visual_embeds = model.mlp1(vit_embeds)
            visual_embeds = compress_visual_tokens(visual_embeds, token_budget=token_budget).to(dtype=dtype)
    return visual_embeds


def build_multimodal_inputs_embeds(
    model,
    input_ids: torch.Tensor,
    visual_embeds: torch.Tensor,
    img_ctx_id: int,
) -> torch.Tensor:
    """Inject visual embeddings into `<IMG_CONTEXT>` positions using autograd-safe `masked_scatter`.

    Works cleanly for both single-item `[1, L]` and mini-batched `[B, L]` inputs: every batch item
    contains `token_budget` `<IMG_CONTEXT>` slots in row-major order, matching `visual_embeds.reshape(-1, C)`.
    """
    text_embeds = model.language_model.get_input_embeddings()(input_ids)
    selected = input_ids == img_ctx_id
    flat_visual = visual_embeds.reshape(-1, text_embeds.shape[-1]).to(
        device=text_embeds.device, dtype=text_embeds.dtype
    )
    n_selected = int(selected.sum().item())
    if n_selected != flat_visual.shape[0]:
        raise ValueError(
            f"Visual token slot mismatch: found {n_selected} <IMG_CONTEXT> slots vs "
            f"{flat_visual.shape[0]} visual embeddings"
        )
    mask_3d = selected.unsqueeze(-1).expand_as(text_embeds)
    return text_embeds.masked_scatter(mask_3d, flat_visual)


def configure_trainable_modules(
    model,
    lora_r: int,
    lora_alpha: int,
    train_mlp1: bool = False,
    target_modules: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, dict[str, int | float | bool]]:
    """Freeze vision tower, configure `mlp1` explicitly, attach LoRA to `language_model`, and return stats."""
    targets = list(target_modules or DEFAULT_LORA_TARGET_MODULES)

    for p in model.vision_model.parameters():
        p.requires_grad = False
    for p in model.mlp1.parameters():
        p.requires_grad = bool(train_mlp1)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=targets,
    )
    model.language_model = get_peft_model(model.language_model, lora_cfg)

    model.vision_model.eval()
    model.mlp1.train(bool(train_mlp1))

    stats = {
        "vision_model": _module_param_stats(model.vision_model),
        "mlp1": _module_param_stats(model.mlp1),
        "language_model": _module_param_stats(model.language_model),
        "total": _module_param_stats(model),
    }

    if train_mlp1 and stats["mlp1"]["total_params"] > 0:
        assert stats["mlp1"]["trainable_params"] == stats["mlp1"]["total_params"], (
            f"Expected all mlp1 params trainable when train_mlp1=True, got {stats['mlp1']}"
        )
    else:
        assert stats["mlp1"]["trainable_params"] == 0, (
            f"Expected mlp1 strictly frozen when train_mlp1=False, got {stats['mlp1']}"
        )
    assert stats["vision_model"]["trainable_params"] == 0, "vision_model must remain frozen"

    if verbose:
        print("Trainable vs Frozen Module Breakdown:", flush=True)
        for mod_name in ("vision_model", "mlp1", "language_model", "total"):
            st = stats[mod_name]
            state_str = "TRAINABLE" if st["is_trainable"] else "FROZEN"
            print(
                f"  - {mod_name:15s}: {state_str:9s} | "
                f"trainable={st['trainable_params']:,} / {st['total_params']:,} ({st['trainable_pct']:.3f}%)",
                flush=True,
            )
    return stats


def save_trainable_artifacts(
    model,
    adapter_dir: str | Path,
    train_mlp1: bool,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save LoRA adapters and (when trained) `mlp1` projector weights together."""
    out_dir = Path(adapter_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = out_dir / "lora_adapter"
    model.language_model.save_pretrained(lora_dir)

    mlp1_path: Path | None = None
    if train_mlp1:
        mlp1_path = out_dir / "mlp1.pt"
        mlp1_state = {k: v.detach().cpu() for k, v in model.mlp1.state_dict().items()}
        torch.save(mlp1_state, mlp1_path)

    meta = {
        "train_mlp1": bool(train_mlp1),
        "lora_adapter_dir": str(lora_dir),
        "mlp1_weights": str(mlp1_path) if mlp1_path is not None else None,
    }
    if extra_meta:
        meta.update(extra_meta)
    (out_dir / "trainable_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return meta


def load_trainable_artifacts(
    model,
    adapter_dir: str | Path,
    load_mlp1: bool = True,
    device: str | torch.device | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load saved LoRA adapters and (if present) `mlp1.pt` weights into a base InternVL model."""
    in_dir = Path(adapter_dir)
    meta_path = in_dir / "trainable_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    lora_dir = in_dir / "lora_adapter"
    if not lora_dir.exists():
        raise FileNotFoundError(f"LoRA adapter directory not found: {lora_dir}")
    model.language_model = PeftModel.from_pretrained(model.language_model, str(lora_dir))

    mlp1_path = in_dir / "mlp1.pt"
    loaded_mlp1 = False
    if load_mlp1 and mlp1_path.exists():
        state_dict = torch.load(mlp1_path, map_location="cpu", weights_only=True)
        model.mlp1.load_state_dict(state_dict, strict=True)
        if device is not None:
            model.mlp1.to(device)
        loaded_mlp1 = True

    meta["loaded_mlp1"] = loaded_mlp1
    return model, meta


def compute_mlp1_weight_delta(
    base_mlp1_state: dict[str, torch.Tensor],
    trained_mlp1_module: torch.nn.Module,
) -> dict[str, Any]:
    """Quantify exact parameter deltas between trained `mlp1` and base `mlp1`."""
    per_tensor: dict[str, dict[str, float]] = {}
    max_abs_all = 0.0
    l2_sq_sum = 0.0
    abs_sum = 0.0
    total_elems = 0
    for k, base_t in base_mlp1_state.items():
        cur_t = trained_mlp1_module.state_dict()[k].detach().cpu().float()
        diff = cur_t - base_t.float()
        m_abs = float(diff.abs().max().item())
        mean_abs = float(diff.abs().mean().item())
        l2 = float(diff.norm().item())
        per_tensor[k] = {
            "max_abs_diff": round(m_abs, 6),
            "mean_abs_diff": round(mean_abs, 6),
            "l2_diff": round(l2, 6),
        }
        max_abs_all = max(max_abs_all, m_abs)
        l2_sq_sum += float((diff * diff).sum().item())
        abs_sum += float(diff.abs().sum().item())
        total_elems += diff.numel()
    return {
        "max_abs_diff": round(max_abs_all, 6),
        "mean_abs_diff": round(abs_sum / max(1, total_elems), 6),
        "l2_diff": round(math.sqrt(l2_sq_sum), 6),
        "updated": max_abs_all > 0.0,
        "per_tensor": per_tensor,
    }


def _resolve_row_prompt_and_target(row: dict, output_format: str) -> tuple[str, str, str]:
    fmt = row.get("output_format", OUTPUT_FORMAT_LEGACY) if output_format == OUTPUT_FORMAT_DUAL else output_format
    if fmt not in VALID_OUTPUT_FORMATS:
        fmt = OUTPUT_FORMAT_LEGACY
    row_fmt = row.get("output_format", OUTPUT_FORMAT_LEGACY)
    if fmt == row_fmt and "prompt" in row and "target" in row:
        prompt_raw = row["prompt"]
        target_raw = row["target"]
    else:
        prompt_raw = build_referring_prompt(row["query"], output_format=fmt)
        target_raw = build_referring_target(row["query"], row["bbox_xyxy_norm1000"], output_format=fmt)
    return fmt, prompt_raw, target_raw


class ReferringSFTDataset(Dataset):
    """Dataset returning preprocessed image tensor + tokenized prompt/target ids."""

    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        token_budget: int,
        output_format: str = OUTPUT_FORMAT_LEGACY,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.token_budget = int(token_budget)
        self.output_format = output_format
        self.eos_token = tokenizer.eos_token or "<|im_end|>"

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        fmt, prompt_raw, target_raw = _resolve_row_prompt_and_target(row, self.output_format)
        sys_prompt = get_system_prompt(fmt)
        prompt_str = build_chat_prompt(self.tokenizer, prompt_raw, self.token_budget, system_prompt=sys_prompt)
        target_str = target_raw + self.eos_token

        prompt_ids = self.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids[0]
        target_ids = self.tokenizer(target_str, return_tensors="pt", add_special_tokens=False).input_ids[0]
        input_ids = torch.cat([prompt_ids, target_ids], dim=0)
        labels = torch.cat([torch.full_like(prompt_ids, -100), target_ids], dim=0)
        pixel_values = preprocess_image(row["image_path"])[0]  # [3, 448, 448] float32
        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "labels": labels,
            "output_format": fmt,
            "source_dataset": row.get("source_dataset", "lasot"),
        }


def make_collate_fn(pad_token_id: int):
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(item["input_ids"].shape[0] for item in batch)
        bsz = len(batch)
        pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            seq_len = item["input_ids"].shape[0]
            input_ids[i, :seq_len] = item["input_ids"]
            attention_mask[i, :seq_len] = 1
            labels[i, :seq_len] = item["labels"]
        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "output_formats": [item["output_format"] for item in batch],
            "source_datasets": [item["source_dataset"] for item in batch],
        }

    return collate_fn


class ReferringTrainWrapper(torch.nn.Module):
    """DDP-friendly training wrapper routing `vision_model` (no_grad) -> `mlp1` -> `language_model`."""

    def __init__(
        self,
        model,
        token_budget: int,
        img_ctx_id: int,
        train_mlp1: bool,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.model = model
        self.token_budget = int(token_budget)
        self.img_ctx_id = int(img_ctx_id)
        self.train_mlp1 = bool(train_mlp1)
        self.dtype = dtype

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ):
        visual_embeds = extract_visual_features_split(
            model=self.model,
            pixel_values=pixel_values.to(dtype=self.dtype),
            token_budget=self.token_budget,
            dtype=self.dtype,
            train_mlp1=self.train_mlp1,
        )
        inputs_embeds = build_multimodal_inputs_embeds(
            model=self.model,
            input_ids=input_ids,
            visual_embeds=visual_embeds,
            img_ctx_id=self.img_ctx_id,
        )
        return self.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
            return_dict=True,
        )


def evaluate_model(
    model,
    tokenizer,
    samples: list[dict],
    token_budget: int,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    max_samples: int | None = None,
    output_format: str = OUTPUT_FORMAT_LEGACY,
) -> dict:
    model.eval()
    subset = samples[:max_samples] if max_samples else samples
    ious = []
    acc_05 = 0
    parsed = 0
    latencies_ms = []
    examples = []
    eff_fmt = OUTPUT_FORMAT_LEGACY if output_format == OUTPUT_FORMAT_DUAL else output_format
    max_new_tokens = 48 if eff_fmt == OUTPUT_FORMAT_LEGACY else DEFAULT_MAX_NEW_TOKENS[OUTPUT_FORMAT_COMPACT]

    for idx, row in enumerate(subset):
        t0 = time.perf_counter()
        text, pred_box = generate_bbox_from_vlm(
            model=model,
            tokenizer=tokenizer,
            image_path=row["image_path"],
            query=row["query"],
            token_budget=token_budget,
            max_new_tokens=max_new_tokens,
            device=device,
            dtype=dtype,
            output_format=eff_fmt,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        gt_box = row["bbox_xyxy_norm1000"]
        if pred_box is not None:
            parsed += 1
            iou = compute_iou(pred_box, gt_box)
        else:
            iou = 0.0
        ious.append(iou)
        if iou >= 0.5:
            acc_05 += 1
        if idx < 10:
            examples.append(
                {
                    "sequence": row["sequence"],
                    "query": row["query"],
                    "gt_box": gt_box,
                    "pred_box": pred_box,
                    "iou": round(iou, 4),
                    "raw_output": text,
                }
            )

    n = max(1, len(subset))
    return {
        "num_samples": len(subset),
        "token_budget": token_budget,
        "output_format": eff_fmt,
        "acc_at_0_5": round(acc_05 / n, 4),
        "mean_iou": round(sum(ious) / n, 4),
        "parse_rate": round(parsed / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 2),
        "examples": examples,
    }


@torch.inference_mode()
def evaluate_val_loss(
    wrapper: ReferringTrainWrapper,
    val_loader: DataLoader,
    device: str | torch.device,
) -> dict[str, Any]:
    """Compute held-out cross-entropy loss overall and broken down by format & source."""
    wrapper.model.language_model.eval()
    wrapper.model.mlp1.eval()
    wrapper.model.vision_model.eval()

    total_loss = 0.0
    total_count = 0
    by_fmt: dict[str, list[float]] = collections.defaultdict(list)
    by_src: dict[str, list[float]] = collections.defaultdict(list)

    for batch in val_loader:
        bsz = batch["input_ids"].shape[0]
        outputs = wrapper(
            pixel_values=batch["pixel_values"].to(device, non_blocking=True),
            input_ids=batch["input_ids"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            labels=batch["labels"].to(device, non_blocking=True),
        )
        loss_val = float(outputs.loss.detach().item())
        total_loss += loss_val * bsz
        total_count += bsz
        # Per-sample tag accounting (batch-level mean proxy when batch_size>1)
        for fmt in batch["output_formats"]:
            by_fmt[fmt].append(loss_val)
        for src in batch["source_datasets"]:
            by_src[src].append(loss_val)

    return {
        "val_loss": round(total_loss / max(1, total_count), 4),
        "num_samples": total_count,
        "by_format_proxy": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_fmt.items())},
        "by_source_proxy": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_src.items())},
    }


def prepare_training_item(
    model,
    tokenizer,
    row: dict,
    token_budget: int,
    img_ctx_id: int,
    device: str,
    dtype: torch.dtype,
    train_mlp1: bool = False,
    output_format: str = OUTPUT_FORMAT_LEGACY,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fmt, prompt_raw, target_raw = _resolve_row_prompt_and_target(row, output_format)
    sys_prompt = get_system_prompt(fmt)
    prompt_str = build_chat_prompt(tokenizer, prompt_raw, token_budget, system_prompt=sys_prompt)
    target_str = target_raw + (tokenizer.eos_token or "<|im_end|>")
    prompt_ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids
    target_ids = tokenizer(target_str, return_tensors="pt", add_special_tokens=False).input_ids
    input_ids = torch.cat([prompt_ids, target_ids], dim=1).to(device)
    labels = torch.cat([torch.full_like(prompt_ids, -100), target_ids], dim=1).to(device)

    pixel_values = preprocess_image(row["image_path"]).to(device=device, dtype=dtype)
    visual_embeds = extract_visual_features_split(
        model=model,
        pixel_values=pixel_values,
        token_budget=token_budget,
        dtype=dtype,
        train_mlp1=train_mlp1,
    )
    inputs_embeds = build_multimodal_inputs_embeds(
        model=model,
        input_ids=input_ids,
        visual_embeds=visual_embeds,
        img_ctx_id=img_ctx_id,
    )
    return inputs_embeds, labels, torch.ones_like(input_ids, device=device)


def _snapshot_trainable_cpu(model, train_mlp1: bool) -> dict[str, dict[str, torch.Tensor]]:
    snap: dict[str, dict[str, torch.Tensor]] = {
        "lora": {
            k: v.detach().cpu().clone()
            for k, v in model.language_model.state_dict().items()
            if "lora_" in k
        }
    }
    if train_mlp1:
        snap["mlp1"] = {k: v.detach().cpu().clone() for k, v in model.mlp1.state_dict().items()}
    return snap


def _restore_trainable_cpu(model, snap: dict[str, dict[str, torch.Tensor]], train_mlp1: bool) -> None:
    if snap.get("lora"):
        model.language_model.load_state_dict(snap["lora"], strict=False)
    if train_mlp1 and snap.get("mlp1"):
        model.mlp1.load_state_dict(snap["mlp1"], strict=True)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-budget", type=int, default=64, choices=[64, 256])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mlp1-lr", type=float, default=None, help="Optional separate LR for mlp1 when --train-mlp1 is enabled.")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1, help="Per-GPU micro-batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lr-scheduler", choices=["cosine", "constant"], default="cosine")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2481)
    parser.add_argument("--train-jsonl", type=str, default="")
    parser.add_argument("--val-jsonl", type=str, default="")
    parser.add_argument("--test-jsonl", type=str, default="")
    parser.add_argument("--max-train-samples", type=int, default=0, help="0 = use all rows in --train-jsonl (or 400 when default train.jsonl used).")
    parser.add_argument("--max-eval-samples", type=int, default=100)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--train-mlp1",
        action="store_true",
        default=False,
        help="Unfreeze mlp1 projector and route gradients through mlp1 outside torch.no_grad() (default: False, frozen).",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        default=OUTPUT_FORMAT_LEGACY,
        choices=list(TRAIN_OUTPUT_FORMATS),
        help="Training/eval bbox output format: 'legacy', 'compact', or 'dual' (per-sample format from JSONL).",
    )
    parser.add_argument("--select-best-val", action="store_true", default=False)
    parser.add_argument("--skip-baseline-eval", action="store_true", default=False)
    parser.add_argument("--skip-post-eval", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save-dir", type=str, default="")
    parser.add_argument("--report-path", type=str, default="")
    parser.add_argument(
        "--save-adapter-dir",
        type=str,
        default="",
        help="Optional directory to save LoRA adapter + mlp1.pt separately before merging (defaults to <save-dir>/adapters).",
    )
    parser.add_argument(
        "--no-save-adapters",
        action="store_true",
        default=False,
        help="Skip saving unmerged LoRA adapter + mlp1.pt artifacts.",
    )
    args = parser.parse_args()

    # Auto-detect torchrun DDP
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = f"cuda:{local_rank}"
    else:
        device = args.device

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _set_seed(args.seed + rank)

    out_dir = ROOT / "results" / "referring_finetune"
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.output_format == OUTPUT_FORMAT_LEGACY else f"-{args.output_format}"
    mlp_suffix = "-mlp1" if args.train_mlp1 else ""
    save_dir = Path(args.save_dir) if args.save_dir else (
        ROOT / "models" / "finetuned" / f"internvl3_5-2b-referring-tb{args.token_budget}{mlp_suffix}{suffix}"
    )

    train_jsonl_path = Path(args.train_jsonl) if args.train_jsonl else (ROOT / "data" / "referring" / "train.jsonl")
    test_jsonl_path = Path(args.test_jsonl) if args.test_jsonl else (ROOT / "data" / "referring" / "test.jsonl")
    val_jsonl_path = Path(args.val_jsonl) if args.val_jsonl else None

    train_rows = load_jsonl(train_jsonl_path)
    if args.max_train_samples > 0:
        train_rows = train_rows[: args.max_train_samples]
    elif not args.train_jsonl:
        train_rows = train_rows[:400]

    val_rows = load_jsonl(val_jsonl_path) if (val_jsonl_path and val_jsonl_path.exists()) else []
    test_rows = load_jsonl(test_jsonl_path) if test_jsonl_path.exists() else []

    if is_main:
        print(
            f"[rank0] Loading base model from {MODEL_DIR} | world_size={world_size} | "
            f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} | "
            f"batch_size={args.batch_size} grad_accum={args.grad_accum} eff_batch={args.batch_size * args.grad_accum * world_size} | "
            f"train_mlp1={args.train_mlp1} fmt={args.output_format}",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, trust_remote_code=True, use_fast=False, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
        use_flash_attn=False,
    ).to(device)

    img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Snapshot initial base mlp1 weights on rank 0 for post-training weight-diff verification
    base_mlp1_state = (
        {k: v.detach().cpu().float().clone() for k, v in model.mlp1.state_dict().items()}
        if is_main
        else {}
    )

    baseline_eval = None
    if is_main and not args.skip_baseline_eval and test_rows:
        print("Evaluating baseline (before LoRA)...", flush=True)
        baseline_eval = evaluate_model(
            model,
            tokenizer,
            test_rows,
            token_budget=args.token_budget,
            device=device,
            max_samples=args.max_eval_samples,
            output_format=args.output_format,
        )
        print("BASELINE_EVAL:", json.dumps({k: v for k, v in baseline_eval.items() if k != "examples"}), flush=True)

    if is_ddp:
        dist.barrier()

    module_stats = configure_trainable_modules(
        model=model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        train_mlp1=args.train_mlp1,
        verbose=is_main,
    )

    train_dataset = ReferringSFTDataset(
        rows=train_rows,
        tokenizer=tokenizer,
        token_budget=args.token_budget,
        output_format=args.output_format,
    )
    collate_fn = make_collate_fn(pad_token_id)
    sampler = (
        DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if is_ddp
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=False,
    )

    val_loader = None
    if is_main and val_rows:
        val_dataset = ReferringSFTDataset(
            rows=val_rows,
            tokenizer=tokenizer,
            token_budget=args.token_budget,
            output_format=args.output_format,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=max(1, args.batch_size),
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=collate_fn,
        )

    wrapper = ReferringTrainWrapper(
        model=model,
        token_budget=args.token_budget,
        img_ctx_id=img_ctx_id,
        train_mlp1=args.train_mlp1,
        dtype=torch.bfloat16,
    )
    ddp_model = DDP(wrapper, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else wrapper

    lora_params = [p for p in model.language_model.parameters() if p.requires_grad]
    mlp1_params = [p for p in model.mlp1.parameters() if p.requires_grad]
    eff_mlp1_lr = args.mlp1_lr if args.mlp1_lr is not None else args.lr
    param_groups = [{"params": lora_params, "lr": args.lr}]
    if mlp1_params:
        param_groups.append({"params": mlp1_params, "lr": eff_mlp1_lr})
    trainable_params = lora_params + mlp1_params
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    total_optim_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_optim_steps * args.warmup_ratio)
    scheduler = (
        get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optim_steps)
        if args.lr_scheduler == "cosine"
        else None
    )

    train_losses = []
    step_loss_curve = []
    t_train_start = time.perf_counter()
    step_count = 0
    mlp1_grad_verified = False
    initial_mlp1_grad_norm = 0.0
    best_val_loss = float("inf")
    best_epoch = -1
    best_snap = None

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.language_model.train()
        model.vision_model.eval()
        model.mlp1.train(bool(args.train_mlp1))

        epoch_loss_sum = 0.0
        epoch_batches = 0
        mlp1_gnorms_epoch: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        window_loss = 0.0
        window_cnt = 0

        for b_idx, batch in enumerate(train_loader):
            is_sync_step = ((b_idx + 1) % args.grad_accum == 0) or ((b_idx + 1) == n_batches)
            sync_ctx = ddp_model.no_sync() if (is_ddp and not is_sync_step) else contextlib.nullcontext()
            with sync_ctx:
                outputs = ddp_model(
                    pixel_values=batch["pixel_values"].to(device, non_blocking=True),
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    labels=batch["labels"].to(device, non_blocking=True),
                )
                loss = outputs.loss / args.grad_accum
                loss.backward()

            raw_loss = float(outputs.loss.detach().item())
            epoch_loss_sum += raw_loss
            epoch_batches += 1
            window_loss += raw_loss
            window_cnt += 1

            if not mlp1_grad_verified:
                if args.train_mlp1:
                    grads = [p.grad.detach().float().norm().item() for p in model.mlp1.parameters() if p.grad is not None]
                    if len(grads) != sum(1 for _ in model.mlp1.parameters()) or sum(grads) <= 0.0:
                        raise RuntimeError("Expected non-zero gradients on all mlp1 parameters when --train-mlp1 is set!")
                    initial_mlp1_grad_norm = float(sum(g * g for g in grads) ** 0.5)
                    if is_main:
                        print(f"[Verified] mlp1 gradient flow active on step 0 (L2 norm={initial_mlp1_grad_norm:.6f})", flush=True)
                else:
                    if any(p.grad is not None for p in model.mlp1.parameters()):
                        raise RuntimeError("mlp1 received unexpected gradients while --train-mlp1 is False!")
                mlp1_grad_verified = True

            if is_sync_step:
                if args.train_mlp1:
                    m_gn = float(
                        sum(p.grad.detach().float().pow(2).sum().item() for p in model.mlp1.parameters() if p.grad is not None)
                        ** 0.5
                    )
                    mlp1_gnorms_epoch.append(m_gn)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step_count += 1

                if is_main and (step_count == 1 or step_count % 20 == 0 or (b_idx + 1) == n_batches):
                    cur_lr = optimizer.param_groups[0]["lr"]
                    cur_mlp1_lr = optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else 0.0
                    avg_w = window_loss / max(1, window_cnt)
                    rec = {
                        "step": step_count,
                        "epoch": epoch + 1,
                        "loss": round(avg_w, 4),
                        "lr": round(cur_lr, 8),
                        "mlp1_lr": round(cur_mlp1_lr, 8),
                        "mlp1_grad_norm": round(mlp1_gnorms_epoch[-1], 4) if mlp1_gnorms_epoch else 0.0,
                        "elapsed_s": round(time.perf_counter() - t_train_start, 1),
                    }
                    step_loss_curve.append(rec)
                    print(
                        f"Epoch {epoch+1}/{args.epochs} step {step_count}/{total_optim_steps} "
                        f"batch {b_idx+1}/{n_batches} | loss={rec['loss']:.4f} | "
                        f"lr={cur_lr:.2e} mlp1_lr={cur_mlp1_lr:.2e} mlp1_gn={rec['mlp1_grad_norm']:.3f} | "
                        f"elapsed={rec['elapsed_s']:.1f}s",
                        flush=True,
                    )
                    window_loss = 0.0
                    window_cnt = 0

        # Reduce epoch train loss across ranks
        if is_ddp:
            t_vec = torch.tensor([epoch_loss_sum, float(epoch_batches)], device=device, dtype=torch.float64)
            dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
            avg_ep_loss = float(t_vec[0].item() / max(1.0, t_vec[1].item()))
        else:
            avg_ep_loss = epoch_loss_sum / max(1, epoch_batches)

        ep_rec: dict[str, Any] = {
            "epoch": epoch + 1,
            "avg_loss": round(avg_ep_loss, 4),
            "mean_mlp1_grad_norm": round(sum(mlp1_gnorms_epoch) / len(mlp1_gnorms_epoch), 4) if mlp1_gnorms_epoch else 0.0,
            "max_mlp1_grad_norm": round(max(mlp1_gnorms_epoch), 4) if mlp1_gnorms_epoch else 0.0,
        }

        if is_main and val_loader is not None:
            val_metrics = evaluate_val_loss(wrapper, val_loader, device=device)
            ep_rec["val_metrics"] = val_metrics
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                best_epoch = epoch + 1
                if args.select_best_val:
                    best_snap = _snapshot_trainable_cpu(model, train_mlp1=args.train_mlp1)
            print(
                f"Epoch {epoch+1} finished: train_loss={avg_ep_loss:.4f} | "
                f"val_loss={val_metrics['val_loss']:.4f} {val_metrics['by_format_proxy']} | "
                f"mean_mlp1_gn={ep_rec['mean_mlp1_grad_norm']:.3f}",
                flush=True,
            )
        elif is_main:
            print(f"Epoch {epoch+1} finished: train_loss={avg_ep_loss:.4f}", flush=True)

        if is_main:
            train_losses.append(ep_rec)
        if is_ddp:
            dist.barrier()

    train_elapsed = time.perf_counter() - t_train_start

    if is_main:
        selected_epoch = args.epochs
        if args.select_best_val and best_snap is not None and best_epoch != args.epochs:
            print(f"Restoring best validation epoch {best_epoch} (val_loss={best_val_loss:.4f})...", flush=True)
            _restore_trainable_cpu(model, best_snap, train_mlp1=args.train_mlp1)
            selected_epoch = best_epoch

        mlp1_weight_delta = compute_mlp1_weight_delta(base_mlp1_state, model.mlp1)
        print(
            f"[Verified] mlp1 weight delta vs base: max_abs={mlp1_weight_delta['max_abs_diff']:.6f}, "
            f"mean_abs={mlp1_weight_delta['mean_abs_diff']:.6f}, l2={mlp1_weight_delta['l2_diff']:.6f}, "
            f"updated={mlp1_weight_delta['updated']}",
            flush=True,
        )
        if args.train_mlp1 and not mlp1_weight_delta["updated"]:
            raise RuntimeError("mlp1 weights did not change after --train-mlp1 training!")
        if not args.train_mlp1 and mlp1_weight_delta["updated"]:
            raise RuntimeError("mlp1 weights changed unexpectedly while --train-mlp1 was False!")

        adapter_meta = None
        if not args.no_save_adapters:
            adapter_dir = Path(args.save_adapter_dir) if args.save_adapter_dir else (save_dir / "adapters")
            adapter_meta = save_trainable_artifacts(
                model=model,
                adapter_dir=adapter_dir,
                train_mlp1=args.train_mlp1,
                extra_meta={
                    "token_budget": args.token_budget,
                    "output_format": args.output_format,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "selected_epoch": selected_epoch,
                },
            )
            print(f"Saved trainable adapter artifacts to {adapter_dir}", flush=True)

        # Merge LoRA and save full model (single clean model.safetensors + InternVL .py files)
        model.language_model = model.language_model.merge_and_unload()
        model.eval()
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir, max_shard_size="10GB")
        tokenizer.save_pretrained(save_dir)
        for py_file in Path(MODEL_DIR).glob("*.py"):
            dst = save_dir / py_file.name
            if not dst.exists():
                shutil.copy2(py_file, dst)
        print(f"Merged fine-tuned model saved to {save_dir}", flush=True)

        finetuned_eval = None
        if not args.skip_post_eval and test_rows:
            print("Evaluating fine-tuned model...", flush=True)
            finetuned_eval = evaluate_model(
                model,
                tokenizer,
                test_rows,
                token_budget=args.token_budget,
                device=device,
                max_samples=args.max_eval_samples,
                output_format=args.output_format,
            )
            print("FINETUNED_EVAL:", json.dumps({k: v for k, v in finetuned_eval.items() if k != "examples"}), flush=True)

        report = {
            "base_model": str(MODEL_DIR),
            "saved_merged_model": str(save_dir),
            "train_jsonl": str(train_jsonl_path),
            "val_jsonl": str(val_jsonl_path) if val_jsonl_path else None,
            "adapter_artifacts": adapter_meta,
            "token_budget": args.token_budget,
            "output_format": args.output_format,
            "world_size": world_size,
            "batch_size_per_gpu": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_global_batch_size": args.batch_size * args.grad_accum * world_size,
            "lr_scheduler": args.lr_scheduler,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "lora_config": {
                "r": args.lora_r,
                "alpha": args.lora_alpha,
                "target_modules": DEFAULT_LORA_TARGET_MODULES,
                "mlp1_trainable": bool(args.train_mlp1),
                "mlp1_grad_verified": bool(mlp1_grad_verified and args.train_mlp1),
                "mlp1_initial_grad_norm": round(initial_mlp1_grad_norm, 6),
                "mlp1_weight_delta": mlp1_weight_delta,
            },
            "module_param_stats": module_stats,
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "epochs": args.epochs,
            "selected_epoch": selected_epoch,
            "best_val_loss": round(best_val_loss, 4) if best_epoch > 0 else None,
            "lr": args.lr,
            "mlp1_lr": eff_mlp1_lr,
            "optimizer_steps": step_count,
            "train_elapsed_seconds": round(train_elapsed, 2),
            "train_losses": train_losses,
            "step_loss_curve": step_loss_curve,
            "baseline_eval": baseline_eval,
            "finetuned_eval": finetuned_eval,
            "acc_at_0_5_gain": (
                round(finetuned_eval["acc_at_0_5"] - baseline_eval["acc_at_0_5"], 4)
                if (finetuned_eval and baseline_eval)
                else None
            ),
        }
        report_path = (
            Path(args.report_path)
            if args.report_path
            else (out_dir / f"eval_report_tb{args.token_budget}{mlp_suffix}{suffix}.json")
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Training report saved to {report_path}", flush=True)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
