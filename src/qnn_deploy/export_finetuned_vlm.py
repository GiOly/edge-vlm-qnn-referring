#!/usr/bin/env python3
"""Export fine-tuned InternVL3.5-2B (ViT + 4-shard static Qwen3 Prefill/Decode + C++ assets) and verify exact match."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.paths import ARTIFACTS_DIR, FINETUNED_MODEL_DIR as FT_MODEL_DIR, PROJECT_ROOT as ROOT
from src.common.qwen3_static_block import StaticQwen3Shard, compute_rope_cos_sin
from src.common.referring_utils import (
    IMG_CONTEXT_TOKEN,
    build_chat_prompt,
    compute_iou,
    generate_bbox_from_vlm,
    load_jsonl,
    parse_bbox_norm1000,
    preprocess_image,
)

SAFETENSORS = FT_MODEL_DIR / "model.safetensors"
OUT_ROOT = ARTIFACTS_DIR / "e2e_vlm_sm8850"

MAX_KV_LEN = 512
PREFILL_CHUNK = 64
NUM_SHARDS = 4
LAYERS_PER_SHARD = 7
TOKEN_BUDGET = 256


def export_vocab_table(tokenizer, out_path: Path, vocab_size: int) -> None:
    """Export flat binary vocab decode table for on-device C++ token-to-UTF8 decoding."""
    encoded_tokens = []
    for tid in range(vocab_size):
        try:
            s = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            s = ""
        encoded_tokens.append(s.encode("utf-8"))
    with out_path.open("wb") as f:
        f.write(struct.pack("<I", vocab_size))
        for b in encoded_tokens:
            f.write(struct.pack("<I", len(b)))
            f.write(b)


def _gpt2_unicode_to_bytes_map() -> dict[str, int]:
    """Return exact inverse of GPT-2/Qwen2 bytes_to_unicode() mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _hbpe_mix64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 33
    return x


def _hbpe_hash_bytes_64(data: bytes) -> int:
    h = 14695981039346656037
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return _hbpe_mix64(h)


def _hbpe_next_pow2_cap(count: int) -> int:
    cap = 16
    while cap * 65 < count * 100:
        cap <<= 1
    return cap


def export_bpe_tokenizer_bin(model_dir: Path, out_path: Path) -> dict:
    """Export self-describing HBPE v1 binary (precomputed hash tables for <20 ms ARM64 load)."""
    model_dir = Path(model_dir).resolve()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    u2b = _gpt2_unicode_to_bytes_map()
    vocab_path = model_dir / "vocab.json"
    merges_path = model_dir / "merges.txt"
    tok_json_path = model_dir / "tokenizer.json"
    tok_cfg_path = model_dir / "tokenizer_config.json"
    added_json_path = model_dir / "added_tokens.json"

    base_vocab: dict[str, int] = {}
    merges_pairs: list[tuple[str, str]] = []
    added_by_id: dict[int, dict] = {}

    if vocab_path.exists() and merges_path.exists():
        base_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        for line in merges_path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#version"):
                continue
            parts = line.split(" ")
            if len(parts) != 2:
                raise ValueError(f"Malformed merges.txt line: {line!r}")
            merges_pairs.append((parts[0], parts[1]))

        if tok_cfg_path.exists():
            cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            special_contents: set[str] = set()
            for key in ("bos_token", "eos_token", "pad_token", "unk_token"):
                val = cfg.get(key)
                if isinstance(val, str):
                    special_contents.add(val)
                elif isinstance(val, dict) and isinstance(val.get("content"), str):
                    special_contents.add(val["content"])
            for s in cfg.get("additional_special_tokens") or []:
                if isinstance(s, str):
                    special_contents.add(s)
                elif isinstance(s, dict) and isinstance(s.get("content"), str):
                    special_contents.add(s["content"])

            atd = cfg.get("added_tokens_decoder") or {}
            for tid_str, info in atd.items():
                tid = int(tid_str)
                content = info["content"]
                added_by_id[tid] = {
                    "content": content,
                    "special": bool(info.get("special", content in special_contents)),
                    "lstrip": bool(info.get("lstrip", False)),
                    "rstrip": bool(info.get("rstrip", False)),
                    "single_word": bool(info.get("single_word", False)),
                    "normalized": bool(info.get("normalized", False)),
                }

        if added_json_path.exists():
            added_raw = json.loads(added_json_path.read_text(encoding="utf-8"))
            for content, tid in added_raw.items():
                tid_int = int(tid)
                if tid_int not in added_by_id:
                    added_by_id[tid_int] = {
                        "content": content,
                        "special": False,
                        "lstrip": False,
                        "rstrip": False,
                        "single_word": False,
                        "normalized": False,
                    }
    elif tok_json_path.exists():
        tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
        base_vocab = tj["model"]["vocab"]
        for m in tj["model"]["merges"]:
            if isinstance(m, str):
                a, b = m.split(" ")
            else:
                a, b = m[0], m[1]
            merges_pairs.append((a, b))
        for info in tj.get("added_tokens") or []:
            tid = int(info["id"])
            added_by_id[tid] = {
                "content": info["content"],
                "special": bool(info.get("special", False)),
                "lstrip": bool(info.get("lstrip", False)),
                "rstrip": bool(info.get("rstrip", False)),
                "single_word": bool(info.get("single_word", False)),
                "normalized": bool(info.get("normalized", False)),
            }
    else:
        raise FileNotFoundError(
            f"Neither (vocab.json + merges.txt) nor tokenizer.json found in {model_dir}"
        )

    base_vocab_size = max(base_vocab.values()) + 1 if base_vocab else 0
    max_added_id = max(added_by_id.keys()) if added_by_id else -1
    vocab_size = max(base_vocab_size, max_added_id + 1)

    token_bytes_list: list[bytes | None] = [None] * vocab_size
    token_flags: list[int] = [0x04] * vocab_size  # 0x04 = unused gap until populated
    byte_to_id = [-1] * 256

    for tok_str, tid in base_vocab.items():
        raw = bytes(u2b[ch] for ch in tok_str)
        if len(raw) > 65535:
            raise ValueError(f"Token {tid} exceeds uint16 length limit: {len(raw)}")
        token_bytes_list[tid] = raw
        token_flags[tid] = 0
        if len(raw) == 1:
            byte_to_id[raw[0]] = tid

    if any(tid < 0 for tid in byte_to_id):
        missing = [b for b, tid in enumerate(byte_to_id) if tid < 0]
        raise ValueError(f"Base vocab missing single-byte tokens: {missing[:10]}")

    for tid, info in added_by_id.items():
        raw = info["content"].encode("utf-8")
        if len(raw) > 65535:
            raise ValueError(f"Added token {tid} exceeds uint16 length limit: {len(raw)}")
        token_bytes_list[tid] = raw
        flags = 0x01 | (0x02 if info["special"] else 0)
        token_flags[tid] = flags

    # Build contiguous token_pool + VocabEntry records
    pool_chunks: list[bytes] = []
    vocab_entries: list[tuple[int, int, int]] = []
    pool_offset = 0
    for tid in range(vocab_size):
        raw = token_bytes_list[tid]
        if raw is None:
            vocab_entries.append((0, 0, 0x04))
        else:
            vocab_entries.append((pool_offset, len(raw), token_flags[tid]))
            pool_chunks.append(raw)
            pool_offset += len(raw)
    token_pool = b"".join(pool_chunks)
    token_pool_bytes = len(token_pool)
    token_pool_padded = token_pool + (b"\x00" * ((8 - (token_pool_bytes % 8)) % 8))

    # Precompute open-addressing token_bytes -> token_id hash table (added tokens override if duplicate)
    token_by_bytes: dict[bytes, int] = {}
    for tid in range(vocab_size):
        raw = token_bytes_list[tid]
        if raw is not None and not (token_flags[tid] & 0x01):
            token_by_bytes[raw] = tid
    for tid in sorted(added_by_id.keys()):
        raw = token_bytes_list[tid]
        if raw is not None:
            token_by_bytes[raw] = tid

    token_hash_cap = _hbpe_next_pow2_cap(len(token_by_bytes))
    token_hash_mask = token_hash_cap - 1
    token_hash_tags = [0] * token_hash_cap
    token_hash_ids = [-1] * token_hash_cap
    for raw, tid in token_by_bytes.items():
        h = _hbpe_hash_bytes_64(raw)
        slot = h & token_hash_mask
        tag = (h >> 32) & 0xFFFFFFFF
        while token_hash_ids[slot] != -1:
            slot = (slot + 1) & token_hash_mask
        token_hash_tags[slot] = tag
        token_hash_ids[slot] = tid

    # Precompute open-addressing (left_id, right_id) -> (rank, merged_id) merge hash table
    num_merges = len(merges_pairs)
    merge_hash_cap = _hbpe_next_pow2_cap(max(1, num_merges))
    merge_hash_mask = merge_hash_cap - 1
    empty_key = 0xFFFFFFFFFFFFFFFF
    merge_keys = [empty_key] * merge_hash_cap
    merge_ranks = [0xFFFFFFFF] * merge_hash_cap
    merge_out_ids = [-1] * merge_hash_cap
    for rank, (a_str, b_str) in enumerate(merges_pairs):
        a_id = base_vocab[a_str]
        b_id = base_vocab[b_str]
        out_id = base_vocab[a_str + b_str]
        pair_key = ((a_id & 0xFFFFFFFF) << 32) | (b_id & 0xFFFFFFFF)
        slot = _hbpe_mix64(pair_key) & merge_hash_mask
        while merge_keys[slot] != empty_key:
            slot = (slot + 1) & merge_hash_mask
        merge_keys[slot] = pair_key
        merge_ranks[slot] = rank
        merge_out_ids[slot] = out_id

    # Added entries sorted by descending byte length (leftmost-longest match), tie-break ascending token_id
    added_entries: list[tuple[int, int]] = []
    for tid in sorted(
        added_by_id.keys(),
        key=lambda t: (-len(token_bytes_list[t] or b""), t),
    ):
        info = added_by_id[tid]
        aflags = (
            (0x01 if info["special"] else 0)
            | (0x02 if info["lstrip"] else 0)
            | (0x04 if info["rstrip"] else 0)
            | (0x08 if info["single_word"] else 0)
            | (0x10 if info["normalized"] else 0)
        )
        added_entries.append((tid, aflags))

    # Compute 8-byte-aligned section offsets
    header_size = 80
    byte_to_id_off = header_size
    vocab_entries_off = byte_to_id_off + 256 * 4
    token_pool_off = vocab_entries_off + vocab_size * 8
    token_hash_off = token_pool_off + len(token_pool_padded)
    merge_hash_off = token_hash_off + token_hash_cap * 8
    added_entries_off = merge_hash_off + merge_hash_cap * 16
    total_file_size = added_entries_off + len(added_entries) * 8

    header = struct.pack(
        "<4sIIIIIIIIIIIIIIIIIQ",
        b"HBPE",
        1,  # version
        0,  # flags
        vocab_size,
        base_vocab_size,
        num_merges,
        len(added_entries),
        token_pool_bytes,
        token_hash_cap,
        merge_hash_cap,
        byte_to_id_off,
        vocab_entries_off,
        token_pool_off,
        token_hash_off,
        merge_hash_off,
        added_entries_off,
        total_file_size,
        0,  # reserved0 (uint32)
        0,  # reserved1 (uint64)
    )
    assert len(header) == header_size, f"Unexpected header size: {len(header)}"

    # Pack sections with numpy for fast binary serialization
    byte_to_id_arr = np.asarray(byte_to_id, dtype="<i4")

    vocab_dt = np.dtype([
        ("byte_offset", "<u4"),
        ("byte_len", "<u2"),
        ("flags", "u1"),
        ("reserved", "u1"),
    ])
    vocab_arr = np.empty(vocab_size, dtype=vocab_dt)
    vocab_arr["byte_offset"] = [e[0] for e in vocab_entries]
    vocab_arr["byte_len"] = [e[1] for e in vocab_entries]
    vocab_arr["flags"] = [e[2] for e in vocab_entries]
    vocab_arr["reserved"] = 0

    tok_hash_dt = np.dtype([("hash_tag", "<u4"), ("token_id", "<i4")])
    tok_hash_arr = np.empty(token_hash_cap, dtype=tok_hash_dt)
    tok_hash_arr["hash_tag"] = token_hash_tags
    tok_hash_arr["token_id"] = token_hash_ids

    merge_hash_dt = np.dtype([("pair_key", "<u8"), ("rank", "<u4"), ("merged_id", "<i4")])
    merge_hash_arr = np.empty(merge_hash_cap, dtype=merge_hash_dt)
    merge_hash_arr["pair_key"] = merge_keys
    merge_hash_arr["rank"] = merge_ranks
    merge_hash_arr["merged_id"] = merge_out_ids

    added_dt = np.dtype([("token_id", "<i4"), ("flags", "<u4")])
    added_arr = np.empty(len(added_entries), dtype=added_dt)
    if added_entries:
        added_arr["token_id"] = [e[0] for e in added_entries]
        added_arr["flags"] = [e[1] for e in added_entries]

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(header)
        f.write(byte_to_id_arr.tobytes())
        f.write(vocab_arr.tobytes())
        f.write(token_pool_padded)
        f.write(tok_hash_arr.tobytes())
        f.write(merge_hash_arr.tobytes())
        f.write(added_arr.tobytes())
    actual_size = tmp_path.stat().st_size
    if actual_size != total_file_size:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch: wrote {actual_size}, expected {total_file_size}")
    tmp_path.replace(out_path)

    return {
        "file": out_path.name,
        "path": str(out_path),
        "format": "HBPE_v1",
        "vocab_size": int(vocab_size),
        "base_vocab_size": int(base_vocab_size),
        "num_merges": int(num_merges),
        "num_added_tokens": int(len(added_entries)),
        "num_special_tokens": int(sum(1 for _, fl in added_entries if fl & 0x01)),
        "token_pool_bytes": int(token_pool_bytes),
        "token_hash_cap": int(token_hash_cap),
        "merge_hash_cap": int(merge_hash_cap),
        "size_bytes": int(total_file_size),
    }


def quantize_per_row_q8(weight: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization (matching C++ NEON vdotq_s32 lm_head & Q8 embed lookup)."""
    w = weight.detach().to(torch.float32).contiguous()
    row_scales = (w.abs().amax(dim=1).clamp(min=1e-8) / 127.0).to(torch.float32)
    w_q8 = torch.clamp(torch.round(w / row_scales.unsqueeze(1)), -127, 127).to(torch.int8).contiguous()
    return w_q8.numpy(), row_scales.numpy()


def quantize_lm_head_w4(weight: torch.Tensor, group_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric groupwise INT4 quantization with split-half 32-element block packing (+8 bias).

    For each 32-element block w[0..31] packed into 16 bytes p[0..15]:
      - low nibble  (p[j] & 0x0F) - 8 == q[j]      for j in 0..15
      - high nibble (p[j] >> 4)   - 8 == q[j + 16] for j in 0..15
    This matches ARM64 NEON unpack (vandq_u8 + vshrq_n_u8 + vsubq_s8) with zero de-interleave overhead.
    """
    w = weight.detach().to(torch.float32).contiguous()
    vocab_size, hidden_size = w.shape
    if group_size <= 0 or hidden_size % group_size != 0 or group_size % 32 != 0:
        raise ValueError(
            f"group_size ({group_size}) must be a positive multiple of 32 dividing hidden_size ({hidden_size})"
        )
    num_groups = hidden_size // group_size
    w_g = w.reshape(vocab_size, num_groups, group_size)
    scales = (w_g.abs().amax(dim=2).clamp(min=1e-8) / 7.0).to(torch.float32)
    q = torch.clamp(torch.round(w_g / scales.unsqueeze(2)), -7, 7).to(torch.int8)
    q_blocks = q.reshape(vocab_size, hidden_size // 32, 32)
    lo = (q_blocks[:, :, :16].to(torch.int16) + 8).to(torch.uint8)
    hi = (q_blocks[:, :, 16:].to(torch.int16) + 8).to(torch.uint8)
    packed = (lo | (hi << 4)).reshape(vocab_size, hidden_size // 2).contiguous()
    return packed.numpy(), scales.contiguous().numpy()


def dequantize_lm_head_w4(packed: np.ndarray, scales: np.ndarray, hidden_size: int, group_size: int = 64) -> np.ndarray:
    """Dequantize split-half packed W4 weights + FP32 group scales back to FP32 [vocab, hidden]."""
    vocab_size = packed.shape[0]
    p_blocks = packed.reshape(vocab_size, hidden_size // 32, 16)
    lo = (p_blocks & 0x0F).astype(np.int16) - 8
    hi = (p_blocks >> 4).astype(np.int16) - 8
    q = np.concatenate([lo, hi], axis=2).reshape(vocab_size, hidden_size // group_size, group_size)
    return (q.astype(np.float32) * scales[:, :, None]).reshape(vocab_size, hidden_size)


def load_tensor_from_model_dir(model_dir: Path, tensor_name: str) -> torch.Tensor:
    """Load a tensor from either single model.safetensors or sharded safetensors index."""
    single = model_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt") as f:
            return f.get_tensor(tensor_name)
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        weight_map = json.loads(idx_file.read_text()).get("weight_map", {})
        shard_name = weight_map.get(tensor_name)
        if shard_name is None:
            raise KeyError(f"Tensor '{tensor_name}' not found in {idx_file}")
        with safe_open(str(model_dir / shard_name), framework="pt") as f:
            return f.get_tensor(tensor_name)
    raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {model_dir}")


COMPACT_SUB_HEAD_SYMBOLS = ["[", "]", ",", " "] + [str(d) for d in range(10)]
COMPACT_SUB_HEAD_SPECIAL_TOKENS = ["<|im_end|>", "<|endoftext|>"]


def resolve_compact_sub_head_token_ids(tokenizer) -> list[int]:
    """Dynamically resolve the deduplicated, sorted 16 compact-grounding token IDs from tokenizer."""
    ids: set[int] = set()
    for sym in COMPACT_SUB_HEAD_SYMBOLS:
        enc = tokenizer.encode(sym, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Expected single token for compact symbol {sym!r}, got {enc}")
        ids.add(int(enc[0]))
    for sp in COMPACT_SUB_HEAD_SPECIAL_TOKENS:
        tid = tokenizer.convert_tokens_to_ids(sp)
        if tid is not None and int(tid) >= 0:
            ids.add(int(tid))
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids.add(int(tokenizer.eos_token_id))
    return sorted(ids)


def write_sub_compact_lm_head_bin(out_path: Path, token_ids: list[int], weights_fp32: np.ndarray) -> None:
    """Write self-describing HSUB v1 binary: magic(4) + version(u32) + num_rows(u32) + hidden(u32) + ids(i32[N]) + W(f32[N,H])."""
    w = np.ascontiguousarray(weights_fp32, dtype=np.float32)
    num_rows, hidden_size = w.shape
    if len(token_ids) != num_rows:
        raise ValueError(f"token_ids len ({len(token_ids)}) != weights rows ({num_rows})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"HSUB")
        f.write(struct.pack("<III", 1, num_rows, hidden_size))
        f.write(np.asarray(token_ids, dtype=np.int32).tobytes())
        f.write(w.tobytes())


def export_sub_compact_lm_head(
    tokenizer,
    assets_dir: Path,
    safetensors_path: Path = SAFETENSORS,
    model_dir: Path | None = None,
    lm_head_w_f32: torch.Tensor | None = None,
) -> dict:
    """Export 16-row FP32 task-pruned compact sub-head (`lm_head_sub_compact.bin`, ~128 KB) without touching Q8/Q4 files."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    src_model_dir = Path(model_dir) if model_dir is not None else safetensors_path.parent
    if lm_head_w_f32 is None:
        if safetensors_path.exists():
            with safe_open(str(safetensors_path), framework="pt") as f:
                lm_head_w_f32 = f.get_tensor("language_model.lm_head.weight").to(torch.float32).contiguous()
        else:
            lm_head_w_f32 = load_tensor_from_model_dir(src_model_dir, "language_model.lm_head.weight").to(torch.float32).contiguous()

    token_ids = resolve_compact_sub_head_token_ids(tokenizer)
    vocab_size, hidden_size = lm_head_w_f32.shape
    if any(tid < 0 or tid >= vocab_size for tid in token_ids):
        raise ValueError(f"Resolved sub_compact token ID out of range [0, {vocab_size}): {token_ids}")

    sub_w = lm_head_w_f32[torch.tensor(token_ids, dtype=torch.long)].contiguous().numpy()
    out_path = assets_dir / "lm_head_sub_compact.bin"
    write_sub_compact_lm_head_bin(out_path, token_ids, sub_w)

    sub_meta = {
        "file": out_path.name,
        "format": "HSUB_v1",
        "dtype": "fp32",
        "num_rows": int(len(token_ids)),
        "hidden_size": int(hidden_size),
        "size_bytes": int(out_path.stat().st_size),
        "token_ids": [int(t) for t in token_ids],
        "token_strings": [tokenizer.decode([t], skip_special_tokens=False) for t in token_ids],
    }

    meta_path = assets_dir / "model_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        meta = {
            "model_dir": str(src_model_dir),
            "vocab_size": int(vocab_size),
            "hidden_size": int(hidden_size),
        }
    meta["has_lm_head_sub_compact"] = True
    meta["lm_head_sub_compact"] = sub_meta
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return sub_meta


def export_cpp_assets(
    model,
    tokenizer,
    assets_dir: Path,
    safetensors_path: Path = SAFETENSORS,
    model_dir: Path | None = None,
    export_w4: bool = True,
    q4_group_size: int = 64,
    export_embed_q8: bool = True,
    export_embed_fp16: bool = True,
    export_sub_compact: bool = True,
    max_kv_len: int = MAX_KV_LEN,
) -> dict:
    """Export mmap-friendly embed_tokens (FP16 + optional Q8), FP32 final_norm, Q8 + W4 lm_head, and vocab table."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    src_model_dir = Path(model_dir) if model_dir is not None else safetensors_path.parent
    if safetensors_path.exists():
        with safe_open(str(safetensors_path), framework="pt") as f:
            embed_w_f32 = f.get_tensor("language_model.model.embed_tokens.weight").to(torch.float32).contiguous()
            final_norm_w = f.get_tensor("language_model.model.norm.weight").to(torch.float32).contiguous()
            lm_head_w = f.get_tensor("language_model.lm_head.weight").to(torch.float32).contiguous()
    else:
        embed_w_f32 = load_tensor_from_model_dir(src_model_dir, "language_model.model.embed_tokens.weight").to(torch.float32).contiguous()
        final_norm_w = load_tensor_from_model_dir(src_model_dir, "language_model.model.norm.weight").to(torch.float32).contiguous()
        lm_head_w = load_tensor_from_model_dir(src_model_dir, "language_model.lm_head.weight").to(torch.float32).contiguous()

    vocab_size, hidden_size = embed_w_f32.shape
    embed_lm_max_diff = float((embed_w_f32 - lm_head_w).abs().max().item())
    tie_word_embeddings = bool(embed_lm_max_diff == 0.0)

    if export_embed_fp16:
        embed_w_fp16 = embed_w_f32.to(torch.float16).contiguous()
        (assets_dir / "embed_tokens_fp16.bin").write_bytes(embed_w_fp16.numpy().tobytes())
    if export_embed_q8:
        embed_q8, embed_scales = quantize_per_row_q8(embed_w_f32)
        (assets_dir / "embed_tokens_q8.bin").write_bytes(embed_q8.tobytes())
        (assets_dir / "embed_tokens_scales_fp32.bin").write_bytes(embed_scales.tobytes())

    (assets_dir / "final_norm_fp32.bin").write_bytes(final_norm_w.numpy().tobytes())

    # Symmetric per-row INT8 quantization for fast NEON dotprod lm_head on SM8850
    lm_head_q8, row_scales = quantize_per_row_q8(lm_head_w)
    (assets_dir / "lm_head_q8.bin").write_bytes(lm_head_q8.tobytes())
    (assets_dir / "lm_head_scales_fp32.bin").write_bytes(row_scales.tobytes())

    # Symmetric groupwise W4 INT4 quantization (~165-175 MB, 2x lower DRAM bandwidth for lm_head)
    if export_w4:
        lm_head_q4, lm_head_q4_scales = quantize_lm_head_w4(lm_head_w, group_size=q4_group_size)
        (assets_dir / "lm_head_q4.bin").write_bytes(lm_head_q4.tobytes())
        (assets_dir / "lm_head_q4_scales_fp32.bin").write_bytes(lm_head_q4_scales.tobytes())

    sub_compact_meta = None
    if export_sub_compact:
        token_ids = resolve_compact_sub_head_token_ids(tokenizer)
        sub_w = lm_head_w[torch.tensor(token_ids, dtype=torch.long)].contiguous().numpy()
        sub_path = assets_dir / "lm_head_sub_compact.bin"
        write_sub_compact_lm_head_bin(sub_path, token_ids, sub_w)
        sub_compact_meta = {
            "file": sub_path.name,
            "format": "HSUB_v1",
            "dtype": "fp32",
            "num_rows": int(len(token_ids)),
            "hidden_size": int(hidden_size),
            "size_bytes": int(sub_path.stat().st_size),
            "token_ids": [int(t) for t in token_ids],
            "token_strings": [tokenizer.decode([t], skip_special_tokens=False) for t in token_ids],
        }

    export_vocab_table(tokenizer, assets_dir / "vocab_decode.bin", vocab_size)
    export_bpe_tokenizer_bin(src_model_dir, assets_dir / "tokenizer_bpe.bin")

    meta = {
        "model_dir": str(src_model_dir),
        "vocab_size": int(vocab_size),
        "hidden_size": int(hidden_size),
        "num_layers": NUM_SHARDS * LAYERS_PER_SHARD,
        "num_shards": NUM_SHARDS,
        "layers_per_shard": LAYERS_PER_SHARD,
        "num_kv_heads": 8,
        "head_dim": 128,
        "max_kv_len": int(max_kv_len),
        "prefill_chunk": PREFILL_CHUNK,
        "token_budget": TOKEN_BUDGET,
        "img_ctx_id": int(tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)),
        "eos_token_id": int(tokenizer.eos_token_id),
        "im_end_token_id": int(tokenizer.convert_tokens_to_ids("<|im_end|>")),
        "tie_word_embeddings": tie_word_embeddings,
        "embed_lm_head_max_abs_diff": round(embed_lm_max_diff, 6),
        "has_embed_fp16": bool(export_embed_fp16),
        "has_embed_q8": bool(export_embed_q8),
        "has_lm_head_q8": True,
        "has_lm_head_q4": bool(export_w4),
        "has_lm_head_sub_compact": bool(export_sub_compact),
        "lm_head_sub_compact": sub_compact_meta,
        "lm_head_q4_group_size": int(q4_group_size) if export_w4 else None,
        "lm_head_q4_packing": "split_half_32_bias8" if export_w4 else None,
        "default_embed_mode": "fp16",
        "default_lm_head_mode": "q8",
    }
    (assets_dir / "model_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def export_finetuned_vision_onnx(
    full_model, onnx_dir: Path, calib_rows: list[dict], calib_dir: Path, calib_count: int = 8
) -> dict:
    """Export fine-tuned vision_model + pixel_shuffle + mlp1 to FP32 ONNX and verify against PyTorch."""
    onnx_dir.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)
    source_class = type(full_model)

    class VisionEncoderFT(nn.Module):
        def __init__(self, source):
            super().__init__()
            self.vision_model = source.vision_model
            self.mlp1 = source.mlp1
            self.select_layer = source.select_layer
            self.downsample_ratio = source.downsample_ratio
            self.ps_version = source.ps_version

        def pixel_shuffle(self, x, scale_factor=0.5):
            return source_class.pixel_shuffle(self, x, scale_factor)

        def forward(self, pixel_values):
            return source_class.extract_feature(self, pixel_values)

    encoder = VisionEncoderFT(full_model).eval().cpu().float()
    mlp1_l2 = float(
        np.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in encoder.mlp1.parameters()))
    )
    pix0 = preprocess_image(calib_rows[0]["image_path"])
    with torch.no_grad():
        ref_out = encoder(pix0).numpy()

    onnx_path = onnx_dir / "vision_encoder_ft.onnx"
    torch.onnx.export(
        encoder,
        (pix0,),
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["visual_embeddings"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    # Re-save with single external data file so QNN converter loads cleanly
    m = onnx.load(str(onnx_path), load_external_data=True)
    for f in onnx_dir.glob("*"):
        if f.name != "vision_encoder_ft.onnx":
            f.unlink()
    onnx.save_model(
        m,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="vision_encoder_ft.weights.bin",
        size_threshold=1024,
    )
    onnx.checker.check_model(str(onnx_path))

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"pixel_values": pix0.numpy()})[0]
    a, b = ref_out.astype(np.float64).reshape(-1), got.astype(np.float64).reshape(-1)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    rel_l2 = float(np.linalg.norm(a - b) / np.linalg.norm(a))
    max_abs_diff = float(np.max(np.abs(a - b)))
    assert cos > 0.99999 and max_abs_diff < 1e-4, (
        f"ViT ONNX mismatch: cos={cos}, rel_l2={rel_l2}, max_abs_diff={max_abs_diff}"
    )

    calib_lines = []
    for i, row in enumerate(calib_rows[:calib_count]):
        px = preprocess_image(row["image_path"]).numpy().astype(np.float32)
        rf = calib_dir / f"pix_{i}.raw"
        rf.write_bytes(px.tobytes())
        calib_lines.append(f"pixel_values:={rf}")
    calib_list_path = calib_dir / "vit_calib_list.txt"
    calib_list_path.write_text("\n".join(calib_lines) + "\n")
    return {
        "onnx_path": str(onnx_path),
        "weights_path": str(onnx_dir / "vision_encoder_ft.weights.bin"),
        "calib_list": str(calib_list_path),
        "cosine": round(cos, 8),
        "rel_l2": round(rel_l2, 8),
        "max_abs_diff": float(f"{max_abs_diff:.3e}"),
        "mlp1_param_l2": round(mlp1_l2, 6),
        "calib_count": len(calib_lines),
    }


def build_prefill_mask(cur_pos: int, valid_in_chunk: int, max_kv_len: int = MAX_KV_LEN) -> torch.Tensor:
    """Build [1, 1, PREFILL_CHUNK, max_kv_len] causal additive mask for past + cur."""
    past_cap = max_kv_len - PREFILL_CHUNK
    mask = torch.full((1, 1, PREFILL_CHUNK, max_kv_len), -10000.0, dtype=torch.float32)
    for i in range(PREFILL_CHUNK):
        if i < valid_in_chunk:
            if cur_pos > 0:
                mask[0, 0, i, :cur_pos] = 0.0
            mask[0, 0, i, past_cap : past_cap + i + 1] = 0.0
        else:
            # Padded query attends safely to slot 0 (or itself) to avoid NaN softmax
            mask[0, 0, i, past_cap + i] = 0.0
    return mask


def build_decode_mask(cur_pos: int, max_kv_len: int = MAX_KV_LEN) -> torch.Tensor:
    """Build [1, 1, 1, max_kv_len] additive mask for past + cur."""
    mask = torch.full((1, 1, 1, max_kv_len), -10000.0, dtype=torch.float32)
    if cur_pos > 0:
        mask[0, 0, 0, :cur_pos] = 0.0
    mask[0, 0, 0, max_kv_len - 1] = 0.0
    return mask


@torch.inference_mode()
def run_static_4shard_generation(
    shards: list[StaticQwen3Shard],
    embed_w_fp32: torch.Tensor,
    final_norm_w: torch.Tensor,
    lm_head_q8: torch.Tensor,
    lm_head_scales: torch.Tensor,
    visual_embeds: torch.Tensor,
    prompt_ids: list[int],
    img_ctx_id: int,
    stop_ids: set[int],
    max_new_tokens: int = 36,
    record_calib: dict | None = None,
    device: str = "cuda:0",
) -> list[int]:
    """Run exact 4-shard static graph Prefill(seq=64) + Decode(seq=1) + INT8 lm_head."""
    prompt_len = len(prompt_ids)
    ids_t = torch.tensor(prompt_ids, dtype=torch.long)
    full_embeds = embed_w_fp32[ids_t].unsqueeze(0).clone()  # [1, P, 2048]
    sel = ids_t == img_ctx_id
    full_embeds[0, sel] = visual_embeds.reshape(-1, 2048).cpu().float()

    # Persistent KV buffers per shard: [7, 1, 8, MAX_KV_LEN-1, 128]
    past_cap_pre = MAX_KV_LEN - PREFILL_CHUNK  # 448
    past_cap_dec = MAX_KV_LEN - 1              # 511
    k_caches = [torch.zeros((LAYERS_PER_SHARD, 1, 8, past_cap_dec, 128), dtype=torch.float32, device=device) for _ in range(NUM_SHARDS)]
    v_caches = [torch.zeros((LAYERS_PER_SHARD, 1, 8, past_cap_dec, 128), dtype=torch.float32, device=device) for _ in range(NUM_SHARDS)]

    # 1. Chunked Prefill (seq=64)
    cur_pos = 0
    last_hidden = None
    while cur_pos < prompt_len:
        valid = min(PREFILL_CHUNK, prompt_len - cur_pos)
        chunk = torch.zeros((1, PREFILL_CHUNK, 2048), dtype=torch.float32, device=device)
        chunk[:, :valid, :] = full_embeds[:, cur_pos : cur_pos + valid, :].to(device)
        positions = torch.arange(cur_pos, cur_pos + PREFILL_CHUNK, dtype=torch.long)
        positions[valid:] = 0
        cos, sin = compute_rope_cos_sin(positions)
        cos, sin = cos.to(device), sin.to(device)
        mask = build_prefill_mask(cur_pos, valid).to(device)

        h = chunk
        for s_idx, shard in enumerate(shards):
            pk = k_caches[s_idx][:, :, :, :past_cap_pre, :]
            pv = v_caches[s_idx][:, :, :, :past_cap_pre, :]
            if record_calib is not None:
                record_calib["prefill"][s_idx].append(
                    (h.cpu().numpy(), pk.cpu().numpy(), pv.cpu().numpy(), mask.cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy())
                )
            h, nk, nv = shard(h, pk, pv, mask, cos, sin)
            k_caches[s_idx][:, :, :, cur_pos : cur_pos + valid, :] = nk[:, :, :, :valid, :]
            v_caches[s_idx][:, :, :, cur_pos : cur_pos + valid, :] = nv[:, :, :, :valid, :]

        if cur_pos + valid == prompt_len:
            last_hidden = h[:, valid - 1 : valid, :]
        cur_pos += valid

    def sample_next_token(h_last: torch.Tensor) -> int:
        # RMSNorm + INT8 lm_head matvec (exact replica of on-device C++ math)
        x = h_last.reshape(2048).cpu().float()
        var = x.pow(2).mean()
        xn = x * torch.rsqrt(var + 1e-6) * final_norm_w
        # Quantize activation to int8 or float dot with dequantized row -> match C++ int8*fp32 dot
        logits = (lm_head_q8.float() @ xn) * lm_head_scales
        return int(logits.argmax().item())

    generated = []
    next_tok = sample_next_token(last_hidden)
    generated.append(next_tok)

    # 2. Autoregressive Decode (seq=1)
    for step in range(max_new_tokens - 1):
        if next_tok in stop_ids or cur_pos >= past_cap_dec:
            break
        h = embed_w_fp32[next_tok].reshape(1, 1, 2048).to(device)
        cos, sin = compute_rope_cos_sin(torch.tensor([cur_pos], dtype=torch.long))
        cos, sin = cos.to(device), sin.to(device)
        mask = build_decode_mask(cur_pos).to(device)

        for s_idx, shard in enumerate(shards):
            pk = k_caches[s_idx]
            pv = v_caches[s_idx]
            if record_calib is not None and step < 3:
                record_calib["decode"][s_idx].append(
                    (h.cpu().numpy(), pk.cpu().numpy(), pv.cpu().numpy(), mask.cpu().numpy(), cos.cpu().numpy(), sin.cpu().numpy())
                )
            h, nk, nv = shard(h, pk, pv, mask, cos, sin)
            k_caches[s_idx][:, :, :, cur_pos : cur_pos + 1, :] = nk
            v_caches[s_idx][:, :, :, cur_pos : cur_pos + 1, :] = nv

        cur_pos += 1
        next_tok = sample_next_token(h)
        generated.append(next_tok)

    return generated


def export_shard_onnx(
    shard: StaticQwen3Shard, seq_len: int, out_dir: Path, name: str, max_kv_len: int = MAX_KV_LEN
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    past_len = max_kv_len - seq_len
    shard_cpu = shard.cpu().eval()
    h = torch.zeros((1, seq_len, 2048), dtype=torch.float32)
    pk = torch.zeros((LAYERS_PER_SHARD, 1, 8, past_len, 128), dtype=torch.float32)
    pv = torch.zeros((LAYERS_PER_SHARD, 1, 8, past_len, 128), dtype=torch.float32)
    mask = torch.zeros((1, 1, seq_len, max_kv_len), dtype=torch.float32)
    cos, sin = compute_rope_cos_sin(torch.arange(seq_len))

    onnx_path = out_dir / f"{name}.onnx"
    torch.onnx.export(
        shard_cpu,
        (h, pk, pv, mask, cos, sin),
        str(onnx_path),
        input_names=["hidden_states", "past_keys", "past_values", "attention_mask", "rope_cos", "rope_sin"],
        output_names=["hidden_out", "new_keys", "new_values"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    return onnx_path


def save_calib_tuples(tuples: list[tuple], calib_dir: Path, list_name: str, max_items: int = 8) -> Path:
    calib_dir.mkdir(parents=True, exist_ok=True)
    names = ["hidden_states", "past_keys", "past_values", "attention_mask", "rope_cos", "rope_sin"]
    # Subsample evenly across visual/text/decode slices
    if len(tuples) > max_items:
        idxs = np.linspace(0, len(tuples) - 1, max_items, dtype=int)
        picked = [tuples[i] for i in idxs]
    else:
        picked = tuples
    lines = []
    for idx, arrays in enumerate(picked):
        parts = []
        for nm, arr in zip(names, arrays):
            rf = calib_dir / f"{list_name}_{idx}_{nm}.raw"
            rf.write_bytes(np.asarray(arr, dtype=np.float32).tobytes())
            parts.append(f"{nm}:={rf}")
        lines.append(" ".join(parts))
    list_path = calib_dir / f"{list_name}_calib.txt"
    list_path.write_text("\n".join(lines) + "\n")
    return list_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Export fine-tuned InternVL3.5-2B ViT ONNX, C++ vocab/lm_head assets (Q8 + W4 + Q8 embed), and test cases."
    )
    ap.add_argument("--model-dir", type=Path, default=FT_MODEL_DIR, help="Fine-tuned model directory (safetensors + tokenizer).")
    ap.add_argument("--out-dir", "--output-dir", dest="output_dir", type=Path, default=OUT_ROOT, help="Output artifact root directory.")
    ap.add_argument("--assets-only", action="store_true", help="Only export C++ binary assets (fast; skips ViT ONNX & test cases).")
    ap.add_argument("--tokenizer-only", action="store_true", help="Export ONLY HBPE v1 tokenizer_bpe.bin into <out-dir>/assets/ (leaves other assets untouched).")
    ap.add_argument("--sub-compact-only", action="store_true", help="Export ONLY 16-row FP32 lm_head_sub_compact.bin and update model_meta.json (leaves Q8/Q4 assets untouched).")
    ap.add_argument("--vit-and-assets-only", action="store_true", help="Export C++ binary assets + verified ViT+mlp1 ONNX (skips AWQ hooks & test cases).")
    ap.add_argument("--vit-onnx-dir", type=Path, default=None, help="Optional override directory for ViT ONNX output (default: <out-dir>/onnx/vision_ft).")
    ap.add_argument("--vit-calib-dir", type=Path, default=None, help="Optional override directory for ViT calibration raw files (default: <out-dir>/calib/vision_ft).")
    ap.add_argument("--vit-calib-count", type=int, default=8, help="Number of calibration images to export for ViT quantization (default 8).")
    ap.add_argument("--calib-jsonl", type=Path, default=None, help="Optional calibration JSONL path (default: <ROOT>/data/referring/calib.jsonl).")
    ap.add_argument("--export-legacy-stacked-kv", action="store_true", help="Also export legacy stacked-KV ONNX shards.")
    ap.add_argument("--no-w4-lm-head", action="store_true", help="Skip exporting W4 groupwise INT4 lm_head_q4.bin.")
    ap.add_argument("--lm-head-q4-group-size", type=int, default=64, help="Group size for W4 lm_head (multiple of 32; default 64).")
    ap.add_argument("--no-embed-q8", action="store_true", help="Skip exporting 2x-smaller embed_tokens_q8.bin.")
    ap.add_argument("--skip-embed-fp16", action="store_true", help="Skip exporting 622 MB embed_tokens_fp16.bin.")
    ap.add_argument("--num-test-cases", type=int, default=10, help="Number of test cases to export (<=0 exports all test.jsonl rows).")
    ap.add_argument("--max-kv-len", type=int, default=MAX_KV_LEN, help="Target static KV cache length metadata/export (default 512).")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()
    model_dir = args.model_dir.resolve()
    safetensors_path = model_dir / "model.safetensors"
    out_root = args.output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    vit_onnx_dir = args.vit_onnx_dir.resolve() if args.vit_onnx_dir is not None else (out_root / "onnx" / "vision_ft")
    vit_calib_dir = args.vit_calib_dir.resolve() if args.vit_calib_dir is not None else (out_root / "calib" / "vision_ft")
    calib_jsonl = args.calib_jsonl.resolve() if args.calib_jsonl is not None else (ROOT / "data" / "referring" / "calib.jsonl")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if args.tokenizer_only:
        print(f"Exporting HBPE v1 tokenizer_bpe.bin from {model_dir}...", flush=True)
        tok_meta = export_bpe_tokenizer_bin(model_dir, out_root / "assets" / "tokenizer_bpe.bin")
        print("TOKENIZER_ONLY_COMPLETE:", json.dumps(tok_meta, indent=2), flush=True)
        return

    print(f"Loading tokenizer from {model_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=True, use_fast=False, local_files_only=True
    )

    if args.sub_compact_only:
        print("Exporting 16-row FP32 lm_head_sub_compact.bin only...", flush=True)
        sub_meta = export_sub_compact_lm_head(
            tokenizer,
            out_root / "assets",
            safetensors_path=safetensors_path,
            model_dir=model_dir,
        )
        print("SUB_COMPACT_ONLY_COMPLETE:", json.dumps(sub_meta, indent=2), flush=True)
        return

    if args.assets_only:
        print("Exporting C++ binary assets only (embed FP16/Q8, final_norm, lm_head Q8/W4, vocab)...", flush=True)
        meta = export_cpp_assets(
            None,
            tokenizer,
            out_root / "assets",
            safetensors_path=safetensors_path,
            model_dir=model_dir,
            export_w4=not args.no_w4_lm_head,
            q4_group_size=args.lm_head_q4_group_size,
            export_embed_q8=not args.no_embed_q8,
            export_embed_fp16=not args.skip_embed_fp16,
            max_kv_len=args.max_kv_len,
        )
        print("ASSETS_ONLY_COMPLETE:", json.dumps(meta, indent=2), flush=True)
        return

    calib_rows = load_jsonl(calib_jsonl)

    print(f"Loading fine-tuned model from {model_dir}...", flush=True)
    full_model = AutoModel.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
        use_flash_attn=False,
    ).eval().to(device)

    print("1/5 Exporting C++ binary assets (embed_tokens FP16/Q8, final_norm, lm_head Q8/W4, vocab)...", flush=True)
    meta = export_cpp_assets(
        full_model,
        tokenizer,
        out_root / "assets",
        safetensors_path=safetensors_path,
        model_dir=model_dir,
        export_w4=not args.no_w4_lm_head,
        q4_group_size=args.lm_head_q4_group_size,
        export_embed_q8=not args.no_embed_q8,
        export_embed_fp16=not args.skip_embed_fp16,
        max_kv_len=args.max_kv_len,
    )
    img_ctx_id = meta["img_ctx_id"]
    stop_ids = {meta["eos_token_id"], meta["im_end_token_id"]}

    if args.vit_and_assets_only:
        print("2/2 Exporting fine-tuned Vision Encoder + mlp1 ONNX...", flush=True)
        vit_report = export_finetuned_vision_onnx(
            full_model, vit_onnx_dir, calib_rows, vit_calib_dir, calib_count=args.vit_calib_count
        )
        print("VIT_FT_EXPORT:", json.dumps(vit_report), flush=True)
        summary = {
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "model_dir": str(model_dir),
            "meta": meta,
            "vit_export": vit_report,
        }
        (out_root / "export_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print("EXPORT_VIT_AND_ASSETS_COMPLETE in", summary["elapsed_seconds"], "s", flush=True)
        return

    test_rows = load_jsonl(ROOT / "data" / "referring" / "test.jsonl")

    print("2/5 Collecting AWQ per-layer activation scales on 16 calib samples...", flush=True)
    attn_acts: dict[int, torch.Tensor] = {}
    mlp_acts: dict[int, torch.Tensor] = {}
    act_counts: dict[int, int] = defaultdict(int)
    handles = []
    for li, layer in enumerate(full_model.language_model.model.layers):
        def mk_attn_hook(idx):
            def hook(_m, inp):
                v = inp[0].detach().float().reshape(-1, 2048).abs().mean(dim=0).cpu()
                attn_acts[idx] = v if idx not in attn_acts else attn_acts[idx] + v
                act_counts[idx] += 1
            return hook
        def mk_mlp_hook(idx):
            def hook(_m, inp):
                v = inp[0].detach().float().reshape(-1, 2048).abs().mean(dim=0).cpu()
                mlp_acts[idx] = v if idx not in mlp_acts else mlp_acts[idx] + v
            return hook
        handles.append(layer.self_attn.q_proj.register_forward_pre_hook(mk_attn_hook(li)))
        handles.append(layer.mlp.gate_proj.register_forward_pre_hook(mk_mlp_hook(li)))

    with torch.inference_mode():
        for row in calib_rows[:16]:
            prompt = build_chat_prompt(tokenizer, row["prompt"], TOKEN_BUDGET)
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            px = preprocess_image(row["image_path"]).to(device=device, dtype=torch.bfloat16)
            vis = full_model.extract_feature(px)
            emb = full_model.language_model.get_input_embeddings()(input_ids).clone()
            emb[input_ids == img_ctx_id] = vis.reshape(-1, 2048)
            full_model.language_model(inputs_embeds=emb, attention_mask=torch.ones_like(input_ids), use_cache=False)
    for h in handles:
        h.remove()
    for li in attn_acts:
        attn_acts[li] = attn_acts[li].clone() / max(1, act_counts[li])
        mlp_acts[li] = mlp_acts[li].clone() / max(1, act_counts[li])

    selected_rows = test_rows if args.num_test_cases <= 0 else test_rows[: args.num_test_cases]
    print(f"3/5 Preparing {len(selected_rows)} real referring test cases with BF16 references...", flush=True)
    tc_root = out_root / "test_cases"
    tc_root.mkdir(parents=True, exist_ok=True)
    test_manifest = []
    for idx, row in enumerate(selected_rows):
        text, pred_box = generate_bbox_from_vlm(
            full_model, tokenizer, row["image_path"], row["query"], token_budget=TOKEN_BUDGET, device=device
        )
        iou = compute_iou(pred_box, row["bbox_xyxy_norm1000"]) if pred_box is not None else 0.0
        prompt = build_chat_prompt(tokenizer, row["prompt"], TOKEN_BUDGET)
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
        px = preprocess_image(row["image_path"]).numpy().astype(np.float32)

        cdir = tc_root / f"case_{idx}"
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "pixel_values.raw").write_bytes(px.tobytes())
        (cdir / "prompt_ids.bin").write_bytes(np.array(prompt_ids, dtype=np.int32).tobytes())
        info = {
            "case_id": idx,
            "sequence": row["sequence"],
            "image_path": row["image_path"],
            "query": row["query"],
            "gt_box": row["bbox_xyxy_norm1000"],
            "prompt_len": len(prompt_ids),
            "bf16_ref_text": text,
            "bf16_ref_box": pred_box,
            "bf16_ref_iou": round(iou, 4),
        }
        (cdir / "meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
        test_manifest.append(info)
    (tc_root / "manifest.json").write_text(json.dumps(test_manifest, indent=2, ensure_ascii=False) + "\n")

    print("4/4 Exporting fine-tuned Vision Encoder ONNX...", flush=True)
    vit_report = export_finetuned_vision_onnx(
        full_model, vit_onnx_dir, calib_rows, vit_calib_dir, calib_count=args.vit_calib_count
    )
    print("VIT_FT_EXPORT:", json.dumps(vit_report), flush=True)

    if not args.export_legacy_stacked_kv:
        summary = {
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "meta": meta,
            "vit_export": vit_report,
        }
        (out_root / "export_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print("EXPORT_VIT_AND_ASSETS_COMPLETE in", summary["elapsed_seconds"], "s", flush=True)
        return

    # Free GPU memory of full_model before loading 4 FP32 static shards
    del full_model
    torch.cuda.empty_cache()

    print("5/5 (Optional legacy) Building 4 AWQ-folded stacked-KV static Qwen3 shards...", flush=True)
    shards = []
    for s_idx in range(NUM_SHARDS):
        layer_ids = list(range(s_idx * LAYERS_PER_SHARD, (s_idx + 1) * LAYERS_PER_SHARD))
        shard = StaticQwen3Shard(safetensors_path, layer_ids, return_new_kv_only=True).eval()
        for mod, li in zip(shard.layers, layer_ids):
            mod.apply_awq_scale_folding(attn_acts.get(li), mlp_acts.get(li), alpha=0.4)
        shards.append(shard.to(device))

    # Load C++ assets back to verify EXACT math that C++ will execute!
    embed_w_fp32 = torch.from_numpy(
        np.fromfile(out_root / "assets" / "embed_tokens_fp16.bin", dtype=np.float16).reshape(meta["vocab_size"], 2048)
    ).float()
    final_norm_w = torch.from_numpy(
        np.fromfile(out_root / "assets" / "final_norm_fp32.bin", dtype=np.float32)
    )
    lm_head_q8 = torch.from_numpy(
        np.fromfile(out_root / "assets" / "lm_head_q8.bin", dtype=np.int8).reshape(meta["vocab_size"], 2048)
    )
    lm_head_scales = torch.from_numpy(
        np.fromfile(out_root / "assets" / "lm_head_scales_fp32.bin", dtype=np.float32)
    )

    vit_sess = ort.InferenceSession(vit_report["onnx_path"], providers=["CPUExecutionProvider"])

    # Verify static 4-shard + ViT ONNX + INT8 lm_head on test cases 0..2 AND record calib on calib_rows 0..3
    record_calib = {
        "prefill": [[] for _ in range(NUM_SHARDS)],
        "decode": [[] for _ in range(NUM_SHARDS)],
    }
    for row in calib_rows[:3]:
        px = preprocess_image(row["image_path"]).numpy().astype(np.float32)
        vis = torch.from_numpy(vit_sess.run(None, {"pixel_values": px})[0])
        prompt = build_chat_prompt(tokenizer, row["prompt"], TOKEN_BUDGET)
        pids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
        run_static_4shard_generation(
            shards, embed_w_fp32, final_norm_w, lm_head_q8, lm_head_scales,
            vis, pids, img_ctx_id, stop_ids, max_new_tokens=6, record_calib=record_calib, device=device
        )

    verify_results = []
    for idx in range(min(3, len(test_manifest))):
        cdir = tc_root / f"case_{idx}"
        px = np.fromfile(cdir / "pixel_values.raw", dtype=np.float32).reshape(1, 3, 448, 448)
        pids = np.fromfile(cdir / "prompt_ids.bin", dtype=np.int32).tolist()
        vis = torch.from_numpy(vit_sess.run(None, {"pixel_values": px})[0])
        gen_ids = run_static_4shard_generation(
            shards, embed_w_fp32, final_norm_w, lm_head_q8, lm_head_scales,
            vis, pids, img_ctx_id, stop_ids, max_new_tokens=36, record_calib=None, device=device
        )
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        gen_box = parse_bbox_norm1000(gen_text)
        ref = test_manifest[idx]
        gen_iou = compute_iou(gen_box, ref["gt_box"]) if gen_box is not None else 0.0
        row_v = {
            "case_id": idx,
            "query": ref["query"],
            "gt_box": ref["gt_box"],
            "bf16_ref_box": ref["bf16_ref_box"],
            "bf16_ref_iou": ref["bf16_ref_iou"],
            "static_4shard_box": gen_box,
            "static_4shard_iou": round(gen_iou, 4),
            "static_4shard_text": gen_text,
            "box_match_iou": round(compute_iou(gen_box, ref["bf16_ref_box"]), 4) if (gen_box and ref["bf16_ref_box"]) else 0.0,
        }
        verify_results.append(row_v)
        print("STATIC_28L_VERIFY:", json.dumps(row_v, ensure_ascii=False), flush=True)

    # Save per-shard calib files and export 4 shards x 2 graphs (prefill seq=64, decode seq=1)
    shard_exports = []
    for s_idx, shard in enumerate(shards):
        cdir = out_root / "calib" / f"shard_{s_idx}"
        pre_list = save_calib_tuples(record_calib["prefill"][s_idx], cdir, "prefill", max_items=6)
        dec_list = save_calib_tuples(record_calib["decode"][s_idx], cdir, "decode", max_items=6)
        odir = out_root / "onnx" / f"shard_{s_idx}"
        pre_onnx = export_shard_onnx(shard, PREFILL_CHUNK, odir, f"shard{s_idx}_prefill", max_kv_len=args.max_kv_len)
        dec_onnx = export_shard_onnx(shard, 1, odir, f"shard{s_idx}_decode", max_kv_len=args.max_kv_len)
        shard_exports.append(
            {
                "shard": s_idx,
                "layers": shard.layer_indices,
                "prefill_onnx": str(pre_onnx),
                "decode_onnx": str(dec_onnx),
                "prefill_calib": str(pre_list),
                "decode_calib": str(dec_list),
            }
        )
        print(f"EXPORTED SHARD {s_idx} (layers {shard.layer_indices})", flush=True)

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "meta": meta,
        "vit_export": vit_report,
        "static_28L_verification": verify_results,
        "shard_exports": shard_exports,
    }
    (out_root / "export_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("EXPORT_ALL_COMPLETE in", summary["elapsed_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
