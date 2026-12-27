#!/usr/bin/env python3
"""Build sequence-disjoint referring grounding and tracking datasets from LaSOT and GOT-10k.

Supports two modes:
- `--mode v1` (default, backward compatible): original 600-sample LaSOT-only referring split.
- `--mode v3`: scaled multi-domain (LaSOT + GOT-10k train), dual-format (`legacy` + `compact`),
  small-target-enriched training & validation dataset with strict 0%-overlap certification against
  `data/referring/test.jsonl`, `data/referring/tracking_eval.json`, `data/referring/calib.jsonl`,
  and `got10k/val` (both sequence names AND YouTube source URLs).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.paths import DATA_DIR, LASOT_ROOT, RESULTS_DIR
from src.common.referring_utils import (
    OUTPUT_FORMAT_COMPACT,
    OUTPUT_FORMAT_LEGACY,
    build_referring_prompt,
    build_referring_target,
    load_jsonl,
)

OUT_DIR = DATA_DIR / "referring"
DEFAULT_GOT10K_ROOT = Path(
    os.environ.get("GOT10K_ROOT", "/path/to/datasets/sot/got10k")
)

_GOT10K_INVALID_TOKENS = {"", "n/a", "none", "null", "unknown"}
_GOT10K_MOTION_REMAP = {
    "motionless": "stationary",
    "no motion": "stationary",
    "static": "stationary",
}


def parse_flags(path: Path) -> list[int]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [int(x) for x in text.replace("\n", ",").split(",") if x.strip() != ""]


def parse_bboxes(path: Path) -> list[tuple[float, float, float, float]]:
    boxes = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [float(x) for x in line.split(",")]
        if len(parts) == 4:
            boxes.append((parts[0], parts[1], parts[2], parts[3]))
    return boxes


def parse_got10k_meta_info(path: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    if not path.exists():
        return info
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("[") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        info[k.strip().lower()] = v.strip()
    return info


def parse_resolution_tuple(res_str: str) -> tuple[int, int] | None:
    m = re.search(r"(\d+)\s*,\s*(\d+)", str(res_str))
    if not m:
        return None
    w, h = int(m.group(1)), int(m.group(2))
    return (w, h) if w > 0 and h > 0 else None


def build_got10k_query(meta_info: dict[str, str], style: str) -> str:
    obj = str(meta_info.get("object_class", "")).strip()
    mot = str(meta_info.get("motion_class", "")).strip()
    maj = str(meta_info.get("major_class", "")).strip()
    if obj.lower() in _GOT10K_INVALID_TOKENS:
        obj = maj if maj.lower() not in _GOT10K_INVALID_TOKENS else "target object"
    maj_clean = maj if maj.lower() not in _GOT10K_INVALID_TOKENS else obj
    mot_clean = ""
    if mot.lower() not in _GOT10K_INVALID_TOKENS:
        mot_clean = _GOT10K_MOTION_REMAP.get(mot.lower(), mot)

    if style == "object_motion":
        return f"{obj} {mot_clean}".strip() if (mot_clean and mot_clean.lower() != obj.lower()) else obj
    if style == "object_only":
        return obj
    if style == "major_class":
        return maj_clean
    if style == "major_motion":
        return f"{maj_clean} {mot_clean}".strip() if (mot_clean and mot_clean.lower() != maj_clean.lower()) else maj_clean
    raise ValueError(f"Unknown got10k query style: {style}")


def collect_sequences(lasot_root: Path = LASOT_ROOT, min_box_px: float = 16.0) -> list[dict]:
    sequences = []
    if not lasot_root.exists():
        raise FileNotFoundError(f"LaSOT root not found: {lasot_root}")
    for cat_dir in sorted(lasot_root.iterdir()):
        if not cat_dir.is_dir():
            continue
        for seq_dir in sorted(cat_dir.iterdir()):
            if not seq_dir.is_dir():
                continue
            nlp_file = seq_dir / "nlp.txt"
            gt_file = seq_dir / "groundtruth.txt"
            img_dir = seq_dir / "img"
            if not (nlp_file.exists() and gt_file.exists() and img_dir.is_dir()):
                continue
            query = nlp_file.read_text(encoding="utf-8", errors="ignore").strip()
            if not query:
                continue
            boxes = parse_bboxes(gt_file)
            occ = parse_flags(seq_dir / "full_occlusion.txt")
            oov = parse_flags(seq_dir / "out_of_view.txt")
            valid_frames = []
            for idx, (x, y, w, h) in enumerate(boxes):
                if w < min_box_px or h < min_box_px:
                    continue
                if idx < len(occ) and occ[idx] == 1:
                    continue
                if idx < len(oov) and oov[idx] == 1:
                    continue
                img_path = img_dir / f"{idx + 1:08d}.jpg"
                if img_path.exists():
                    valid_frames.append((idx, img_path, (x, y, w, h)))
            if len(valid_frames) >= 10:
                sequences.append(
                    {
                        "category": cat_dir.name,
                        "sequence": seq_dir.name,
                        "query": query,
                        "seq_dir": str(seq_dir),
                        "boxes": boxes,
                        "valid_frames": valid_frames,
                    }
                )
    return sequences


def make_sample(
    seq: dict,
    frame_tuple: tuple,
    output_format: str = OUTPUT_FORMAT_LEGACY,
    source_dataset: str = "lasot",
    query_override: str | None = None,
    query_style: str = "nlp",
    img_wh: tuple[int, int] | None = None,
    min_box_px: float = 12.0,
) -> dict | None:
    idx, img_path, (x, y, w, h) = frame_tuple
    if img_wh is None:
        with Image.open(img_path) as im:
            img_w, img_h = im.size
    else:
        img_w, img_h = img_wh
    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(img_w), x + w)
    y2 = min(float(img_h), y + h)
    if x2 - x1 < min_box_px or y2 - y1 < min_box_px:
        return None
    nx1 = int(round(x1 / img_w * 1000))
    ny1 = int(round(y1 / img_h * 1000))
    nx2 = int(round(x2 / img_w * 1000))
    ny2 = int(round(y2 / img_h * 1000))
    nx1 = max(0, min(999, nx1))
    ny1 = max(0, min(999, ny1))
    nx2 = max(nx1 + 1, min(1000, nx2))
    ny2 = max(ny1 + 1, min(1000, ny2))
    rel_area = max(0.0, (x2 - x1) / img_w) * max(0.0, (y2 - y1) / img_h)
    query = query_override if query_override is not None else seq["query"]
    prompt = build_referring_prompt(query, output_format=output_format)
    target = build_referring_target(query, [nx1, ny1, nx2, ny2], output_format=output_format)
    return {
        "source_dataset": source_dataset,
        "sequence": seq["sequence"],
        "category": seq["category"],
        "query_style": query_style,
        "output_format": output_format,
        "frame_idx": int(idx),
        "image_path": str(img_path),
        "width": int(img_w),
        "height": int(img_h),
        "gt_rel_area": round(rel_area, 6),
        "query": query,
        "bbox_xyxy_pixel": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
        "bbox_xyxy_norm1000": [nx1, ny1, nx2, ny2],
        "prompt": prompt,
        "target": target,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _area_bucket(rel_area: float) -> str:
    if rel_area < 0.01:
        return "<1%"
    if rel_area < 0.03:
        return "1-3%"
    if rel_area < 0.10:
        return "3-10%"
    return ">10%"


def _summarize_split(rows: list[dict]) -> dict[str, Any]:
    by_src = collections.Counter(r.get("source_dataset", "lasot") for r in rows)
    by_fmt = collections.Counter(r.get("output_format", OUTPUT_FORMAT_LEGACY) for r in rows)
    by_qstyle = collections.Counter(r.get("query_style", "nlp") for r in rows)
    by_area = collections.Counter(_area_bucket(float(r.get("gt_rel_area", 0.0))) for r in rows)
    return {
        "num_samples": len(rows),
        "unique_sequences": len({(r.get("source_dataset"), r["sequence"]) for r in rows}),
        "unique_categories": len({r["category"] for r in rows}),
        "by_source_dataset": dict(sorted(by_src.items())),
        "by_output_format": dict(sorted(by_fmt.items())),
        "by_query_style": dict(sorted(by_qstyle.items())),
        "by_gt_rel_area": {k: by_area.get(k, 0) for k in ("<1%", "1-3%", "3-10%", ">10%")},
    }


def _select_lasot_frames_diverse(
    seq: dict,
    img_wh: tuple[int, int],
    n_picks: int,
    rng: random.Random,
) -> list[tuple]:
    """Select temporally spaced + small-target-enriched frames from one LaSOT sequence."""
    vf = seq["valid_frames"]
    if not vf:
        return []
    img_w, img_h = img_wh
    img_area = float(img_w * img_h)

    chosen: list[tuple] = []
    chosen_idxs: set[int] = set()

    # 1. Always include earliest valid frame (usually Frame 0) for SOT initialization fidelity
    first = vf[0]
    chosen.append(first)
    chosen_idxs.add(first[0])

    # 2. Prioritize up to 2 small-target frames (<3% relative area) spaced across time
    small_cands = [
        ft for ft in vf
        if ft[0] not in chosen_idxs and 0.0004 <= (ft[2][2] * ft[2][3] / img_area) < 0.03
    ]
    if small_cands and len(chosen) < n_picks:
        n_small = min(2, n_picks - len(chosen), len(small_cands))
        # Stratified picks across small_cands sorted by frame index
        step = len(small_cands) / n_small
        for j in range(n_small):
            lo = int(j * step)
            hi = max(lo + 1, int((j + 1) * step))
            pick = rng.choice(small_cands[lo:hi])
            if pick[0] not in chosen_idxs:
                chosen.append(pick)
                chosen_idxs.add(pick[0])

    # 3. Fill remaining slots with temporally stratified picks across the full sequence
    rem_need = n_picks - len(chosen)
    if rem_need > 0:
        pool = [ft for ft in vf if ft[0] not in chosen_idxs]
        if len(pool) <= rem_need:
            chosen.extend(pool)
        else:
            step = len(pool) / rem_need
            for j in range(rem_need):
                lo = int(j * step)
                hi = max(lo + 1, int((j + 1) * step))
                pick = rng.choice(pool[lo:hi])
                if pick[0] not in chosen_idxs:
                    chosen.append(pick)
                    chosen_idxs.add(pick[0])
    return chosen


def _collect_got10k_val_exclusion(got10k_val_dir: Path) -> tuple[set[str], set[str]]:
    val_seqs: set[str] = set()
    val_urls: set[str] = set()
    if not got10k_val_dir.exists():
        return val_seqs, val_urls
    for d in sorted(got10k_val_dir.iterdir()):
        if not d.is_dir():
            continue
        val_seqs.add(d.name)
        meta = parse_got10k_meta_info(d / "meta_info.ini")
        url = meta.get("url", "").strip()
        if url:
            val_urls.add(url)
    return val_seqs, val_urls


def _sample_got10k_train_candidate(
    seq_dir: Path,
    rng: random.Random,
    min_box_px: float = 10.0,
) -> dict[str, Any] | None:
    meta = parse_got10k_meta_info(seq_dir / "meta_info.ini")
    gt_path = seq_dir / "groundtruth.txt"
    if not gt_path.exists():
        return None
    obj = meta.get("object_class", "").strip()
    maj = meta.get("major_class", "").strip()
    if obj.lower() in _GOT10K_INVALID_TOKENS and maj.lower() in _GOT10K_INVALID_TOKENS:
        return None

    boxes = parse_bboxes(gt_path)
    if not boxes:
        return None
    absence = parse_flags(seq_dir / "absence.label")
    cover = parse_flags(seq_dir / "cover.label")

    res = parse_resolution_tuple(meta.get("resolution", ""))
    if res is None:
        img0 = seq_dir / "00000001.jpg"
        if not img0.exists():
            return None
        with Image.open(img0) as im:
            res = im.size
    img_w, img_h = res
    img_area = float(img_w * img_h)

    valid_frames = []
    small_frames = []
    for idx, (x, y, w, h) in enumerate(boxes):
        if w < min_box_px or h < min_box_px:
            continue
        if idx < len(absence) and absence[idx] == 1:
            continue
        if idx < len(cover) and cover[idx] < 4:
            continue
        img_path = seq_dir / f"{idx + 1:08d}.jpg"
        if not img_path.exists():
            continue
        rel_area = (w * h) / img_area
        ft = (idx, img_path, (x, y, w, h))
        valid_frames.append(ft)
        if 0.0004 <= rel_area < 0.03:
            small_frames.append(ft)

    if not valid_frames:
        return None

    # 50% Frame-0 (earliest valid) for Init-Only alignment; 50% small or diverse visible frame
    if rng.random() < 0.50:
        pick = valid_frames[0]
    elif small_frames and rng.random() < 0.65:
        pick = rng.choice(small_frames)
    else:
        pick = rng.choice(valid_frames)

    rel_area = (pick[2][2] * pick[2][3]) / img_area
    return {
        "sequence": seq_dir.name,
        "category": maj if maj.lower() not in _GOT10K_INVALID_TOKENS else obj,
        "meta_info": meta,
        "url": meta.get("url", "").strip(),
        "img_wh": (img_w, img_h),
        "frame_tuple": pick,
        "rel_area": rel_area,
        "is_small": rel_area < 0.03,
    }


def build_v1(lasot_root: Path = LASOT_ROOT, out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2481)
    sequences = collect_sequences(lasot_root=lasot_root, min_box_px=16.0)
    rng.shuffle(sequences)
    n_seq = len(sequences)
    n_train_seq = int(n_seq * 0.7)
    n_calib_seq = int(n_seq * 0.1)
    train_seqs = sequences[:n_train_seq]
    calib_seqs = sequences[n_train_seq : n_train_seq + n_calib_seq]
    test_seqs = sequences[n_train_seq + n_calib_seq :]

    def sample_from_seqs(seqs: list[dict], target_count: int, per_seq: int) -> list[dict]:
        rows = []
        for s in seqs:
            vf = s["valid_frames"]
            picks = rng.sample(vf, min(per_seq, len(vf)))
            for ft in picks:
                item = make_sample(s, ft, output_format=OUTPUT_FORMAT_LEGACY, min_box_px=12.0)
                if item is not None:
                    rows.append(item)
                if len(rows) >= target_count:
                    return rows
        return rows

    train_rows = sample_from_seqs(train_seqs, 600, per_seq=2)
    calib_rows = sample_from_seqs(calib_seqs, 64, per_seq=1)
    test_rows = sample_from_seqs(test_seqs, 120, per_seq=1)

    swift_rows = [
        {
            "messages": [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["target"]},
            ],
            "images": [r["image_path"]],
        }
        for r in train_rows
    ]

    tracking_seqs = []
    for s in test_seqs[:8]:
        img_dir = Path(s["seq_dir"]) / "img"
        frames = []
        for idx, (x, y, w, h) in enumerate(s["boxes"][:100]):
            img_path = img_dir / f"{idx + 1:08d}.jpg"
            if img_path.exists():
                frames.append(
                    {
                        "frame_idx": idx,
                        "image_path": str(img_path),
                        "gt_xywh": [x, y, w, h],
                    }
                )
        if len(frames) >= 50:
            tracking_seqs.append(
                {
                    "sequence": s["sequence"],
                    "category": s["category"],
                    "query": s["query"],
                    "frames": frames,
                }
            )

    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "calib.jsonl", calib_rows)
    write_jsonl(out_dir / "test.jsonl", test_rows)
    write_jsonl(out_dir / "ms_swift_train.jsonl", swift_rows)
    (out_dir / "tracking_eval.json").write_text(
        json.dumps(tracking_seqs, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary = {
        "total_valid_sequences": n_seq,
        "train_sequences": len(train_seqs),
        "calib_sequences": len(calib_seqs),
        "test_sequences": len(test_seqs),
        "train_samples": len(train_rows),
        "calib_samples": len(calib_rows),
        "test_samples": len(test_rows),
        "tracking_eval_sequences": len(tracking_seqs),
    }
    (out_dir / "dataset-summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


def build_v3(
    lasot_root: Path,
    got10k_root: Path,
    existing_referring_dir: Path,
    out_dir: Path,
    summary_path: Path,
    lasot_train_target: int = 5000,
    got10k_train_target: int = 5000,
    val_lasot_target: int = 150,
    val_got10k_target: int = 150,
    seed: int = 2481,
) -> dict[str, Any]:
    """Build strictly leak-free multi-domain dual-format v3 dataset (train_v3.jsonl + val_v3.jsonl)."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load ALL existing test/calib/tracking sequences to guarantee 0% leakage
    test_jsonl_rows = load_jsonl(existing_referring_dir / "test.jsonl")
    calib_jsonl_rows = load_jsonl(existing_referring_dir / "calib.jsonl")
    tracking_eval_list = json.loads(
        (existing_referring_dir / "tracking_eval.json").read_text(encoding="utf-8")
    )
    test_jsonl_seqs = {r["sequence"] for r in test_jsonl_rows}
    calib_jsonl_seqs = {r["sequence"] for r in calib_jsonl_rows}
    tracking_eval_seqs = {s["sequence"] for s in tracking_eval_list}

    # Reproduce v1 deterministic split on the exact v1 sequence universe so all 279 v1 test_seqs
    # and 139 v1 calib_seqs stay strictly out of train_v3
    v1_seqs = collect_sequences(lasot_root=lasot_root, min_box_px=16.0)
    v1_rng = random.Random(2481)
    v1_rng.shuffle(v1_seqs)
    n_v1 = len(v1_seqs)
    n_v1_train = int(n_v1 * 0.7)
    n_v1_calib = int(n_v1 * 0.1)
    v1_calib_seq_names = {s["sequence"] for s in v1_seqs[n_v1_train : n_v1_train + n_v1_calib]}
    v1_test_seq_names = {s["sequence"] for s in v1_seqs[n_v1_train + n_v1_calib :]}

    lasot_forbidden_train = test_jsonl_seqs | tracking_eval_seqs | calib_jsonl_seqs | v1_test_seq_names | v1_calib_seq_names
    lasot_forbidden_val = test_jsonl_seqs | tracking_eval_seqs | v1_test_seq_names

    # Re-collect LaSOT with min_box_px=10.0 so genuinely small targets (<1% area) are included
    all_lasot_seqs = collect_sequences(lasot_root=lasot_root, min_box_px=10.0)
    lasot_train_seqs = [s for s in all_lasot_seqs if s["sequence"] not in lasot_forbidden_train]
    lasot_val_seqs = [
        s for s in all_lasot_seqs
        if s["sequence"] in v1_calib_seq_names and s["sequence"] not in lasot_forbidden_val
    ]
    rng.shuffle(lasot_train_seqs)
    rng.shuffle(lasot_val_seqs)

    # 2. Sample LaSOT train (~5 frames/seq -> 5,000) and LaSOT val (150 from calib seqs)
    def build_lasot_rows(seqs: list[dict], target_count: int) -> list[dict]:
        rows: list[dict] = []
        base_per_seq = max(1, target_count // max(1, len(seqs)))
        extra = max(0, target_count - base_per_seq * len(seqs))
        for i, s in enumerate(seqs):
            if len(rows) >= target_count:
                break
            n_pick = base_per_seq + (1 if i < extra else 0)
            first_img = s["valid_frames"][0][1]
            with Image.open(first_img) as im:
                img_wh = im.size
            picks = _select_lasot_frames_diverse(s, img_wh=img_wh, n_picks=n_pick + 1, rng=rng)
            added = 0
            for ft in picks:
                if added >= n_pick or len(rows) >= target_count:
                    break
                fmt = OUTPUT_FORMAT_LEGACY if (len(rows) % 2 == 0) else OUTPUT_FORMAT_COMPACT
                item = make_sample(
                    s,
                    ft,
                    output_format=fmt,
                    source_dataset="lasot",
                    query_style="nlp",
                    img_wh=img_wh,
                    min_box_px=10.0,
                )
                if item is not None:
                    rows.append(item)
                    added += 1
        # Top-up pass if any sequence had fewer than n_pick valid frames
        if len(rows) < target_count:
            seen_keys = {(r["sequence"], r["frame_idx"]) for r in rows}
            for s in seqs:
                if len(rows) >= target_count:
                    break
                first_img = s["valid_frames"][0][1]
                with Image.open(first_img) as im:
                    img_wh = im.size
                cands = [ft for ft in s["valid_frames"] if (s["sequence"], ft[0]) not in seen_keys]
                if not cands:
                    continue
                ft = rng.choice(cands)
                fmt = OUTPUT_FORMAT_LEGACY if (len(rows) % 2 == 0) else OUTPUT_FORMAT_COMPACT
                item = make_sample(
                    s,
                    ft,
                    output_format=fmt,
                    source_dataset="lasot",
                    query_style="nlp",
                    img_wh=img_wh,
                    min_box_px=10.0,
                )
                if item is not None:
                    rows.append(item)
                    seen_keys.add((s["sequence"], ft[0]))
        return rows

    lasot_train_rows = build_lasot_rows(lasot_train_seqs, lasot_train_target)
    lasot_val_rows = build_lasot_rows(lasot_val_seqs, val_lasot_target)

    # 3. Collect GOT-10k train with STRICT sequence AND YouTube URL exclusion vs got10k/val
    got10k_train_dir = got10k_root / "train"
    got10k_val_dir = got10k_root / "val"
    val_got_seqs, val_got_urls = _collect_got10k_val_exclusion(got10k_val_dir)

    all_got_dirs = sorted(d for d in got10k_train_dir.iterdir() if d.is_dir())
    excluded_by_seq = 0
    excluded_by_url = 0
    got_candidates: list[dict[str, Any]] = []
    for d in all_got_dirs:
        if d.name in val_got_seqs:
            excluded_by_seq += 1
            continue
        meta = parse_got10k_meta_info(d / "meta_info.ini")
        url = meta.get("url", "").strip()
        if url and url in val_got_urls:
            excluded_by_url += 1
            continue
        cand = _sample_got10k_train_candidate(d, rng=rng, min_box_px=10.0)
        if cand is not None:
            got_candidates.append(cand)

    rng.shuffle(got_candidates)
    # Reserve first 250 completely disjoint GOT-10k train seqs for val_v3, rest for train_v3
    got_val_pool = got_candidates[: max(val_got10k_target + 50, 200)]
    got_train_pool = got_candidates[max(val_got10k_target + 50, 200) :]

    # Enrich small-target representation in GOT-10k train: take ALL small-target sequences first (up to 45% of budget),
    # then fill remaining slots uniformly across the remaining pool for maximum class diversity.
    small_got = [c for c in got_train_pool if c["is_small"]]
    normal_got = [c for c in got_train_pool if not c["is_small"]]
    n_small_take = min(len(small_got), int(got10k_train_target * 0.45))
    selected_got_train = small_got[:n_small_take] + normal_got[: (got10k_train_target - n_small_take)]
    if len(selected_got_train) < got10k_train_target:
        selected_got_train.extend(small_got[n_small_take : n_small_take + (got10k_train_target - len(selected_got_train))])
    rng.shuffle(selected_got_train)

    # Query style schedule: 45% object_motion, 25% object_only, 20% major_class, 10% major_motion
    qstyles_pool = (
        ["object_motion"] * 45
        + ["object_only"] * 25
        + ["major_class"] * 20
        + ["major_motion"] * 10
    )

    def build_got_rows(cands: list[dict[str, Any]], target_count: int) -> list[dict]:
        rows: list[dict] = []
        for idx, c in enumerate(cands):
            if len(rows) >= target_count:
                break
            qstyle = qstyles_pool[idx % len(qstyles_pool)]
            query = build_got10k_query(c["meta_info"], qstyle)
            fmt = OUTPUT_FORMAT_LEGACY if (len(rows) % 2 == 0) else OUTPUT_FORMAT_COMPACT
            item = make_sample(
                {"sequence": c["sequence"], "category": c["category"], "query": query},
                c["frame_tuple"],
                output_format=fmt,
                source_dataset="got10k_train",
                query_override=query,
                query_style=qstyle,
                img_wh=c["img_wh"],
                min_box_px=10.0,
            )
            if item is not None:
                item["youtube_url"] = c["url"]
                rows.append(item)
        return rows

    got_train_rows = build_got_rows(selected_got_train, got10k_train_target)
    got_val_rows = build_got_rows(got_val_pool, val_got10k_target)

    train_rows = lasot_train_rows + got_train_rows
    val_rows = lasot_val_rows + got_val_rows
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # 4. HARD LEAKAGE ASSERTIONS (0% tolerance!)
    tr_lasot_seqs = {r["sequence"] for r in train_rows if r["source_dataset"] == "lasot"}
    va_lasot_seqs = {r["sequence"] for r in val_rows if r["source_dataset"] == "lasot"}
    tr_got_seqs = {r["sequence"] for r in train_rows if r["source_dataset"] == "got10k_train"}
    va_got_seqs = {r["sequence"] for r in val_rows if r["source_dataset"] == "got10k_train"}
    tr_got_urls = {r.get("youtube_url", "") for r in train_rows if r["source_dataset"] == "got10k_train" and r.get("youtube_url")}
    va_got_urls = {r.get("youtube_url", "") for r in val_rows if r["source_dataset"] == "got10k_train" and r.get("youtube_url")}

    leakage_checks = {
        "train_lasot_vs_test_jsonl_seq_overlap": len(tr_lasot_seqs & test_jsonl_seqs),
        "train_lasot_vs_tracking_eval_seq_overlap": len(tr_lasot_seqs & tracking_eval_seqs),
        "train_lasot_vs_calib_jsonl_seq_overlap": len(tr_lasot_seqs & calib_jsonl_seqs),
        "train_lasot_vs_v1_all_279_test_seq_overlap": len(tr_lasot_seqs & v1_test_seq_names),
        "train_lasot_vs_val_v3_seq_overlap": len(tr_lasot_seqs & va_lasot_seqs),
        "val_lasot_vs_test_jsonl_seq_overlap": len(va_lasot_seqs & test_jsonl_seqs),
        "val_lasot_vs_tracking_eval_seq_overlap": len(va_lasot_seqs & tracking_eval_seqs),
        "train_got10k_vs_got10k_val_seq_overlap": len(tr_got_seqs & val_got_seqs),
        "train_got10k_vs_got10k_val_youtube_url_overlap": len(tr_got_urls & val_got_urls),
        "train_got10k_vs_val_v3_seq_overlap": len(tr_got_seqs & va_got_seqs),
        "val_got10k_vs_got10k_val_youtube_url_overlap": len(va_got_urls & val_got_urls),
    }
    for check_name, overlap_count in leakage_checks.items():
        if overlap_count != 0:
            raise RuntimeError(f"LEAKAGE CHECK FAILED: {check_name} = {overlap_count}")

    # Strip helper youtube_url key before writing clean JSONL? Keep it or drop it — keeping clean metadata helps auditing!
    train_path = out_dir / "train_v3.jsonl"
    val_path = out_dir / "val_v3.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)

    summary = {
        "version": "v3_multi_domain_dual_format",
        "seed": seed,
        "outputs": {
            "train_v3_jsonl": str(train_path),
            "val_v3_jsonl": str(val_path),
        },
        "source_pools": {
            "lasot_total_valid_seqs_min10px": len(all_lasot_seqs),
            "lasot_train_eligible_seqs": len(lasot_train_seqs),
            "lasot_val_eligible_seqs_from_calib": len(lasot_val_seqs),
            "got10k_train_total_dirs": len(all_got_dirs),
            "got10k_excluded_seq_overlap": excluded_by_seq,
            "got10k_excluded_youtube_url_overlap_vs_val": excluded_by_url,
            "got10k_clean_valid_candidates": len(got_candidates),
            "got10k_small_target_candidates_lt3pct": len(small_got),
        },
        "train_v3_summary": _summarize_split(train_rows),
        "val_v3_summary": _summarize_split(val_rows),
        "leakage_audit_all_zero_certified": leakage_checks,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LaSOT / multi-domain v3 referring grounding datasets.")
    parser.add_argument("--mode", choices=["v1", "v3"], default="v1")
    parser.add_argument("--lasot-root", type=str, default=str(LASOT_ROOT))
    parser.add_argument("--got10k-root", type=str, default=str(DEFAULT_GOT10K_ROOT))
    parser.add_argument("--existing-referring-dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--summary-path", type=str, default="")
    parser.add_argument("--lasot-train-samples", type=int, default=5000)
    parser.add_argument("--got10k-train-samples", type=int, default=5000)
    parser.add_argument("--val-lasot-samples", type=int, default=150)
    parser.add_argument("--val-got10k-samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=2481)
    args = parser.parse_args()

    if args.mode == "v1":
        out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
        build_v1(lasot_root=Path(args.lasot_root), out_dir=out_dir)
    else:
        out_dir = Path(args.out_dir) if args.out_dir else (DATA_DIR / "referring_v3")
        summary_path = (
            Path(args.summary_path)
            if args.summary_path
            else (RESULTS_DIR / "v3_opt" / "opt2_sft" / "dataset_v3_summary.json")
        )
        build_v3(
            lasot_root=Path(args.lasot_root),
            got10k_root=Path(args.got10k_root),
            existing_referring_dir=Path(args.existing_referring_dir),
            out_dir=out_dir,
            summary_path=summary_path,
            lasot_train_target=args.lasot_train_samples,
            got10k_train_target=args.got10k_train_samples,
            val_lasot_target=args.val_lasot_samples,
            val_got10k_target=args.val_got10k_samples,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
