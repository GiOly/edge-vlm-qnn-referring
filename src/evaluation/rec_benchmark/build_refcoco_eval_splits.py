#!/usr/bin/env python3
"""Build verified RefCOCO, RefCOCO+, RefCOCOg, and Flickr30k Entities evaluation JSONLs.

Cross-verifies every RefCOCO/+/g sample's bbox and image dimensions directly against local
COCO2017 `instances_{train,val}2017.json` and actual JPEG files, and computes exact
same-category instance crowding counts for multi-instance analysis.
"""

from __future__ import annotations

import collections
import csv
import json
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.evaluation import WORKSPACE_ROOT

PARENT = WORKSPACE_ROOT
RAW_DIR = PARENT / "data" / "refcoco_eval" / "raw_parquets"
OUT_DIR = PARENT / "data" / "refcoco_eval"

COCO_ROOT = Path(os.environ.get("COCO2017_ROOT", "/path/to/datasets/COCO2017"))
COCO_IMG_TR = COCO_ROOT / "Images" / "train2017"
COCO_IMG_VA = COCO_ROOT / "Images" / "val2017"
COCO_ANN_TR = COCO_ROOT / "Annotations" / "annotations_trainval2017" / "annotations" / "instances_train2017.json"
COCO_ANN_VA = COCO_ROOT / "Annotations" / "annotations_trainval2017" / "annotations" / "instances_val2017.json"

FLICKR_ROOT = Path(os.environ.get("FLICKR30K_ROOT", "/path/to/datasets/flickr30k"))
FLICKR_ENTITIES_ROOT = Path(
    os.environ.get("FLICKR30K_ENTITIES_ROOT", "/path/to/datasets/flickr30k_entities")
)
FLICKR_IMG_DIR = FLICKR_ROOT / "flickr30k-images"
FLICKR_CSV = FLICKR_ROOT / "flickr_annotations_30k.csv"
FLICKR_ANN_DIR = FLICKR_ENTITIES_ROOT / "Annotations"
FLICKR_SENT_DIR = FLICKR_ENTITIES_ROOT / "Sentences"

ENTITY_RE = re.compile(r"\[/EN#(\d+)/([^\s\]]+)\s+([^\]]+)\]")


def area_bucket(rel_area: float) -> str:
    if rel_area < 0.01:
        return "<1%"
    if rel_area < 0.03:
        return "1-3%"
    if rel_area < 0.10:
        return "3-10%"
    return ">10%"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_coco_index() -> tuple[dict[int, dict[str, Any]], dict[tuple[int, int], int], dict[int, str]]:
    """Load COCO2017 train+val annotations: ann_id -> ann, (image_id, cat_id) -> count, cat_id -> name."""
    ann_by_id: dict[int, dict[str, Any]] = {}
    same_cat_counts: dict[tuple[int, int], int] = collections.Counter()
    cat_names: dict[int, str] = {}
    for p in (COCO_ANN_TR, COCO_ANN_VA):
        print(f"Loading {p.name}...", flush=True)
        data = json.loads(p.read_text(encoding="utf-8"))
        for c in data.get("categories", []):
            cat_names[int(c["id"])] = str(c["name"])
        for a in data.get("annotations", []):
            aid = int(a["id"])
            iid = int(a["image_id"])
            cid = int(a["category_id"])
            ann_by_id[aid] = {"image_id": iid, "category_id": cid, "bbox_xywh": [float(v) for v in a["bbox"]]}
            same_cat_counts[(iid, cid)] += 1
    return ann_by_id, same_cat_counts, cat_names


def resolve_coco_image(image_id: int) -> Path:
    p = COCO_IMG_TR / f"{image_id:012d}.jpg"
    if p.exists():
        return p
    p2 = COCO_IMG_VA / f"{image_id:012d}.jpg"
    if p2.exists():
        return p2
    raise FileNotFoundError(f"COCO image {image_id:012d}.jpg not found in train2017 or val2017")


def build_refcoco_split(
    dataset_name: str,
    parquet_path: Path,
    ann_by_id: dict[int, dict[str, Any]],
    same_cat_counts: dict[tuple[int, int], int],
    cat_names: dict[int, str],
    n_samples: int = 500,
    seed: int = 2481,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tbl = pq.read_table(parquet_path)
    # Group rows by unique image_id so each sampled item comes from a distinct image
    by_img: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(tbl.num_rows):
        by_img[int(tbl["image_id"][i].as_py())].append(i)

    rng = random.Random(seed)
    img_ids = sorted(by_img.keys())
    rng.shuffle(img_ids)

    rows: list[dict[str, Any]] = []
    max_coco_bbox_diff = 0.0
    max_wh_mismatch = 0
    coco_matched = 0

    for iid in img_ids:
        if len(rows) >= n_samples:
            break
        # Pick one ref deterministically from this image
        row_idx = rng.choice(by_img[iid])
        ann_id = int(tbl["ann_id"][row_idx].as_py())
        ref_id = int(tbl["ref_id"][row_idx].as_py())
        cat_id = int(tbl["category_id"][row_idx].as_py())
        bbox_xyxy = [float(v) for v in tbl["bbox"][row_idx].as_py()]
        raw_anns = json.loads(tbl["raw_anns"][row_idx].as_py())
        raw_img = json.loads(tbl["raw_image_info"][row_idx].as_py())
        sents = tbl["sentences"][row_idx].as_py()

        # Pick first non-empty natural referring expression
        query = ""
        for s in sents:
            cand = str(s.get("raw") or s.get("sent") or "").strip()
            if cand:
                query = " ".join(cand.split())
                break
        if not query:
            continue

        img_path = resolve_coco_image(iid)
        with Image.open(img_path) as im:
            img_w, img_h = im.size
        if int(raw_img.get("width", img_w)) != img_w or int(raw_img.get("height", img_h)) != img_h:
            max_wh_mismatch += 1

        # Cross-verify bbox against official COCO2017 instances JSON
        coco_ann = ann_by_id.get(ann_id)
        if coco_ann is None:
            raise RuntimeError(f"{dataset_name}: ann_id {ann_id} missing from COCO2017 instances!")
        assert coco_ann["image_id"] == iid, f"image_id mismatch for ann_id {ann_id}"
        cx, cy, cw, ch = coco_ann["bbox_xywh"]
        coco_xyxy = [cx, cy, cx + cw, cy + ch]
        diff = max(abs(a - b) for a, b in zip(bbox_xyxy, coco_xyxy))
        max_coco_bbox_diff = max(max_coco_bbox_diff, diff)
        assert diff < 0.05, f"BBox mismatch for {dataset_name} ann_id={ann_id}: parquet={bbox_xyxy} vs coco={coco_xyxy}"
        coco_matched += 1

        x1 = max(0.0, min(float(img_w), cx))
        y1 = max(0.0, min(float(img_h), cy))
        x2 = max(x1 + 1.0, min(float(img_w), cx + cw))
        y2 = max(y1 + 1.0, min(float(img_h), cy + ch))
        nx1 = max(0, min(999, int(round(x1 / img_w * 1000.0))))
        ny1 = max(0, min(999, int(round(y1 / img_h * 1000.0))))
        nx2 = max(nx1 + 1, min(1000, int(round(x2 / img_w * 1000.0))))
        ny2 = max(ny1 + 1, min(1000, int(round(y2 / img_h * 1000.0))))
        rel_area = max(0.0, (x2 - x1) / img_w) * max(0.0, (y2 - y1) / img_h)
        n_same_cat = int(same_cat_counts.get((iid, cat_id), 1))

        rows.append({
            "case_id": len(rows),
            "dataset": dataset_name,
            "split": "val",
            "sequence": f"{dataset_name}_{iid:012d}_ref{ref_id}",
            "image_id": iid,
            "ann_id": ann_id,
            "ref_id": ref_id,
            "category_id": cat_id,
            "category": cat_names.get(cat_id, str(cat_id)),
            "same_cat_count": n_same_cat,
            "is_crowded_multi_instance": n_same_cat >= 2,
            "image_path": str(img_path),
            "width": img_w,
            "height": img_h,
            "query": query,
            "query_words": len(query.split()),
            "all_sentences": [str(s.get("raw") or s.get("sent") or "").strip() for s in sents],
            "bbox_xywh_pixel": [round(cx, 2), round(cy, 2), round(cw, 2), round(ch, 2)],
            "bbox_xyxy_pixel": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "bbox_xyxy_norm1000": [nx1, ny1, nx2, ny2],
            "gt_rel_area": round(rel_area, 6),
            "area_bucket": area_bucket(rel_area),
        })

    assert len(rows) == n_samples
    audit = {
        "dataset": dataset_name,
        "num_samples": len(rows),
        "unique_images": len({r["image_id"] for r in rows}),
        "coco_ann_id_verified_count": coco_matched,
        "max_coco_bbox_abs_diff_px": round(max_coco_bbox_diff, 6),
        "pil_wh_mismatches": max_wh_mismatch,
        "avg_query_words": round(sum(r["query_words"] for r in rows) / len(rows), 2),
        "multi_instance_count": sum(1 for r in rows if r["is_crowded_multi_instance"]),
        "single_instance_count": sum(1 for r in rows if not r["is_crowded_multi_instance"]),
        "area_buckets": dict(collections.Counter(r["area_bucket"] for r in rows)),
    }
    return rows, audit


def build_flickr30k_split(n_samples: int = 500, seed: int = 2481) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 500 single-box referring phrase samples from official Flickr30k Entities val split."""
    val_filenames: list[str] = []
    with FLICKR_CSV.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if str(row.get("split", "")).strip().lower() == "val":
                val_filenames.append(str(row["filename"]).strip())
    rng = random.Random(seed)
    val_filenames = sorted(set(val_filenames))
    rng.shuffle(val_filenames)

    rows: list[dict[str, Any]] = []
    wh_mismatches = 0

    for fname in val_filenames:
        if len(rows) >= n_samples:
            break
        stem = Path(fname).stem
        img_path = FLICKR_IMG_DIR / fname
        xml_path = FLICKR_ANN_DIR / f"{stem}.xml"
        sent_path = FLICKR_SENT_DIR / f"{stem}.txt"
        if not (img_path.exists() and xml_path.exists() and sent_path.exists()):
            continue

        # Parse XML boxes grouped by entity_id (keep strictly single-box entities!)
        root = ET.parse(xml_path).getroot()
        xml_w = int(root.findtext("size/width", default="0"))
        xml_h = int(root.findtext("size/height", default="0"))
        boxes_by_eid: dict[str, list[tuple[float, float, float, float]]] = collections.defaultdict(list)
        total_box_count = 0
        for obj in root.findall("object"):
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            x1 = float(bnd.findtext("xmin", default="0"))
            y1 = float(bnd.findtext("ymin", default="0"))
            x2 = float(bnd.findtext("xmax", default="0"))
            y2 = float(bnd.findtext("ymax", default="0"))
            if x2 <= x1 or y2 <= y1:
                continue
            total_box_count += 1
            for name_el in obj.findall("name"):
                eid = str(name_el.text or "").strip()
                if eid:
                    boxes_by_eid[eid].append((x1, y1, x2, y2))

        # Parse phrases from Sentences/<stem>.txt referencing single-box entities
        cands: list[tuple[str, str, str, tuple[float, float, float, float]]] = []
        seen_eids: set[str] = set()
        for line in sent_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            for m in ENTITY_RE.finditer(line):
                eid, etype, phrase = m.group(1), m.group(2), " ".join(m.group(3).split())
                if eid in seen_eids:
                    continue
                b_list = boxes_by_eid.get(eid, [])
                if len(b_list) != 1:
                    continue
                if etype.lower() == "notvisual" or len(phrase) < 2:
                    continue
                seen_eids.add(eid)
                cands.append((eid, etype, phrase, b_list[0]))

        if not cands:
            continue

        eid, etype, phrase, (x1, y1, x2, y2) = rng.choice(cands)
        with Image.open(img_path) as im:
            img_w, img_h = im.size
        if xml_w != img_w or xml_h != img_h:
            wh_mismatches += 1

        x1 = max(0.0, min(float(img_w), x1))
        y1 = max(0.0, min(float(img_h), y1))
        x2 = max(x1 + 1.0, min(float(img_w), x2))
        y2 = max(y1 + 1.0, min(float(img_h), y2))
        nx1 = max(0, min(999, int(round(x1 / img_w * 1000.0))))
        ny1 = max(0, min(999, int(round(y1 / img_h * 1000.0))))
        nx2 = max(nx1 + 1, min(1000, int(round(x2 / img_w * 1000.0))))
        ny2 = max(ny1 + 1, min(1000, int(round(y2 / img_h * 1000.0))))
        rel_area = max(0.0, (x2 - x1) / img_w) * max(0.0, (y2 - y1) / img_h)

        rows.append({
            "case_id": len(rows),
            "dataset": "flickr30k_entities",
            "split": "val",
            "sequence": f"flickr30k_{stem}_en{eid}",
            "image_id": stem,
            "entity_id": eid,
            "category": etype,
            "same_cat_count": total_box_count,
            "is_crowded_multi_instance": total_box_count >= 4,
            "image_path": str(img_path),
            "width": img_w,
            "height": img_h,
            "query": phrase,
            "query_words": len(phrase.split()),
            "bbox_xyxy_pixel": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "bbox_xyxy_norm1000": [nx1, ny1, nx2, ny2],
            "gt_rel_area": round(rel_area, 6),
            "area_bucket": area_bucket(rel_area),
        })

    assert len(rows) == n_samples
    audit = {
        "dataset": "flickr30k_entities",
        "num_samples": len(rows),
        "unique_images": len({r["image_id"] for r in rows}),
        "xml_pil_wh_mismatches": wh_mismatches,
        "avg_query_words": round(sum(r["query_words"] for r in rows) / len(rows), 2),
        "area_buckets": dict(collections.Counter(r["area_bucket"] for r in rows)),
        "entity_types": dict(collections.Counter(r["category"] for r in rows).most_common(10)),
    }
    return rows, audit


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ann_by_id, same_cat_counts, cat_names = load_coco_index()

    audits: dict[str, Any] = {}
    for ds_name, pq_name in (
        ("refcoco", "refcoco_val.parquet"),
        ("refcocoplus", "refcocoplus_val.parquet"),
        ("refcocog", "refcocog_val.parquet"),
    ):
        rows, audit = build_refcoco_split(
            ds_name, RAW_DIR / pq_name, ann_by_id, same_cat_counts, cat_names, n_samples=500, seed=2481
        )
        write_jsonl(OUT_DIR / f"{ds_name}_val_500.jsonl", rows)
        audits[f"{ds_name}_val_500"] = audit
        if ds_name == "refcoco":
            rows_200 = rows[:200]
            write_jsonl(OUT_DIR / "refcoco_val_200.jsonl", rows_200)
            audits["refcoco_val_200_nested_subset"] = {
                "num_samples": len(rows_200),
                "unique_images": len({r["image_id"] for r in rows_200}),
                "exact_prefix_of_refcoco_val_500": True,
                "multi_instance_count": sum(1 for r in rows_200 if r["is_crowded_multi_instance"]),
                "area_buckets": dict(collections.Counter(r["area_bucket"] for r in rows_200)),
            }

    f_rows, f_audit = build_flickr30k_split(n_samples=500, seed=2481)
    write_jsonl(OUT_DIR / "flickr30k_val_500.jsonl", f_rows)
    audits["flickr30k_val_500"] = f_audit

    audit_path = OUT_DIR / "splits_verification_audit.json"
    audit_path.write_text(json.dumps(audits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audits, indent=2))


if __name__ == "__main__":
    main()
