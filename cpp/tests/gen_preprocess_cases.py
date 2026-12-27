#!/usr/bin/env python3
"""Generate parity cases for cpp/tests/test_preprocess.cpp (cpp/vlm_preprocess.hpp).

Writes raw inputs, float32 references and a manifest into --out (a scratch dir,
never the repo). Manifest line (space separated):

    group name fmt width height stride_w stride_h rotation input_path ref1_path ref2_path

fmt: 0 RGB, 1 BGR, 2 NV21, 3 NV12. ref1 must be matched exactly; ref2 is
informational ("-" when absent): stored pixel_values.raw for real images, the
original-RGB preprocess for the NV round trip.

Reference: src/common/referring_utils.py::preprocess_image.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.common.referring_utils import preprocess_image  # noqa: E402

ART = Path("/path/to/workspace/edge-vlm/artifacts/e2e_vlm_sm8850_v3")
SETS = {"lasot": ART / "test_cases_100_legacy", "refcoco": ART / "refcoco_val_200_legacy"}
FMT = {"rgb": 0, "bgr": 1, "nv21": 2, "nv12": 3}


def pp(arr: np.ndarray) -> np.ndarray:
    """Reference preprocess for an upright HxWx3 uint8 RGB array."""
    return preprocess_image(np.ascontiguousarray(arr)).numpy().astype(np.float32)


def rgb_to_nv(rgb: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """BT.601 full-range (JFIF) RGB -> Y plane, interleaved 4:2:0 chroma (2x2 mean)."""
    f = rgb.astype(np.float64)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    h, w = y.shape

    def sub(c):
        return c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))

    y8 = np.clip(np.rint(y), 0, 255).astype(np.uint8)
    u8 = np.clip(np.rint(sub(u)), 0, 255).astype(np.uint8)
    v8 = np.clip(np.rint(sub(v)), 0, 255).astype(np.uint8)
    uv = np.empty((h // 2, w), np.uint8)
    if kind == "nv21":
        uv[:, 0::2], uv[:, 1::2] = v8, u8
    else:
        uv[:, 0::2], uv[:, 1::2] = u8, v8
    return y8, uv


def nv_to_rgb(y8: np.ndarray, uv: np.ndarray, kind: str) -> np.ndarray:
    """Integer BT.601 full-range decode, nearest chroma; identical to vlm_preprocess.hpp."""
    if kind == "nv21":
        v8, u8 = uv[:, 0::2], uv[:, 1::2]
    else:
        u8, v8 = uv[:, 0::2], uv[:, 1::2]
    up = lambda c: np.repeat(np.repeat(c.astype(np.int64), 2, axis=0), 2, axis=1)  # noqa: E731
    yy = y8.astype(np.int64)
    u, v = up(u8) - 128, up(v8) - 128
    r = yy + ((91881 * v + 32768) >> 16)
    g = yy + ((-22554 * u - 46802 * v + 32768) >> 16)
    b = yy + ((116130 * u + 32768) >> 16)
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


class Writer:
    def __init__(self, out: Path, rng: np.random.Generator):
        self.out, self.rng, self.lines = out, rng, []
        (out / "in").mkdir(parents=True, exist_ok=True)
        (out / "ref").mkdir(parents=True, exist_ok=True)

    def ref(self, name: str, arr: np.ndarray) -> str:
        p = self.out / "ref" / f"{name}.f32"
        arr.astype(np.float32).tofile(p)
        return str(p)

    def add(self, group, name, fmt, w, h, sw, sh, rot, buf: bytes, ref1: str, ref2: str = "-"):
        p = self.out / "in" / f"{name}.bin"
        p.write_bytes(buf)
        self.lines.append(f"{group} {name} {FMT[fmt]} {w} {h} {sw} {sh} {rot} {p} {ref1} {ref2}")

    # ---- buffer builders -------------------------------------------------
    def packed(self, img: np.ndarray, sw: int, sh: int, minimal: bool) -> bytes:
        h, w, _ = img.shape
        buf = self.rng.integers(0, 256, (sh, sw, 3), dtype=np.uint8)
        buf[:h, :w] = img
        flat = buf.tobytes()
        return flat[: ((h - 1) * sw + w) * 3] if minimal else flat

    def nv(self, y8, uv, sw: int, sh: int, minimal: bool) -> bytes:
        h, w = y8.shape
        yb = self.rng.integers(0, 256, (sh, sw), dtype=np.uint8)
        yb[:h, :w] = y8
        ub = self.rng.integers(0, 256, (h // 2, sw), dtype=np.uint8)
        ub[:, :w] = uv
        flat = yb.tobytes() + ub.tobytes()
        return flat[: sw * sh + (h // 2 - 1) * sw + w] if minimal else flat


def rot_cw(img: np.ndarray, deg: int) -> np.ndarray:
    return np.rot90(img, k=-(deg // 90)) if deg else img


def real_cases(wr: Writer, nv_per_set: int) -> list[tuple[str, np.ndarray]]:
    samples = []
    for group, root in SETS.items():
        cases = sorted((d for d in root.glob("case_*") if d.is_dir()), key=lambda d: int(d.name.split("_")[1]))
        for i, d in enumerate(cases):
            meta = json.loads((d / "meta.json").read_text())
            path = meta["image_path"]
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"))
            h, w, _ = rgb.shape
            name = f"{group}_{d.name}"
            ref1 = wr.ref(name, preprocess_image(path).numpy())
            raw = d / "pixel_values.raw"
            ref2 = str(raw) if raw.is_file() and raw.stat().st_size == 3 * 448 * 448 * 4 else "-"
            wr.add(group, name, "rgb", w, h, w, h, 0, rgb.tobytes(), ref1, ref2)
            if i < nv_per_set:
                he, we = h & ~1, w & ~1
                even = rgb[:he, :we]
                kind = "nv21" if i % 2 == 0 else "nv12"
                y8, uv = rgb_to_nv(even, kind)
                nm = f"nv_{group}_{d.name}_{kind}"
                r1 = wr.ref(nm, pp(nv_to_rgb(y8, uv, kind)))
                r2 = wr.ref(nm + "_orig", pp(even))
                wr.add("nv_roundtrip", nm, kind, we, he, we, he, 0, wr.nv(y8, uv, we, he, False), r1, r2)
            if i < 2:
                samples.append((name, rgb))
            print(f"\r{group} {i + 1}/{len(cases)}", end="", flush=True)
        print()
    return samples


def synthetic(wr: Writer, samples):
    rng = wr.rng
    for w, h in [(333, 217), (17, 9), (448, 448), (300, 448), (1000, 448), (448, 123), (1, 1), (2, 2), (4097, 31)]:
        samples.append((f"noise{w}x{h}", rng.integers(0, 256, (h, w, 3), dtype=np.uint8)))
    big = samples[0][1]
    samples.append(("hd1920x1080", np.asarray(Image.fromarray(big).resize((1920, 1080), Image.BICUBIC))))

    for name, rgb in samples:
        h, w, _ = rgb.shape
        # packed formats
        ref0 = wr.ref(f"{name}_r0", pp(rgb))
        wr.add("rgb_basic", f"{name}_rgb", "rgb", w, h, w, h, 0, rgb.tobytes(), ref0)
        wr.add("bgr", f"{name}_bgr", "bgr", w, h, w, h, 0, rgb[..., ::-1].tobytes(), ref0)
        wr.add("stride", f"{name}_pad", "rgb", w, h, w + 64, h + 16, 0, wr.packed(rgb, w + 64, h + 16, False), ref0)
        wr.add("stride", f"{name}_padmin", "rgb", w, h, w + 7, h + 3, 0, wr.packed(rgb, w + 7, h + 3, True), ref0)
        for deg in (90, 180, 270):
            rref = wr.ref(f"{name}_rot{deg}", pp(rot_cw(rgb, deg)))
            wr.add("rotate", f"{name}_rot{deg}", "rgb", w, h, w, h, deg, rgb.tobytes(), rref)
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            wr.add("combo", f"{name}_bgr_pad_rot{deg}", "bgr", w, h, w + 64, h + 16, deg,
                   wr.packed(bgr, w + 64, h + 16, deg == 270), rref)
        wr.add("rotate", f"{name}_rot360", "rgb", w, h, w, h, 360, rgb.tobytes(), ref0)
        # NV formats
        he, we = h & ~1, w & ~1
        if he == 0 or we == 0:
            continue
        even = np.ascontiguousarray(rgb[:he, :we])
        for kind in ("nv21", "nv12"):
            y8, uv = rgb_to_nv(even, kind)
            dec = nv_to_rgb(y8, uv, kind)
            for deg, sw, sh, minimal in [(0, we, he, False), (90, we + 32, he + 8, False),
                                         (180, we, he, True), (270, we + 2, he + 6, True)]:
                nm = f"{name}_{kind}_rot{deg}_s{sw}x{sh}"
                r1 = wr.ref(nm, pp(rot_cw(dec, deg)))
                r2 = wr.ref(nm + "_orig", pp(rot_cw(even, deg)))
                wr.add("nv_synth", nm, kind, we, he, sw, sh, deg, wr.nv(y8, uv, sw, sh, minimal), r1, r2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="scratch output dir (not inside the repo)")
    ap.add_argument("--nv-per-set", type=int, default=30, help="real images per set used for the NV round trip")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    out = args.out.resolve()
    if REPO in out.parents or out == REPO:
        sys.exit("--out must not be inside the repo")
    wr = Writer(out, np.random.default_rng(args.seed))
    samples = real_cases(wr, args.nv_per_set)
    synthetic(wr, samples)
    (out / "manifest.txt").write_text("\n".join(wr.lines) + "\n")
    print(f"wrote {len(wr.lines)} cases -> {out / 'manifest.txt'}")


if __name__ == "__main__":
    main()
