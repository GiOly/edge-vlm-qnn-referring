#!/usr/bin/env python3
"""Generate HuggingFace BPE + referring prompt + bbox parse parity fixtures in a scratch directory."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.common.referring_utils import parse_bbox_norm1000_detailed  # noqa: E402

DEFAULT_MODEL_DIR = Path(
    "/path/to/workspace/edge-vlm/models/finetuned/internvl3_5-2b-referring-v3-mlp1"
)
DEFAULT_ARTIFACTS_DIR = Path(
    "/path/to/workspace/edge-vlm/artifacts/e2e_vlm_sm8850_v3"
)
CASE_DIRS = (
    "test_cases_100_legacy",
    "test_cases_100_compact",
    "refcoco_val_200_legacy",
    "refcoco_val_200_compact",
)


def _write_bytes(f, data: bytes) -> None:
    f.write(struct.pack("<I", len(data)))
    if data:
        f.write(data)


def _write_str(f, s: str) -> None:
    _write_bytes(f, s.encode("utf-8"))


def build_edge_encode_cases() -> list[tuple[str, str]]:
    return [
        ("empty", ""),
        ("single_space", " "),
        ("multi_space_3", "   "),
        ("leading_spaces_word", "   hello"),
        ("trailing_spaces_word", "hello   "),
        ("inner_multi_spaces", "a  b   c    d"),
        ("tabs_and_spaces", "\t\ta\t  b \t \n c"),
        ("crlf_runs", "a\r\nb\r\n\r\nc\n\nd\re"),
        ("ws_newline_combos", " \n \n  \r\n  a\t\n \r\n\t b  \n\t\n  "),
        ("punct_with_newlines", "!\r\n !\r\n  !\r\n!\r\na"),
        ("contractions_lower", "it's don't we're I've I'm they'll he'd"),
        ("contractions_upper", "IT'S DON'T WE'RE I'VE I'M THEY'LL HE'D"),
        ("contractions_mixed", "'s 'S 't 'T 're 'Re 'rE 've 'Ve 'm 'M 'll 'Ll 'd 'D"),
        ("contractions_boundaries", " 's !'s 1's\n's a's't 'sabc 'reabc 'x ''s '\u017fa"),
        ("digits_single_and_long", "0 1 9 12345678901234567890 a123b456 123! 123\n !123"),
        ("unicode_digits", "٠١٢٣ ④⑤⑥ ½¾ ０１２３"),
        ("punct_runs", "... ??? !!! --- === ::: a...b  ... ...a !a !!a !a!"),
        ("long_punct_run_200", "!" * 200),
        ("long_word_200", "a" * 200),
        ("long_repeat_abab_200", "ab" * 100),
        ("cjk_chinese_simple", "你好世界"),
        ("cjk_chinese_referring", "请定位画面左下角穿红衣服的小孩"),
        ("cjk_mixed_latin_digits", "图中第3个SUV汽车 (red car) 在哪里？2026年12月!"),
        ("cjk_jp_kr", "日本語のテストです。한국어 테스트 123!"),
        ("cjk_punct", "a，b。c！d？「测试」【框】"),
        ("emoji_basic", "😀"),
        ("emoji_sentence", "Hello 🌍🎉🚀 world!"),
        ("emoji_zwj_flags", "Family 👨‍👩‍👧‍👦 flags 🇨🇳🇺🇸 thumbs 👍🏽"),
        ("emoji_boundaries", "😀a a😀 😀😀 😀\n 😀!a  😀"),
        ("unicode_spaces", "a\u00a0b \u00a0a a\u00a0\u00a0b \u00a0\n \u00a0! a\u3000b a\u2002b a\u2028b a\u0085b"),
        ("nfc_nfd_latin", "caf\u0065\u0301 na\u0069\u0308ve r\u0065\u0301sum\u0065\u0301"),
        ("nfc_reordering", "a\u0308\u0323 a\u0323\u0308 s\u0323\u0307 s\u0307\u0323"),
        ("nfc_hangul_jamo", "\u1100\u1161\u11a8 \u1112\u1161\u11ab\u1100\u1173\u11af"),
        ("nfc_singleton_angstrom", "\u212b \u00c5 \u0041\u030a"),
        ("special_box_inline", "<box>[[10, 20, 30, 40]]</box>"),
        ("special_ref_box", "<ref>red car</ref><box>[[123, 456, 789, 999]]</box>"),
        ("special_im_tags", "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"),
        ("special_img_ctx", "<img><IMG_CONTEXT><IMG_CONTEXT><IMG_CONTEXT></img>\nLocate \"cat\"."),
        ("special_endoftext", "before<|endoftext|>after<|im_end|>tail"),
        ("added_nonspecial_think", "<think>step 1: check</think>[10,20,30,40]"),
        ("added_nonspecial_tool", "<tool_call>{\"x\":1}</tool_call><tool_response>ok</tool_response>"),
        ("added_fim_tokens", "<|fim_prefix|>def f():<|fim_suffix|>return 1<|fim_middle|> pass<|fim_pad|>"),
        ("added_partial_lookalikes", "<bo <box <|im_en <IMG_CONTEXT <box>> <<<box>>> <ref></re"),
        ("added_adjacent_mix", "<|im_start|><|endoftext|><img></img><box></box><think></think>"),
        ("quotes_and_brackets", 'Locate "a "quoted" [1,2,3,4] thing". Output ONLY [x1,y1,x2,y2].'),
        ("cyrillic_greek_arabic", "Привет мир! Γειά σου κόσμε! مرحبا بالعالم 123"),
        ("control_chars", "a\x00b\x01c\x07d\x0be\x0cf\x1fg\x7fh"),
    ]


def build_synthetic_bbox_cases() -> list[tuple[str, str]]:
    return [
        ("syn_empty", ""),
        ("syn_no_box", "the cat is sitting on the mat"),
        ("syn_tagged_double", "<ref>cat</ref><box>[[100, 200, 300, 400]]</box>"),
        ("syn_tagged_single", "<box>[10,20,30,40]</box>"),
        ("syn_tagged_case_ws_spaced_brackets", "  <BOX> [ [ 12.5 , 23.25 , 345.5 , 678.75 ] ] </Box> "),
        ("syn_tagged_case_ws", "  <BOX> [[ 12.5 , 23.25 , 345.5 , 678.75 ]] </Box> "),
        ("syn_tagged_space_sep", "<box>[[10 20 300 400]]</box>"),
        ("syn_tagged_mixed_brackets", "<box>[10, 20, 300, 400]]</box>"),
        ("syn_tagged_unclosed_fallback", "<box>[[10, 20, 300, 400]]"),
        ("syn_double_basic", "desc [[10, 20, 300, 400]] tail"),
        ("syn_double_reversed", "[[300, 400, 10, 20]]"),
        ("syn_double_degenerate_x", "[[100, 20, 100, 400]]"),
        ("syn_double_degenerate_y", "[[100, 200, 300, 200]]"),
        ("syn_double_clamped_neg", "[[-15, 20, 1050, 400]]"),
        ("syn_double_corrupt_open", "[[[10, 20, 300, 400]]]"),
        ("syn_compact_basic", "[498,225,569,442]"),
        ("syn_compact_spaces", "[ 10 , 20 , 300 , 400 ]"),
        ("syn_compact_space_sep", "[10 20 300 400]"),
        ("syn_compact_corrupt_close", "[10,20,300,400]]]"),
        ("syn_compact_unit_scale", "[0.1, 0.2, 0.8, 0.9]"),
        ("syn_compact_unit_edge_01", "[0, 0.5, 1, 1]"),
        ("syn_compact_not_unit_01", "[0, 0, 1, 1]"),
        ("syn_compact_not_unit_zero", "[0, 0, 0, 0]"),
        ("syn_compact_not_unit_gt1", "[0.1, 0.2, 1.5, 0.9]"),
        ("syn_compact_neg_unit", "[-0.1, 0.2, 0.8, 0.9]"),
        ("syn_paren_basic", "box is (10, 20, 300, 400)."),
        ("syn_paren_unit", "(0.125, 0.25, 0.75, 0.875)"),
        ("syn_kv_json", '{"x1": 10, "y1": 20, "x2": 300, "y2": 400}'),
        ("syn_kv_eq", "x1=10, y1=20, x2=300, y2=400"),
        ("syn_kv_upper_quoted", "X1: '0.1', Y1: '0.2', X2: '0.8', Y2: '0.9'"),
        ("syn_kv_multiline", "result:\n  x1 = 15\n  y1 = 25\n  x2 = 350\n  y2 = 450\n"),
        ("syn_kv_word_boundary", "ax1=999 x1=10 y1=20 x2=300 y2=400"),
        ("syn_kv_incomplete", "x1=10 y1=20 x2=300"),
        ("syn_raw_4num_comma", "10, 20, 300, 400"),
        ("syn_raw_4num_space", "  10 20 300 400  "),
        ("syn_raw_4num_unit", "0.1,0.2,0.8,0.9"),
        ("syn_raw_4num_extra_text", "box 10, 20, 300, 400"),
        ("syn_bad_3num", "[10, 20, 30]"),
        ("syn_bad_5num", "[10, 20, 30, 40, 50]"),
        ("syn_bad_double_comma", "[10,,20,30,40]"),
        ("syn_bad_trailing_dot", "[10., 20, 30, 40]"),
        ("syn_bad_plus_sign", "[+10, 20, 30, 40]"),
        ("syn_priority_tagged_over_compact", "[1,2,3,4] <box>[[10,20,30,40]]</box>"),
        ("syn_priority_double_over_compact", "[1,2,3,4] [[10,20,30,40]]"),
        ("syn_priority_compact_over_paren", "(1,2,3,4) [10,20,30,40]"),
        ("syn_priority_paren_over_kv", "x1=1 y1=2 x2=3 y2=4 (10,20,30,40)"),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Scratch output directory (must NOT be inside the repo).",
    )
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    if PROJECT_ROOT in out_dir.parents or out_dir == PROJECT_ROOT:
        raise ValueError(f"--out-dir must be outside the repo ({PROJECT_ROOT}): got {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(
        args.model_dir, trust_remote_code=True, local_files_only=True
    )

    prompt_cases: list[tuple[str, str, int, int, list[int]]] = []
    unique_queries: list[str] = []
    seen_queries: set[str] = set()
    bbox_cases: list[tuple[str, str]] = []
    seen_bbox_texts: set[str] = set()

    for rel_dir in CASE_DIRS:
        cdir = args.artifacts_dir / rel_dir
        case_paths = sorted(cdir.glob("case_*"), key=lambda p: int(p.name.split("_")[1]))
        for cp in case_paths:
            meta = json.loads((cp / "meta.json").read_text(encoding="utf-8"))
            query = str(meta["query"])
            out_fmt = str(meta["output_format"])
            fmt_int = 0 if out_fmt == "legacy" else 1
            ids = np.fromfile(cp / "prompt_ids.bin", dtype="<i4").tolist()
            num_img = ids.count(151671)
            prompt_cases.append((f"{rel_dir}/{cp.name}", query, fmt_int, num_img, ids))

            if query not in seen_queries:
                seen_queries.add(query)
                unique_queries.append(query)

            ref_text = meta.get("bf16_ref_text")
            if isinstance(ref_text, str) and ref_text not in seen_bbox_texts:
                seen_bbox_texts.add(ref_text)
                bbox_cases.append((f"{rel_dir}/{cp.name}", ref_text))

    encode_cases: list[tuple[str, str]] = [
        (f"query_{i:03d}", q) for i, q in enumerate(unique_queries)
    ]
    encode_cases.extend(build_edge_encode_cases())
    bbox_cases.extend(build_synthetic_bbox_cases())

    bin_path = out_dir / "bpe_parity_cases.bin"
    with bin_path.open("wb") as f:
        f.write(b"BPAR")
        f.write(struct.pack("<I", 1))

        # Section 1: raw encode / decode parity cases
        f.write(struct.pack("<I", len(encode_cases)))
        for name, text in encode_cases:
            ids = tok.encode(text, add_special_tokens=False)
            dec_keep = tok.decode(ids, skip_special_tokens=False)
            dec_skip = tok.decode(ids, skip_special_tokens=True)
            _write_str(f, name)
            _write_str(f, text)
            f.write(struct.pack("<I", len(ids)))
            if ids:
                f.write(struct.pack(f"<{len(ids)}i", *ids))
            _write_str(f, dec_keep)
            _write_str(f, dec_skip)

        # Section 2: full referring prompt cases (all 600 cases)
        f.write(struct.pack("<I", len(prompt_cases)))
        for name, query, fmt_int, num_img, ids in prompt_cases:
            _write_str(f, name)
            _write_str(f, query)
            f.write(struct.pack("<iiI", fmt_int, num_img, len(ids)))
            if ids:
                f.write(struct.pack(f"<{len(ids)}i", *ids))

        # Section 3: parse_bbox_norm1000 parity cases
        f.write(struct.pack("<I", len(bbox_cases)))
        for name, text in bbox_cases:
            d = parse_bbox_norm1000_detailed(text)
            ok = 1 if d["bbox"] is not None else 0
            sv = 1 if d["strict_valid"] else 0
            box = d["bbox"] if d["bbox"] is not None else [0.0, 0.0, 0.0, 0.0]
            fmt_str = d["format"] or ""
            _write_str(f, name)
            _write_str(f, text)
            f.write(struct.pack("<BB4f", ok, sv, *[float(v) for v in box]))
            _write_str(f, fmt_str)

    summary = {
        "out_file": str(bin_path),
        "size_bytes": bin_path.stat().st_size,
        "unique_queries": len(unique_queries),
        "edge_encode_cases": len(encode_cases) - len(unique_queries),
        "total_encode_cases": len(encode_cases),
        "total_prompt_cases": len(prompt_cases),
        "total_bbox_cases": len(bbox_cases),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
