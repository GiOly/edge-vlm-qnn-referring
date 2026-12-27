"""跟着 Track B 查掉点。无参数运行教学示例，--real 仅读取 v2 两份原始报告。"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.common.qwen3_static_block import StaticQwen3Layer, compute_rope_cos_sin
from src.common.referring_utils import parse_bbox_norm1000_detailed
from src.evaluation.bottleneck_analysis import build_track_b_report as track
from src.qnn_deploy.compile_qnn_sm8850 import _make_asym_v1_encoding


def paired_reports():
    ref = track.V2 / "bf16_100_ref.json"
    dev = track.V2 / "sm8850_e2e_100_lpbq_bos_legacy.json"
    for path in (ref, dev):
        if not path.is_file():
            raise SystemExit(f"缺少原始报告 {path}，请去掉 --real 运行教学示例。")
    bf = json.loads(ref.read_text(encoding="utf-8"))["legacy"]["cases"]
    device = json.loads(dev.read_text(encoding="utf-8"))["cases"]
    by_id = {row["case_id"]: row for row in bf}
    if not (len(bf) == len(device) == len(by_id) == 100 and
            set(by_id) == {row["case_id"] for row in device}):
        raise ValueError("需要各 100 个唯一且相互对应的 case_id")
    for row in device:
        other = by_id[row["case_id"]]
        for field in ("query", "gt_box", "sequence"):
            if field in row and field in other and row[field] != other[field]:
                raise ValueError(f"case {row['case_id']} 的 {field} 不一致")
    pairs = track.load_lasot_pairs(dev, bf)
    report = track.analyze_paired_dataset("LaSOT-100 legacy", pairs)
    for key in ("confusion_matrix", "regression_breakdown_counts", "regression_prefix_analysis",
                "four_digit_corruption_analysis"):
        print(key, report[key])
    for p in pairs:
        if p["bf16_iou"] >= 0.5 > p["dev_iou"]:
            print(f"case_{p['id']}  IoU {p['bf16_iou']} → {p['dev_iou']}")
            print(p["bf16_text"], "→", p["dev_text"])


def inspect_case():
    print("1. 根据 docs/optimization_log.md 第 3.3 节的汇总反推，未读取逐条数据")
    n, bf_hits, dev_hits, lost = 100, 62, 50, 16
    both = bf_hits - lost
    gained = dev_hits - both
    print(f"两端都对 {both}，对变错 {lost}，错变对 {gained}，两端都错 {n-both-lost-gained}")
    print(f"净损失 ({lost} - {gained}) / {n} = {(lost-gained)/n*100:.0f} 个百分点")
    print("\n2. 用日志 case_41 的坐标片段调用项目解析器，不假设原始真值框")
    text = "[[512, 302, 6472, 592]]"
    raw = track.raw_nums(text)
    parsed = parse_bbox_norm1000_detailed(text)
    print("原始", raw, "→ 解析", parsed["bbox"], "严格有效", parsed["strict_valid"])
    print("反事实删末位", track.drop_4th_digit(raw), "（只用于诊断）")
    assert parsed["clamped"] and not parsed["strict_valid"]


def encode(x, bits, lo, hi):
    # 和 run_part2b_exact_kv_isolation.fake_quant_asym 相同的仿射舍入规则。
    enc = _make_asym_v1_encoding("cache", lo, hi, bits)
    step, offset = enc["scale"][0], enc["offset"][0]
    codes = (torch.round(x / step) - offset).clamp(0, 2**bits - 1)
    return (codes + offset) * step, step


@torch.no_grad()
def isolate(peak):
    print("\n3. 用日志里的两组范围手算。探针是构造的标量，不是相同输入的均衡前后 K")
    probe = torch.tensor([0.4, 1.0, 1.8, 2.0])
    for lo, hi in [(-439.56, 494.50), (-52.67, 59.93)]:
        restored, step = encode(probe, 8, lo, hi)
        print(f"步长 {step:.4f}，[0.4, 1.0, 1.8, 2.0] →",
              [round(x, 4) for x in restored.tolist()])

    print(f"\n4. 合成单层实验，k_norm[50]={peak}。只比较 decode 隐状态，不预测 Acc")
    torch.manual_seed(42)
    layer = StaticQwen3Layer(hidden_size=256, num_heads=2, num_kv_heads=1,
                             head_dim=128, intermediate_size=512, return_new_kv_only=True).eval()
    layer.k_norm.weight[50] = peak
    history = torch.randn(1, 64, 256)
    query = torch.randn(1, 1, 256)
    empty = torch.empty(1, 1, 0, 128)
    mask = torch.triu(torch.full((1, 1, 64, 64), -100.0), diagonal=1)
    pos = compute_rope_cos_sin(torch.arange(64))
    next_pos = compute_rope_cos_sin(torch.tensor([64]))

    def decode(k, v):
        return layer(query, k, v, torch.zeros(1, 1, 1, 65), *next_pos)[0]

    # 一层、无独立 BOS。用同批历史的极值定标，隔离位宽影响，不模拟全套板端算子。
    ref = None
    for label in ("原始", "成对均衡"):
        if label == "成对均衡":
            layer.apply_rope_qk_norm_equalization()
        _, k, v = layer(history, empty, empty, mask, *pos)
        if ref is None:
            ref = decode(k, v)
        else:
            torch.testing.assert_close(decode(k, v), ref, atol=1e-5, rtol=1e-5)
        k8, step = encode(k, 8, k.min().item(), k.max().item())
        k16, _ = encode(k, 16, k.min().item(), k.max().item())
        v8, _ = encode(v, 8, v.min().item(), v.max().item())
        print(f"{label}  K8 步长 {step:.5f}，还原为零 {(k8 == 0).float().mean():.2%}")
        for name, pk, pv in [("只量化 V8", k, v8), ("只量化 K8", k8, v),
                             ("K8 + V8", k8, v8), ("K16 + V8", k16, v8)]:
            rel = (decode(pk, pv) - ref).norm() / ref.norm()
            print(f"  {name}  相对 L2 {rel:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="读取历史 LaSOT-100 原始结果")
    parser.add_argument("--peak", type=float, default=65.0, help="设为 1 取消合成异常通道")
    args = parser.parse_args()
    if args.real:
        paired_reports()
    else:
        inspect_case()
        isolate(args.peak)
