"""CPU 教学实验。比较 W4 粒度与历史 K 的量化轴，不依赖权重或 QNN SDK。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.common.qwen3_static_block import StaticQwen3Layer, apply_rope, compute_rope_cos_sin
from src.qnn_deploy.compile_qnn_sm8850 import _make_asym_v1_encoding
from src.quantization.quantize_awq_mixed import (
    compute_lpbq_encoding, quantize_weight_groupwise, quantize_weight_lpbq,
    quantize_weight_per_row,
)


def weights():
    w = torch.tensor([[70., 7., 2., 1., 0.7, 0.4, 0.2, 0.1],
                      [7., 4., 2., 1., 0.7, 0.4, 0.2, 0.1]])
    s = w.abs().max() / 7
    tensor = (w / s).round().clamp(-7, 7) * s
    row = quantize_weight_per_row(w)
    group = quantize_weight_groupwise(w, group_size=4)
    lpbq = quantize_weight_lpbq(w, group_size=4)
    print("W4 合成权重 [O=2,I=8]，每组 4 个元素只为便于手算")
    for label, value in [("原始", w), ("整张量", tensor), ("每输出行", row),
                         ("每行分组", group), ("LPBQ", lpbq)]:
        print(label, value, sep="\n")
    print("LPBQ 有效步长", compute_lpbq_encoding(w, group_size=4)["eff_scale"])
    torch.testing.assert_close(row, quantize_weight_groupwise(w, group_size=w.size(1)))


def quantize_k(calib, test, width, bits):
    # K 形状 [B,H,T,D]。每 width 个相邻 D 共用一套静态参数，跨 B,H,T 统计。
    def split(x):
        return x.unflatten(-1, (128 // width, width))

    reduce = (0, 1, 2, 4)
    lo = split(calib).amin(dim=reduce)
    hi = split(calib).amax(dim=reduce)
    # 复用项目标量编码公式。构造多套参数只用于仿真，不代表 QNN 接受这种图 IO。
    enc = [_make_asym_v1_encoding("pk", float(a), float(b), bits) for a, b in zip(lo, hi)]
    scale = torch.tensor([e["scale"][0] for e in enc])[:, None]
    offset = torch.tensor([e["offset"][0] for e in enc])[:, None]
    codes = ((split(test) / scale).round() - offset).clamp(0, 2**bits - 1)
    return ((codes + offset) * scale).flatten(-2), scale.numel()


@torch.no_grad()
def keys(peak):
    torch.manual_seed(42)
    # 只使用真实的共享 q_norm、k_norm 和成对均衡方法，跳过投影。
    layer = StaticQwen3Layer(hidden_size=128, num_heads=1, num_kv_heads=1,
                             intermediate_size=128, head_dim=128).eval()
    layer.k_norm.weight[50] = peak
    calib = torch.randn(16, 8, 64, 128)
    test = torch.randn(1, 8, 64, 128)
    query = torch.randn(1, 8, 1, 128)
    pos = compute_rope_cos_sin(torch.arange(64))
    next_pos = compute_rope_cos_sin(torch.tensor([64]))

    def features():
        return (apply_rope(layer.k_norm(calib), *pos), apply_rope(layer.k_norm(test), *pos),
                apply_rope(layer.q_norm(query), *next_pos))

    def scores(q, k):
        return (q @ k.transpose(-1, -2)) / 128**0.5

    kc, k, q = features()
    ref = scores(q, k)
    print(f"\n合成历史 K [1,8,64,128]，k_norm[50]={peak:g}，独立校准集")
    print("模式 | 参数组数 | K 还原为零占比 | softmax 前分数 RMSE")

    def measure(name, width, bits):
        restored, count = quantize_k(kc, k, width, bits)
        rmse = (scores(q, restored) - ref).square().mean().sqrt()
        zeros = (restored == 0).float().mean()
        print(f"{name} | {count} | {zeros:.2%} | {rmse:.6f}")

    measure("K8 全张量", 128, 8)
    measure("K8 每16维", 16, 8)
    measure("C 每个 D", 1, 8)
    measure("B K16 全张量", 128, 16)

    layer.apply_rope_qk_norm_equalization()
    kc, k, q = features()
    torch.testing.assert_close(scores(q, k), ref, rtol=1e-5, atol=1e-5)
    measure("D 均衡后 K8 全张量", 128, 8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peak", type=float, default=65, help="把第 50 维设成 1 可移除异常值")
    args = parser.parse_args()
    torch.set_printoptions(precision=4, sci_mode=False)
    weights()
    keys(args.peak)
