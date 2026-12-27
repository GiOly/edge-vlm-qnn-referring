"""在仓库根目录执行 python -X utf8 learn/fold_scale.py。CPU 小实验，无需模型文件。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.common.qwen3_static_block import StaticQwen3Layer, apply_rope, compute_rope_cos_sin


def move_scale():
    # 已经过 RoPE。每行一个历史 token，列对应特征维。先按项目的 offset 约定去零点。
    q = torch.tensor([2., 3.])
    codes = torch.tensor([[132, 133], [130, 127]], dtype=torch.uint8)
    centered = codes.float() - 128
    s = torch.tensor([0.5, 2.])
    restored = centered * s
    print("1. 两个历史 token，省略 1/sqrt(d)")
    print("还原 K 后点积", (restored @ q).tolist())
    print("先把 Q 变成", (q * s).tolist(), "再点积", (centered @ (q * s)).tolist())
    torch.testing.assert_close(restored @ q, centered @ (q * s))

    # 每个 token 各有一个标量，沿列共享。同一行的标量可以放到该行点积之后。
    a = torch.tensor([0.5, 2.])
    expected = (centered * a[:, None]) @ q
    print("2. 改为逐 token 尺度，每行点积后再缩放", ((centered @ q) * a).tolist())
    print("误把逐 token 当逐特征维", (centered @ (q * a)).tolist())
    torch.testing.assert_close(expected, (centered @ q) * a)
    assert not torch.allclose(expected, centered @ (q * a))


def rotate():
    # 用 90 度方便手算。这里直接给 cos、sin，下一节使用项目的真实位置角。
    q = torch.tensor([1., 0.])
    cos, sin = torch.zeros(2), torch.ones(2)
    for s in (torch.tensor([2., 3.]), torch.tensor([2., 2.])):
        early = apply_rope(q * s, cos, sin)
        late = apply_rope(q, cos, sin) * s
        print(f"3. 尺度 {s.tolist()}，先缩放后旋转 {early.tolist()}，先旋转后缩放 {late.tolist()}")
        assert torch.equal(early, late) == bool(s[0] == s[1])


def fold_norm():
    # 单头，4 维，旋转对为 (0,2)、(1,3)。用不同位置的 Q 和 K 验证。
    layer = StaticQwen3Layer(hidden_size=4, num_heads=1, num_kv_heads=1,
                             head_dim=4, intermediate_size=8).eval()
    layer.k_norm.weight[0] = 64.
    xq = torch.tensor([[[[1., 2., -1., 3.]]]])
    xk = torch.tensor([[[[2., 1., 3., 1.], [1., -1., 2., 3.]]]])
    pos_q = compute_rope_cos_sin(torch.tensor([2]), head_dim=4)
    pos_k = compute_rope_cos_sin(torch.tensor([0, 1]), head_dim=4)

    def features():
        return (apply_rope(layer.q_norm(xq), *pos_q),
                apply_rope(layer.k_norm(xk), *pos_k))

    q, k = features()
    old_q_weight = layer.q_norm.weight.clone()
    layer.apply_rope_qk_norm_equalization()
    c = layer.q_norm.weight / old_q_weight
    q1, k1 = features()
    torch.testing.assert_close(q1, q * c)
    torch.testing.assert_close(k1, k / c)
    scores = q @ k.transpose(-1, -2)
    folded = q1 @ k1.transpose(-1, -2)
    torch.testing.assert_close(scores, folded)
    print("4. 项目实际均衡系数", c.tolist(), "浮点点积最大差", (scores-folded).abs().max().item())

    # 仅为展示等价关系，指定均衡后的对称量化步长。没有对 Q 做额外舍入。
    s0 = 0.125
    codes1 = (k1 / s0).round().clamp(-127, 127)
    codes2 = (k / (s0 * c)).round().clamp(-127, 127)
    torch.testing.assert_close(codes1, codes2)
    a = q1 @ (codes1 * s0).transpose(-1, -2)
    b = q @ (codes2 * (s0 * c)).transpose(-1, -2)
    torch.testing.assert_close(a, b)
    print("5. 均衡后统一步长", s0, "对应原 K 的逐维有效步长", (s0 * c).tolist())
    print("两种写法的点积最大差", (a-b).abs().max().item(),
          "与未量化点积最大差", (a-scores).abs().max().item())


if __name__ == "__main__":
    with torch.no_grad():
        move_scale()
        rotate()
        fold_norm()
