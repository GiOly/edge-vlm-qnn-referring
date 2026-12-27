"""在仓库根目录执行 python learn/edge_lab.py 1。输入均为合成数据，无需模型或手机。"""

import argparse
import json
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def boxes(args):
    from src.common.referring_utils import (
        build_referring_prompt, build_referring_target, compute_iou,
        parse_bbox_norm1000_detailed,
    )
    from src.referring_sot.vlm_sot_pipeline import norm1000_to_xywh_pixel

    query, gt = "the red car on the left", [100, 200, 500, 600]
    print(build_referring_prompt(query, "compact"))
    print("标注生成的训练答案", build_referring_target(query, gt, "compact"))
    print("假设原图为 1000×500，跟踪器使用像素 (x,y,w,h)")
    examples = ["[200,200,600,600]", "[700,200,900,600]", "[500,200,100,600]", "unknown"]
    for raw in [args.box] if args.box is not None else examples:
        parsed = parse_bbox_norm1000_detailed(raw)
        box = parsed["bbox"]
        iou = compute_iou(gt, box) if box else 0.0
        pixel = norm1000_to_xywh_pixel(box, 1000, 500) if box else None
        print(f"{raw!r} → 严格有效={parsed['strict_valid']} 解析框={box}")
        print(f"  像素框={pixel}  IoU={iou:.3f}  命中={iou >= 0.5}")
    assert abs(compute_iou(gt, [200, 200, 600, 600]) - 0.6) < 1e-6


def vision(args):
    import torch
    from PIL import Image
    from src.common.referring_utils import compress_visual_tokens, preprocess_image

    pixels = preprocess_image(Image.new("RGB", (1000, 500), "red"))
    print("图像", list(pixels.shape), "归一化后的红色像素", pixels[0, :, 0, 0].tolist())
    # 用位置编号代替 ViT + mlp1 的输出，方便看清池化时哪些位置被平均。
    grid = torch.arange(256.0).reshape(1, 256, 1).expand(-1, -1, 2048)
    for budget in (256, 64):
        visual = compress_visual_tokens(grid, budget)
        # 只模拟图像前后各一个文本位置。-1 表示文本，0 表示图像占位。
        ids = torch.tensor([[-1] + [0] * budget + [-1]])
        embeds = torch.full((1, ids.size(1), 2048), -1.0)
        selected = ids == 0
        assert selected.sum() == visual.size(1)
        embeds[selected] = visual.reshape(-1, 2048)
        print(f"视觉 {list(visual.shape)} → 融合 {list(embeds.shape)}，前四项首通道 {embeds[0,:4,0].tolist()}")
        assert embeds[0, 1, 0] == (0 if budget == 256 else 8.5)


def tiny_layer():
    from src.common.qwen3_static_block import StaticQwen3Layer

    return StaticQwen3Layer(hidden_size=32, num_heads=4, num_kv_heads=2, head_dim=8,
                            intermediate_size=64, return_new_kv_only=True,
                            use_conv1x1_proj=True).eval()


def kv(args):
    import torch
    from src.common.qwen3_static_block import compute_rope_cos_sin
    from src.qnn_deploy.export_plkv_llm import build_decode_mask, build_prefill_mask

    # 同一个随机层、相同的四个输入。比较整段前向与前三个位置预填充后再走一步。
    layer = tiny_layer()
    x = torch.randn(1, 4, 32)
    empty = torch.zeros(1, 2, 0, 8)
    rope = compute_rope_cos_sin(torch.arange(4), head_dim=8)
    full, _, _ = layer(x, empty, empty, build_prefill_mask(0, 4, 4, 4), *rope)
    pre_mask = build_prefill_mask(0, 3, 4, 4)
    pre, k, v = layer(x, empty, empty, pre_mask, *rope)
    # 第四行是填充，不能缓存。这里用 x 的第 4 行充当填充值。
    dec_mask = build_decode_mask(3, 4)
    step, nk, nv = layer(x[:, 3:], k[:, :, :3], v[:, :, :3], dec_mask,
                         *(t[:, :, 3:] for t in rope))
    print("预填充 mask，0 可见，-100 屏蔽，末行输出丢弃\n", pre_mask[0, 0])
    print("单步 mask", dec_mask[0, 0].tolist(), "新增 K/V", list(nk.shape), list(nv.shape))
    print("末位置最大绝对差", (full[:, 3:] - step).abs().max().item())
    torch.testing.assert_close(pre[:, :3], full[:, :3])
    torch.testing.assert_close(step, full[:, 3:])
    size = 2 * 28 * 8 * 128
    print(f"项目尺寸下，仅普通 INT8 KV 有效载荷每位置 {size // 1024} KiB，"
          f"{args.tokens} 个位置 {size * args.tokens / 2**20:.3f} MiB")


def quant(args):
    import torch
    from src.quantization.quantize_awq_mixed import quantize_weight, search_awq_group_scales

    w = torch.randn(16, 256) * 0.1
    x = torch.randn(128, 256)
    x[:, :4] *= 20
    result = search_awq_group_scales([w], x.abs().mean(0), act_samples=x)
    print("搜索目标", result["objective"], "选中的 alpha", result["best_alpha"])
    print("在同一组权重上，比较不同输入分布下的输出 MSE")
    test = torch.randn_like(x)
    test[:, -4:] *= 20
    for name, wq in [("W4 LPBQ", quantize_weight(w)), ("W4 LPBQ + AWQ", result["weights_q"][0]),
                     ("W8 per-row", quantize_weight(w, bits=8))]:
        errors = [((a @ w.T - a @ wq.T) ** 2).mean().item() for a in (x, test)]
        print(f"{name:16} 校准集 {errors[0]:.6f}   大激活换通道后 {errors[1]:.6f}")
    assert result["best_mse"] <= result["base_mse"]


def rope(args):
    import torch
    from src.common.qwen3_static_block import apply_rope, compute_rope_cos_sin
    from src.qnn_deploy.compile_qnn_sm8850 import _make_asym_v1_encoding

    layer = tiny_layer()
    layer.k_norm.weight[0] = 64
    q, k = torch.randn(2, 1, 1, 6, 8)
    angles = compute_rope_cos_sin(torch.arange(6), head_dim=8)

    def scores():
        qr = apply_rope(layer.q_norm(q), *angles)
        kr = apply_rope(layer.k_norm(k), *angles)
        return qr @ kr.transpose(-1, -2), qr, kr

    before, q0, k0 = scores()
    info = layer.apply_rope_qk_norm_equalization()
    after, q1, k1 = scores()
    print("成对缩放系数", layer.q_norm.weight.tolist(), "最大系数", info["max_c"])
    print("成对缩放后 QK 点积最大绝对差", (before - after).abs().max().item())
    torch.testing.assert_close(before, after, atol=1e-4, rtol=1e-5)
    # 前五个位置提供历史 K，最后一个位置提供查询。用本样本极值代替真实校准集。
    for name, query, key, bits in [("原始", q0, k0, 8), ("均衡", q1, k1, 8), ("原始", q0, k0, 16)]:
        past = key[:, :, :-1]
        enc = _make_asym_v1_encoding("pk_0", float(past.min()), float(past.max()), bits)
        scale, offset = enc["scale"][0], enc["offset"][0]
        code = (torch.round(past / scale) - offset).clamp(0, 2**bits - 1)
        restored = (code + offset) * scale
        zeros = (restored == 0).float().mean()
        approx = query[:, :, -1:] @ restored.transpose(-1, -2)
        mse = (approx - before[:, :, -1:, :-1]).square().mean()
        print(f"{name} K{bits} 步长 {scale:.6f}，还原为零占比 {zeros:.1%}，点积 MSE {mse:.6g}")
    # 反例：取消位置 4 的缩放，让位置 0 和 4 的系数不同。
    layer.q_norm.weight[4] = layer.k_norm.weight[4] = 1
    broken, _, _ = scores()
    print("拆散旋转对后 QK 点积最大绝对差", (before - broken).abs().max().item())
    assert not torch.allclose(before, broken)


def overrides(args):
    """导出一个真实的缩小版解码层，逐项检查 QNN 所需的 JSON，不调用厂商工具。"""
    import onnx
    import onnxruntime as ort
    import torch
    from src.common.qwen3_static_block import StaticQwen3Layer, compute_rope_cos_sin
    from src.qnn_deploy.compile_qnn_sm8850 import build_plkv_overrides
    from src.qnn_deploy.export_plkv_llm import build_decode_mask
    from src.quantization.quantize_awq_mixed import quantize_weight, search_awq_group_scales

    class Shard(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # 维持 /layers.0/... 的命名，让编译脚本能匹配敏感层。
            layer = StaticQwen3Layer(hidden_size=256, num_heads=4, num_kv_heads=2,
                                     head_dim=64, intermediate_size=192 if args.unaligned else 256,
                                     return_new_kv_only=True, use_conv1x1_proj=True)
            self.layers = torch.nn.ModuleList([layer])

        def forward(self, h, mask, cos, sin, bk, bv, pk, pv):
            return self.layers[0](h, pk, pv, mask, cos, sin, bk, bv)

    model = Shard().eval()
    names = ["hidden_states", "attention_mask", "rope_cos", "rope_sin",
             "bos_k_0", "bos_v_0", "pk_0", "pv_0"]
    inputs = (torch.randn(1, 1, 256), build_decode_mask(3, 4),
              *compute_rope_cos_sin(torch.tensor([3]), head_dim=64),
              torch.randn(1, 2, 1, 64), torch.randn(1, 2, 1, 64),
              torch.randn(1, 2, 2, 64), torch.randn(1, 2, 2, 64))
    ref = model(*inputs)
    layer = model.layers[0]
    x = torch.randn(128, 256)
    x[:, :4] *= 20
    scales = search_awq_group_scales([p.weight for p in (layer.q_proj, layer.k_proj, layer.v_proj)],
                                     x.abs().mean(0), act_samples=x)["best_scales"]
    print("AWQ 折叠", layer.apply_awq_scale_folding(attn_scales=scales))
    torch.testing.assert_close(model(*inputs), ref)

    output = nullcontext(tempfile.mkdtemp(prefix="edge-lab-")) if args.keep else tempfile.TemporaryDirectory()
    with output as tmp:
        folder = Path(tmp)
        if args.keep:
            print("保留实验文件", folder)
        graph, config = folder / "decode.onnx", folder / "overrides.json"
        torch.onnx.export(model, inputs, str(graph), opset_version=17, dynamo=False,
                          input_names=names, output_names=["hidden_out", "nk_0", "nv_0"])
        onnx.checker.check_model(str(graph))
        session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
        outputs = session.run(None, {name: v.numpy() for name, v in zip(names, inputs)})
        for name, expected, actual in zip(("hidden_out", "nk_0", "nv_0"), ref, outputs):
            actual = torch.from_numpy(actual)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
            print(f"{name} 对折叠前 PyTorch 的最大绝对误差 {(actual-expected).abs().max():.2e}")
        meta = build_plkv_overrides(
            graph, config, shard_idx=0, layer_indices=[0], is_decode=True,
            layer_kv_ranges=[{"k": [-5, 5], "v": [-2, 2]}], embed_range=[-3, 3],
            decoupled_bos_kv=True, layer_bos_kv_ranges=[{"k": [-30, 30], "v": [-15, 15]}],
            sensitive_layer_names={"model.layers.0.self_attn.o_proj"},
            k16_layers={0} if args.k16 else set())
        payload = json.loads(config.read_text(encoding="utf-8"))
        params = {p["name"]: p for p in payload["param_encodings"]}
        acts = {a["name"]: a for a in payload["activation_encodings"]}
        count = 0
        for node in onnx.load(str(graph)).graph.node:
            if node.op_type != "Conv":
                continue
            p = params[node.input[1]]
            count += p["enc_type"] == "LPBQ"
            print(node.name, p["enc_type"], "W" + str(p.get("compressed_bw", p["bw"])))
            if "/q_proj/" in node.name:
                # 只从 JSON 恢复步长，用折叠后权重重建 W4，再与项目的伪量化路径交叉检查。
                w = layer.q_proj.weight
                channel = torch.tensor(p["scale"])[:, None]
                blocks = torch.tensor(p["per_block_int_scale"]).reshape(len(w), -1)
                step = (channel * blocks).repeat_interleave(p["block_size"], dim=1)
                recon = torch.round(w / step).clamp(-8, 7) * step
                torch.testing.assert_close(recon, quantize_weight(w))
                print("  首行 S、k、有效步长", channel[0].item(), blocks[0].tolist(), (channel * blocks)[0].tolist())
        print("汇总中 W4 LPBQ 数量", meta["w4_lpbq_overrides"], "逐项核验 LPBQ 数量", count)
        assert meta["w8_matmul_overrides"] == 1 and count == (5 if args.unaligned else 6)
        for key in ("bos_k_0", "pk_0", "nk_0", "pv_0", "nv_0"):
            a = acts[key]
            print(f"{key:8} {a['bw']:2} bit  scale={a['scale'][0]:.7f}  offset={a['offset'][0]}")
        for past, new in (("pk_0", "nk_0"), ("pv_0", "nv_0")):
            assert all(acts[past][k] == acts[new][k] for k in ("scale", "offset", "bw"))
        assert acts["pk_0"]["bw"] == (16 if args.k16 else 8)
        assert acts["pv_0"]["bw"] == 8 and acts["bos_k_0"]["bw"] == 16


def system(args):
    from src.qnn_deploy.run_sm8850_e2e_benchmark import wilson_score_interval
    from src.referring_sot.vlm_sot_pipeline import compensate_vlm_box_motion, should_accept_vlm_update

    # 下列数字来自 README 的 LaSOT-100 表格，不是本机测试。
    for name, e2e, ttft, hits in [("Q8", 831.2, 365.0, 68), ("子头", 577.9, 312.8, 69)]:
        ci = wilson_score_interval(hits, 100)
        print(f"{name} 首 token 后 {e2e-ttft:.1f} ms，Acc@0.5 的 95% Wilson 区间 "
              f"[{ci['ci_low']:.1%}, {ci['ci_high']:.1%}]")
    print("模拟跟踪器右移 200 像素，VLM 迟到，比较两段历史置信度")
    old, now = [100, 100, 80, 80], [300, 100, 80, 80]
    for conf in (0.9, 0.2):
        box, info = compensate_vlm_box_motion(old, old, now, 640, 480, [conf])
        ok, why = should_accept_vlm_update(box, now, "periodic", 0.95, 640, 480)
        print(f"历史置信度 {conf}，补偿={info['motion_applied']}，候选框={box}，采纳={ok} ({why})")
        assert ok == (conf == 0.9)


if __name__ == "__main__":
    labs = {"1": boxes, "2": vision, "3": kv, "4": quant, "5": rope, "6": overrides, "7": system}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=[*labs, "all"], nargs="?", default="1")
    parser.add_argument("--box", help="实验 1 自定义输出，例如 '[100,200,500,600]'")
    parser.add_argument("--tokens", type=int, default=512, help="实验 3 估算 KV 容量的位置数")
    parser.add_argument("--k16", action="store_true", help="实验 6 提高第 0 层普通 Key 位宽")
    parser.add_argument("--unaligned", action="store_true", help="实验 6 让 down_proj 的输入宽度变成 192")
    parser.add_argument("--keep", action="store_true", help="实验 6 在独立临时目录保留 ONNX 和 JSON")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens 必须为正整数")
    import torch

    with torch.no_grad():
        for number, run in labs.items():
            if args.lab in (number, "all"):
                print(f"\n实验 {number} · {run.__name__}")
                torch.manual_seed(42)
                run(args)
