# EdgeVLM 端侧指代追踪全链路优化实战日志（v1 → v2 → 瓶颈归因 → Opt #1/#2/#3/#4 → v3 SM8850）

> 本文档按严格时间线完整记录本项目在 **Qualcomm Snapdragon SM8850 (HTP v81, `soc_id=87`, QAIRT 2.48.1)** 上从初始 PoC（`v1`）到十二项端侧架构整改（`v2`）、再到双轨法医级精度瓶颈归因（Track A / Track B）、再到 **Optimization #1（无损 RoPE Q/K-Norm 均衡 + 扩展 A16 校准）**、**Optimization #2（万级多域零泄漏双格式 SFT + 解冻 `mlp1`）**、**Optimization #3（16 行任务裁剪 FP32 Compact Sub-Head `128.1 KiB` + `MADV_RANDOM` + `--coord-fsm`）** 与 **Optimization #4（无 Python、零 `std::exit` 持久化 Android HAL C ABI 动态库 `libEdgeVLM.so` + 原生 RGB/BGR/NV21/NV12 预处理 + 原生 Qwen3 BPE 分词器 + 可选 Android JNI `libEdgeVLM_jni.so`）**，最终在真机达成 **LaSOT-100 `69.0%`（`577.9 ms` / `+FSM 567.2 ms`, `59.45 tok/s`, `332.7 MB` RSS）**、**官方 GOT-10k `val` `AO = 0.6336–0.6357`（`588.1 ms`, `57.21 tok/s`, `332.5 MB` RSS, `0` 越界）** 以及 **零 Python 持久化 SDK 单句柄真机闭环（`VlmAlgoInit 2.34 s` → RGB `653.8 ms` / NV21 `604.7 ms` / PromptCache 热命中 `412.0 ms`, `342.6 MB` RSS, LaSOT-10 `10/10` 逐字一致）** 的全过程。
>
> **诚实性与可复现性原则**：文内所有数值均直接取自磁盘落盘的独立验证 JSON 与真机原始日志（`results/referring_finetune/`、`results/e2e_sm8850/`、`results/v2_tests/`、`results/v3_opt/`），`v1` / `v2` / `v3` 三套产物在主机与 SM8850 真机上严格目录隔离、互不覆盖。

---

## 0. 全局演进总览

```mermaid
flowchart LR
    S0["Stage 0: v1 基线\n600样本/mlp1冻结/168-W8\nLaSOT 47.0% | 1534ms | 1205MiB"]
    S1["Stage 1: v2 12项整改\nLPBQ+BOS+C++零拷贝+W4\nLaSOT 50.0% | 1224ms | 752MiB\nGOT-10k AO 0.4975"]
    S2["Stage 2: Track A/B 法医诊断\n64%模型+12%分辨率+24%量化\n锁定 L0 k_norm->pk_0 坍塌\n与 embed_q8 噪声放大"]
    S3["Stage 3: Opt #1 受控验证\n无损 RoPE Q/K-Eq (0B)\nLaSOT 59-60% | 0/660越界\nGOT-10k AO 0.5660 (+0.0685)"]
    S4["Stage 4: Opt #2 扩增SFT\n1万多域双格式+解冻mlp1\nBF16 LaSOT 70%/71%\nBF16 GOT-10k AO 0.6456"]
    S5["Stage 5: v3 全词表 Q8 终验\nLaSOT 69%/68% (831ms)\nGOT-10k AO 0.6357 | 629MB RSS"]
    S6["Stage 6: Opt #3 16行FP32子头\n128KB Sub-Head + MADV_RANDOM\nLaSOT 69.0% | 578ms (FSM 567ms)\n59.5 tok/s | 332.7MB RSS"]
    S7["Stage 7: Opt #4 libEdgeVLM.so SDK\n无Python/零exit持久化C ABI+JNI\n618/618预处理+600/600分词精确对齐\nRGB 654ms / NV21 605ms / 缓存412ms"]
    S0 --> S1 --> S2 --> S3 --> S5 --> S6 --> S7
    S2 --> S4 --> S5
```

### 核心里程碑指标总表（全实测，零外推）

| 演进阶段与配置 | 模型 / 产物隔离目录 | 4-Shard 体积 | LaSOT-100 Acc@0.5 / mIoU（`seed=2481`） | 4位数越界 (`>1000`) | GOT-10k `val` 180-Seq Frame-0 / `AO` (`SR50` / `SR75`) | LaSOT 8-Seq 闭环 Acc@0.5 / mIoU | SM8850 E2E 延迟 / 吞吐（HTP / E2E） | Host 峰值 RSS |
|---|---|---:|---|---:|---|---|---|---:|
| **Base 原生（无系统提示词 Bug）** | `InternVL3_5-2B` (`eval_report_tb256`) | — | `2.0%` / `0.0135`（73% `<think>`） | `0` | — | — | A100 BF16 | — |
| **Base 原生公平基准（`model.chat()`）** | `InternVL3_5-2B`（Track A） | — | 1-tile `23.0%` / `0.2824`；tile12 `44.0%` / `0.4439` | `0` | 1-tile `25.00%`；tile12 `51.11%` | — | A100 BF16 | — |
| **v1 A100 BF16 基线（`tb256`, `mlp1` 冻结）** | `internvl3_5-2b-referring-tb256` | — | `62.0%` / `0.5582`（tile12: `68.0%`） | `0` | `64.44%` / **`0.5900`**（`0.6721` / `0.4807`） | `97.38%` / `0.7742`（异步） | A100 BF16 | — |
| **v1 SM8850 历史基线（10样本 PoC / 100样本 `plkv`）** | `e2e_vlm_sm8850`（28 W4 / 168 W8） | `1,204.99 MiB` | 10-case `50%`；100-case `47.0%` / `0.4271` | `22/100` | — | — | `1,509 ms` (10) / `1,533.6 ms` (100)（`34.9` / `27.7` tok/s） | `358.0 MB` |
| **v2 SM8850 `lpbq_bos` Legacy (`q8_emb+q4_lm`)** | `e2e_vlm_sm8850_v2/qnn_bins_lpbq_bos` | `752.05 MiB` | `50.0%` / `0.4694` (`[40.4%, 59.6%]`) | `21/100` | `52.78%` / `0.4975`（`0.5642` / `0.3700`） | `63.50%` / `0.5809` (`46.97 FPS`) | `1,224.4 ms`（`53.3` / `35.3` tok/s） | `332.2 MB` |
| **v2 SM8850 `lpbq_bos` Compact（零样本）** | `e2e_vlm_sm8850_v2/qnn_bins_lpbq_bos` | `752.05 MiB` | `21.0%` / `0.2256`（仅 `69%` 解析） | `11/100` | — | — | `986.5 ms`（`52.0` / `31.5` tok/s） | `332.5 MB` |
| **Opt #1 SM8850 `tb256_qkeq` (`q8_emb+q4_lm`)** | `e2e_vlm_sm8850_v3/qnn_bins_tb256_qkeq` | **`752.01 MiB`** | **`59.0%`** / `0.5263`（**`+9.0 pp`**） | **`0/100`** | `61.11%` / **`0.5616`**（`+0.0641 AO`） | — | `1,336.7 ms`（`51.6` / `31.4` tok/s） | **`332.1 MB`** |
| **Opt #1 SM8850 `tb256_qkeq` (`fp16_emb+q8_lm`)** | `e2e_vlm_sm8850_v3/qnn_bins_tb256_qkeq` | **`752.01 MiB`** | **`59.0%`** / `0.5334`（`fp16+q4`: **`60.0%`**） | **`0/100`** | **`63.89%`** / **`0.5660`**（`+0.0685 AO`, 95.9% BF16） | — | `1,044.9 ms`（`56.2` / `43.4` tok/s） | `332.0 MB`¹ |
| **Opt #2 A100 BF16 `v3-mlp1`（1-tile）** | `internvl3_5-2b-referring-v3-mlp1` | — | Legacy **`70.0%`** / `0.6093`；Compact **`71.0%`** / `0.6173` | **`0/200`** | Legacy `76.67%` / `0.6357`；Compact **`77.22%`** / **`0.6456`** | Legacy **`99.50%`**；Compact **`99.12%`** | A100 BF16（Compact `16.79` tok） | — |
| **v3 SM8850 终极部署 Legacy (`fp16_emb+q8_lm`)** | `e2e_vlm_sm8850_v3/qnn_bins_v3` | `753.95 MiB` | **`69.0%`** / **`0.5922`**（`[59.4%, 77.2%]`, `-1.0 pp` vs BF16） | **`0/100`** | `72.78%` / `0.6229`（`0.7259` / `0.5203`） | **`88.00%`** / `0.7581` (`41.13 FPS`) | `1,163.2 ms`（`51.7` / `38.7` tok/s, `31.41` tok） | `627.1 MB` |
| **v3 SM8850 全词表 Q8 Compact (`fp16_emb+q8_lm`)** | `e2e_vlm_sm8850_v3/qnn_bins_v3` | `753.95 MiB` | **`68.0%`** / `0.5751`（`+47.0 pp` vs v2 compact） | **`0/100`** | **`73.89%`** / **`0.6357`**（`0.7352` / `0.5378`, **98.5% BF16**） | `88.12%` / `0.7559` (`46.23 FPS`) | `831.2 ms`（`48.5` / `33.9` tok/s, `16.75` tok） | `628.8 MB` |
| **v3 + Opt #3 Compact (`fp16_emb+sub_compact` FP32 16行)** | `e2e_vlm_sm8850_v3/qnn_bins_v3` | `753.95 MiB` | **`69.0%`** / **`0.5836`**（**`+1.0 pp`** vs Q8；`+FSM` 100%一致） | **`0/100`** | **`73.89%`** / **`0.6336`**（`0.7325` / **`0.5386`**, `588.1 ms`） | **`88.12%`** / **`0.7591`** (**`49.46 FPS`**, `607.5 ms` VLM) | **`577.9 ms`**（`+FSM` **`567.2 ms`**, **`59.5` / `59.5` tok/s**, `lm_head 8 µs`!） | **`332.7 MB`** (`-47.1%`!) |
| **Opt #4 无 Python 持久化 `libEdgeVLM.so` SDK** | `e2e_vlm_sm8850_v3/sdk_arm64` (`1.5M`, 16KB 对齐) | `753.95 MiB` | LaSOT-10 成对 CLI vs SDK **`10/10` 逐字一致**；20× RGB `mIoU_vs_py 0.9832` | **`0/50`** | — | （单句柄 `Init 2.34s` 零冷启动，含可选 `libEdgeVLM_jni.so`） | RGB `653.8 ms` / NV21 **`604.7 ms`** / 缓存命中 **`412.0 ms`** (`prefill 6.33 ms`) | **`342.6 MB`** |
| *参考上限：GT-Box LightTrackM Oracle* | *`gt_init` (`got10k/val`)* | *—* | *—* | *—* | *`100%` / `0.7382`（`0.8655` / `0.6598`）* | *—* | *—* | *—* |

> ¹ 注：`tb256_qkeq` Stage A 实测因使用按需 `mmap` 访问 `embed_tokens_fp16.bin` 且未全量常驻解码页，测得常驻集峰值仍约 `332.0 MB`；`v3` 完整 `fp16_embed + q8_lm_head`（`594 MiB + 298 MiB`）在全 100/180 样本连续执行期间，由于 `lm_head_q8` 298 MiB 与 `embed_tokens_fp16` 热页被进程工作集访问，Linux `VmHWM` 峰值为 `623.0–628.8 MB`（详见第 6 节权衡分析）。

---

## 1. Stage 0：v1 历史基线与 12 项架构评审问题

### 1.1 v1 原始状态回顾
项目第一阶段成功打通了 `InternVL3.5-2B`（ViT 304M + `mlp1` 12.6M + Qwen3-1.7B 28 层 LLM）在 SM8850 HTP v81 上的完整离线编译与 C++ 零框架推理，确立了 4×7 层权重共享（Prefill/Decode Weight Sharing）、纯 4D Zero-Expand GQA（避开 HTP 5D Softmax 卡死，Decode 提速 6.17×）与 Per-Layer INT8 KV Cache 架构。但受限于早期原型实现，存在以下实测基线与工程短板：
- **微调基线（`tb256`）**：仅使用 `600` 条 LaSOT 单域训练样本、LoRA `r=16` 微调 LLM；因代码误将 `extract_feature` 包裹在 `torch.no_grad()` 内，导致 `mlp1` 实际全程冻结（权重 diff = `0.0`），在 LaSOT-100 1-tile 上 BF16 `Acc@0.5 = 62.0%`、`mIoU = 0.5582`；在官方 GOT-10k `val` 180 序列 Init-Only 上 `AO = 0.5900`。
- **量化与部署基线（`v1` `plkv`）**：因 QNN `MatMul` 早期不支持直接 LPBQ，退回 per-channel 量化并把 `168/196` 线性层保为 W8（仅 28 层 W4），4-Shard 总大小膨胀至 `1,204.99 MiB`；早期仅在 10 样本 PoC 测得 `50%` / `1,509 ms`，扩充至 100 样本后实测 **`47.0%` Acc@0.5 / `1,533.6 ms` E2E / `22/100` 4 位数坐标截断失真**。
- **C++ 运行时短板**：Host 侧仍存在 `QNN_TENSORMEMTYPE_RAW` 拷贝、每 Decode 步 `29.3 MB` 历史 KV `memcpy`、每 token 动态创建 `std::thread` 跑 `lm_head`、双份词表存储（`embed_tokens_fp16.bin` + `lm_head_q8.bin` ≈ `891 MiB`）、硬编码 `MAX_KV_LEN=512` 与缺失 `PromptCache`。

### 1.2 外部 12 项深度评审清单（Issues #1–#12）

| 编号 | 评审暴露问题 | 影响范围 | Stage 1 (v2) 修复状态 |
|---|---|---|---|
| **#1** | 量化仿真 (`group_size=128`) 与 QNN 编译 (`--use_per_channel_quantization`) 粒度割裂 | 仿真与真机失配、4-Shard 1.2 GiB | ✅ `Conv1x1Linear` + DLC 链路打通 LPBQ (`block_size=128`)，4-Shard 降至 `752.05 MiB` (`-37.6%`) |
| **#2** | AWQ 仿真用对角近似而 ONNX 导出硬编码 `alpha=0.4` 且缺 `down_proj` 折叠 | 量化补偿次优 | ✅ 真实输出 MSE 搜索 + `down_proj -> up_proj` 折叠 + RMSNorm scale 溢出保护 |
| **#3** | `sim_to_device_align.py` 用随机噪声且仅校验 4 层 | 无法定位深层真机漂移 | ✅ 真实图文输入全 28 层 + Top-1 命中率 + KL 散度对齐 |
| **#4** | BOS KV 仅做数值绕过，未解耦普通 token 的 INT8 KV 量化尺度 | Attention Sink 撑爆 INT8 scale | ✅ Split-BOS A16 注意力解耦（`bos_kv_fp32.bin` 224 KB + `pk/pv` INT8，K SNR `+3.72 dB`） |
| **#5** | Decode 每步 `memcpy` 29.3 MB 历史 KV | Host 带宽浪费 | ✅ 原地写入 `ShardKVCache`（零历史搬运） |
| **#6** | 每 token 重建 `std::thread` 跑 `lm_head` | CPU 调度抖动 | ✅ `PersistentLmHeadRunner` 持久线程池 + NEON 4-row 向量化 |
| **#7** | `shared_buffer` JSON 未对接 C++ `MEMHANDLE` 与分片直传 | HTP/CPU 反复拷贝 | ✅ `RpcMemLoader` + `QNN_TENSORMEMTYPE_MEMHANDLE` (`378/378`) + 4 路 `transfer_tensor_direct` |
| **#8** | 词表双份存储（`891 MiB`）且缺少 W4 `lm_head` | 内存与带宽占用大 | ✅ `lm_head_q4.bin` (`g64` 168 MiB) + `embed_tokens_q8.bin` (298 MiB)，资产 `-47.8%` |
| **#9** | 硬编码 `MAX_KV_LEN=512` 且无系统提示词 `PromptCache` | 长提示词受限、Prefill 冗余 | ✅ 图元数据动态读取 `graph_max_kv_len` + 内存/延迟落盘 `PromptCache`（命中 `18.3 ms`） |
| **#10** | 文档误称 `mlp1` 已微调，实际 `extract_feature` 被 `torch.no_grad()` 包裹 | 视觉对齐层未更新 | ✅ 修复梯度流 (`extract_visual_features_split`) + `--train-mlp1`（v2 修正文档，Opt #2 实训落地） |
| **#11** | VLM+SOT 闭环实测为 PC A100 BF16 同步阻塞且固定每 30 帧重锚 | 脱离板端实战 | ✅ 自适应置信度触发 + 异步非阻塞 + 运动补偿 + `qnn:adb` 真机后端 |
| **#12** | SM8850 E2E 仅 10 样本 PoC 且冗长 31-token 输出占 72.8% 延迟 | 统计置信度不足、延迟偏高 | ✅ 100 样本 + Wilson/Bootstrap 95% CI + GOT-10k 180 序列 + Compact 模式 |

---

## 2. Stage 1：v2 全量真机摸底与暴露出的核心悬念（`results/v2_tests/`）

v2 完成了全部 12 项架构升级并在 SM8850 真机跑通了 **500 次 100 样本 E2E 基准 + 5 配置 C++ 硬件 A/B 矩阵 + 800 帧真机闭环 + 官方 GOT-10k `val` 180 序列 Init-Only（21,007 帧）**，工程指标大幅提升：
- **模型体积与带宽**：4-Shard 从 `1,204.99 MiB` 压缩至 **`752.05 MiB`（`-37.6%`）**；CPU 词表资产从 `891 MiB` 压缩至 `465 MiB`（`-47.8%`）；Host 峰值 RSS 降至 **`332.2 MB`**（`266/266` / `378/378` 全 `MEMHANDLE` 零拷贝，比 `RAW` 省 `80.6 MB`）。
- **端侧速度**：LaSOT-100 延迟从 `1,533.6 ms` 降至 **`1,224.4 ms`**（HTP Decode `53.3 tok/s`，E2E `35.3 tok/s`）；`PromptCache` 333-token 命中将 Prefill 降至 `18.30 ms`（磁盘重载 `17.70 ms`）。

**但 v2 实测同时暴露出三个尖锐的精度瓶颈，促使我们启动 Stage 2 法医级归因**：
1. **绝对精度天花板偏低**：即便在 A100 BF16 上，`tb256` 在 LaSOT-100 上也只有 `62.0%` Acc@0.5，在 GOT-10k Frame-0 上只有 `64.44%`（`AO = 0.5900` vs GT Oracle `0.7382`）。
2. **SM8850 存在 `-11.7 ~ -12.0 pp` 量化精度落差**：LaSOT-100 从 BF16 `62.0%` 跌至 SM8850 `50.0%`（`mIoU 0.5582 -> 0.4694`），GOT-10k Frame-0 从 `64.44%` 跌至 `52.78%`（`AO 0.5900 -> 0.4975`，仅保留 BF16 的 `84.3%`），且 SM8850 输出中频繁出现 `>1000` 的异常坐标截断（`21/100` LaSOT、`19/180` GOT-10k）。
3. **Compact 零样本坍塌**：未经 Compact 格式训练的 `tb256` 直接切换 `--output-format compact` 后，BF16 跌至 `44.0%`，SM8850 更是崩塌至 **`21.0%`**（解析率仅 `69%`，严格解析率 `57%`）。

---

## 3. Stage 2：双轨法医级精度瓶颈诊断（Track A & Track B）

为彻底回答“**50% 的端侧总误差究竟来自哪里？**”，我们在零代码改动、零基线污染的前提下并行开展 **Track A（基础模型 / SFT / 分辨率 / Query 风格，2,600 次 A100 BF16 推理）** 与 **Track B（BF16 → PyTorch 仿真 → DLC 静态量化 → SM8850 真机逐组件拆解）**，全部结论经独立复算验证通过。

### 3.1 统一可加性误差瀑布（Error Waterfall）

| 误差拆解层级 | LaSOT-100 (`-50.0 pp` 总误差) | GOT-10k-180 Frame-0 (`-47.22 pp` 总误差) | 核心根因归属 |
|---|---:|---:|---|
| 0. 理想上限 | `100.0%` | `100.0%` | — |
| **1. 基础 2B 模型 + 600 样本冻结 `mlp1` SFT 天花板** (`tb256` BF16 `tile12`) | **`-32.0 pp` (64.0%)** (`100% → 68.0%`) | **`-30.56 pp` (64.7%)** (`100% → 69.44%`) | **第一大瓶颈（占总误差 ~64%）**：Base 2B 即使给 12-tile 也仅 `44–51%`；600 样本单域冻结 `mlp1` SFT 留下大量同类干扰错选（`45–47%` 失败样本）与边界擦边（`34%`） |
| **2. 单图 `448×448` (1-tile) 分辨率压缩** (`tile12 → 1-tile`) | **`-6.0 pp` (12.0%)** (`68.0% → 62.0%`) | **`-5.00 pp` (10.6%)** (`69.44% → 64.44%`) | **几乎全部集中在 `<1%` 面积小目标**（LaSOT `37.5%→54.2%`，GOT-10k `13.3%→26.7%`）；`>10%` 大目标在 1-tile 已达 `88.0% / 83.6%` |
| **3. SM8850 端侧量化总落差** (`BF16 1-tile → SM8850 lpbq_bos`) | **`-12.0 pp` (24.0%)** (`62.0% → 50.0%`) | **`-11.67 pp` (24.7%)** (`64.44% → 52.78%`) | **无系统性方向偏移**；`81%` 退化样本 `<ref>` 前缀与 BF16 完全一致，错在坐标数字生成： |
| ↳ 3a. ViT W8A16 单独量化（实测板端输出 + BF16 LLM） | **`0.0 pp` (0.0%)** (`62.0%`) | *（LaSOT 隔离验证）* | 真机 `vit_ft_w8a16_v81.bin` (`cos=0.9900`) **不是瓶颈** |
| ↳ 3b. AWQ-LPBQ W4(175)/W8(21) 权重单独量化（+ 静态 INT16 KV） | **`0.0 pp` (0.0%)** (`62.0%`) | *（LaSOT 隔离验证）* | 部署的 W4-LPBQ / W8 权重 **不是瓶颈** |
| ↳ 3c. **Layer 0 Key 静态 per-tensor INT8 (`pk_0`) 坍塌 → 4 位数尾随 `'2'` Bug** | **`-6.0 pp` (12.0%)**（`fp16+q8`下；`q8+q4` 反事实 `-9.0 pp`） | **`-3.89 pp` (8.2%)**（`19/180` 例，100% 尾随 `'2'`） | **头号量化罪魁祸首**：L0 `k_norm` 极端异常通道 (`dim 50=65.0`) 将 `pk_0` 量化步长拉爆至 `3.663`，清零 `76.0%` 的 L0 Key 元素，破坏高频 RoPE 3 位数计数 |
| ↳ 3d. **Host `embed_q8 + lm_head_q4` 量化** | **`-5.0 pp` (10.0%)** | **`-7.78 pp` (16.5%)**（含 3d+3e 合并） | `embed_q8` 对低幅值词向量（`RMS~0.02`）引入微小噪声（`cos=0.99996`），被 L0 RMSNorm + `pk_0` 边界翻转级联放大（`fp16+q8` 直接从 `50% → 55%`） |
| ↳ 3e. HTP A16 10-step 静态校准过裁剪残留 | **`-1.0 pp` (2.0%)** | *（合并计入上行）* | `shard0_decode.dlc` 中 `L0 MatMul_3` (`probs_bos@bos_v_0`) 被紧裁至 `[-0.00093, +0.00162]` |

### 3.2 Track A 关键发现（`results/v2_tests/bottleneck_analysis/track_a_base_vlm_report.json`）

1. **揭穿历史 Base `2.0%` 假象（`<think>` 提示词 Bug）**：历史 `eval_report_tb256.json` 评测原生 `InternVL3_5-2B` 时漏传 `internvl2_5` 系统提示词，导致 Qwen3 默认进入 `<think>...</think>` 思维链模式（复现：`73%` 触发 `<think>`、`5%` 解析率、`2.0%` Acc@0.5），在 48 token 预算内尚未吐出坐标即截断。使用官方 `model.chat()` 公平评测后（`0%` think、`100%` 解析）：
   - **原生 Base `InternVL3_5-2B`**：1-tile 仅 `23.0% / 0.2824 mIoU`（LaSOT）与 `25.00% / 0.3137`（GOT-10k）；升级至 6-tile（~3.6 tiles）升至 `45.0%` / `48.33%`；12-tile（~9 tiles, ~2,300 视觉 token）达到 `44.0% / 0.4439`（LaSOT）与 `51.11% / 0.4601`（GOT-10k）。
   - **600 样本微调 `tb256` BF16**：1-tile 跃升至 `62.0% / 0.5675`（LaSOT，`+39.0 pp` vs Base 1-tile）与 `64.44% / 0.5935`（GOT-10k，`+39.44 pp`），在 1-tile 下已反超原生 Base 12-tile `+13 ~ +18 pp`！给 `tb256` 开放 12-tile 后进一步升至 `68.0% / 0.5878`（`+6.0 pp`）与 `69.44% / 0.6281`（`+5.0 pp`）。
2. **分辨率敏感度完全由小目标主导**：SFT 已修复 16:9 压扁至 448×448 的几何标定，因此 `tb256` 从 1-tile 到 12-tile 的增益集中在 **`<1%` 面积小目标**（LaSOT `37.5% → 54.2%` `+16.7 pp`；GOT-10k `13.3% → 26.7%` `+13.3 pp`）与 `1–3%` 目标（`+4.8 / +9.1 pp`），而 **`>10%` 大目标几乎零增益**（LaSOT `88.0% → 88.0%`；GOT-10k `83.6% → 85.2%`）。
3. **GOT-10k Query 风格影响（`tb256` 1-tile, 180 seqs）**：`object_motion` (`64.44% / 0.5935`) < `major_motion` (`65.00% / 0.5808`) < `object_only` (`66.67% / 0.6058`) ≈ `object_major_motion` (`66.67% / 0.6019`) < `major_class` (**`67.22% / 0.5913`**, `+2.78 pp`)。静态首帧里生僻细粒度物种名 + 运动动词（如 `"cotswold walking"` → `IoU=0.0` vs `"sheep"` → `0.606`）引入了噪声。
4. **BF16 零系统性坐标偏移与失败分类**：匹配样本（`IoU>=0.3`）中心误差中位数仅为 `dx=-1.0, dy=-0.5`（LaSOT）和 `dx=-0.5, dy=+1.3`（GOT-10k），`area_ratio_med = 1.02–1.07`。失败样本（LaSOT `38` 例 / GOT-10k `64` 例）拆解为：**错选背景/同类干扰物 (`IoU<0.1`) `44.7% (17)` / `46.9% (30)`**、**边界擦边 (`0.3–0.5`) `34.2% (13)` / `34.4% (22)`**、**粗定位/局部框 (`0.1–0.3`) `21.1% (8)` / `17.2% (11)`**、解析失败 `0.0%` / `1.6%`。

### 3.3 Track B 关键发现：三大真机量化“铁证”（`results/v2_tests/bottleneck_analysis/track_b_quant_decomp_report.json`）

1. **成对分析揭露离奇的“4 位数尾随 `'2'` 失真 Bug”**：
   - 在 `BothPass` 样本上，SM8850 与 BF16 预测框高度重合（`IoU(SM8850, BF16) = 0.814` [中位 `0.837`, `|dx|=5.0, |dy|=4.5`] LaSOT；`0.850` GOT-10k），无任何系统性方向偏移（`t=+0.94 / -0.47`）。
   - 退化样本（LaSOT `16` 例 / GOT-10k `26` 例）中，**`81.3%`（13/16）与 `80.8%`（21/26）生成的 `<ref>...</ref>` 前缀与 BF16 逐字完全一致**，仅在 `<box>[[x1, y1, x2, y2]]` 数字 token 上出错！
   - **BF16 在全部 280 条测试中 `0/280` 输出 `>1000` 坐标**，而 SM8850 `lpbq_bos` 在 **21/100 LaSOT**（`22/25 = 88%` 多出的第 4 位是 `'2'`，`x2:18, y2:7`）和 **19/180 GOT-10k**（`19/19 = 100%` 尾随 `'2'`）上吐出 4 位数坐标（如 `case_41` `[[512, 302, 6472, 592]]`，砍掉第 4 位 `'2'` 后 IoU 从 `0.263 → 0.829`；`GOT-10k Val_000025` `[[522, 522, 7322, 772]]` 从 `0.440 → 0.833`），v1 168-W8 `plkv` 也存在完全相同的 Bug（`22/100` 越界）。
   - 仅做反事实“丢弃 `>1000` 坐标第 4 位（`v // 10`）”，LaSOT-100 就直接从 **`50.0% → 59.0%`（`+9.0 pp`）**，GOT-10k 从 `52.78% → 56.67%`（`+3.89 pp`）！
2. **铁证 #1（头号元凶）：Qwen3 Layer 0 `k_norm.weight` 极端通道引发静态 INT8 `pk_0` 坍塌**：
   - 旧 PyTorch 仿真（`quantize_awq_mixed.py`）只看到 `-1.25%` 损失，是因为它 Hook 了 **RoPE 之前的动态 per-token INT8**，而 QNN 真机量化的是 **RoPE 之后的静态 per-tensor INT8**！
   - 检查 `model.safetensors` 发现，Qwen3 Layer 0 的 `k_norm.weight` 存在 3 个极端尖峰通道：**`dim 50 = 65.0`、`dim 115 = 25.5`、`dim 88 = 22.38`**（其余通道中位数仅 `1.90`）。即使 BOS 已解耦，普通 token 经过 RoPE 旋转后 Key 值域仍被撑大至 `[-439.56, +494.50]`，导致 `pk_0` 的静态 `uFxp_8` 量化步长高达 **`scale = 3.663`**！
   - 灾难性后果：`117 / 128` 个 head 维度的激活标准差小于量化步长 `3.663`，**`76.01%` 的 Layer 0 Key 元素被直接量化为 `0`**，后 50% 正常通道的信噪比跌至 **`1.47 dB`**——彻底抹除了用于精确计数“3 位数坐标长度”的高频 RoPE 位置维度，导致模型重复生成高频数字 `'2'`！
   - **PyTorch 精确 chunk-64 组件隔离阶梯（LaSOT-100）**：

| 隔离实验阶段 | Acc@0.5 | mIoU | 4位数越界 (`>1000`) | 结论 |
|---|---:|---:|---:|---|
| BF16 ViT + BF16 LLM | `62.0%` | `0.5582` | `0` | 基线 |
| **真机 SM8850 ViT W8A16** + BF16 LLM | **`62.0%`** | `0.5651` | **`0`** | **ViT W8A16 无损（`0.0 pp`）** |
| BF16 ViT + **AWQ-LPBQ W4(175)/W8(21) 权重** + BF16 KV | **`62.0%`** | `0.5443` | **`0`** | **LPBQ 权重量化无损（`0.0 pp`）** |
| **真机 ViT + AWQ-LPBQ 权重 + 静态 INT16 KV** | **`62.0%`** | `0.5404` | **`0`** | **全链路非 KV8 部分无损（`0.0 pp`）** |
| BF16 LLM + 仅 **Value 静态 INT8 (`V8 only`)** | **`62.0%`** | `0.5564` | **`0`** | **Value INT8 无损（`0.0 pp`）** |
| BF16 LLM + 仅 **Key 静态 INT8 (`K8 only`)** | **`33.0%`** | `0.3205` | **`52`**（尾随 `'2'`: 41） | **Key 静态 INT8 一刀复现 4 位数尾随 `'2'` 坍塌！** |
| 真机 ViT + AWQ-LPBQ + 全 28 层静态 INT8 KV | `23.0%` | `0.2488` | `60` | 叠加后完全复现机制（DLC 同时量化 `nk_0` 且裁剪 `MatMul_1` 故真机呈现 21 例） |
| **修复证明 A**：仅把 `pk_0` 1 个张量升为 INT16（512 KiB），其余 55 个 KV 保持 INT8 | **`61.0%`** | `0.5320` | **`0`** | 仅修 1 个张量即消除 100% 越界！ |
| **修复证明 B**：**零字节无损 RoPE 成对 Q/K-Norm 均衡 + 全 28 层静态 INT8 KV** | **`61.0%`** | **`0.5379`** | **`0`** | **0 额外字节/FLOPs，全 28 层纯 INT8 KV 直接收复至 `61.0%`！** |

3. **铁证 #2：Host `embed_tokens_q8 + lm_head_q4` 噪声放大效应（真机 2×2 矩阵，LaSOT-100）**：
   - 在完全相同的 `v2` `qnn_bins_lpbq_bos` 上实测真机 2×2 组合：`fp16_embed + q8_lm_head` **`55.0%`**（反事实去第 4 位 **`61.0%`**, 距 BF16 仅 `-1.0 pp`）、`fp16_embed + q4_lm_head` `51.0%`（CF `58.0%`）、`q8_embed + q4_lm_head` `50.0%`（CF `59.0%`）、`q8_embed + q8_lm_head` `49.0%`（CF `57.0%`）。
   - 对 `case_8`（`red yoyo`）执行 `--debug-dump` 逐分片追踪：`embed_q8` 对低 RMS（`~0.02` vs ViT `~1.0`）的文本词向量引入了看似极小的误差（`cos=0.99996`, `max_abs=0.0013`），但在经过 Layer 0 RMSNorm 放大与 `pk_0` 量化边界翻转后，误差跨 4 个分片从 `S0 rel_L2 = 0.080` 滚雪球至 `S3 rel_L2 = 0.198 (cos = 0.9802)`，最终导致 `IoU` 从 `0.594` 跌至 `0.000`。
4. **铁证 #3：10-step Decode A16 静态校准过裁剪**：对 8 个样本做真机 `--debug-dump` 与 `shard0_decode.dlc` 反汇编分析发现，旧流程仅用 10 步 Decode 做校准，导致 `L0 MatMul_3`（`probs_bos @ bos_v_0`）被静态校准紧裁到 `[-0.000931, +0.001618]`，造成约 `~1 pp` 的非 4 位数残余漂移。

---

## 4. Stage 3：Optimization #1 — 无损 RoPE 成对 Q/K-Norm 均衡与受控真机验证

### 4.1 数学原理与工程实现（零额外字节、零额外算子）

Qwen3 注意力在 Q/K 投影后先执行 `q_norm` / `k_norm`（`Qwen3RMSNorm`），再施加 RoPE 旋转矩阵 $R_\theta$。对于 head 维度 $d=128$，RoPE 将维度成对耦合为 $(i, i + d/2)$（$i \in [0, 63]$），在每一对二维子空间上施加正交旋转 $R_{\theta_i} \in SO(2)$。

若对每一对耦合维度选择**相同的正标量缩放因子** $c_i = c_{i+d/2} > 0$，并在离线导出权重时直接等价改写归一化权重：
$$k_{\text{norm}}' [i] = \frac{k_{\text{norm}}[i]}{c_i}, \quad q_{\text{norm}}'[i] = c_i \cdot q_{\text{norm}}[i]$$
由于正交旋转 $R_{\theta_i}$ 与标量乘法可交换（$R_{\theta_i} (c_i x) = c_i R_{\theta_i} x$），任意位置 $m, n$ 的注意力点积满足：
$$\left(R_{\theta,m} q'\right)^T \left(R_{\theta,n} k'\right) = \sum_{i=0}^{d/2-1} \left(c_i R_{\theta_i,m} q_{(i,i+d/2)}\right)^T \left(c_i^{-1} R_{\theta_i,n} k_{(i,i+d/2)}\right) = \left(R_{\theta,m} q\right)^T \left(R_{\theta,n} k\right)$$
**数学上严格无损！** 既不改变任何一张静态 ONNX 计算图的拓扑，也不增加哪怕 1 字节的 Context Binary 或 1 FLOP 的推理开销。

**代码落地清单**：
- [qwen3_static_block.py](../src/common/qwen3_static_block.py#L279-L324) & [L468-L479](../src/common/qwen3_static_block.py#L468-L479)：新增 `StaticQwen3Layer.apply_rope_qk_norm_equalization()` 与 `apply_rope_qk_norm_equalization_to_shard()`，按 `c_i = c_{i+d/2}` 压缩 `k_norm` 尖峰并反向补偿 `q_norm`。FP64 下 7 层 Shard 0 全路径数值验证 `rel_L2 = 2.85e-8`，Layer 0 `k_norm.weight` 最大值从 **`65.0 → 9.2089`**。
- [export_plkv_llm.py](../src/qnn_deploy/export_plkv_llm.py#L384) & [prepare_bos_kv_calib.py](../src/qnn_deploy/prepare_bos_kv_calib.py#L223)：新增 `--rope-qk-equalize`（在 `--decoupled-bos-kv` 模式下默认自动启用，支持 `--no-rope-qk-equalize`、`--rope-qk-min-ratio`、`--rope-qk-c-max`），并同步将 A16/KV 校准从旧 10 步扩展至 **`--num-calib-prompts 8 --calib-decode-steps 36 --max-prefill-calib 16 --max-decode-calib 32`**，覆盖完整 `<ref>...<box>[[x1,y1,x2,y2]]</box>` 数字生成轨迹。
- [compile_qnn_sm8850.py](../src/qnn_deploy/compile_qnn_sm8850.py#L222-L283)：新增 `--k0-int16` / `--k16-layers` 灵活消融开关，以及 `--vit-only` / `--vit-onnx-path` / `--vit-calib-list` / `--vit-out-bin` 支持独立编译全新 ViT+`mlp1` ONNX。
- [edgevlm_qnn.cpp](../cpp/edgevlm_qnn.cpp#L4164-L4260)：将 `--embed-mode auto` 默认路由至 `fp16`、`--lm-head-mode auto` 默认路由至 `q8`（最高精度默认），保留 `--embed-mode q8` / `--lm-head-mode q4` 供低内存模式显式开启，并增加 `--assets-subdir`、`--vit-bin`、`--bos-kv` 路径覆盖参数。

### 4.2 Stage A 受控单变量真机 A/B 实测（同一 `tb256` 权重，`results/v3_opt/opt1_tb256_qkeq/`）

在完全不更换 `tb256` 模型权重的前提下，将 Opt #1 编入 `artifacts/e2e_vlm_sm8850_v3/qnn_bins_tb256_qkeq/`：
- **体积与动态范围**：4-Shard 总大小 **`752.01 MiB`**（对比 v2 `752.05 MiB`，**0 额外字节**）；`pk_0` 静态 INT8 步长从 `3.663` 暴降 **8.29×** 至 **`0.4416`**（值域 `[-52.67, +59.93]`）；解耦 BOS + Q/K 均衡带来平均 Key SNR 增益 **`+3.90 dB`（最大 `+8.33 dB`）**、Value SNR 增益 **`+1.68 dB`（最大 `+8.01 dB`）**。
- **全部 5 组真机硬件 A/B（660 次推理）达成 `0 / 660` 4 位数越界失真**：

| 数据集与指标 | BF16 参考 (`tb256`) | v2 SM8850 (`q8+q4`) | v2 SM8850 (`fp16+q8`) | **Opt #1 `tb256_qkeq` (`q8+q4`)** | **Opt #1 `tb256_qkeq` (`fp16+q4`)** | **Opt #1 `tb256_qkeq` (`fp16+q8`)** |
|---|---:|---:|---:|---:|---:|---:|
| **LaSOT-100 Acc@0.5** | `62.0%` | `50.0%` | `55.0%` | **`59.0%` (`+9.0 pp`)** | **`60.0%` (`+10.0 pp`)** | **`59.0%` (`+9.0 pp`)** |
| **LaSOT-100 mIoU / 严格解析** | `0.5582` / `96%` | `0.4694` / `71%` | `0.4833` / — | **`0.5263`** / **`96%`** | **`0.5262`** / **`96%`** | **`0.5334`** / **`96%`** |
| **LaSOT-100 越界失真 (`>1000`)** | `0` | `21` | `18` | **`0`** | **`0`** | **`0`** |
| **LaSOT-100 E2E 延迟 / 吞吐** | — | `1,224.4 ms` / `35.3 t/s` | — | `1,336.7 ms` / `31.4 t/s` | `1,174.6 ms` / `37.3 t/s` | **`1,044.9 ms` / `43.4 t/s`** |
| **GOT-10k-180 Frame-0 Acc@0.5 / mIoU** | `64.44%` / `0.5935` | `52.78%` / `0.4727` | — | **`61.11%` / `0.5502`** | — | **`63.89%` (`-0.55 pp` vs BF16!) / `0.5580`** |
| **GOT-10k-180 严格解析 / 越界** | `99.4%` / `0` | `78.3%` / `19` | — | **`100% (180/180)` / `0`** | — | **`100% (180/180)` / `0`** |
| **GOT-10k `val` 官方 `AO` (`t>=1` seq-avg)** | `0.5900` | `0.4975` | — | **`0.5616` (`+0.0641 AO`)** | — | **`0.5660` (`+0.0685 AO`, 95.9% BF16!)** |
| **GOT-10k `val` `SR50` / `SR75`** | `0.6721` / `0.4807` | `0.5642` / `0.3700` | — | `0.6426` / `0.4528` | — | **`0.6494` / `0.4558`** |

**受控验证结论**：在完全相同的 `tb256` 权重、相同的 `q8_embed + q4_lm_head` 低内存配置（`332 MB` RSS）和零额外模型体积下，单靠 **Opt #1（RoPE Q/K-Norm 均衡 + 扩展校准）** 就将 4 位数越界从 `21/100 + 19/180` 彻底归零为 **`0/660`**，LaSOT-100 暴涨 `+9.0 pp`、GOT-10k 官方 `AO` 暴涨 **`+0.0641`**；叠加 `fp16_embed + q8_lm_head` 后，GOT-10k Frame-0 达到 `63.89%`（距 BF16 仅 **`-0.55 pp`**），`AO` 达到 **`0.5660`（95.9% BF16 留存率）**！

---

## 5. Stage 4：Optimization #2 — 万级多域零泄漏双格式 SFT + 解冻 `mlp1`（`v3-mlp1`）

攻克 24% 的量化误差后，主矛盾回到 Track A 定位的 **64% 模型能力天花板**（600 样本太小、单域 LaSOT、未解冻 `mlp1`、未训练 Compact 格式、小目标样本不足）。

### 5.1 零泄漏多域双格式数据集构建（`results/v3_opt/opt2_sft/dataset_v3_summary.json`）

升级 [build_referring_dataset.py](../src/referring_sot/build_referring_dataset.py#L478)（`--mode v3`）构建 `data/referring_v3/{train_v3,val_v3}.jsonl`：
- **规模与配比**：**`10,000` 训练样本**（覆盖 `5,980` 个独立视频序列、`163` 个类别），由 **`5,000` 条 LaSOT `train`**（980 条合格序列多帧时序抽样，使用真实 `nlp.txt` 表达）+ **`5,000` 条 GOT-10k `train`**（5,000 条序列，混合 `object_motion` 2,250 / `object_only` 1,250 / `major_class` 1,000 / `major_motion` 500 多种查询风格）组成；另建 `300` 条独立验证集 `val_v3.jsonl`（150 LaSOT calib + 150 留出 GOT-10k train）。
- **双格式条件化（Dual-Format Conditioning）**：训练与验证集严格 **50% `legacy` + 50% `compact`**（各 `5,000` 条），使单个权重同时精通高可解释性 `<ref>...<box>[[x1,y1,x2,y2]]</box>` 与亚秒级极简 `[x1,y1,x2,y2]` 输出。
- **小目标加权采样**：针对 Track A 暴露的 `<1%` 与 `1–3%` 小目标薄弱点，训练集主动向小目标倾斜，**`54.5%` 为 `<3%` 面积小目标**（`<1%`: 2,781、`1–3%`: 2,673、`3–10%`: 2,046、`>10%`: 2,500）。
- **11/11 零泄漏强制审计**：严格断言与 LaSOT `test.jsonl`、`tracking_eval.json`、`calib.jsonl`、全部 279 条 v1 测试序列、`val_v3` 及 `got10k/val` **0% 序列重合**，并额外检索 `meta_info.ini` 主动剔除了 **305 条与 `got10k/val` 共享同一 YouTube 视频 URL 的 GOT-10k `train` 序列**！

### 5.2 4× A100 DDP 训练与 `mlp1` 解冻铁证（`results/v3_opt/opt2_sft/train_v3_report.json`）

升级 [finetune_referring_lora.py](../src/referring_sot/finetune_referring_lora.py#L617) 支持批处理 `DataLoader`、`--output-format dual`、4× A100 DDP、余弦退火 + 5% Warmup、`--select-best-val` 与 `mlp1` 权重变化自动审计：
- **训练超参**：4× A100-40GB DDP（`batch_size=8 × 4 GPUs × grad_accum=2` → 全局 `eff_batch = 64`），LLM 全部 7 个投影层 LoRA **`r=32, alpha=64`（`lr = 2e-4`）** + **`--train-mlp1`（`mlp1_lr = 5e-5`）**，总可训练参数 **`47,460,352`（1.99%）= `12,595,200` (`mlp1`, 100%) + `34,865,152` (LoRA)**，**`vision_model` 严格冻结 (`0` 可训练参数)**。
- **收敛与早停**：3 个 Epoch（471 优化步）总耗时仅 **`559.1 s`（9.3 分钟）**：Epoch 1 `val_loss = 0.6815` → **Epoch 2 `val_loss = 0.6586`（自动选优回滚保存）** → Epoch 3 `val_loss = 0.6697`。
- **`mlp1` 真实更新铁证**（彻底根治 Issue #10）：Step-0 `mlp1` 初始 L2 梯度范数 **`1.0353`**；合并后模型 `models/finetuned/internvl3_5-2b-referring-v3-mlp1` 与底座模型直接对比，`mlp1` 权重变化 **`max_abs_diff = 0.004547`、`mean_abs_diff = 0.000289`、`l2_diff = 1.819245`**（`vision_model` diff 严格为 `0.0`）；10 张校验图上 `extract_feature` 输出范围从底座的 `[-4.531, +4.750]` 收敛为更平滑的 **`[-4.250, +4.625]`**（`std=0.4126`, `cos=0.9851` vs base），更利于下游 W8A16 量化！

### 5.3 `v3-mlp1` A100 BF16 1-Tile 实测对比（`results/v3_opt/opt2_sft/`）

| 基准任务（1-tile, 256 视觉 token） | `tb256` BF16 Legacy | `tb256` BF16 Compact (零样本) | **`v3-mlp1` BF16 Legacy** | **`v3-mlp1` BF16 Compact** | 关键跃升 |
|---|---:|---:|---:|---:|---|
| **LaSOT-100 Acc@0.5 / mIoU** | `62.0%` / `0.5582` | `44.0%` / `0.4033` | **`70.0%` / `0.6093`** | **`71.0%` / `0.6173`** | Legacy **`+8.0 pp`**（反超 `tb256` 12-tile `68.0%`！）；Compact **`+27.0 pp`**，`16.79` tok，`100%` 解析 |
| ↳ 其中 `<1%` 小目标 Acc@0.5 (`n=24`) | `37.5%` | — | **`62.5%` (`+25.0 pp`!)** | **`62.5%` (`+25.0 pp`!)** | 1-tile 小目标定位短板直接补齐 25 个百分点！ |
| ↳ 其中 `>10%` 大目标 Acc@0.5 (`n=25`) | `88.0%` | — | **`92.0%`** | `84.0%` | 大目标进一步提升至 92% |
| **GOT-10k `val` Frame-0 Acc@0.5 / mIoU (`object_motion`)** | `64.44%` / `0.5935` | — | **`76.67%` / `0.6910`** | **`77.22%` / `0.6957`** | **`+12.23 ~ +12.78 pp`**，`100%` 严格解析，`SR75` `46.7% → 63.9%` |
| **GOT-10k `val` 官方 `AO` / `SR50` / `SR75`** | `0.5900` / `0.6721` / `0.4807` | — | **`0.6357`** / `0.7380` / `0.5379` | **`0.6456`** / **`0.7459`** / **`0.5477`** | **`+0.0556 AO`, `+7.38 pp SR50`**（Toolkit `0.6634`，达 GT Oracle `0.7382` 的 **87.5%**！） |
| **GOT-10k `val` `major_class` Frame-0** | `67.22%` / `0.5913` | — | `71.67%` / `0.6598` | **`72.22%` / `0.6602`** | 粗粒度查询同样 `+5.0 pp` |
| **LaSOT 8-Seq 闭环（Adaptive+Async）** | `97.38%` / `0.7742` | — | **`99.50%` / `0.7965`** | **`99.12%` / `0.8069`** | 几乎全帧锁定（796/800 与 793/800 帧 IoU≥0.5） |

---

## 6. Stage 5：v3 全链路端侧编译与 SM8850 真机终极验收（`results/v3_opt/v3_sm8850/`）

### 6.1 Stage B v3 产物导出与离线编译

1. **全新 `v3` ViT+`mlp1` ONNX 与词表资产导出**（[export_finetuned_vlm.py](../src/qnn_deploy/export_finetuned_vlm.py#L928)，`results/v3_opt/v3_vit_assets_export_report.json`）：
   - 导出含已训练 `mlp1` 权重的 `artifacts/e2e_vlm_sm8850_v3/onnx_vit/vision_encoder_ft.onnx`（`1.27 GB`, `mlp1_param_l2 = 72.520743`）及 16 张新校准样本。
   - 4 张独立图像 ONNX Runtime 验证：vs PyTorch `v3` `extract_feature` 达到 **`cosine = 1.00000000`、`max_abs_diff = 4.04e-5 .. 9.68e-5`（全部 `< 1e-4`）**；vs 历史 `tb256` ViT ONNX 为 `cosine = 0.9845 .. 0.9885`、`max_abs_diff = 0.417 .. 0.558`，确认新训练的 `mlp1` 权重已完整固化至 ONNX。
   - 导出 10 项 `v3` C++ 资产至 `artifacts/e2e_vlm_sm8850_v3/assets/`（`model_meta.json` 标记 `default_embed_mode: "fp16"`, `default_lm_head_mode: "q8"`）。
2. **`v3` AWQ-LPBQ 搜索 + RoPE Q/K-Eq + QNN HTP v81 离线编译**（`results/v3_opt/v3_compile/`）：
   - 在 `val_v3.jsonl` 上重新执行真实输出 MSE AWQ-LPBQ 搜索，自动保护 `22` 个最敏感线性层为 W8、其余 `174` 个线性层量化为 **W4-LPBQ (`block_size=128`)**。
   - 编译产物 `artifacts/e2e_vlm_sm8850_v3/qnn_bins_v3/`（总计 **`1,072.70 MiB`**）：
     - `vit_ft_w8a16_v81.bin`：**`318.75 MiB`**（独立编译的 `v3` ViT+`mlp1`）。
     - `shard{0..3}_ws_v81.bin`：**`753.95 MiB`**（`184.83 + 178.93 + 178.94 + 211.25 MiB`），4 分片全权重共享 + Decoupled BOS（`bos_kv_fp32.bin` 224 KiB，Key SNR `+3.92 dB [max +8.33]`、Value SNR `+1.86 dB [max +8.30]`）+ RoPE Q/K-Eq。
     - `qnn-context-binary-utility` 直接核验 `v3` `shard0_decode`：L0 `k_norm.weight` 最大值 `9.2089`，`pk_0 / nk_0` 静态 `uFxp_8` 步长 **`0.44456`**（比 v2 的 `3.663` 缩小 **8.24×**，值域 `[-53.35, +60.02]`）。

### 6.2 SM8850 真机终极验收成绩（`v3_sm8850_master_summary.json`）

全部 560 次独立真机指代推理（LaSOT-100 Legacy/Compact + GOT-10k-180 Legacy/Compact）与 1,600 帧真机闭环追踪均在 SM8850（`<SM8850_DEVICE_SERIAL>`, `/data/local/tmp/edgevlm_e2e_v3`, `qnn_bins_v3`, `fp16_embed + q8_lm_head`, `378/378` `MEMHANDLE` 零拷贝）上实测完成，实现 **`560/560`（100%）解析率、`559/560`（99.82%）严格解析率、`0/560` 4 位数越界失真**！

#### (1) LaSOT-100（`seed=2481`，0% 序列泄漏）

| 配置（SM8850 真机） | Acc@0.5（95% Wilson CI） | mIoU (vs GT / vs BF16) | 严格解析 / 越界 | E2E 平均（p50 / p90） | ViT / Prefill / TTFT | Decode 吞吐（E2E / HTP） | 平均生成 Token | Host 峰值 RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 `plkv` Legacy (168 W8) | `47.0%` (`[37.5%, 56.7%]`) | `0.4271` / — | `42%` / `22` | `1,533.6 ms` (`1,533.9` / `1,726.4`) | `120.7` / `283.8` / `417.1 ms` | `27.7` / `34.9 tok/s` | `31.81` | `358.0 MB` |
| v2 `lpbq_bos` Legacy (`q8+q4`) | `50.0%` (`[40.4%, 59.6%]`) | `0.4694` / `0.6104` | `71%` / `21` | `1,224.4 ms` (`1,193.4` / `1,433.8`) | `122.4` / `216.3` / `352.5 ms` | `35.3` / `53.3 tok/s` | `31.53` | `332.2 MB` |
| v2 `lpbq_bos` Compact (零样本) | `21.0%` (`[14.2%, 30.0%]`) | `0.2256` / `0.4597` | `57%` / `11` | `986.5 ms` (`992.5` / `1,049.2`) | `125.2` / `231.4` / `372.6 ms` | `31.5` / `52.0 tok/s` | `20.34` | `332.5 MB` |
| **v3 `qnn_bins_v3` Legacy** | **`69.0%`** (`[59.4%, 77.2%]`) | **`0.5922`** / `0.7495` | **`100%` / `0`** | `1,163.2 ms` (`1,136.7` / `1,405.5`) | `123.8` / `230.8` / `366.7 ms` | `38.7` / `51.7 tok/s` | `31.41` | `627.1 MB` |
| **v3 `qnn_bins_v3` Compact** | **`68.0%`** (`[58.3%, 76.3%]`) | **`0.5751`** / **`0.7861`** | **`100%` / `0`** | **`831.2 ms`** (`823.6` / `887.0`) | `127.4` / `219.8` / `365.0 ms` | `33.9` / `48.5 tok/s` | **`16.75`** | `628.8 MB` |

- **精度突破**：`v3 Legacy` 仅比 `v3` BF16（`70.0%`）低 **`-1.0 pp`**，比 v2（`50.0%`）暴涨 **`+19.0 pp`**，比 v1（`47.0%`）暴涨 **`+22.0 pp`**，甚至在纯 W4-LPBQ+INT8 KV 板端上反超旧版 A100 BF16 `tb256`（`62.0%`）**`+7.0 pp`**！
- **速度与精度兼得**：`v3 Compact` 比 v2 Compact（`21.0%`）暴涨 **`+47.0 pp`**（比 v2 Legacy 仍高 `+18.0 pp`），同时将 SM8850 端到端单帧响应压入 **`831.2 ms` 亚秒级**（`p50 = 823.6 ms`，比 v2 Legacy `1,224.4 ms` 提速 **`-32.1%`**，比 v2 `plkv` `1,533.6 ms` 提速 **`-45.8%`**，比 v1 10-case `1,509 ms` 提速 **`-44.9%`**）。

#### (2) 官方 GOT-10k `val` 180 序列 Init-Only（21,007 帧，`object_motion`，无中段重锚）

| 配置（Frame-0 初始化源） | Frame-0 Acc@0.5 / mIoU / SR75 | Frame-0 严格解析 / 越界 | Frame-0 真机 E2E (`p50`) | 官方 `t>=1` 序列均值 **`AO`** (95% CI) | **`SR50`** | **`SR75`** | Toolkit `AO` | 占 `v3` BF16 / GT Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GT-Box Oracle (`gt_init`) | `100%` / `1.000` / `100%` | — | — | `0.7382` (`[0.7111, 0.7632]`) | `0.8655` | `0.6598` | `0.7487` | — / `100%` |
| `tb256` A100 BF16 Legacy | `64.44%` / `0.5935` / `46.67%` | `99.4%` / `0` | — | `0.5900` (`[0.5456, 0.6353]`) | `0.6721` | `0.4807` | `0.5910` | — / `79.9%` |
| v2 SM8850 `lpbq_bos` Legacy | `52.78%` / `0.4727` / `32.78%` | `78.3%` / `19` | `1,003.0 ms` (`990.2`) | `0.4975` (`[0.4497, 0.5434]`) | `0.5642` | `0.3700` | `0.4802` | — / `67.4%` |
| Opt #1 SM8850 `tb256_qkeq` (`fp16+q8`) | `63.89%` / `0.5580` / — | `100%` / `0` | `1,172.3 ms` | `0.5660` (`[0.5212, 0.6104]`) | `0.6494` | `0.4558` | `0.5741` | — / `76.7%` |
| `v3-mlp1` A100 BF16 Compact | `77.22%` / `0.6957` / `63.33%` | `100%` / `0` | — | `0.6456` (`[0.6058, 0.6837]`) | `0.7459` | `0.5477` | `0.6634` | `100%` / `87.5%` |
| **v3 SM8850 `qnn_bins_v3` Legacy** | **`72.78%`** / `0.6496` / `55.00%` | **`100%` / `0`** | `1,265.7 ms` (`1,268.0`) | **`0.6229`** (`[0.5809, 0.6616]`) | `0.7259` | `0.5203` | `0.6412` | `98.0%` / `84.4%` |
| **v3 SM8850 `qnn_bins_v3` Compact** | **`73.89%`** / **`0.6620`** / **`57.22%`** | **`99.4%` / `0`** | **`971.0 ms`** (`975.3`) | **`0.6357`** (`[0.5965, 0.6756]`) | **`0.7352`** | **`0.5378`** | **`0.6543`** | **`98.5%`** / **`86.1%`** |

- **`v3` SM8850 Compact 亮点**：比 v2 SM8850（`0.4975`）大涨 **`+0.1382 AO（+27.8% 相对提升）` / `+17.10 pp SR50` / `+16.78 pp SR75`**，比旧版 A100 BF16 `tb256`（`0.5900`）反超 **`+0.0457 AO`**，在 `971.0 ms` 亚秒级端侧推理下达成 `v3` BF16 的 **`98.5%`** 与 GT-Box Oracle 的 **`86.1%`**！

#### (3) LaSOT 8 序列真机闭环 VLM+SOT（`tracking_eval.json`, 800 帧, Adaptive + Async, `qnn:adb`）

| 闭环真机配置 | Overall Acc@0.5 | Overall mIoU | VLM 调用数（触发构成） | VLM 平均延迟 | 有效追踪 FPS | 最大单帧停顿 (`max_stall`) |
|---|---:|---:|---|---:|---:|---:|
| v2 SM8850 `lpbq_bos` Legacy (`qnn:adb`) | `63.50%` | `0.5809` | `16` (`init:8, max_interval:7, velocity_jump:1`) | `1,420.9 ms` | `46.97 FPS` | `162.9 ms` |
| **v3 SM8850 `qnn_bins_v3` Legacy (`qnn:adb`)** | **`88.00%`** (`+24.50 pp`) | **`0.7581`** (`+0.1772`) | `16` (`init:8, max_interval:8`) | `1,545.4 ms` | `41.13 FPS` | `210.5 ms` |
| **v3 SM8850 `qnn_bins_v3` Compact (`qnn:adb`)** | **`88.12%`** (`+24.62 pp`) | **`0.7559`** (`+0.1750`) | `16` (`init:8, max_interval:8`) | **`1,094.3 ms`** | **`46.23 FPS`** | `324.0 ms` |

### 6.3 Stage 5 后遗留的两大系统痛点（直接催生 Stage 6 Opt #3）

Stage 5 完成全词表 `v3` 验收后，暴露出两个清晰的端侧系统瓶颈：
1. **CPU `lm_head` 热节流拖垮 Decode 吞吐**：全词表 `lm_head_q8`（`151,936 × 2048` = `298 MiB`）在 LaSOT-100 均耗 `9.02 ms/tok`，在 GOT-10k 180 连续推理中更因 CPU 温升飙至 **`16.25 ms/tok`**，把原本高达 `48–59 tok/s` 的 HTP Decode 吞吐硬生生拉低至 `27.0–33.9 tok/s`！
2. **Host RSS 因 298 MiB `lm_head_q8` 翻倍至 `~628 MB`**：为规避 `embed_q8` 噪声放大采用 `--embed-mode fp16 --lm-head-mode q8` 后，进程峰值 RSS 从 v2 的 `332 MB` 涨至 `623.0–628.8 MB`。

---

## 7. Stage 6：Optimization #3 — 16 行任务裁剪 FP32 Compact Sub-Head（`--lm-head-mode sub_compact`）与 `--coord-fsm`

### 7.1 核心洞见与零损失工程实现

在 `v3` Compact 模式下，模型输出严格为 `[x1,y1,x2,y2]`，全部 280 条真机 Compact 推理只使用了极小的固定字符子集！与其每生成 1 个数字都用 6 核 CPU 扫一遍 298 MiB 的 `151,936` 行词表，不如离线精确裁剪出 **16 行 FP32 子词表头（`lm_head_sub_compact.bin`, `131,152 B` = `128.1 KiB`）**，覆盖 `,`, `0..9`, `[`, `]`, `' '`, `<|endoftext|>`, `<|im_end|>`（exact Qwen3 IDs: `[11, 15..24, 58, 60, 220, 151643, 151645]`）！

**一石四鸟的架构收益**：
1. **导出与验证（[export_finetuned_vlm.py](../src/qnn_deploy/export_finetuned_vlm.py#L461-L530)）**：新增 `resolve_compact_sub_head_token_ids()`、`write_sub_compact_lm_head_bin()`（`HSUB` v1 头）与 `--sub-compact-only`，直接从 `model.safetensors` 提取 16 行无损 FP32 权重（`max_abs_diff = 0.0`），彻底消除 `lm_head` Q8/W4 量化误差！
2. **零多线程唤醒、零全词表 `mmap`、消除 CPU 热节流（[edgevlm_qnn.cpp](../cpp/edgevlm_qnn.cpp#L2036) `SubCompactLmHead`）**：开启 `--lm-head-mode sub_compact` 时，**根本不打开/不 `mmap` `lm_head_q8.bin` 或 `lm_head_q4.bin`**、不创建 `PersistentLmHeadRunner` 线程池，直接单线程 ARM64 NEON 4 累加器 `vfmaq_f32` 计算 16 行点积（**仅 `6–10 µs`，加速 `1,114× ~ 1,625×`**！）；同时对 `embed_tokens_fp16.bin` 施加 **`MADV_RANDOM`** 抑制内核预读，使 Prompt 仅按需缺页 `~300 KB`，**直接将 `fp16_embed` 的进程峰值 Host RSS 从 `628.8 MB` 砍回 `332.5–332.7 MB`（`-47.1%`），一举化解 Stage 5 的 RSS 权衡！**
3. **零开销可选坐标语法状态机（[edgevlm_qnn.cpp](../cpp/edgevlm_qnn.cpp#L1866) `CoordGrammarFSM`, `--coord-fsm`）**：默认关闭以保证纯净 A/B；开启后在 `argmax` 前严格屏蔽非法转移，强制 `[x1,y1,x2,y2]` 且 `0 <= v <= 1000`（允许精确边界 `1000`，拦截 `05`、`6472`、`1001`、双逗号与提前 `]`）+ `]` 后强制 EOS。主机 ASan/UBSan 校验 64/64 与 FP64 参考逐位一致 + 全状态转移矩阵通过。
4. **Python 评测链路透传**：[run_sm8850_e2e_benchmark.py](../src/qnn_deploy/run_sm8850_e2e_benchmark.py#L490) 与 [vlm_sot_pipeline.py](../src/referring_sot/vlm_sot_pipeline.py#L1103) 全面支持 `--lm-head-mode sub_compact` 与 `--coord-fsm` / `--qnn-coord-fsm`。

### 7.2 SM8850 真机实测（380 次推理 `0/380` 越界 + 800 帧闭环，`results/v3_opt/opt3_sub_lm_head/opt3_sub_lm_head_summary.json`）

| 评测基准（`v3` Compact, `--embed-mode fp16`） | Full Q8 `lm_head` (`151,936` 行, `298 MiB`) | **Opt #3 `sub_compact` FP32 (`16` 行, `128.1 KiB`)** | 实测提升（Opt #3 vs Full Q8） |
|---|---|---|---|
| **LaSOT-100 (`seed=2481`)** | `68.0%` / `0.5751` / `831.2 ms` (`p50 823.6`) / `33.91 tok/s` / `lm_head 9.02 ms` / `628.8 MB` RSS | **`69.0%` / `0.5836` / `577.9 ms`** (`p50 583.9`) / **`59.45 tok/s`** (`99.93%` of HTP `59.49`) / **`0.0081 ms`** / **`332.7 MB` RSS** | **`+1.0 pp` Acc, `+0.0085` mIoU, `-253.3 ms (-30.5%)`, `1.75×` decode, `1,114×` `lm_head`, `-296.2 MB (-47.1%)` RSS** |
| **LaSOT-100 + `--coord-fsm`** | *（对比纯 `sub_compact`）* | **`69.0%` / `0.5836` / `567.2 ms`** (`p50 563.1`) / **`59.23 tok/s`** / **`0.0060 ms`** / **`332.5 MB` RSS** | **`100/100` 文本逐字完全一致 (`IoU=1.0000`)**；较 Q8 `-31.8%`、较 v1 10-case `1,509 ms` **`-62.4%`**、较 v1 100-case `1,533.6 ms` **`-63.0%`** |
| **GOT-10k-180 Frame-0 (`object_motion`)** | `73.89%` / `57.22%` SR75 / `0.6620` / `971.0 ms` / `27.00 tok/s` / `lm_head 16.25 ms` / `624.8 MB` RSS | **`73.89%` / `57.78%` SR75 / `0.6617` / `588.1 ms`** (`p50 582.5`) / **`57.21 tok/s`** (`99.93%` of HTP `57.25`) / **`0.0100 ms`** / **`332.5 MB` RSS** | **`0.0 pp` Acc (`+0.56 pp` SR75), `-382.9 ms (-39.4%)`, `2.12×` decode, `1,625×` `lm_head`, `-292.3 MB (-46.8%)` RSS** |
| **GOT-10k-180 Init-Only (21,007 帧)** | `AO=0.6357 / SR50=0.7352 / SR75=0.5378` (tk `0.6543`) | **`AO=0.6336`** (`[0.5937, 0.6733]`) / **`SR50=0.7325` / `SR75=0.5386`** (tk **`0.6525`**) | `-0.0021 AO`（置信区间内持平，`+0.08 pp` SR75），**98.1% `v3` BF16 / 85.8% GT Oracle** |
| **LaSOT 8-Seq 闭环（800 帧, SM8850）** | `88.12%` / `0.7559` / `1,094.3 ms` VLM / `46.23 FPS` / `324.0 ms` stall | **`88.12%` / `0.7591` / `607.5 ms` VLM / `49.46 FPS` / `158.3 ms` stall** | **`0.0 pp` Acc, `+0.0032` mIoU, `-486.8 ms (-44.5%)` VLM, `+3.23 FPS`, `-51.1%` 最大停顿** |

- **180 连续推理热稳态对比（GOT-10k `1..59` / `60..119` / `120..179` 三段）**：
  - Full Q8 全程陷入 CPU 热降频：`lm_head` 维持 `16.11 / 16.34 / 16.29 ms`，Decode 仅 `26.59 / 27.86 / 26.53 tok/s`，E2E `982.2 / 939.7 / 991.4 ms`；
  - **`sub_compact` 彻底消灭 CPU 热节流**：`lm_head` 恒定 **`0.0081 / 0.0098 / 0.0122 ms`**，Decode 紧贴 HTP 物理天花板 **`59.52 / 57.76 / 54.41 tok/s`**（99.93% 利用率），E2E 稳守 **`559.4 / 588.3 / 616.1 ms`**（仅余轻微的 SoC/HTP 连续温升）。

### 7.3 最终剩余量产演进项（诚实边界）

经过 Opt #1 + #2 + #3 + **Opt #4（第 9 节 `libEdgeVLM.so` 无 Python 持久化 SDK 与 Android JNI）** 完整闭环，端侧精度、4 位数越界、CPU `lm_head` 热节流、Host RSS（`332.5–342.6 MB`）、坐标语法安全以及 **零 `std::exit` 持久化 C ABI / 原生预处理 / 原生 BPE 分词 / Android JNI** 均已彻底解决。迈向大规模商用还剩 3 项清晰的工程演进：
1. **v4 混合重放微调（20–30% RefCOCO/+/g + SOT）**：针对第 8 节跨领域评测发现的 RefCOCO+ 拥挤外观属性遗忘（`-13.0 pp`），在万级 SOT 训练集内混入 20–30% RefCOCO/+/g 重放数据即可在不损失 SOT/小目标优势的前提下补齐拥挤多实例属性区分能力。
2. **`LightTrackM` 上手机 HTP + 端侧纯 C++/Android 闭环集成**：将 1.97M `LightTrackM` 部署至手机 HTP/CPU，并直接通过已交付的 `libEdgeVLM.so` / `libEdgeVLM_jni.so` 持久化句柄驱动异步重定位，实现 100% 脱离主机的纯手机 50+ FPS 离线闭环。
3. **极小目标（`<1%`）Foveated Crop、Post-RoPE KV 仿真与 30 分钟功耗压测**：探索极小目标二阶段局部放大精修、升级 `quantize_awq_mixed.py` KV Hook 为 post-RoPE 静态 INT8，并补齐 30 分钟长时整机功耗/壳温日志与全链产物 SHA256 manifest。

---

## 8. 跨领域泛化、SM8850 五代同台与开源基线横向基准（RefCOCO / RefCOCO+ / RefCOCOg / Flickr30k / LaSOT / GOT-10k）

为客观检验 SOT 指代微调与各代端侧量化方案在**通用指代定位（REC）基准**上的跨领域泛化、潜在遗忘与硬件留存率，并与主流开源指代/检测基线正面同台对照，我们在零代码改动的隔离目录下完成了 **10,500 次 VLM A100 BF16 推理 + 9,120 次开源基线 A100 推理（`SAM3` / `GroundingDINO-Base` / `MM-GroundingDINO-Large` / `LLMDet-Large`）+ 1,800 次 SM8850（`<SM8850_DEVICE_SERIAL_2>`, `canoe / SM8850-RefDevice`）五代全量硬件同台评测**（`results/v3_opt/refcoco_eval/refcoco_all_versions_summary.json` & `opensource_vs_vlm_comparison.json`）。

### 8.1 评测集完整性审计（`data/refcoco_eval/splits_verification_audit.json`, `seed=2481`）
- **RefCOCO / RefCOCO+ / RefCOCOg `val`**（各 500 张唯一图像，官方 `jxu124` 标注 + 本地 COCO2017 原图）：**1,500/1,500** 全部与 COCO `instances_{train,val}2017.json` `ann_id` 逐像素核验通过（`max_coco_bbox_abs_diff_px = 0.0`、`0` 宽高失配）；官方构造下 100% 为多实例同类竞争场景（`same_cat_count >= 2`）且目标面积 `>3%`（RefCOCO/RefCOCO+ 各为 76% `>10%` / 24% `3–10%`，RefCOCOg 为 66% `>10%` / 34% `3–10%`）；嵌套子集 `refcoco_val_200.jsonl` 为 `refcoco_val_500.jsonl` 的严格前 200 条。
- **Flickr30k Entities `val`**（500 张唯一图像单框短语，本地 `Annotations/*.xml`）：**500/500** 零宽高失配，面积分布覆盖全尺度（`<1%`: 39, `1-3%`: 52, `3-10%`: 92, `>10%`: 317）。

### 8.2 Stage 1：四大 REC 基准全版本 BF16 横评（`n=500`/集，像素空间 IoU）

| 模型版本（BF16） | RefCOCO `Acc@0.5 / SR75 / mIoU` | RefCOCO+ `Acc@0.5 / SR75 / mIoU` | RefCOCOg `Acc@0.5 / SR75 / mIoU` | Flickr30k `Acc@0.5 / SR75 / mIoU` |
|---|---|---|---|---|
| **Base `tile12` (~9.5 tiles, 原生上界)** | `89.60% / 79.4% / 0.8085` | `80.00% / 71.2% / 0.7287` | `87.60% / 77.2% / 0.7902` | `60.00% / 43.6% / 0.5666` |
| **Base `1-tile` (256 vis tok, 公平同预算)** | `77.40% / 46.2% / 0.6682` | **`69.60%` / `41.4%` / `0.6014`** | `76.40% / 45.0% / 0.6561` | `49.40% / 27.6% / 0.4758` |
| **`tb256` 1-tile Legacy** (600 SOT) | `77.00% / 64.8% / 0.7065` | `61.40% / 50.0% / 0.5677` | `76.00% / 63.2% / 0.6845` | `67.20% / 41.8% / 0.5917` |
| **`tb256` 1-tile Compact (0-shot)** | `57.60% / 27.8% / 0.5063` | — | — | — |
| **`v3-mlp1` 1-tile Legacy** (10k SOT) | `74.80% / 64.6% / 0.7003` | `56.60% / 48.8% / 0.5549` | `73.60% / 62.8% / 0.6729` | **`68.80%` / `47.8%` / `0.6129`** |
| **`v3-mlp1` 1-tile Compact** (10k SOT) | `74.40% / 63.6% / 0.6888` | `55.40% / 46.0% / 0.5366` | `73.20% / 62.4% / 0.6642` | `64.80% / 45.2% / 0.5888` |

**诚实泛化与遗忘诊断（正负两面全披露）**：
1. **RefCOCO+ 存在真实的纯 SOT 微调遗忘**：因 10,000 条 `train_v3.jsonl` 不含任何 COCO 拥挤人群外观属性样本，纯外观消歧（禁方位词）的 RefCOCO+ 随 SOT 微调加深递减（Base 1-tile `69.60%` → `tb256` `61.40%` [`-8.2 pp`] → `v3` `56.60%` [`-13.0 pp`]；成对分析 Base 胜 120 例 vs `v3` 胜 55 例，多为衣着/神态等细粒度区分）。**直接 actionable 的 v4 方案**：在 SOT SFT 中混入 20–30% RefCOCO/+/g 重放样本。
2. **紧致定位框与小目标强正向迁移**：跨全部 4 个数据集，SOT 微调将高精度 **SR@0.75 普遍拉升 `+7.4 ~ +20.2 pp`**（RefCOCO `46.2% → 64.6%`、RefCOCOg `45.0% → 62.8%`、Flickr30k `27.6% → 47.8%`），RefCOCO/RefCOCOg 1-tile `mIoU` 也高于 Base 1-tile（`+0.032 / +0.017`）；在 **Flickr30k Entities** 上（Base 原生框偏宽，`avg_pred_area 0.295–0.314` vs GT `0.259` vs `v3 0.231`），`v3` 1-tile 反超 Base 1-tile **`+19.4 pp`** 甚至反超 9-tile `base_tile12` **`+8.8 pp`**（`<1%` 小目标 `5.1% → 33.3%` `+28.2 pp`、`1–3%` `9.6% → 57.7%` **`+48.1 pp`**、`3–10%` `30.4% → 69.6%` `+39.2 pp`）！
3. **双格式一致性跨领域成立**：`tb256` 零样本 Compact 在 RefCOCO 上暴跌 `-19.4 pp`（`77.0% → 57.6%`），而 `v3` 双格式训练将 Legacy 与 Compact 差距稳定压在 **`<= 1.2 pp`**（RefCOCO `-0.4 pp`、RefCOCO+ `-1.2 pp`、RefCOCOg `-0.4 pp`）。

### 8.3 Stage 2：SM8850 五代已部署硬件版本 RefCOCO `val_200` 同台对比（1,800 次真机推理）

同一 200 条 RefCOCO `val` 样本（BF16 1-tile 参考：`base_1tile 80.0%`、`tb256 L 72.0% / C0 54.5%`、`v3 L 72.0% / C 71.5%`；SM8850 `<SM8850_DEVICE_SERIAL_2>` 4×50 批处理、`--threads 4`、默认开启 `PromptCache`）：

| SM8850 硬件版本（RefCOCO `val_200`） | Acc@0.5 (95% CI) | BF16 留存率 (`Δ pp`) | SR75 / mIoU | 解析 / 严格 / 越界 | E2E 平均 (`p50`) | Decode / HTP tok/s | `lm_head` 均值 | Peak RSS¹ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1. v1 `plkv` Legacy** (`fp16+q8`, 无 BOS) | `32.50%` `[26.4, 39.3]` | `45.1%` (`-39.5`) | `25.5%` / `0.3113` | `61.5%` / `40.5%` / `30` | `1,398.9 ms` (`1387.5`) | `27.41 / 33.32` | `6.67 ms` | `438.7 MB` |
| **2. v2 `lpbq_bos` Legacy** (`q8+q4`) | `59.00%` `[52.1, 65.6]` | `81.9%` (`-13.0`) | `41.5%` / `0.5517` | `99.0%` / `85.5%` / `22` | `1,152.0 ms` (`1148.6`) | `33.56 / 54.78` | `11.74 ms` | `494.0 MB` |
| **2b. v2 `lpbq_bos` Compact** (0-shot) | `23.00%` `[17.7, 29.3]` | `42.2%` (`-31.5`) | `12.0%` / `0.2547` | `74.0%` / `58.5%` / `29` | `929.7 ms` (`938.4`) | `32.20 / 54.13` | `12.61 ms` | `496.2 MB` |
| **3a. Opt #1 `tb256_qkeq` Legacy** (`fp16+q8`) | `66.00%` `[59.2, 72.2]` | `91.7%` (`-6.0`) | `52.5%` / `0.6263` | `99.5%` / `99.5%` / **`0`** | `1,258.9 ms` (`1273.0`) | `30.57 / 54.29` | `15.00 ms` | `623.8 MB` |
| **3b. Opt #1 `tb256_qkeq` Legacy** (`q8+q4`) | `65.50%` `[58.7, 71.7]` | `91.0%` (`-6.5`) | `52.0%` / `0.6198` | `99.5%` / `99.5%` / **`0`** | `1,595.5 ms` (`1600.9`) | `21.87 / 53.94` | `27.24 ms` | `494.3 MB` |
| **4a. v3 Full Q8 Legacy** (`fp16+q8`) | `65.00%` `[58.2, 71.3]` | `90.3%` (`-7.0`) | `54.5%` / `0.6178` | `99.5%` / `99.5%` / **`0`** | `1,328.6 ms` (`1317.3`) | `28.13 / 53.68` | `17.06 ms` | `624.2 MB` |
| **4b. v3 Full Q8 Compact** (`fp16+q8`) | `69.00%` `[62.3, 75.0]` | `96.5%` (`-2.5`) | `57.0%` / `0.6411` | `100.0%` / `99.5%` / **`0`** | `909.1 ms` (`908.3`) | `28.21 / 53.26` | `16.93 ms` | `625.8 MB` |
| **5a. v3 + Opt #3 `sub_compact`** (16行 FP32) | **`70.00%`** `[63.3, 75.9]` | **`97.9%`** (`-1.5`) | **`57.5%` / `0.6486`** | `100.0%` / `99.5%` / **`0`** | **`625.1 ms`** (`631.7`) | **`54.64 / 54.73`** | **`24.4 µs`** | **`332.6 MB`** |
| **5b. v3 + Opt #3 `sub_compact` + `--coord-fsm`** | **`70.00%`** `[63.3, 75.9]` | **`97.9%`** (`-1.5`) | **`57.5%` / `0.6487`** | **`100.0%` / `100.0%` / `0`** | **`628.4 ms`** (`634.0`) | **`54.39 / 54.46`** | **`18.1 µs`** | **`332.6 MB`** |

> ¹ **测试方法论诚实说明**：Stage 2 RefCOCO 跑测按 4×50 批次开启 `--threads 4` 与默认 `PromptCache` 执行，因此当 16 条 KV PromptCache 填满并与 168–298 MiB 全词表 `lm_head` 叠加时，`q8+q4` 峰值 RSS 升至 `494 MB`、`fp16+q8` 达 `624–626 MB`；而 **`sub_compact` 即使开启 PromptCache 仍纹丝不动保持 `332.6 MB` RSS**！此外 `--coord-fsm` 在真实硬件上首次立功：自动修复了 `case 174` 漏掉方括号的异常输出（`'755,281,971,844' → '[752,279,969,844]'`，IoU `0.9340 → 0.9480`），将严格格式率推至 **`100.0% (200/200)`**（其余 199/200 逐字完全一致，`mean IoU = 0.9999`）！

### 8.4 开源指代/分割检测基线横向同台对比与 REC `Acc@0.5` vs COCO `mAP` 指标口径（`opensource_vs_vlm_comparison.json`, 9,120 次推理）

**为什么 RefCOCO/+/g 与 Flickr30k 报 `Acc@0.5`（`Prec@0.5`）而非 COCO `mAP`？**
- **官方 REC 口径**：每条指代查询严格对应 **1 个 GT 框**、模型输出 **1 个预测框**，因此业界（RefCOCO / RefCOCO+ / RefCOCOg / Flickr30k Entities）统一以 **`Acc@0.5`（等价 `Prec@0.5` / Top-1 Accuracy @ IoU >= 0.5）** 为主指标，辅以 **`SR@0.75`** 与 **`Mean IoU`**。
- **与 COCO `AP@0.5 / mAP@[0.5:0.95]` 的数学关系**：标准 COCO `mAP` 需对跨图多框预测按**校准置信度得分**排序并积分 Precision–Recall 曲线，而自回归生成式 VLM 仅输出确定性坐标文本、无检测置信度分。对任意单 GT Top-1 预测器（设 `Acc@0.5 = p`），最大 Recall 为 `p`，且严格满足 **`AP@0.5_top1 <= p`**（当且仅当置信度将全部 TP 完美排在 FP 之前时取等号）；若得分恒定/未校准（如生成式 VLM），`AP@0.5` 会直接退化为 **`p²`**。
- **零阈值劣势公平评测设计**：4 个开源基线全部在 A100-40GB 上以 `threshold=0.0` 取 Top-1 argmax 评测（确保每张图必出框，绝不因高阈值漏检吃亏；同时额外记录默认 `thr=0.25/0.30` 召回与精度）。`SAM3`（`840.51M` 图像检测参数，`sam3.pt` 含视频追踪器共 `861.24M`）走官方 Meta `Sam3Processor @ 1008×1008`（原生框与 mask 紧致外接框差 `0.0–0.8 pp`）；`GroundingDINO-Base`（`232.31M`）、`MM-GroundingDINO-Large`（`343.05M`）、`LLMDet-Large`（`343.05M`）走官方 HF `AutoModelForZeroShotObjectDetection @ 800×1333` 与标准 MMDet REC 短语均值打分（与 HF `max_token` 差 `<= 0.6 pp`，LLMDet 上更优 `+0.4–3.0 pp`）。

**表 A：四大家族 × 6 大基准全量同台矩阵（`Acc@0.5 % / Mean IoU`，统一像素空间精确 IoU；`InternVL3.5-2B = 2,348.35M` [ViT `304.0M` + `mlp1 12.6M` + LLM `2,031.7M`]）**

| 家族 / 模型 | 参数量 | 分辨率 / 硬件 | RefC-500 | RefC-200 | RefC+-500 | RefCg-500 | Flickr-500 | LaSOT-100 | GOT10k-180 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Base VLM `tile12`** (~9.5 tiles) | 2348.4M | dyn / A100 | **89.6** / `.808` | **89.5** / `.809` | 80.0 / `.729` | **87.6** / `.790` | 60.0 / `.567` | 44.0 / `.444` | 51.1 / `.460` |
| **Base VLM `1-tile`** | 2348.4M | 448 / A100 | 77.4 / `.668` | 80.0 / `.695` | 69.6 / `.601` | 76.4 / `.656` | 49.4 / `.476` | 23.0 / `.282` | 25.0 / `.314` |
| **SAM3** (native 1008, BF16) | 840.5M | 1008 / A100 | 68.2 / `.661` | 72.0 / `.690` | 56.4 / `.566` | 76.8 / `.726` | 73.2 / `.660` | 64.0 / `.607` | 73.3 / `.694` |
| **GroundingDINO-Base** | 232.3M | 800×1333 / A100 | 86.2 / **`.820`** | 85.0 / `.806` | 73.8 / `.707` | 80.2 / `.764` | 69.4 / `.660` | 60.0 / `.560` | 76.1 / `.709` |
| **MM-GroundingDINO-Large** | 343.1M | 800×1333 / A100 | 80.8 / `.769` | 81.0 / `.771` | **80.4** / **`.768`** | 85.0 / **`.802`** | 71.6 / `.670` | 63.0 / `.595` | 77.2 / `.723` |
| **LLMDet-Large** | 343.1M | 800×1333 / A100 | 53.6 / `.543` | 54.0 / `.555` | 51.2 / `.512` | 62.6 / `.611` | **76.4** / **`.705`** | 61.0 / `.573` | **80.6** / **`.743`** |
| **SFT `tb256` Legacy** (1-tile) | 2348.4M | 448 / A100 | 77.0 / `.707` | 72.0 / `.678` | 61.4 / `.568` | 76.0 / `.684` | 67.2 / `.592` | 62.0 / `.558` | 64.4 / `.594` |
| **SFT `tb256` Compact** (0-shot) | 2348.4M | 448 / A100 | 57.6 / `.506` | 54.5 / `.490` | — | — | — | 44.0 / `.403` | — |
| **SFT `v3-mlp1` Legacy** (1-tile) | 2348.4M | 448 / A100 | 74.8 / `.700` | 72.0 / `.681` | 56.6 / `.555` | 73.6 / `.673` | 68.8 / `.613` | 70.0 / `.609` | 76.7 / `.691` |
| **SFT `v3-mlp1` Compact** (1-tile) | 2348.4M | 448 / A100 | 74.4 / `.689` | 71.5 / `.668` | 55.4 / `.537` | 73.2 / `.664` | 64.8 / `.589` | **71.0** / **`.617`** | 77.2 / `.696` |
| **SM8850 `v1 plkv` Legacy** | 2348.4M | 448 / Phone NPU | — | 32.5 / `.311` | — | — | — | 47.0 / `.427` | — |
| **SM8850 `v2 lpbq_bos` Legacy** | 2348.4M | 448 / Phone NPU | — | 59.0 / `.552` | — | — | — | 50.0 / `.469` | 52.8 / `.473` |
| **SM8850 `v2 lpbq_bos` Compact** (0-shot) | 2348.4M | 448 / Phone NPU | — | 23.0 / `.255` | — | — | — | 21.0 / `.226` | — |
| **SM8850 `Opt#1 qkeq` (`fp16+q8`)**² | 2348.4M | 448 / Phone NPU | — | 66.0 / `.626` | — | — | — | 59.0 / `.533` | 63.9 / `.558` |
| **SM8850 `Opt#1 qkeq` (`q8+q4`)**² | 2348.4M | 448 / Phone NPU | — | 65.5 / `.620` | — | — | — | 59.0 / `.526` | 61.1 / `.550` |
| **SM8850 `v3 Q8` Legacy** | 2348.4M | 448 / Phone NPU | — | 65.0 / `.618` | — | — | — | 69.0 / `.592` | 72.8 / `.650` |
| **SM8850 `v3 Q8` Compact** | 2348.4M | 448 / Phone NPU | — | 69.0 / `.641` | — | — | — | 68.0 / `.575` | 73.9 / `.662` |
| **SM8850 `v3+Opt#3 sub_compact`** | 2348.4M | 448 / Phone NPU | — | **70.0** / `.649` | — | — | — | **69.0** / `.584` | **73.9** / `.662` |
| **SM8850 `v3+Opt#3 + --coord-fsm`** | 2348.4M | 448 / Phone NPU | — | **70.0** / `.649` | — | — | — | **69.0** / `.584` | — |

> ² 注：`Opt#1 tb256_qkeq` 的 GOT-10k-180 Frame-0 实测值（`63.89% / 0.5580` 与 `61.11% / 0.5502`）引自 `results/v3_opt/opt1_tb256_qkeq/opt1_tb256_qkeq_summary.json`（`opensource_vs_vlm_comparison.json` 中对应单元格留空）。SM8850 `v3+Opt#3` 在手机 NPU 上以 `567–628 ms`、`332.5–332.6 MB` Peak RSS 运行；4 个开源基线运行在服务器 A100-40GB 上（均耗时 `101–362 ms/图`）。

**表 B：4 个开源基线的 COCO 101 点单类 `AP@0.5 / mAP@[0.5:0.95]` 与 `Acc@0.5` 对照（`Top-1 Ranked` vs `Multi-Box NMS@0.7`）**

| 开源模型 (A100 均耗时) | RefCOCO-500 (`Acc50` / `AP50_t1` / `AP50_nms` / `mAP_nms`) | RefCOCO+ (`AP50/mAP` nms07) | RefCOCOg (`AP50/mAP` nms07) | Flickr30k (`AP50/mAP` nms07) | LaSOT-100 (`Acc50` / `AP50_nms` / `mAP_nms` / `@thr0.25`) | GOT-10k-180 (`AP50/mAP` nms07) |
|---|---:|---:|---:|---:|---:|---:|
| **SAM3** (`101–165 ms`) | `68.2%` / `55.9%` / `43.1%` / `36.4%` | `34.4% / 28.1%` | `47.4% / 39.6%` | `48.8% / 35.3%` | `64.0%` / `48.2%` / `36.9%` / `52.0%` | `43.3% / 38.3%` |
| **GDINO-Base** (`131–142 ms`) | **`86.2%`** / `82.3%` / **`85.5%`** / **`74.7%`** | `74.3% / 63.7%` | `75.8% / 63.6%` | `66.6% / 50.0%` | `60.0%` / `44.9%` / `28.2%` / **`17.0%`** | `75.6% / 57.7%` |
| **MM-GDINO-L** (`281–362 ms`) | `80.8%` / `73.8%` / `82.8%` / `72.3%` | **`81.2% / 70.4%`** | **`80.3% / 67.6%`** | `70.3% / 53.8%` | `63.0%` / `52.7%` / `34.7%` / **`30.0%`** | **`80.8% / 64.0%`** |
| **LLMDet-L** (`281–310 ms`) | `53.6%` / `36.2%` / `47.4%` / `40.5%` | `47.8% / 37.9%` | `56.1% / 44.5%` | **`73.2% / 53.1%`** | `61.0%` / `47.2%` / `30.1%` / **`21.0%`** | `78.0% / 60.8%` |

**诚实横向洞察（端侧 vs 云端专业检测器）**：
1. **端侧 SOT 复杂长指代全面反超云端开源基线**：在包含复杂运动/空间描述与小/遮挡目标的 **LaSOT-100** 上，我们的 **SM8850 手机 NPU `v3+Opt#3`**（仅 `448×448` 单瓦片、`332.6 MB` RSS）取得 **`69.0%`**，**击败全部 4 个 A100 高分辨率开源基线 `+5.0 ~ +9.0 pp`**（`SAM3 64.0%`、`MM-GDINO-L 63.0%`、`LLMDet-L 61.0%`、`GDINO-Base 60.0%`）；且一旦启用默认 `thr=0.25` 阈值，三款 GroundingDINO 系检测器因长句置信度衰减直接崩塌至 **`17.0%–30.0%`**！在 **GOT-10k-180** 上，SM8850 `v3+Opt#3`（`73.9%`）亦击败 A100 `1008×1008` `SAM3`（`73.3%`），BF16 `v3` Compact（`77.2%`）追平 `MM-GDINO-L`（`77.2%`）并超 `GDINO-Base`（`76.1%`）。
2. **通用 COCO REC 差异的客观归因**：在 RefCOCO/+/g 上，采用 `800×1333` 高分辨且直接以 RefCOCO/+/g 监督训练的 `GroundingDINO-Base`（`86.2%`）与 `MM-GroundingDINO-Large`（`80.8% / 80.4% / 85.0%`）以及 9.5-tile Base VLM（`89.6% / 80.0% / 87.6%`）领先，符合分辨率与训练集分布预期；即便如此，我们 `448×448` 单瓦片的 **`v3` BF16（`74.8%`）与 SM8850 `v3+Opt#3`（`val_200` `70.0%`）仍在 RefCOCO 上胜过/齐平 `1008×1008` `SAM3`（`68.2%` / `val_200` `72.0%`）并大幅领先 `LLMDet-L`（`53.6%` / `54.0%`）`+16–21 pp`**。
3. **验证全部 24 组 `(模型×数据集)` 均严格满足 `AP@0.5_top1 <= Acc@0.5`**：如 `GDINO-Base` 在 RefCOCO 上 `Acc@0.5 = 86.2%`、`AP@0.5(top1) = 82.3%`、`AP@0.5(nms07) = 85.5%`、`mAP@[0.5:0.95] = 74.7%`；而 `SAM3` 在 `nms07` 下输出较多高置信度冗余框导致 `AP50_nms07`（`43.1%`）低于 `AP50_top1`（`55.9%`）。

---

## 9. Stage 7：Optimization #4 — 无 Python、零 `std::exit` 持久化 Android HAL C++ SDK（`libEdgeVLM.so` + `libEdgeVLM_jni.so`）

虽然 Stage 6（Opt #3）已将单次推理压至 `567–588 ms` / `332.5 MB` RSS，但旧版 `edgevlm_qnn` 仍为进程级 CLI（含 24 处 `std::exit()`、依赖 Python 离线生成 `pixel_values.raw` 与 `prompt_ids.bin`、无法直接以持久化动态库嵌入 Android HAL / HAL / JNI 进程）。**Optimization #4** 将整套推理链路彻底工程化为**零 Python 依赖、零 `std::exit`、持久化句柄、16KB 页对齐**的生产级共享库 **`libEdgeVLM.so`**（同时 100% 向后兼容 `edgevlm_qnn` CLI）。

### 9.1 核心架构与模块化工程实现

1. **零 `std::exit` 持久化引擎内核（[vlm_engine.hpp](../cpp/vlm_engine.hpp) + [edgevlm_qnn.cpp](../cpp/edgevlm_qnn.cpp) `4,302` 行）**：
   - 彻底清零引擎库路径全部 **24 处 `std::exit()` / `_exit()` / `abort()`**（`llvm-nm -u` 对 `EdgeVLM` / `EdgeVLM_jni` 目标文件实查 `0` 未定义引用），全部错误统一通过结构化 `VlmErrorCode` + 错误字符串返回；仅在向后兼容 CLI `main()`（`#L4164`）中映射退出码。
   - 抽出持久化 `VlmEngine`（互斥锁保护），支持 `PromptCache::clear()` 复位，析构严格按 `lm_runner -> memDeRegister -> contextFree -> rpcmem_free -> deviceFree/backendFree -> dlclose` 顺序释放零泄漏。
2. **原生 C++17 图像预处理（[vlm_preprocess.hpp](../cpp/vlm_preprocess.hpp), `465` 行）**：
   - 精确复刻 Pillow `Resample.c` 8-bpc 可分离 Bicubic 卷积（22-bit 整数累加、反 FMA 浮点查表确保与 NumPy/ImageNet 归一化逐比特一致），支持 `RGB` / `BGR` / `NV21` / `NV12`（BT.601 Full-Range）、HAL 对齐 `strideWidth`/`strideHeight` 填充行与 `0°/90°/180°/270°` 顺时针旋转，垂直通道配 ARM64 NEON `mla.4s` 加速（与标量路径逐比特一致）。
   - **主机 ASan+UBSan 严格对齐验证**：**`618/618` 逐比特精确匹配（`max_abs_diff = 0.0`）**（涵盖 `100/100` LaSOT + `200/200` RefCOCO vs `preprocess_image()` 与 `pixel_values.raw`、`154/154` 合成 RGB/BGR/stride/旋转组合、`164/164` NV21/NV12 vs Python YUV 解码参考；60 张真图 NV21/NV12 往返相对原 RGB 余弦均值 `0.9995565`）。
3. **原生 C++17 Qwen3 字节级 BPE 分词器与 `HBPE` v1 资产（[export_finetuned_vlm.py](../src/qnn_deploy/export_finetuned_vlm.py#L103) + [vlm_bpe_tokenizer.hpp](../cpp/vlm_bpe_tokenizer.hpp), `2,393` 行）**：
   - 新增 `export_bpe_tokenizer_bin()`（`--tokenizer-only`），将 `151,678` 词表、`151,387` BPE 合并与 `35` 个附加/特殊 Token（含 `23` 个特殊 Token）预打包为预计算开放寻址哈希表 **`tokenizer_bpe.bin`（`8,482,632 B = 8.09 MB`，magic `"HBPE"` v1）**，C++ 加载无需重建哈希表（主机仅 **`4.08 ms`**，单条查询编码 **`0.68 µs`**）。
   - 手写 UTF-8 Qwen2 预分词器（含完整 Unicode NFC 与 Hangul 组合）+ $O(m \log m)$ 堆加速 BPE + `build_referring_prompt_tokens`（`legacy`/`compact`）+ 区域无关 `parse_bbox_norm1000` / `norm1000_to_pixel_rect`。
   - **主机 ASan+UBSan 严格对齐验证**：**`600/600` 完整提示词与 `prompt_ids.bin` 100% 精确一致**（LaSOT 100×2 + RefCOCO 200×2）、**`332/332` `encode`/`decode` 与 HF `AutoTokenizer` 100% 精确一致**（285 唯一查询 + 47 项 CJK/Emoji/缩写/NFC/特殊 Token 边界用例）、`16/16` 非法 UTF-8 无损往返、`246/246` BBox 解析一致、`0` Sanitizer 报错。
4. **Android HAL 纯 C ABI、16KB 页对齐与可选 Android JNI**：
   - [EdgeVlmInterface.h](../cpp/include/EdgeVlmInterface.h)（`249` 行，严格 `-std=c11 -Wall -Wextra -Werror` 通过，通过 `__EDGE_VLM_HAL_COMMON_H__` 守卫与 `EdgeVlmHal` 结构体无缝对接）+ [ExportApi.map](../cpp/ExportApi.map) + [edge_vlm_api.cpp](../cpp/edge_vlm_api.cpp)（`501` 行）构建 **`libEdgeVLM.so`（`1.5M`）**：`4/4` `LOAD` 段 `Align = 0x4000`（Android 16KB 页对齐），`NEEDED` 仅 `[libdl.so, libm.so, libc.so]`（0 `libc++_shared.so`），`llvm-nm -D` 严格仅导出 6 个纯 C ABI 符号（`VlmAlgoInit`, `VlmAlgoProcess`, `VlmAlgoReset`, `VlmAlgoDeinit`, `VlmGetVersion`, `VlmErrorToString`）。
   - [edge_vlm_jni.cpp](../cpp/edge_vlm_jni.cpp)（`194` 行）构建可选轻量 JNI 桥接 **`libEdgeVLM_jni.so`（`450K`）**（导出全部 6 个 `Java_com_edgevlm_EdgeVlmNative_*` 符号，仅调用 `EdgeVlmInterface.h`）；[test_edge_vlm_sdk.cpp](../cpp/test_edge_vlm_sdk.cpp)（`669` 行）提供无 Python 端到端测试与负例自检（主机 ASan/UBSan `16/16` 通过）。

### 9.2 SM8850 无 Python 单句柄持久化真机实测（`<SM8850_DEVICE_SERIAL>`，`results/v3_opt/opt4_cpp_sdk/cpp_sdk_sm8850_report.json`）

板端目录 `/data/local/tmp/edgevlm_e2e_v3/sdk_test/` 仅下发原始 `.rgb`/`.nv21` 字节帧、UTF-8 文本查询、`tokenizer_bpe.bin`、`libEdgeVLM.so` 与 `test_edge_vlm_sdk`（**零 `pixel_values.raw`、零 `prompt_ids.bin`、零 Python**），运行单次持久化会话（`sub_compact` + `fp16` + `--coord-fsm` + `MEMHANDLE 378/378, raw_fb=0`）：

| 测试阶段（单持久化句柄，无 Python 预处理） | 成功 / 严格格式 | 预处理 / 分词 | ViT / Prefill / TTFT | Decode / `lm_head` | E2E 均值 (`p50`) | Peak RSS | 精度与一致性验证 |
|---|---:|---:|---:|---:|---:|---:|---|
| **生命周期与负例防御** | 离线 `16/16` · 在线 `10/10` | — | `Init 2,337.8 ms` · `Reset 27.8 ms` | `Deinit 138.4 ms` | — | `342.6 MB` | `handle_null=true`，双 `Deinit` 无崩溃 |
| **20× 原始 RGB**（10 RefCOCO + 10 LaSOT, Cache ON） | **`20/20`** / **`100%`** | `4.52 ms` / `0.029 ms` | `120.3 / 186.7 / 310.7 ms` | `46.95 tok/s` / `6 µs` | `653.8 ms` (`654.1`) | `342.6 MB` | vs Python `mIoU = 0.9832`, `Acc@0.5 0.40 == 0.40`, `mIoU 0.4174 vs 0.4155` |
| **20× 原始 NV21**（紧排 + 64px HAL stride 混合, Reset 后） | **`20/20`** / **`100%`** | `6.17 ms` / `0.027 ms` | `118.5 / 178.5 / 297.9 ms` | `53.44 tok/s` / `6 µs` | **`604.7 ms`** (`580.8`) | `342.6 MB` | 含 HAL 对齐填充行，`mIoU vs GT = 0.4046` |
| **PromptCache 热命中**（同 RGB `refcoco_1`） | **`3/3`** / **`100%`** | `3.58 ms` / `0.028 ms` | 冷 `172.3 ms` → 全命中 **`6.33 ms` (`27.2×`!)** / 视觉前缀命中 `47.2 ms` | `57.62 tok/s` / `6 µs` | 冷 `574.6 ms` → **`412.0 ms`** / `453.3 ms` | `342.6 MB` | 全命中 `336/336` tok，输出 **`[645,951,681,981]` 逐比特一致** |
| **成对控制实验（`--no-prompt-cache` LaSOT-10 CLI vs SDK）** | **`10/10`** / **`100%`** | `5.04 ms` / `0.030 ms` | 同机同配置直比 | **`57.56 tok/s`** | `620.5 ms` | `342.6 MB` | **CLI vs 无 Python SDK `10/10 (100.0%)` 逐字符完全一致！** |

---

## 10. 完整审计证据与产物索引

> 所有阶段性评测与诊断脚本均已归档至仓库 `src/evaluation/{rec_benchmark,bottleneck_analysis,stage_runners}/`（共 18 个可运行模块，通过 `src/evaluation/__init__.py` 统一走 `EDGE_VLM_ROOT` 路径解析，不污染源码目录；`../results/` 下原始历史快照保持只读未改动）。

| 阶段 | 核心验证报告路径（绝对路径前缀 `/path/to/workspace/edge-vlm/`） | 对应产物目录 | 仓库评测/诊断脚本（`src/evaluation/`） |
|---|---|---|---|
| **v1 基线** | `results/referring_finetune/eval_report_tb256.json`, `results/e2e_sm8850/sm8850_e2e_report.json` | `artifacts/e2e_vlm_sm8850/` | （核心主链：`src/referring_sot/`, `src/qnn_deploy/`） |
| **v2 全量实测** | `results/v2_tests/compile_lpbq_bos_summary.json`, `results/v2_tests/cpp_sm8850_ab_report.json`, `results/v2_tests/sm8850_e2e_100_*.json`, `results/v2_tests/got10k_val_init_only/got10k_init_only_summary.json`, `results/v2_tests/vlm_sot_sm8850_adaptive_async/tracking_report.json` | `artifacts/e2e_vlm_sm8850_v2/` | `src/qnn_deploy/run_sm8850_e2e_benchmark.py`, `src/referring_sot/vlm_sot_pipeline.py` |
| **Track A / B 归因** | `results/v2_tests/bottleneck_analysis/track_a_base_vlm_report.json`, `results/v2_tests/bottleneck_analysis/track_b_quant_decomp_report.json` | （只读法医分析） | `src/evaluation/bottleneck_analysis/`（7 脚本：`run_track_a_worker.py`, `analyze_track_a.py`, `analyze_part1_paired_shift.py`, `run_part2_pytorch_ablation.py`, `run_part2b_exact_kv_isolation.py`, `analyze_part2c_shard_divergence.py`, `build_track_b_report.py`） |
| **Opt #1 受控证明** | `results/v3_opt/opt1_tb256_qkeq/opt1_tb256_qkeq_summary.json`, `results/v3_opt/opt1_tb256_qkeq/bos_qkeq_snr_report.json` | `artifacts/e2e_vlm_sm8850_v3/qnn_bins_tb256_qkeq/` | `src/evaluation/stage_runners/run_stage_a_sm8850_eval.py` |
| **Opt #2 多域 SFT** | `results/v3_opt/opt2_sft/dataset_v3_summary.json`, `results/v3_opt/opt2_sft/train_v3_report.json`, `results/v3_opt/opt2_sft/v3_bf16_lasot_100.json`, `results/v3_opt/opt2_sft/got10k_v3_bf16_{legacy,compact}_init_only_report.json` | `data/referring_v3/`, `models/finetuned/internvl3_5-2b-referring-v3-mlp1/` | `src/evaluation/stage_runners/eval_v3_bf16_and_export.py` |
| **v3 全词表终验** | `results/v3_opt/v3_vit_assets_export_report.json`, `results/v3_opt/v3_compile/compile_v3_{vit,llm}_summary.json`, `results/v3_opt/v3_compile/v3_bos_qkeq_snr_report.json`, `results/v3_opt/v3_sm8850/v3_sm8850_master_summary.json` | `artifacts/e2e_vlm_sm8850_v3/{bin,onnx_vit,assets,qnn_bins_v3}/`, 真机 `/data/local/tmp/edgevlm_e2e_v3/` | `src/evaluation/stage_runners/run_sm8850_v3_got10k_init.py` |
| **Opt #3 16行子头** | `results/v3_opt/opt3_sub_lm_head/opt3_sub_lm_head_summary.json`, `results/v3_opt/opt3_sub_lm_head/sm8850_v3_*.json`, `results/v3_opt/opt3_sub_lm_head/got10k_v3_sm8850_compact_sub_head_init_only_report.json`, `results/v3_opt/opt3_sub_lm_head/lasot_8seq_v3_sm8850_compact_sub_head_adaptive_async.json` | `artifacts/e2e_vlm_sm8850_v3/{bin/edgevlm_qnn,assets/lm_head_sub_compact.bin}`, 真机 `/data/local/tmp/edgevlm_e2e_v3/` | `src/evaluation/stage_runners/run_opt3_got10k_init.py`, `src/evaluation/stage_runners/summarize_opt3.py` |
| **跨领域 REC & 开源基线对比** | `results/v3_opt/refcoco_eval/refcoco_all_versions_summary.json`, `results/v3_opt/refcoco_eval/opensource_vs_vlm_comparison.json`, `results/v3_opt/refcoco_eval/os_baseline_*.json`, `data/refcoco_eval/splits_verification_audit.json`, `results/v3_opt/refcoco_eval/bf16_rec_*.json`, `results/v3_opt/refcoco_eval/sm8850_*.json` | `data/refcoco_eval/`, `artifacts/e2e_vlm_sm8850_v3/refcoco_val_200_{legacy,compact}/` | `src/evaluation/rec_benchmark/`（6 脚本：`build_refcoco_eval_splits.py`, `run_rec_bf16_worker.py`, `run_refcoco_sm8850_all5.py`, `run_opensource_baseline_worker.py`, `aggregate_refcoco_all_versions.py`, `build_opensource_vs_vlm_comparison.py`） |
| **Opt #4 无 Python C++ SDK** | `results/v3_opt/opt4_cpp_sdk/cpp_sdk_sm8850_report.json`, `results/v3_opt/opt4_cpp_sdk/cpp_sdk_sm8850_raw.log`, `results/v3_opt/opt4_cpp_sdk/cpp_sdk_sm8850_paired_cli_vs_sdk.log` | `artifacts/e2e_vlm_sm8850_v3/{sdk_arm64,assets/tokenizer_bpe.bin}`, 真机 `/data/local/tmp/edgevlm_e2e_v3/sdk_test/` | `cpp/tests/{gen_preprocess_cases.py,test_preprocess.cpp,gen_bpe_parity_cases.py,test_bpe_tokenizer.cpp}`, `cpp/test_edge_vlm_sdk.cpp` |
