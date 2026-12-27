# 从一次掉点排查学会端侧 VLM 部署

你已经做过推理部署，可以直接从这个问题开始。

> 同一张图、同一句话，浮点模型输出 `[128,245,630,790]`，手机却生成了 `[128,245,6302,790]`。同事建议把所有 W4 权重回退到 W8。你准备先做哪一个成本更低、信息量更大的实验？

这是构造的例子。先写下自己的猜测，学完第 3 节再回来答。**今天只做实验 4、5、6**。先预测哪一个指标会变，再运行，最后说出这个实验还证明不了什么。

```powershell
# 从仓库根目录运行，使用当前 Python 环境
python -X utf8 learn/edge_lab.py 4
python -X utf8 learn/edge_lab.py 5
python -X utf8 learn/edge_lab.py 6
python -X utf8 learn/edge_lab.py 6 --unaligned
```

[实验源码](edge_lab.py)直接调用仓库函数。使用 CPU、合成数据、随机权重和固定种子。实验 6 会导出一层 ONNX、跑 ONNX Runtime，并生成给 QNN 转换器的 JSON。加 `--keep` 可在打印的独立目录里查看文件。全部实验用 `python -X utf8 learn/edge_lab.py all`。本机已验证的组合是 Python 3.12、PyTorch 2.5、ONNX 1.21、ORT 1.20，另用到 NumPy、Pillow、safetensors。换环境时参考 [Python 依赖](../requirements-qnn.txt)。

这些练习无需下载模型、QAIRT 或连接手机。**验证范围到浮点 ONNX 和量化配置为止**。下文中 SM8850 的指标来自仓库文档，当前检出不含原始评测文件。完整复现另需相应权重、校准数据、QAIRT、Android NDK 和目标设备，路径见 [环境模板](../configs/project_env.example.sh)。

## 1. 先把一个请求和一套部署产物分开

**在线请求**。先读 [generate_bbox_from_vlm](../src/common/referring_utils.py#L280)，再读 [VlmAlgoProcess](../cpp/edge_vlm_api.cpp#L256)。打开 C++ 大文件时，直接跳到 [Impl::generate](../cpp/edgevlm_qnn.cpp#L3828)。

```text
原图 → CPU 缩放与归一化 [1,3,448,448] → HTP 上的 ViT + mlp1 → [1,256,2048] ┐
描述 → CPU 构造 prompt、BPE 分词、查 embedding → 预留 256 个图像位置       ┘
                                    ↓ 替换占位符，得到 [1,L,2048]
              HTP 上的 4 个分片依次执行，每片 7 层，按块处理输入
                                    ↓ 最后一个有效位置的 hidden
                 CPU 选第一个 token → 每次回送 1 个 token → 遇到 ] 停止
                                    ↓ compact 文本框
                   CPU 解析 0～1000 坐标 → 原图像素 → 跟踪器初始化或纠偏
```

**离线产物**。先看谁读写同一个文件，再研究内部算法。

| 要追的对象 | 谁生成 | 谁消费 | 首要检查 |
|---|---|---|---|
| 模型与投影层 | [数据构造](../src/referring_sot/build_referring_dataset.py#L478)、[LoRA 与 mlp1](../src/referring_sot/finetune_referring_lora.py#L89) | [视觉与 CPU 资产导出](../src/qnn_deploy/export_finetuned_vlm.py)、[LLM 导出](../src/qnn_deploy/export_plkv_llm.py) | 两端同一版权重、模板、tokenizer |
| `awq_scales.json` | [搜索](../src/quantization/quantize_awq_mixed.py#L182) | [静态层折叠](../src/common/qwen3_static_block.py#L196) | 哪些投影共用输入，各层实际折叠标志 |
| `sensitive_layers.json` | [敏感度排序](../src/quantization/quantize_awq_mixed.py#L578) | [编译端层名匹配](../src/qnn_deploy/compile_qnn_sm8850.py#L198) | 全局层号、分片内层号、节点名 |
| 两套 ONNX、校准列表、KV 范围 | [分片导出](../src/qnn_deploy/export_plkv_llm.py#L640) | [生成量化配置](../src/qnn_deploy/compile_qnn_sm8850.py#L284) | 张量名、形状、位宽、scale、offset |
| DLC、Context Binary | [compile_shard](../src/qnn_deploy/compile_qnn_sm8850.py#L541) | [C++ 加载图](../cpp/edgevlm_qnn.cpp#L3504) | 共享或独立文件、图名、IO 元数据 |
| 原始字符串、分段耗时 | C++ 引擎和 SDK | [基准评测](../src/qnn_deploy/run_sm8850_e2e_benchmark.py#L490)、[闭环跟踪](../src/referring_sot/vlm_sot_pipeline.py#L1103) | 样本配对、计时边界、冷启动与缓存 |

**快速自测**。实验 1 给出原始预测 `[500,200,100,600]`。解析器会重排左右端点，修复后 IoU 为 1，严格有效性仍为假。实验 2 把网格位置编号当作图像特征。首个池化输出是 `(0+1+16+17)/4=8.5`，说明 256→64 做了二维邻域平均。图像 token 数变化时，prompt 占位数、视觉输出和运行时配置要一起改。池化发生在视觉特征提取之后，因此 ViT 开销不会随之自动降到四分之一。

## 2. 实验 4 · 分清 AWQ 与 LPBQ

先跑 [量化粒度对照实验](granularity.py)。在仓库根目录执行 `python -X utf8 learn/granularity.py`，再加 `--peak 1` 去掉异常通道。观察 W4 权重矩阵第二行和第一行后四列何时恢复，再看合成历史 K 的注意力分数误差。权重的逐通道指输出行，实验中 K 的逐通道指每个 head 内的特征维 D，跨 head 和时间共享。K 的多尺度编码仅作 CPU 仿真，未验证板端支持。

**问题**。某个通道输入常常很大，这一列权重的小误差会怎样传到输出？

令 `X[N,I]` 为校准输入，`W[O,I]` 为权重。看 `Y=XWᵀ` 的一个输出，误差是 `Σ xᵢ·δwᵢ`。这解释了为什么单看权重 MSE 会漏掉重要通道。取正对角矩阵 `D=diag(s)`，有

```text
原始浮点输出    X Wᵀ = (X D⁻¹)(W D)ᵀ
量化后的近似    Ŷ(s) = (X D⁻¹) Q(W D)ᵀ
搜索目标        min_s mean((Y - Ŷ(s))²)
```

这里 `Q` 包括舍入和反量化。[搜索函数](../src/quantization/quantize_awq_mixed.py#L182)用激活绝对均值的不同幂构造候选尺度，包含原始基线。提供 `act_samples` 才走真实输出 MSE，否则用对角近似。Q/K/V 共用同一输入，折叠到前一个 RMSNorm 时要共用尺度。`down_proj` 的列乘 s，可让 `up_proj` 的对应行除以 s。若把除法移入 SiLU，一般有 `SiLU(x/s) ≠ SiLU(x)/s`。[在源码中找两行相反的乘除](../src/common/qwen3_static_block.py#L167)。

**LPBQ 决定 Q 怎样取整**。沿输入维每 128 个值一块。读 [compute_lpbq_encoding](../src/quantization/quantize_awq_mixed.py#L74)，用一行两块手算一遍。

1. 两块的绝对最大值为 7 和 2.1。W4 的理想步长分别为 1、0.3。
2. 通道尺度 `S=max(1,0.3)/16=0.0625`，每块整数系数 `k=clip(round(s_block/S),1,16)`，得到 16、5。
3. 有效步长是 `S·k`，得到 1、0.3125。第二块的 0.8 映射到 3，再还原到 0.9375。即使位宽与分组相同，直接用 0.3 的模拟器也会给出不同结果。

**本机观察**。实验 4 把大激活放在前四个通道。W4 LPBQ 的输出 MSE 约 0.2714，搜索后约 0.1118。测试时把大激活移到最后四个通道，同一组尺度使误差从约 0.3200 变成 0.3233。搜索成功与泛化是两件事。

**现在自己改一次**。把 `test[:, -4:]` 改为 `test[:, :4]`，保持测试样本独立。若收益恢复，说明通道分布比样本是否相同更值得关注。真实项目应分开保留校准集与验证集，按图文比例、目标大小、输出格式、prefill/decode 阶段统计误差，最后再比较任务指标。

## 3. 实验 5 · 坐标多了一位，先隔离哪一条路径

配套练习 [trace_drop.py](trace_drop.py) 从 [Track B 日志](../docs/optimization_log.md#L115) 的 62% → 50% 开始，复算净退化数，解析 case_41，再用项目的静态层分别扰动历史 K、V。先预测去掉异常通道后，哪一组误差会明显缩小。

```powershell
python -X utf8 learn/trace_drop.py
python -X utf8 learn/trace_drop.py --peak 1
```

两次运行使用相同的随机输入与初始权重。每次都以本组未量化的解码结果为参照，比较相对 L2 误差。单层实验没有独立 BOS，用 64 个普通历史位置的极值定标。它演示误差机制，无法复现整机准确率。若已有 `results/v2_tests/` 下的 `bf16_100_ref.json` 与 `sm8850_e2e_100_lpbq_bos_legacy.json`，加 `--real` 调用原项目的配对分析，查看每条退化样本。

先给开头那道题一个可执行的回答。**固定同一条输入和同一段正确输出前缀，在首个分歧位置比较 logits**。若两边各自采样，第一次分歧后连输入都变了，后面几十处差异很难归因。先保留未经解析修复的字符串和 token ID，再按下表逐项加变量。

| 对照 | 只改变什么 | 结果如何指导下一步 |
|---|---|---|
| 主机浮点 vs 静态浮点 | 图改写、分块和缓存逻辑 | 先检查图像张量、prompt ID、mask、位置、最后有效行及 KV 追加 |
| 静态浮点 vs W4/W8 伪量化 | 只换权重，保留高精度 KV | 找投影输出误差突增层，给候选层回退 W8 |
| K-only、V-only、K+V | 仅历史缓存按导出范围舍入 | 若只有 K 显著恶化，优先检查 post-RoPE K 的范围与异常维 |
| K8 vs 仅第 0 层 K16 | 保持相同权重、前缀、校准范围 | 若恢复，再比较成对均衡 + K8，权衡存储、量化误差和速度 |
| 主机模拟 vs 板端 | 比同一分片、同一时刻的输入输出 | 若只在设备发散，查真实编码、布局、分片传输及旧产物复用 |

读两处容易混淆的实现。[Int8KVCacheHooks](../src/quantization/quantize_awq_mixed.py#L673)挂在 `k_proj/v_proj`，按当前输出动态取尺度。K 还没过 QK-Norm 与 RoPE。另一处 [ExactSM8850StaticKVCache.update](../src/evaluation/bottleneck_analysis/run_part2b_exact_kv_isolation.py#L103)用导出的逐层静态范围，当前块直接参与注意力，存进历史时才量化，BOS 独立处理。后者适合隔离缓存误差，仍有 BF16 模拟和硬件计算的差别。

**为什么成对均衡有用？** 本项目 [apply_rope](../src/common/qwen3_static_block.py#L46) 把维度前后两半配对。128 维时，第 50 维与第 114 维旋转。若同一对都乘 c，二维缩放矩阵就是 `cI`，与任意位置的旋转矩阵可交换。对不同位置 m、n，令每对尺度一致且大于零，则

```text
(Rₘ D q)ᵀ(Rₙ D⁻¹ k) = (D Rₘ q)ᵀ(D⁻¹ Rₙ k) = (Rₘ q)ᵀ(Rₙ k)
```

[实现](../src/common/qwen3_static_block.py#L279)用每对 K、Q 权重峰值之比的平方根构造系数并限幅。实验 5 用 8 维头，放大第 0 维，配对维是 4。成对缩放时浮点点积保持一致，拆开后最大绝对差约 83。K8 步长缩小约 8 倍，点积 MSE 从 0.0901 到 0.0642。**步长缩小 8 倍不保证点积误差也缩小 8 倍**，因为 Q 同时被放大。实验只量化历史 K，用该样本极值作范围。真实部署还要看 Q 侧激活饱和、不同输入的裁剪率、首个错误 token 和最终 IoU。

**一个很隐蔽的混杂因素**。[导出脚本](../src/qnn_deploy/export_plkv_llm.py#L505)开启 `--decoupled-bos-kv` 时默认也启用 Q/K 均衡。想单独测 BOS，显式设置 `--no-rope-qk-equalize`，再跑同时开启的版本。每一组重新计算对应的 BOS KV 与校准产物。固定的 token、位置、权重和因果注意力让首位置可以预计算，模板改了也要核对第一个 token。

### 进阶练习 · 能把 K 的量化步长移到 Q 的哪里？

执行 `python -X utf8 learn/fold_scale.py`，对照 [五个小实验](fold_scale.py)。第二个实验里 Q 和历史 K 恰好都是二维，逐 token 和逐特征的尺度向量长度相同，错误广播也能运行。先猜哪一行结果会变，再依次检查尺度所在的轴、它是否在部署前已知、它能否穿过 RoPE。

设去掉零点的历史整数编码为 Z，所有 token 共享逐特征步长 s。RoPE 后可以直接算 `Z @ (q * s)`。若把缩放移到 RoPE 前的 `q_norm.weight`，还要求同一旋转对的系数相等，且所有共享这组权重的头都适用。项目同时改变 Q 和 K，避免只改 Q 造成 BOS、历史和当前块的分数失配。对均衡系数 c 和均衡后统一步长 s₀，在同样的舍入、限幅、零点条件下，`round((K/c)/s₀)` 等于 `round(K/(c*s₀))`。实验最后一行分别检查两种量化写法之间的差，以及量化结果与浮点基准之间的差。

## 4. 实验 6 · 沿着一行权重走到 QNN

先在 [实验源码](edge_lab.py) 中找 `overrides`。缩小版保留真实 `StaticQwen3Layer`、GQA、Conv 投影、独立 BOS 和普通历史 KV。这里的层宽 256，真实模型宽 2048。

```powershell
python -X utf8 learn/edge_lab.py 6 --keep
python -X utf8 learn/edge_lab.py 6 --k16
python -X utf8 learn/edge_lab.py 6 --unaligned
```

先看三组证据，每次只动一个变量。

1. **折叠与导出**。用折叠前结果对照折叠后的 PyTorch 和 ONNX Runtime，比较 `hidden_out/nk_0/nv_0`。本机默认例子的最大绝对误差均小于 `1e-6`。这一步用浮点权重，尚未运行硬件量化图。[Conv1x1Linear](../src/common/qwen3_static_block.py#L14) 把输入从 [B,T,I] 改排为 [B,I,1,T]，权重由 [O,I] 改为 [O,I,1,1]。卷积核只跨通道求和，每个位置仍算同一个线性变换。这样能在目标后端走 Conv 的 LPBQ 路径，换芯片时应重测布局转换成本与算子支持。
2. **编码**。只有 `o_proj` 被指定为 W8。其他投影期望 W4 LPBQ。检查 JSON 中的 `compressed_bw=4`、`bw=8`、`block_size=128`。实验用 `scale` 和 `per_block_int_scale` 恢复 `q_proj` 两块的步长，与伪量化函数比对。**AWQ 尺度已折进浮点权重，JSON 记录的是折叠后权重的量化尺度。** 两条路径共用编码函数，一致性检查仍需转换器和板端独立验证。
3. **激活**。`pk_0` 表示历史 K 输入，`nk_0` 是要写回的新增 K。合成范围 [-5,5] 下，8 位步长 `10/255≈0.039216`，16 位变成 `10/65535≈0.000153`。这里的约定是 `x≈(q+offset)·scale`。`--k16` 同时改变新旧 K，V 仍为 8 位，BOS 仍为 16 位。项目实际校准用 [分位数与留量](../src/qnn_deploy/export_plkv_llm.py#L640)。

**故障复现**。`--unaligned` 把中间宽度设为 192。`down_proj` 的输入宽度不能被 128 整除。[主机 LPBQ 模拟](../src/quantization/quantize_awq_mixed.py#L92)会补齐，[配置生成函数](../src/qnn_deploy/compile_qnn_sm8850.py#L162)会退到 `PER_CHANNEL W4`，[调用方](../src/qnn_deploy/compile_qnn_sm8850.py#L320)仍把该分支计入 LPBQ。因此实验中汇总为 6，真实 JSON 为 5。`gate_proj/up_proj` 改的是输出宽度，仍可按输入维分块。原模型的 2048、6144 均能整除 128，这个反例针对迁移到不同模型的风险。做发布检查时应按节点名核对 `enc_type`，并记录所有回退项。

### 有真模型和设备后，怎样继续

按 [仓库复现命令](../README.md) 分阶段执行。这里每一步都给出一个能决定是否继续的检查。

| 阶段 | 检查与失败时的第一步 |
|---|---|
| 导出 | 确认 `export_plkv_summary.json` 中各分片层号、AWQ、均衡、校准列表及范围。抽同一输入比较 PyTorch 和 ORT |
| 生成配置 | 用已有 ONNX 与摘要，给 LLM 编译命令加 `--dry-run-overrides`。检查 prefill/decode 两份 JSON 的新旧 KV 编码，并确认全局敏感层映射正确。实验 6 的小图只用于教学 |
| 转换 | [build_converter_command](../src/qnn_deploy/compile_qnn_sm8850.py#L479) 将 ONNX、样本列表和 overrides 交给转换器生成 DLC。对照实际日志核对命名、未命中的覆盖项、权重布局及量化方式 |
| 编译 | [build_context_binary_command](../src/qnn_deploy/compile_qnn_sm8850.py#L510) 将同一分片的两套 DLC 交给 HTP 后端，结合 [v81 配置](../configs/qnn_htp_v81_weight_share.json) 生成上下文。核对是否真的共享成功，是否退回两个文件 |
| 运行 | [运行时](../cpp/edgevlm_qnn.cpp#L1580) 从图元数据读取实际维度。检查图名、dtype、量化参数、内存注册，按分片导出中间结果，定位首个偏差。需要算子耗时再用 [profile 脚本](../src/qnn_deploy/profile_qnn_shards.py#L219) |
| 验收 | 相同样本顺序和输出格式，分别报告冷启动、热请求、缓存命中、持续负载，附 p50/p90、RSS、能耗、解析失败数及配对准确率 |

特别注意 [compile_shard](../src/qnn_deploy/compile_qnn_sm8850.py#L615) 会复用已有 DLC 或 bin。每组 A/B 用独立的 `--compile-subdir` 和 `--bin-dir`，保留模型、ONNX、JSON、二进制的哈希和编译日志。否则会出现 JSON 已变、运行的图没变的情况。

继续看 [运行时推演、两周练习与面试追问](interview.md)。
