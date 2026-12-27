# 端侧 VLM 指代追踪微调、混合精度量化、Sim-to-Device 对齐与 SM8850 QNN 部署技术报告

v1 历史基线日期：2026-12-07 ｜ v2 12 项升级实测日期：2026-12-15 ｜ v3 瓶颈归因与 Opt #1/#2 实测日期：2026-12-15 ｜ **Opt #3/#4 & 跨领域/开源基准：2026-12-16~18**  
模型基座：`OpenGVLab/InternVL3_5-2B`（InternViT-300M + Qwen3-1.7B, 28 层）  
实测硬件：8× NVIDIA A100-PCIE-40GB（主机训练/量化搜索/主机 VLM+SOT 与开源基线对比）+ **Qualcomm SM8850 真机**（`canoe` / `SM8850-RefDevice`，两台同型号设备 `<SM8850_DEVICE_SERIAL>` & `<SM8850_DEVICE_SERIAL_2>`，QAIRT `2.48.1`，HTP `v81`，`soc_id=87`）

> **边界、口径与如实说明（请优先阅读）**
> 1. **v1 / v2 / v3 三代严格隔离留存（零覆盖）**：
>    - 第 1–4 节保留 2026-12-07 的 v1 历史基线（`results/`、`artifacts/e2e_vlm_sm8850/`）；
>    - 第 5–6 节记录 12 项端侧架构评审整改与 v2 全量 SM8850 实测（`results/v2_tests/`、`artifacts/e2e_vlm_sm8850_v2/`）；
>    - **第 7 节完整呈现 Track A/B 双轨法医级瓶颈诊断、Optimization #1（无损 RoPE Q/K-Norm 均衡 + 扩展校准）、Optimization #2（万级多域零泄漏双格式 SFT + 真实解冻 `mlp1`）、Optimization #3（16 行任务裁剪 FP32 Compact Sub-Head + `MADV_RANDOM` + `--coord-fsm`）与 Optimization #4（无 Python、零 `std::exit` 持久化 Android HAL C++ SDK `libEdgeVLM.so` + 原生预处理/BPE 分词 + 可选 Android JNI `libEdgeVLM_jni.so`），以及 `v3` 在 SM8850 真机上的终极验收结果**（`results/v3_opt/`、`artifacts/e2e_vlm_sm8850_v3/`、`/data/local/tmp/edgevlm_e2e_v3/`）；**第 8 节提供 RefCOCO / RefCOCO+ / RefCOCOg / Flickr30k 跨领域泛化与遗忘实测、SM8850 五代硬件同台对比，以及与 `SAM3` / `GroundingDINO-Base` / `MM-GroundingDINO-Large` / `LLMDet-Large` 的 6 基准横向对照与 `Acc@0.5` vs `mAP` 口径辨析**。完整时间线优化实录另见 [optimization_log.md](optimization_log.md)。
> 2. **已解决项与剩余工程边界如实声明**：
>    - v2 遗留的 `--train-mlp1` 与 `compact` 重训缺口、SM8850 4 位数越界失真 Bug、Stage 5 CPU `lm_head` 热节流与 `~628 MB` Host RSS、以及 **进程级 `std::exit` / Python 预处理依赖 / 持久化 HAL & JNI 封装** 均已通过 Opt #1–#4 全面闭环：Compact 模式下实测 **LaSOT-100 `69.0%`（`577.9 ms` / `+FSM 567.2 ms`，`59.45 tok/s`，`332.7 MB` RSS）**、**GOT-10k `val` `AO = 0.6336`（`588.1 ms`, `332.5 MB` RSS, 0 CPU 热节流）**、**LaSOT 8 序列闭环 `88.12%`（`49.46 FPS`）**，以及 **无 Python `libEdgeVLM.so` 持久化句柄真机实测（`Init 2.34 s` → RGB `653.8 ms` / NV21 `604.7 ms` / 缓存热命中 `412.0 ms`, `342.6 MB` RSS, LaSOT-10 CLI vs SDK `10/10` 逐字一致）**；
>    - **剩余诚实边界**：(a) 开放文本 Legacy 模式若需全 151,936 词表且用 `fp16_embed + q8_lm_head` 仍需 `~627 MB` RSS（低内存可切 `q8+q4` 维持 `332 MB`）；(b) 研究侧 Python 脚本 `vlm_sot_pipeline.py --qnn-mode adb` 保留独立 CLI 子进程模式以复现实验，纯手机离线闭环还需将 `LightTrackM` 上 HTP 并接入已交付的 `libEdgeVLM.so` 持久化句柄。
> 3. **内存与包体口径对比**：
>    - v1 历史基线：5 个 Context Binary `1,523.54 MiB` + 词表 `892.57 MiB` ≈ `2.36 GiB`，Host RSS `439.73 MiB`；
>    - v2 低内存配置（`q8+q4`）：5 个 Context Binary `1,070.60 MiB`（LLM `752.05 MiB`）+ 词表 `465 MiB`，Host RSS `332.2 MB`；
>    - **v3 + Opt #3 终极 Compact 配置（`fp16_embed` `MADV_RANDOM` + `lm_head_sub_compact.bin` `128.1 KiB`）**：5 个 Context Binary **`1,072.70 MiB`**（`v3` ViT+`mlp1` `318.75 MiB` + 4×7L 174 W4-LPBQ / 22 W8 + RoPE Q/K-Eq `753.95 MiB`）+ 按需缺页 `embed_tokens_fp16` + **`128.1 KiB` 16 行无损 FP32 子头**，Host 峰值 RSS 压回 **`332.5–332.7 MB`**（全词表 `fp16+q8` 资产仍保留于 `assets/` 供 Legacy 模式使用）。

---

## 1. 端侧指代追踪微调与 VLM + SOT 协同方案（v1 主机 A100 基线）

### 1.1 数据集构建（严格按视频序列隔离）
- 脚本：`src/referring_sot/build_referring_dataset.py`
- 数据源：LaSOT（扫描 1,392 条含 `nlp.txt` 与 `groundtruth.txt` 的有效序列，过滤遮挡与出视野帧）
- 序列隔离划分（随机种子 `2481`，训练/校准/测试序列交集为空）：
  - 训练集：600 样本（从 974 条训练序列池采样，覆盖 300 条序列），同步生成 `ms-swift` 格式 `data/referring/ms_swift_train.jsonl`
  - 校准集：64 样本（139 条独立序列池）
  - 测试集：120 样本（279 条独立序列池）
  - 视频追踪评测集：8 条独立测试视频序列 × 前 100 帧 = 800 帧（`data/referring/tracking_eval.json`）

### 1.2 LoRA 微调与视觉 Token 预算消融
- 脚本：`src/referring_sot/finetune_referring_lora.py`、`src/common/referring_utils.py`
- **历史实测权重范围如实更正**：历史归档模型（`tb64`/`tb256`）冻结 `vision_model`，对 `language_model` 全部 7 类线性层（`q/k/v/o/gate/up/down_proj`，`r=16, alpha=32`，可训练参数 17.43M / 0.85%）执行 LoRA 微调并合并权重。旧版脚本虽将 `mlp1.requires_grad` 设为 `True`，但 `extract_feature()` 整体位于 `torch.no_grad()` 内——**逐张量比对本地 `tb256` checkpoint 与基座模型确认，6 个 `mlp1.*` 参数 `max_abs_diff = 0.0`**。下表历史结果实为**纯语言模型 LoRA 微调**；该缺陷已在最新代码中通过 `--train-mlp1` 拆分前向修复并经真实 GPU 梯度验证（见第 5.3 节）。
- 独立测试集（100 条，主机 A100 BF16；注：64/256 组训练预算分别为 400×2 与 600×3）：

| 方案 | 视觉 Token 预算 | 训练规模 | 格式解析率 | Acc@0.5 | Mean IoU |
|---|---:|---|---:|---:|---:|
| 原始 InternVL3.5-2B（压缩 Token 未微调） | 64 | - | 0.0% | 0.0% | 0.0000 |
| LoRA 微调（64-Token 2×2 空间池化，仅 LLM LoRA） | 64 | 400 样本 × 2 epoch | 100.0% | **29.0%** | 0.2770 |
| 原始 InternVL3.5-2B（原分辨率未微调） | 256 | - | 4.0% | 2.0% | 0.0135 |
| **LoRA 微调（256-Token 全网格，仅 LLM LoRA）** | **256** | **600 样本 × 3 epoch** | **100.0%** | **65.0%** | **0.5794** |

### 1.3 “低频 VLM 语义定位 + 高频轻量级 SOT 追踪”协同方案（v1 主机 A100 同步基线）
- 脚本：`src/referring_sot/vlm_sot_pipeline.py`
- **历史基线边界**：下表 800 帧实测运行于 **主机 NVIDIA A100 GPU（BF16 VLM + LightTrackM 1.97M）**，采用旧版固定周期 `f_idx % 30 == 0` 同步阻塞重锚（32 次 VLM / 4% + 768 次 SOT / 96%）。`55.26 FPS` 仅计 SOT 耗时（主机 VLM 单次均值 `1,063.99 ms`，同步综合约 `16.7 FPS`）。**v2 主机与 SM8850 真机自适应异步闭环实测见第 6.4 节！**

| 协同配置（v1 主机 A100 同步基线） | VLM 调用次数 | SOT 调用次数 | 800 帧整体 Acc@0.5 | 整体 Mean IoU | SOT-Only 速度 | 同步估算综合吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| VLM(64-Token, BF16) + LightTrackM | 32 (4%) | 768 (96%) | 41.63% | 0.3788 | 52.06 FPS | ~16 FPS |
| **VLM(256-Token, BF16) + LightTrackM** | **32 (4%)** | **768 (96%)** | **89.12%** | **0.7232** | **55.26 FPS** | **~16.7 FPS** |

---

## 2. AWQ/LPBQ 混合精度量化与 Sim-to-Device 对齐（v1 历史基线）

### 2.1 v1 主机 AWQ 混合精度伪量化（`group_size=128`，历史 A100 基线）
- 历史数据（`results/quantization/awq_mixed_eval.json`，100 样本）使用旧版 `group_size=128` 浮点伪量化与对角近似目标（174 W4 / 22 W8 / 1 BF16），与第 4 节历史 SM8850 PLKV（`per_row`、28 W4 / 168 W8、无 AWQ 折叠）粒度不同。**v2 真实输出 MSE AWQ + LPBQ `g128` 与 SM8850 同粒度编译结果见第 6.1 节。**

| 量化策略（v1 256-Token，100 样本，GPU `g128` 伪量化） | 精度分布 (W4 / W8 / BF16) | KV Cache | Acc@0.5 | 相对 BF16 | Mean IoU |
|---|---|---|---:|---:|---:|
| BF16 基线 | 0 / 0 / 197 | BF16 | 65.0% | - | 0.5794 |
| Naive W4A16 (`g128`) | 196 / 0 / 1 | BF16 | 67.0% | +2.0% | 0.5620 |
| AWQ W4A16 + 敏感层 W8A16 (`g128`) | 174 / 22 / 1 | BF16 | 62.0% | -3.0% | 0.5649 |
| **AWQ W4A16 + 敏感层 W8A16 + INT8 KV (`g128`)** | **174 / 22 / 1** | **INT8** | **64.0%** | **-1.0%** | **0.5680** |

> 64-Token（80 样本，`awq_mixed_eval_tb64.json`）历史对照中，Naive W4A16 跌 `-10.0%`（`27.5% → 17.5%`），AWQ 混合精度恢复至 `27.5%`（`+INT8 KV` `25.0%`）。

### 2.2 v1 历史 4 层 SM8850 三方逐层对齐基线
- `results/sim_to_device/alignment_report.json`（注：使用 `BASE_MODEL_DIR` 基座 `layers[0..3]`、201M 参数，旧脚本复制了 Layer 0 KV；**v2 全 28 层微调模型真实因果 KV + Top-1/KL 实测见第 6.1 节**）：

| 变体（v1 基座 4 层真实权重，`per_row`） | Context Binary | Layer 0 Cos (FP32→真机) | Layer 3 Cos (FP32→真机) | Layer 3 Rel-L2 (FP32→真机) | Sim vs SM8850 Cos |
|---|---:|---:|---:|---:|---:|
| `qwen3_4L_w4a16` | **97.93 MB** | 0.995527 | 0.980821 | 0.195772 | **0.999998** |
| **`qwen3_4L_mixed_w4w8`** (`down`/`o_proj` W8A16) | **129.87 MB** | **0.997722** | **0.989322** | **0.148029 (-24.4%)** | **0.999998** |
| `qwen3_4L_w8a16` | 193.67 MB | 0.999984 | 0.999952 | 0.009813 | **0.999998** |

---

## 3. QNN 静态图拆分、Zero-Expand GQA 与单分片 Profiling（v1 历史实测）

- 脚本：`src/qnn_deploy/profile_qnn_shards.py`（`results/qnn_profile/qnn_sm8850_profile.json`）
- 剖析 7 层 `decode_7L_seq1` 定位到 GQA `Expand` 消耗 `46M / 73.7M` HTP cycles（63%）；改写为**纯 4D Zero-Expand GQA**（同时避开 5D Softmax 死锁）后，SM8850 `qnn-net-run --shared_buffer --perf_profile burst` 实测如下：

| 模块（SM8850 HTP v81 `qnn-net-run` 实测） | Context Binary | 峰值 RSS | 优化前耗时 | **优化后 HTP Accelerator（均值 / 最快）** | 加速比 | FP32 对齐 Cos |
|---|---:|---:|---:|---:|---:|---:|
| 完整 `Vision Encoder` (316M, **W8A16**) | 318.58 MB | 328.04 MB | 640.9 ms | **658.07 ms / 633.88 ms** | - | **0.9943** |
| 完整 `Vision Encoder` (316M, W8A8 对比) | 313.35 MB | 323.04 MB | - | 353.15 ms / 341.73 ms | 1.86× | 0.4893 (精度崩溃) |
| 7 层 LLM `Prefill` (`seq=64`, W4A16 + INT8 KV) | 171.91 MB | 181.54 MB | 108.0 ms | **40.03 ms / 35.93 ms** | **2.70×** | - |
| 7 层 LLM `Decode` (`seq=1`, W4A16 + INT8 KV) | 171.45 MB | 181.04 MB | 106.3 ms | **17.23 ms / 16.22 ms** | **6.17×** | - |

---

## 4. SM8850 真机完整 28 层端到端 C++ 部署（v1 历史 10 样本 PoC 基线）

- 归档结果：`results/e2e_sm8850/sm8850_e2e_report.json`、`artifacts/e2e_vlm_sm8850/compile_plkv_summary.json`
- **v1 编译配置**：QNN Mixed W4/W8 A16 + Per-Layer INT8 KV（无 AWQ 折叠、`per_row` 整行量化、28 层 W4 / 168 层 W8），4×7L 权共享 LLM Context **`1,204.99 MiB`** + ViT W8A16 `318.55 MiB` = **`1,523.54 MiB`（1.49 GiB）**。
- **v1 历史 10 样本 PoC 实测（去首条冷启动，均生成 32.7 冗长 Token）**：
  - 性能：ViT **`120.36 ms`**、28L Prefill **`281.92 ms`**、TTFT **`410.72 ms`**、Decode **`28.54 tok/s`**（4 分片循环 `33.76 tok/s`）、NEON Q8 `lm_head` **`5.42 ms`**、端到端 **`1.51 s`（1,508.65 ms，Decode 占 72.8%）**、Host 峰值 RSS **`439.73 MiB`**。
  - 精度（PoC 10 样本，完整测试集 120 条）：BF16 `7/10`（`mIoU 0.6041`）；SM8850 宽松解析 `9/10`、**严格格式率 `6/10`**、**`Acc@0.5 = 5/10`（50.0%，Wilson 95% CI `[23.7%, 76.3%]`）**、**对 GT `Mean IoU = 0.4436`（Bootstrap CI `[0.200, 0.665]`）**、对 BF16 `Mean IoU = 0.6709`（`case_1` 输出 `2228`、`case_4` 输出 `7912`、`case_7` 含 `,,` 叠字）。

---

## 5. 十二项端侧架构评审修复与关键工程突破

针对 v1 基线的 12 项系统性评审缺口，本仓库完成了全链路重构（全部通过独立单元测试、NDK r27d `arm64-v8a` & x86_64 CMake 零错构建、ASan/UBSan/TSan 与 QAIRT 2.48.1 DLC 验证）：

1. **Issue #1（Sim 与 QNN 编译量化粒度一致 + QAIRT HTP v81 `Conv1x1Linear` 突破）**：
   - `quantize_awq_mixed.py`（919 行）与 `compile_qnn_sm8850.py`（898 行）统一支持 Qualcomm **LPBQ**（`--quant-granularity lpbq --block-size 128`）与 `per_row`；
   - **QAIRT 2.48.1 HTP v81 关键排障**：实测发现 ONNX `MatMul`（`FullyConnected_w_blk_exp_scale`）在 HTP v81 prepare 阶段报错 `no properties registered for q::GenPad`，而 1×1 `Conv2d`（`Conv2d_w_blk_exp_scale`）原生完整支持 LPBQ (`block_size=128`) + Prefill/Decode 权重共享！在 `qwen3_static_block.py`（635 行）中实现 `Conv1x1Linear`（`--use-conv1x1-proj`，LPBQ 自动开启，对外保留 2D `.weight` 兼容无损 AWQ 折叠），并经 `--export_format dlc` → `libQnnModelDlc.so` 完整跑通全部 4×7L 权共享分片编译。
2. **Issue #2（真实输出 MSE AWQ + 无损 `down_proj -> up_proj` 折叠）**：采集真实激活批次最小化 `||XW^T - XW_q^T||_2^2`，导出 `awq_scales.json/.pt` 由 `export_plkv_llm.py`（743 行）消费；在 SwiGLU 内部无损折叠 `up_proj /= s, down_proj *= s`（FP32 误差 `3.58e-7`，不碰 RMSNorm），`per_row` 模式下自动跳过 RMSNorm 折叠。
3. **Issue #3（全 28 层真实因果 KV 对齐 + `lm_head` Top-1/KL）**：`sim_to_device_align.py`（1,018 行）默认 `--input-mode real --layers all`（真实 28 层因果 KV 传播），新增离群统计与 `final_norm + lm_head` Top-1/Top-5/KL/JS 指标。
4. **Issue #4（Decoupled A16 BOS KV + Split-BOS 注意力）**：`StaticQwen3DecoupledBOSPerLayerKVShard`（`--decoupled-bos-kv`）分离 A16 `bos_k_0..6`/`bos_v_0..6` 与正常 Token INT8 `pk_0..6`/`pv_0..6`，图内分别计算 BOS/past/cur 注意力分数并在 Softmax 前拼接 A16 scores，杜绝 QNN `Concat` 提升 INT8 位宽；`prepare_bos_kv_calib.py`（625 行）排除 BOS 槽位校准并输出逐层 SQNR 报告。
5. **Issues #5–#9（原生 C++ 引擎全面升级，`cpp/edgevlm_qnn.cpp` 4,302 行）**：
   - `ShardKVCache` 直接绑定解码图缓冲省去 29.3 MB 冗余分配 + `--legacy-mode` 对照 + `pack_for_prefill` 越界守卫；
   - `PersistentLmHeadRunner` 持久化线程池 + 64 B 顺序流式 4 行展开 NEON Q8 & **编译期特化 `G=32/64/128` W4 核**（修复 Oryon L1D set-aliasing）；
   - `RpcMemLoader` 动态加载 `libcdsprpc.so` + `QnnMem_register` 实现 **`QNN_TENSORMEMTYPE_MEMHANDLE` 零拷贝**（自动回退 `RAW`）+ 相邻分片 `try_alias_tensor_from_peer()` / `FUSED_QUANT_RESCALE` 融合 `UFIXED16` 直传；
   - `export_finetuned_vlm.py` 新增 `lm_head_q4.bin`（g64 168 MiB）与 `embed_tokens_q8.bin`（298 MiB），检测 `tie_word_embeddings=false` 并提供 `--lm-head-mode` / `--embed-mode` / `--unified-vocab`；
   - `ModelConfig` 动态推断 `graph_max_kv_len` 并独立于 `--max-kv-len` 逻辑上限、自动检测 `bos_k_0`；`PromptCache` 实现 128-bit 视觉哈希防跨图误命中、系统前缀/全提示复用与 **TTFT 之外延迟异步落盘**；修复 `cpp/CMakeLists.txt` Android bionic 链接错误。
6. **Issues #10–#12（微调、异步协同与大样本评测）**：`finetune_referring_lora.py` 新增 `--train-mlp1` 梯度流拆分与 `mlp1.pt` 保存；`vlm_sot_pipeline.py` 实现 `PyTorchVLMBackend` / `QnnDeviceVLMBackend`、`AdaptiveReanchorController` 与 `--async-vlm` 运动补偿/IoU 门控；`run_sm8850_e2e_benchmark.py`（946 行）新增 100 样本默认配置、`compact|legacy`、`--stop-string`、Wilson/Bootstrap 95% CI 与 v2/v3 路径隔离参数。

---

## 6. v2 全量 SM8850 真机硬件实测报告（2026-12-15，`results/v2_tests/`）

以下所有指标均直接来自独立核验通过的隔离产物 `/path/to/workspace/edge-vlm/artifacts/e2e_vlm_sm8850_v2/` 与 `/path/to/workspace/edge-vlm/results/v2_tests/`。

### 6.1 真实 MSE AWQ 搜索、Decoupled BOS 校准、全 28 层对齐与 4×7L LPBQ 真机编译

1. **AWQ 真实输出 MSE 搜索（LPBQ `g128`，`results/v2_tests/awq_lpbq/`）**：
   - 全 28 层均搜得非零最优 `alpha`：真实输出 MSE 平均降幅 **`mlp_down`（`down_proj -> up_proj`）30.7%（最高 93.4%）**、**`attn_qkv` 29.2%（最高 43.1%）**、**`mlp_gate_up` 19.6%（最高 63.1%）**；
   - 80 样本微调 `tb256` 仿真评测（`awq_mixed_eval.json`，175 层 W4-LPBQ + 21 层 W8）：BF16 `60.00%`（mIoU `0.5511`）、Naive W4-LPBQ `63.75%`（`0.5479`）、AWQ+Mixed `58.75%`（`0.5226`）、**AWQ+Mixed+解耦 BOS INT8 KV `58.75%`（mIoU `0.5240`，解析率 `100%`，INT8 KV 掉点 `0%`）**。
2. **Decoupled BOS KV 校准（`results/v2_tests/bos_calib/bos_decoupling_snr_report.json`）**：
   - 正常 Token 采用精确无裁切 min/max（严格排除 BOS slot 0）：**28/28 层零负增益**，Key INT8 SQNR 均值 **`+0.65 dB`（最大 `+3.74 dB`）**，Value 均值 **`+0.16 dB`（最大 `+4.50 dB`）**，BOS A16 SQNR **`74.9–83.1 dB`**。
3. **4×7L SM8850 HTP v81 权共享 LPBQ + Decoupled BOS 实编译产物（`results/v2_tests/compile_lpbq_bos_summary.json`）**：
   - 严格对齐 `sensitive_layers.json` 的 **175 层 W4-LPBQ（`block_size=128`）+ 21 层 W8-per-channel**（4 分片全部 `weight_shared: true`，总编译耗时 `238.9 s`）：

| Context Binary（`qnn_bins_lpbq_bos/`） | 权重分布（W4-LPBQ / W8） | 张量接口（`qnn-context-binary-utility` 核验） | v1 `per_row` 体积 | **v2 `lpbq_bos` 体积** | 压缩收益 |
|---|---|---|---:|---:|---:|
| `shard0_ws_v81.bin`（L0~6） | 48 / 1 | 32 in / 15 out（7×`bos_k/v` U16 + 7×`pk/pv` U8） | `259.25 MiB` | **`184.84 MiB`** | `-28.7%` |
| `shard1_ws_v81.bin`（L7~13） | 49 / 0 | 同上 | `259.25 MiB` | **`178.94 MiB`** | `-31.0%` |
| `shard2_ws_v81.bin`（L14~20） | 49 / 0 | 同上 | `343.24 MiB` | **`178.95 MiB`** | `-47.9%` |
| `shard3_ws_v81.bin`（L21~27） | 29 / 20 | 同上 | `343.25 MiB` | **`209.32 MiB`** | `-39.0%` |
| **28L LLM 总计** | **175 W4-LPBQ / 21 W8** | 全部权共享 + Decoupled BOS | **`1,204.99 MiB`** | **`752.05 MiB`** | **`-37.6%`** |
| 含 ViT W8A16（`318.55 MiB`）总计 | + ViT W8A16 | - | `1,523.54 MiB` | **`1,070.60 MiB`（1.05 GiB）** | **`-29.7%`** |

4. **全 28 层真实多模态因果 KV + `lm_head` 对齐（`results/v2_tests/sim_to_device_28L.json`，微调 `tb256`，16 评估 Token，离群比 `max/p50=28.06`）**：

| 量化方案（全 28 层真实权重） | Layer 27 Cos | Layer 27 Rel-L2 | `lm_head` Top-1 | Top-5 Overlap | Logit KL 散度 | 相对 `per_row` KL 降幅 |
|---|---:|---:|---:|---:|---:|---:|
| `w4a16_per_row` | 0.6617 | 0.8217 | 31.25% | 28.75% | 3.3822 | 1.0× |
| `w4a16_lpbq_b128` | **0.8351** | 0.5792 | **43.75%** | 52.50% | **1.5480** | **2.18× 更低** |
| **`mixed_w4w8_lpbq`** | **0.9762** | **0.2187** | **75.00%** | **80.00%** | **0.2525** | **13.40× 更低** |
| `w8a16_per_row` | 0.9951 | 0.0990 | 93.75% | 91.25% | 0.0293 | 115.4× |

### 6.2 控制变量 SM8850 C++ 引擎 5 配置硬件 A/B 矩阵（`results/v2_tests/cpp_sm8850_ab_report.json`）

在 SM8850（`/data/local/tmp/edgevlm_e2e_v2/`）使用相同 10 条样例与既有 `qnn_bins_plkv`（稳态 case 1..9 均值；Acc@0.5 / mIoU 统计全部 10 条）：

| 配置 | 关键参数（`--bins-subdir qnn_bins_plkv --max-tokens 36 --threads 6`） | Decode tok/s | HTP-Only tok/s | `lm_head` ms | Prefill ms | TTFT ms | E2E ms | Peak RSS MB | `MEMHANDLE` | Acc@0.5 | mIoU vs GT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **(A) Legacy** | `--legacy-mode --lm-head-mode q8 --embed-mode fp16 --no-prompt-cache` | 29.26 | 34.83 | 5.47 | 278.27 | 413.15 | 1,484.15 | 438.57 | 0 (RAW) | 0.50 | 0.4437 |
| **(B) Opt Q8+FP16** | `--shared-buffer --lm-head-mode q8 --embed-mode fp16 --no-prompt-cache` | **31.29** (`+6.9%`) | **37.47** (`+7.6%`) | **5.27** | 272.54 | 406.42 | **1,407.61** | 357.95 (`-80.6 MB`) | **266/266** | **0.50** | **0.4385** |
| **(C) Opt W4+FP16** | `--shared-buffer --lm-head-mode q4 --embed-mode fp16 --no-prompt-cache` | 30.22 | 37.40 | 6.35 | 271.19 | 407.48 | 1,455.44 | **357.71** | **266/266** | 0.40 | 0.3496 |
| **(D) Opt W4+Q8** | `--shared-buffer --lm-head-mode q4 --embed-mode q8 --no-prompt-cache` | 30.32 | **37.50** | 6.31 | **250.53** | **379.96** | 1,409.87 | 357.82 | **266/266** | **0.50** | 0.4146 |
| **(E) Opt W4+Q8+PCache** | `--shared-buffer --lm-head-mode q4 --embed-mode q8 --prompt-cache --prompt-cache-dir .../pcache` | 30.09 | 37.21 | 6.35 | 277.60 | 414.37 | 1,448.13 | 370.30 | **266/266** | **0.50** | 0.4114 |

- **词表体积瘦身**：`embed_tokens_q8.bin`（298 MiB）+ `lm_head_q4.bin`（168 MiB, g64）总计 **`465 MiB`**，较 FP16+Q8（`891 MiB`）直降 **`47.8%`**；
- **`PromptCache` 热命中与跨进程磁盘重载实测（`case_0` 333 Tokens）**：不同图片间安全命中 4 个纯文本系统前缀（零跨图视觉泄漏）；重复 `case_0` 内存热命中 **333/333 Token**，`prefill_ms = 18.30 ms`（`-15×`）、`ttft_ms = 149.58 ms`、`e2e_ms = 1,288.07 ms`（输出比特一致）；新进程从磁盘加载 10 条缓存条目后命中 **333/333 Token**，`prefill_ms = 17.70 ms`、`ttft_ms = 220.16 ms`（输出比特一致）。

### 6.3 SM8850 100 样本端到端全量基准（`N=100`, `seed=2481`, `results/v2_tests/sm8850_e2e_100_*.json`）

在 SM8850 真机上连续跑完 **500 次完整 28 层端到端推理**（统一开启 `--shared-buffer --embed-mode q8 --no-prompt-cache`，`legacy` 设 `max_new_tokens=40, stop="</box>"`，`compact` 设 `max_new_tokens=22, stop="]"`）：

| 配置（相同 100 样本，`seed=2481`） | LLM Bins | Peak RSS | Acc@0.5 (95% Wilson CI) | Mean IoU vs GT (95% Boot CI) | Parse / Strict | Avg Toks (Dec%) | TTFT ms | HTP / E2E tok/s | Avg E2E ms (`p50 / p90`) |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| **A100 BF16 参考（legacy）** | FP16 | - | `62.0%` `[52.2, 70.9]` | `0.5582` `[0.491, 0.625]` | `96% / 96%` | `27.4` | - | - | `1,259.9` (`1247 / 1407`) |
| **A100 BF16 参考（compact 0-shot）** | FP16 | - | `44.0%` `[34.7, 53.8]` | `0.4033` `[0.350, 0.455]` | `96% / 96%` | `19.8` | - | - | `819.3` (`814 / 880`) |
| **SM8850 v1 `plkv` + Opt W4（legacy）** | `1,205.0 MiB` | `358.0 MB` | `47.0%` `[37.5, 56.7]` | `0.4271` `[0.358, 0.501]` | `86% / 42%` | `31.8` (`72.6%`) | `417.1` | `34.9 / 27.7` | `1,533.6` (`1534 / 1726`) |
| **SM8850 v1 `plkv` + Opt W4（compact）** | `1,205.0 MiB` | `358.0 MB` | `11.0%` `[6.3, 18.6]` | `0.1197` `[0.077, 0.167]` | `43% / 30%` | `19.0` (`62.5%`) | `426.6` | `34.0 / 24.7` | `1,156.3` (`1184 / 1288`) |
| **SM8850 v2 `lpbq_bos` + Opt W4（legacy）** | **`752.1 MiB`** | **`332.2 MB`** | **`50.0%`** `[40.4, 59.6]` | **`0.4694`** `[0.405, 0.538]` | **`99% / 71%`** | `31.5` (`70.9%`) | **`352.5`** | **`53.3 / 35.3`** (pk `59.3 / 43.1`) | **`1,224.4`** (`1193 / 1434`) |
| **SM8850 v2 `lpbq_bos` + Opt Q8（legacy）** | **`752.1 MiB`** | **`332.1 MB`** | `49.0%` `[39.4, 58.7]` | `0.4684` `[0.401, 0.534]` | **`99% / 71%`** | `31.5` (`69.4%`) | `367.3` | `52.9 / 36.2` | **`1,211.4`** (`1186 / 1353`) |
| **SM8850 v2 `lpbq_bos` + Opt W4（compact）** | **`752.1 MiB`** | `332.5 MB` | `21.0%` `[14.2, 30.0]` | `0.2256` `[0.173, 0.285]` | `69% / 57%` | **`20.3`** (`62.1%`) | `372.6` | `52.0 / 31.5` | **`986.5`** (`992 / 1049`) |

**核心硬件洞察**：
1. **`lpbq_bos` 全面碾压 `plkv`（N=100 同样本）**：LLM Context 缩减 **`-37.6%`**（175 层走真 LPBQ 4-bit 反而因为减少 CDSP 权重访存带宽，把 HTP-only Decode 从 `34.9` 直接拉升至 **`53.3 tok/s`（+52.6%，峰值 59.3 tok/s）**！），同时将解析率从 `86% → 99%`、严格格式率从 `42% → 71%`（**+29%**）、`mIoU vs GT` 从 `0.4271 → 0.4694`、Host RSS 降至 **`332.2 MB`**（378/378 `MEMHANDLE` 零回退）、端到端均耗时压至 **`1,224.4 ms`**（甚至快于主机 A100 BF16 `1,259.9 ms`！）。
2. **W4 vs Q8 `lm_head` 在 100 样本上精度持平**：`50.0% / 0.4694`（W4）vs `49.0% / 0.4684`（Q8），节省 ~130 MiB 词表存储；同时连续 100 条高负载推理暴露出手机 CPU 温升效应（W4 `lm_head` 从冷态 `6.33 ms` 升至 100 条均值 `9.77 ms`，Q8 均值 `8.75 ms`），这是未来若将 `lm_head` 迁移至 HTP 或做词表裁剪的重要实测依据。
3. **Zero-shot `compact` 证明延迟潜力与 SFT 必要性**：`lpbq_bos` 下 zero-shot `compact` 已实现 **亚秒级端到端（`986.5 ms` 均值 / `992.5 ms` p50，`-19.4%`）**，但因既有模型仅在 `<ref>...<box>` 格式上微调，zero-shot 切换格式即使 A100 BF16 也会从 `62% → 44%`；使用 `finetune_referring_lora.py --output-format compact` 重训即可同时获得亚秒延迟与高精度。

### 6.4 真实闭环 VLM + LightTrackM 800 帧视频追踪对比（A100 vs SM8850 真机）

8 条独立 LaSOT 序列 × 100 帧 = 800 帧（`results/v2_tests/vlm_sot_{a100,sm8850}_*/tracking_report.json`）：

| 平台与策略（8 序列 / 800 帧） | VLM 调用（触发分布） | Acc@0.5 | Mean IoU | 板端/GPU VLM 推理均值 | Effective Tracking FPS | 最大单帧阻塞 |
|---|---|---:|---:|---:|---:|---:|
| **A100 GPU (BF16)** — Periodic Sync (`f%30==0`) | 32 (`init:8, periodic:24`) | `89.12%` | `0.7232` | `1,263.3 ms` | `15.48 FPS` | `1,551.2 ms` |
| **A100 GPU (BF16)** — **Adaptive + Async** | **16** (`init:8, max_int:7, vel:1`) | **`97.38%`** (`+8.26%`) | **`0.7742`** (`+0.051`) | `1,360.7 ms` | **`34.49 FPS`** (`2.23×`) | **`166.0 ms`** (`-9.35×`) |
| **SM8850 (`lpbq_bos`, `qnn:adb`)** — Periodic Sync | 32 (100% 解析) | `60.00%` | `0.5515` | `1,556.2 ms` | `1.83 FPS` | `18,205.1 ms` |
| **SM8850 (`lpbq_bos`, `qnn:adb`)** — **Adaptive + Async** | **16** (`init:8, max_int:7, vel:1`) | **`63.50%`** (`+3.50%`) | **`0.5809`** (`+0.029`) | `1,420.9 ms` | **`46.97 FPS`** (`25.7×`) | **`162.9 ms`** (`-111.8×`) |

> **关键发现与诚实说明**：
> - 在 A100 上，事件驱动 + 异步运动补偿把 VLM 调用砍半（32 → 16）的同时反而将 800 帧 `Acc@0.5` 推高 **`+8.26%`（`89.12% → 97.38%`）**（避免了周期重锚在稳定跟踪阶段误覆写 SOT 模板），并将最大帧阻塞降低 **9.35×**；
> - 在 SM8850 真实闭环中，Adaptive + Async 将有效跟踪帧率从 `1.83 FPS` 提至 **`46.97 FPS`（25.7×）**，最大阻塞从 `18.2 s` 降至 **`162.9 ms`（111.8×）**，`4/8` 条序列达 `100% Acc@0.5`（`racing-13` mIoU 达 `0.9048`）。**需如实说明**：因当前 `QnnDeviceVLMBackend --qnn-mode adb` 为每次调用拉起单次 `edgevlm_qnn` 进程（冷加载 CDSP + 推理耗时约 `15–16 s`），而无帧率限制的 SOT 跑完 99 帧仅需 `~2.1 s`，故中段 8 次异步重定位任务在 100 帧结束之后才返回；工程上线时改为常驻守护进程/进程内调用（跳过重复 `contextCreateFromBinary` 冷启动），即可在序列中段以实测 **`1.22 s`** 热推理完成异步纠偏。

### 6.5 官方 GOT-10k `val`（180 序列、21,007 帧）Init-Only 追踪评测

为进一步评估无中段重定位（`--reanchor-mode init_only`，VLM 仅在第 0 帧依据自然语言描述输出初始框，后续全部帧由 `LightTrackM` 独立追踪，零中段重锚）在标准 SOT 基准上的泛化能力，在 `src/referring_sot/vlm_sot_pipeline.py`（1,965 行）中新增官方 GOT-10k `val` 加载与 `compute_bounded_rect_iou()`（与 `got_benchmark::rect_iou` 差值 `0.0`）以及单会话批处理 SM8850 首帧推理（`--qnn-batched-init`），在全部 **180 条 GOT-10k `val` 序列（21,007 帧，`--got10k-query-style object_motion`）** 上完成三组对照（`results/v2_tests/got10k_val_init_only/got10k_init_only_summary.json`）。**严格诚信口径**：第 0 帧解析失败的序列全部输出全零框、所有帧按 `0.0` IoU 计分，绝不回退 Ground Truth。

| 策略（GOT-10k `val` 180 序列，`init_only` 零中段重锚） | `t>=1` 序列均值 (`AO / SR50 / SR75`, 95% AO CI) | `t>=1` `got10k-toolkit` Cover>0 (`AO / SR50 / SR75`) | `t>=1` Abs==0 Pooled (`AO / SR50 / SR75`) | `t>=0` 序列均值 (`AO / SR50 / SR75`) | Frame-0 定位 (`Acc@0.5 / mIoU / 解析`) | Frame-0 延迟与板端指标 |
|---|---|---|---|---|---|---|
| **(1) GT-Init 上界 (`LightTrackM`)** | `0.7382 / 0.8655 / 0.6598` `[0.711, 0.763]` | `0.7487 / 0.8738 / 0.6862` | `0.7485 / 0.8736 / 0.6860` | `0.7409 / 0.8669 / 0.6634` | `100.0% / 1.0000 / 100.0%`（0 失败） | SOT `25.17 FPS`（含 4K 序列） |
| **(2) A100 BF16 (`tb256`) Init-Only + `LightTrackM`** | **`0.5900 / 0.6721 / 0.4807`** `[0.546, 0.635]`（达 GT `79.9%`） | **`0.5910 / 0.6676 / 0.4911`** | `0.5909 / 0.6674 / 0.4909` | `0.5900 / 0.6718 / 0.4806` | `64.44%` `[57.2, 71.1]` / `0.5935` / `99.44%`（`179/180`，1 失败计 `0.0`） | `995.6 ms` 均值 (A100 BF16) |
| **(3) SM8850 `qnn_bins_lpbq_bos` + Opt C++ (W4+Q8+MEMHANDLE) Init-Only + `LightTrackM`** | **`0.4975 / 0.5642 / 0.3700`** `[0.450, 0.543]`（达 BF16 **`84.3%`**） | **`0.4802 / 0.5475 / 0.3535`** | `0.4801 / 0.5473 / 0.3534` | `0.4973 / 0.5637 / 0.3696` | `52.78%` `[45.5, 59.9]` / `0.4727` / `97.78%`（`176/180`，严格 `78.3%`，4 失败计 `0.0`） | **`1,003.0 ms`** (`p50 990.2 ms`), `TTFT 346.0 ms`, `lm_head 6.52 ms`, **`56.89` HTP / `41.57` E2E tok/s**, `332.2 MB` RSS, **`378/378 MEMHANDLE`** |

> **关键分析**：
> 1. **跨领域零样本泛化**：微调模型仅在 LaSOT 训练集训练，面对 GOT-10k 150 个未见细粒度物种（如 `peludo`、`dhow`、`binturong` 等）仍达成 BF16 `AO = 0.5900`（`SR50 = 0.6721`）与 SM8850 端侧量化 `AO = 0.4975`（`SR50 = 0.5642`，保留 BF16 `84.3%` 的 `AO`）。
> 2. **短指令下 SM8850 首帧已逼近亚秒级**：GOT-10k 的 `object_motion` 查询词简洁，在单次批处理会话（180 条总耗时 `215.5 s`）中，SM8850 `qnn_bins_lpbq_bos` 均值仅 **`1,003.0 ms`（中位数 `990.2 ms` 进亚秒）**、HTP 吞吐 **`56.89 tok/s`**、端到端 **`41.57 tok/s`**、CPU `lm_head` 均值仅 **`6.52 ms`（p50 `6.36 ms`）**。

### 6.6 v2 真机复现命令

```bash
# 1) 在 SM8850 真机上直接运行单条样本（v2 LPBQ + Decoupled BOS + MEMHANDLE + W4 lm_head + Q8 embed）
adb shell "cd /data/local/tmp/edgevlm_e2e_v2 && \
  LD_LIBRARY_PATH=/data/local/tmp/edgevlm_e2e_v2:/system/lib64:/vendor/lib64 \
  ADSP_LIBRARY_PATH='/data/local/tmp/edgevlm_e2e_v2;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp' \
  ./edgevlm_qnn /data/local/tmp/edgevlm_e2e_v2 \
  /data/local/tmp/edgevlm_e2e_v2/test_cases/case_8 \
  --bins-subdir qnn_bins_lpbq_bos --max-new-tokens 40 --stop-string '</box>' \
  --threads 6 --shared-buffer --lm-head-mode q4 --embed-mode q8 --prompt-cache"

# 2) 复跑 v2 100 样本 SM8850 基准评测（全路径隔离，不触碰历史 v1 目录）
source configs/project_env.sh
python3 -m src.qnn_deploy.run_sm8850_e2e_benchmark \
  --out-root artifacts/e2e_vlm_sm8850_v2 --device-dir /data/local/tmp/edgevlm_e2e_v2 \
  --results-dir results/v2_tests --bins-subdir qnn_bins_lpbq_bos \
  --cases-dir artifacts/e2e_vlm_sm8850_v2/test_cases_100_legacy \
  --num-samples 100 --reuse-existing-manifest --output-format legacy \
  --max-new-tokens 40 --stop-string '</box>' \
  --shared-buffer --lm-head-mode q4 --embed-mode q8 --no-prompt-cache

# 3) 复跑官方 GOT-10k val (180 序列) SM8850 Init-Only 评测（单会话批处理 180 条首帧）
python3 -m src.referring_sot.vlm_sot_pipeline \
  --got10k-val-dir /path/to/datasets/sot/got10k/val \
  --got10k-query-style object_motion --reanchor-mode init_only \
  --backend qnn --qnn-mode adb --qnn-batched-init \
  --qnn-runtime-dir /data/local/tmp/edgevlm_e2e_v2 \
  --qnn-bins-subdir qnn_bins_lpbq_bos --qnn-lm-head-mode q4 --qnn-embed-mode q8 \
  --qnn-shared-buffer --token-budget 256 --max-new-tokens 40 --stop-string '</box>' \
  --save-pred-boxes-dir results/v2_tests/got10k_val_init_only/pred_boxes/sm8850_lpbq_bos_init_only \
  --report-path results/v2_tests/got10k_val_init_only/got10k_sm8850_lpbq_bos_init_only_report.json
```

---

## 7. 双轨法医级瓶颈归因、Opt #1/#2 与 v3 SM8850 终极真机实测（`results/v3_opt/`）

v2 实测之后，端侧仍存在两大核心问题：(1) SM8850 `lpbq_bos` 较 A100 BF16 存在 `-11.7 ~ -12.0 pp` 量化落差且频繁吐出 `>1000` 异常坐标；(2) `tb256` BF16 本身在 LaSOT-100 仅 `62.0%`、GOT-10k `AO` 仅 `0.5900` 且 zero-shot compact 掉至 `21.0%`。为此我们开展了双轨法医诊断并落地两项根治性优化（完整逐阶段日志见 [optimization_log.md](optimization_log.md)）。

### 7.1 Track A & Track B 双轨误差归因（`results/v2_tests/bottleneck_analysis/`）

- **统一可加性误差瀑布（LaSOT-100 `100% → 50.0%` | GOT-10k-180 Frame-0 `100% → 52.78%`）**：
  1. **基础 2B 模型 + 600 样本冻结 `mlp1` SFT 天花板（占总误差 ~64%）**：`-32.0 pp`（`100% → 68.0%`）| `-30.56 pp`（`100% → 69.44%`）。Track A（18 组 BF16 配置、2,600 次推理）同时查明：历史 `2.0%` 原生基线实为漏传 `internvl2_5` 系统提示词引发的 `<think>` 模式 Bug（复现 `73%` think / `5%` parse / `2.0%` Acc）；经官方 `model.chat()` 公平评测，原生 `InternVL3_5-2B` 在 1-tile 仅 `23.0% / 25.0%`、12-tile 仅 `44.0% / 51.1%`，600 样本微调已在 1-tile 上拉升 `+39 pp`，且 **BF16 零系统性坐标偏移**（`med dx/dy ≈ -1..+1`），剩余失败由错选干扰物（`44.7–46.9%`）和擦边（`34.2–34.4%`）主导。
  2. **1-tile `448×448` 分辨率压缩（占总误差 ~11–12%）**：`-6.0 pp`（`68.0% → 62.0%`）| `-5.00 pp`（`69.44% → 64.44%`），几乎全部集中在 **`<1%` 小目标**（LaSOT `37.5% → 54.2%`，GOT-10k `13.3% → 26.7%`），`>10%` 大目标在 1-tile 已达 `88.0% / 83.6%`。
  3. **SM8850 端侧量化总落差（占总误差 ~24–25%）**：`-12.0 pp` | `-11.67 pp`。Track B 逐组件精确隔离证明 **ViT W8A16（`62.0%`, `0.0 pp`）与 AWQ-LPBQ W4(175)/W8(21) 权重（`62.0%`, `0.0 pp`）均非瓶颈**，真正的三大真机量化元凶是：
     - **Smoking Gun #1 — Layer 0 `k_norm.weight` 极端通道引发静态 INT8 `pk_0` 坍塌（`-6.0 ~ -9.0 pp`）**：Qwen3 Layer 0 `k_norm.weight` 含 3 个极端尖峰（`dim 50 = 65.0`, `dim 115 = 25.5`, `dim 88 = 22.38` vs 中位 `1.90`），导致 RoPE 后普通 token 的 `pk_0` 静态 `uFxp_8` 步长高达 **`3.663`**（值域 `[-439.6, +494.5]`），`117/128` 维被压扁、**`76.0%` 元素被清零**、后 50% 通道 SNR 跌至 `1.47 dB`，破坏高频 RoPE 3 位数长度计数并导致 **`21/100` LaSOT（88% 尾随 `'2'`）与 `19/180` GOT-10k（100% 尾随 `'2'`）吐出 4 位数越界坐标**（如 `6472`、`7322`；BF16 为 `0/280`）！
     - **Smoking Gun #2 — Host `embed_q8 + lm_head_q4` 级联放大（`-5.0 pp`）**：真机 2×2 实测 `fp16_embed + q8_lm_head` 立即将旧 `lpbq_bos` 从 `50.0%` 提至 `55.0%`（反事实去第 4 位达 `61.0%`）；`--debug-dump` 追踪证实低 RMS（`~0.02`）文本嵌入的 `embed_q8` 噪声经 L0 RMSNorm + `pk_0` 跨 4 分片放大至 `S3 rel_L2 = 0.198`。
     - **Smoking Gun #3 — 10-step Decode A16 静态校准过裁剪（`~1.0 pp`）**：`shard0_decode.dlc` 中 `L0 MatMul_3`（`probs_bos @ bos_v_0`）被紧裁至 `[-0.00093, +0.00162]`。

### 7.2 Optimization #1：无损 RoPE 成对 Q/K-Norm 均衡与受控真机验证（`results/v3_opt/opt1_tb256_qkeq/`）

- **无损数学变换（`qwen3_static_block.py` `apply_rope_qk_norm_equalization`）**：利用 RoPE 在耦合维度对 $(i, i+64)$ 上施加正交 2×2 旋转与标量乘法可交换的性质，令 $c_i = c_{i+64}$ 并离线改写 $k_{\text{norm}}' = k_{\text{norm}} / c$、$q_{\text{norm}}' = q_{\text{norm}} \cdot c$，**零额外二进制字节、零额外算子、FP64 7 层 Shard 0 `rel_L2 = 2.85e-8`**，将 L0 `k_norm` 峰值从 `65.0 → 9.2089`、`pk_0` 静态 INT8 步长从 `3.663` 缩窄 **8.29× 至 `0.4416`**，配合 8-Prompt/36-Step 扩展校准（`--num-calib-prompts 8 --calib-decode-steps 36 --max-prefill-calib 16 --max-decode-calib 32`）。
- **受控 SM8850 硬件 A/B（同一 `tb256` 权重，4-Shard `752.01 MiB` `+0 B`，全部 5 组 660 次推理 **`0 / 660` 越界**）**：
  - **LaSOT-100**：同为 `q8_embed + q4_lm_head`（`332.1 MB` RSS）下从 `50.0% → 59.0%`（**`+9.0 pp`**, `mIoU 0.5263`, 严格解析 `71% → 96%`）；`fp16_embed + q8_lm_head` 达 **`59.0% / 0.5334 mIoU`**（`1,044.9 ms`, `43.4 tok/s`）；`fp16_embed + q4_lm_head` 达 **`60.0% / 0.5262 mIoU`**。
  - **GOT-10k `val` 180 序列 Init-Only**：`fp16_embed + q8_lm_head` Frame-0 跃至 **`63.89%`**（距 BF16 `64.44%` 仅 **`-0.55 pp`**，`180/180` 严格解析，`0` 越界），官方 `t>=1` 序列均值 **`AO = 0.5660 / SR50 = 0.6494 / SR75 = 0.4558`**（较 v2 `0.4975` 暴涨 **`+0.0685 AO`**，保留 BF16 `0.5900` 的 **95.9%**）；纯 `q8+q4` 低内存配置同样达到 **`AO = 0.5616`（`+0.0641 AO`）**。

### 7.3 Optimization #2：万级多域零泄漏双格式 SFT + 真实解冻 `mlp1`（`results/v3_opt/opt2_sft/`）

- **数据集（`build_referring_dataset.py --mode v3`）**：`10,000` 条训练（`5,000` LaSOT 980 序列 + `5,000` GOT-10k `train` 5,000 序列；**50/50 `legacy`/`compact`**；**`54.5%` `<3%` 小目标**；多风格 GOT-10k query）+ `300` 条独立验证集，**11/11 零泄漏断言全部为 `0`**（并额外排查剔除 **305 条与 `got10k/val` 共享 YouTube URL 的训练序列**）。
- **4× A100 DDP 训练（`finetune_referring_lora.py --train-mlp1 --output-format dual --select-best-val`）**：`eff_batch=64`，LoRA `r=32/a=64`（`lr=2e-4`）+ **真实解冻 `mlp1`**（`mlp1_lr=5e-5`，47.46M 可训练 = 12.60M `mlp1` + 34.87M LoRA；`vision_model` 严格冻结 `0.0`），3 epochs 耗时 `559.1 s`，自动选优回滚 Epoch 2（`val_loss = 0.6586`）。直接核验合并模型 `models/finetuned/internvl3_5-2b-referring-v3-mlp1` 证实 `mlp1` 权重显著更新（`max_abs = 0.004547`, `l2 = 1.819245`）且视觉输出动态范围较底座更平滑（`[-4.25, +4.625]` vs `[-4.53, +4.75]`）。
- **`v3-mlp1` A100 BF16 1-Tile 成果**：LaSOT-100 Legacy **`70.0% / 0.6093`**（`<1%` 小目标 `37.5% → 62.5%` **`+25.0 pp`**，1-tile 直接反超 `tb256` 12-tile `68.0%`）、Compact **`71.0% / 0.6173`**（`+27.0 pp` vs `tb256` 零样本 `44.0%`, `16.79` tok, `100%` 解析）；GOT-10k Init-Only Legacy `AO = 0.6357` / Compact **`AO = 0.6456 / SR50 = 0.7459 / SR75 = 0.5477`**（Frame-0 `77.22%`, 达 GT Oracle `87.5%`）；LaSOT 8 序列闭环 **`99.50%` / `99.12%`**。

### 7.4 `v3` 全链路编译与 SM8850 真机终极验收（`results/v3_opt/v3_sm8850/v3_sm8850_master_summary.json`）

- **v3 导出与编译**：重新导出含已训练 `mlp1` 的 `v3` ViT ONNX（4 图 ORT vs PyTorch `v3` `max_abs_diff = 4.04e-5 .. 9.68e-5 < 1e-4`；vs `tb256` `cos = 0.9845..0.9885`），独立编译 `vit_ft_w8a16_v81.bin`（`318.75 MiB`）；在 `val_v3.jsonl` 重搜 `v3` AWQ-LPBQ（`174 W4-LPBQ + 22 W8`）并开启 Decoupled BOS（Key SNR `+3.92 dB [max +8.33]`）+ RoPE Q/K-Eq 编译 4 分片共 **`753.95 MiB`**（`qnn-context-binary-utility` 核验 `v3` `pk_0` 步长 **`0.44456`**，较 v2 缩 **8.24×**）。
- **SM8850 真机终极实测（`/data/local/tmp/edgevlm_e2e_v3`, `qnn_bins_v3`, `fp16_embed + q8_lm_head`, `378/378` `MEMHANDLE`, `560/560` 解析, `559/560` 严格解析, **`0/560` 越界**）**：

| 评测基准（SM8850 真机 `qnn_bins_v3` vs 历代基线） | v1 `plkv` | v2 `lpbq_bos` | Opt #1 `tb256_qkeq` | **`v3` Legacy (`fp16+q8`)** | **`v3` Compact (`fp16+q8`)** | 相对 v2 核心提升 |
|---|---:|---:|---:|---:|---:|---|
| **LaSOT-100 Acc@0.5** (`seed=2481`) | `47.0%` | `50.0%` (compact `21.0%`) | `59.0–60.0%` | **`69.0%`** `[59.4, 77.2]` | **`68.0%`** `[58.3, 76.3]` | Legacy **`+19.0 pp`**；Compact **`+47.0 pp`**（距 `v3` BF16 仅 `-1~3 pp`） |
| **LaSOT-100 Mean IoU / 严格解析 / 越界** | `0.4271` / `42%` / `22` | `0.4694` / `71%` / `21` | `0.5334` / `96%` / `0` | **`0.5922` / `100%` / `0`** | **`0.5751` / `100%` / `0`** | 越界 `21 → 0`，严格率 `+29 pp` 达 `100%` |
| **LaSOT-100 E2E 延迟 (`p50`) / 生成 Token** | `1,533.6 ms` (`31.8` tok) | `1,224.4 ms` (`31.5` tok) | `1,044.9 ms` (`fp16+q8`) | `1,163.2 ms` (`1136.7`, `31.4` tok) | **`831.2 ms`** (`823.6`, **`16.75` tok**) | Compact 稳进亚秒级（`-32.1%` vs v2, `-45.8%` vs v1） |
| **GOT-10k `val` Frame-0 Acc@0.5 / mIoU / 越界** | — | `52.78%` / `0.4727` / `19` | `63.89%` / `0.5580` / `0` | **`72.78%`** / `0.6496` / **`0`** | **`73.89%`** / **`0.6620`** / **`0`** | **`+21.11 pp` Frame-0**，亚秒级 `971.0 ms` |
| **GOT-10k `val` 官方 `AO` / `SR50` / `SR75`** | — | `0.4975` / `0.5642` / `0.3700` | `0.5660` / `0.6494` / `0.4558` | `0.6229` / `0.7259` / `0.5203` | **`0.6357` / `0.7352` / `0.5378`** (tk `0.6543`) | **`+0.1382 AO (+27.8%)` / `+17.1 pp SR50`**（98.5% `v3` BF16 / 86.1% GT Oracle!） |
| **LaSOT 8-Seq 闭环 Acc@0.5 / mIoU / FPS** | — | `63.50%` / `0.5809` / `46.97` | — | **`88.00%`** / `0.7581` / `41.13` | **`88.12%`** / `0.7559` / **`46.23`** | **`+24.62 pp` Acc / `+0.1750` mIoU** |
| **Host 峰值 RSS** | `358.0 MB` | `332.2 MB` (`q8+q4`) | `332.1 MB` (`q8+q4`) | `627.1 MB` (`fp16+q8`) | `628.8 MB` (`fp16+q8`) | 诚实权衡：`fp16+q8` 增 `~295 MB`，低内存可回切 `q8+q4` (`332 MB`) |

### 7.5 Optimization #3：16 行任务裁剪 FP32 Compact Sub-Head（`--lm-head-mode sub_compact`）与 `--coord-fsm`（`results/v3_opt/opt3_sub_lm_head/`）

针对第 7.4 节全词表 Q8 `lm_head`（298 MiB）在连续推理中出现的 CPU 热节流（LaSOT `9.02 ms`、GOT-10k `16.25 ms`，把 HTP `48–59 tok/s` 拖慢至 `27–34 tok/s`）与 `~628 MB` Host RSS 问题，Opt #3 针对 Compact 固定输出字符集落地了 **16 行无损 FP32 裁剪子头（`lm_head_sub_compact.bin`, `131,152 B` = `128.1 KiB`）**：
- **实现要点**：`export_finetuned_vlm.py`（1,214 行，`--sub-compact-only`）提取 16 个精确 Qwen3 Token IDs（`,`, `0..9`, `[`, `]`, `' '`, `<|endoftext|>`, `<|im_end|>`，`max_abs_diff=0.0` vs `model.safetensors`）；`cpp/edgevlm_qnn.cpp`（4,302 行）新增 `SubCompactLmHead`（单线程 NEON 4 累加器 `vfmaq_f32`、不 `mmap` 全词表 Q8/W4、0 工作线程唤醒）、对 `embed_tokens` 施加 `MADV_RANDOM` 避免内核预读、并新增可选零开销 `CoordGrammarFSM`（`--coord-fsm`，严格限制 `[0..1000]` 合法坐标转移）。
- **SM8850 380 次真机实测 + 800 帧闭环（`opt3_sub_lm_head_summary.json`, `378/378` `MEMHANDLE`, `0/380` 越界）**：

| 基准（`v3` Compact, `fp16_embed`） | Full Q8 `lm_head` (151,936 行) | **Opt #3 `sub_compact` FP32 (16 行)** | 实测增益（vs Full Q8） |
|---|---|---|---|
| **LaSOT-100 (`seed=2481`)** | `68.0%` / `0.5751` / `831.2 ms` / `33.9 tok/s` / `9.02 ms` `lm_head` / `628.8 MB` RSS | **`69.0%` / `0.5836` / `577.9 ms`** / **`59.45 tok/s`** (`99.93%` HTP) / **`0.0081 ms`** / **`332.7 MB` RSS** | **`+1.0 pp` Acc, `-30.5%` E2E, `1.75×` decode, `1,114×` `lm_head`, `-47.1%` RSS** |
| **LaSOT-100 + `--coord-fsm`** | *（对照纯 `sub_compact`）* | **`69.0%` / `0.5836` / `567.2 ms`** (`p50 563.1`) / **`59.23 tok/s`** / **`0.0060 ms`** / **`332.5 MB` RSS** | **`100/100` 逐字一致**, 较 v1 `1,509 ms` **`-62.4%`** |
| **GOT-10k-180 Frame-0 / Init-Only** | `73.89%` / `AO 0.6357` / `971.0 ms` / `27.0 tok/s` / `16.25 ms` `lm_head` / `624.8 MB` RSS | **`73.89%` (`57.78%` SR75) / `AO 0.6336` (tk `0.6525`) / `588.1 ms` / `57.21 tok/s` / `0.0100 ms` / `332.5 MB` RSS** | **`-39.4%` E2E, `2.12×` decode, `1,625×` `lm_head`, `-46.8%` RSS**, 180 连续推理 0 CPU 热节流 |
| **LaSOT 8-Seq 闭环（SM8850）** | `88.12%` / `0.7559` / `1,094.3 ms` VLM / `46.23 FPS` / `324.0 ms` stall | **`88.12%` / `0.7591` / `607.5 ms` VLM / `49.46 FPS` / `158.3 ms` stall** | **`-44.5%` VLM 耗时, `+3.23 FPS`, `-51.1%` 停顿** |

### 7.6 Optimization #4：无 Python、零 `std::exit` 持久化 Android HAL C++ SDK（`libEdgeVLM.so` + `libEdgeVLM_jni.so`，`results/v3_opt/opt4_cpp_sdk/`）

为彻底消除 CLI 进程冷启动、Python 预处理依赖与库路径 `std::exit()` 风险，Opt #4 在保持 `edgevlm_qnn` CLI 100% 向后兼容的前提下，将引擎重构为生产级 Android 共享库：
- **核心架构与 ELF/ABI 指标**：
  - **零 `std::exit` 持久化核心**：清除引擎库路径全部 24 处 `std::exit()`（`llvm-nm -u` 确认 `0` `exit`/`_exit`/`abort`），抽出 `cpp/vlm_engine.hpp` + `cpp/edge_vlm_api.cpp`（501 行）互斥持久化句柄与严格逆序析构；
  - **C11/HAL 纯 C ABI + 16KB 页对齐**：`cpp/include/EdgeVlmInterface.h`（249 行，strict `-std=c11 -Werror` 通过，兼容 `EdgeVlmHal` 结构体布局）+ `cpp/ExportApi.map` 仅导出 6 个 C ABI 符号（`VlmAlgoInit/Process/Reset/Deinit/GetVersion/ErrorToString`）；`libEdgeVLM.so`（`1.5M`）4/4 `LOAD` 段 `Align = 0x4000`、`NEEDED` 仅 `[libdl.so, libm.so, libc.so]`；可选 `cpp/edge_vlm_jni.cpp` 编译出 `libEdgeVLM_jni.so`（`450K`，导出 6 个 `Java_com_edgevlm_EdgeVlmNative_*` 符号）；
  - **原生预处理（`cpp/vlm_preprocess.hpp`, 465 行）**：Pillow `Resample.c` 8-bpc Bicubic + ImageNet 归一化 + BT.601 Full-Range NV21/NV12 + HAL stride/CW 旋转 + ARM64 NEON `vpass`，主机 ASan/UBSan 校验 **`618/618` 逐比特精确（`max_abs_diff = 0.0`）**；
  - **原生 Qwen3 BPE 分词（`cpp/vlm_bpe_tokenizer.hpp`, 2,393 行）+ `tokenizer_bpe.bin`（`8.09 MB`, `HBPE` v1, `--tokenizer-only`）**：预计算开放寻址哈希表（加载 `4.08 ms`、编码 `0.68 µs/query`），主机 ASan/UBSan 校验 **`600/600` 完整提示词、`332/332` `encode`/`decode`、`16/16` 非法 UTF-8、`246/246` BBox 解析 100% 精确一致**。
- **SM8850（`<SM8850_DEVICE_SERIAL>`）无 Python 单句柄持久化实测（`cpp_sdk_sm8850_report.json`，仅原始 `.rgb`/`.nv21` + UTF-8 查询，零 `pixel_values.raw`/`prompt_ids.bin`）**：
  - 生命周期：`VlmAlgoInit 2,337.8 ms` · 离线负例 `16/16` · 在线负例 `10/10` · `VlmAlgoReset 27.8 ms` · 双 `Deinit 138.4 ms`（`handle_null=true`）；
  - **20× RGB（Cache ON）**：`20/20 VLM_OK`、`100%` strict、`prep 4.52 ms` / `tok 0.029 ms` / `vit 120.3 ms` / `prefill 186.7 ms` / `decode 46.95 tok/s` / `lm_head 6 µs` / **`e2e 653.8 ms`** / `RSS 342.6 MB`（vs Python `mIoU = 0.9832`）；
  - **20× NV21（含 64px HAL stride，Reset 后）**：`20/20 VLM_OK`、`100%` strict、`prep 6.17 ms` / `tok 0.027 ms` / `decode 53.44 tok/s` / **`e2e 604.7 ms` (`p50 580.8`)** / `RSS 342.6 MB`；
  - **Warm `PromptCache`（同 RGB `refcoco_1`）**：冷 `prefill 172.3 ms` (`e2e 574.6 ms`) → 全命中 `336/336` **`prefill 6.33 ms`（`27.2×`! `e2e 412.0 ms`，逐比特一致 `[645,951,681,981]`）** → 视觉前缀命中 `308/339` `prefill 47.2 ms` (`e2e 453.3 ms`)；
  - **成对控制实验（`--no-prompt-cache` LaSOT-10 CLI vs SDK）**：**`10/10 (100.0%)` 逐字符完全一致**（`prep 5.04 ms`, `tok 0.030 ms`, `decode 57.56 tok/s`, `e2e 620.5 ms`）。

### 7.7 v3 + Opt #3/#4 真机复现命令

```bash
# 0) 编译 Opt #4 无 Python 持久化 ARM64 SDK（libEdgeVLM.so + libEdgeVLM_jni.so + test_edge_vlm_sdk + edgevlm_qnn）
bash cpp/build_android_runner.sh --sdk artifacts/e2e_vlm_sm8850_v3/sdk_arm64

# 1) 在 SM8850 真机上直接运行单条 v3 + Opt #3 compact 样本（567–578 ms, 332.5 MB RSS）
adb shell "cd /data/local/tmp/edgevlm_e2e_v3 && \
  LD_LIBRARY_PATH=/data/local/tmp/edgevlm_e2e_v3:/system/lib64:/vendor/lib64 \
  ADSP_LIBRARY_PATH='/data/local/tmp/edgevlm_e2e_v3;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp' \
  ./edgevlm_qnn /data/local/tmp/edgevlm_e2e_v3 \
  /data/local/tmp/edgevlm_e2e_v3/test_cases_100_compact/case_1 \
  --bins-subdir qnn_bins_v3 --max-new-tokens 22 --stop-string ']' \
  --threads 6 --shared-buffer --embed-mode fp16 --lm-head-mode sub_compact --coord-fsm --no-prompt-cache"

# 2) 复跑 v3 + Opt #3 100 样本 SM8850 Compact 基准评测（全路径隔离于 v3 目录）
source configs/project_env.sh
python3 -m src.qnn_deploy.run_sm8850_e2e_benchmark \
  --out-root artifacts/e2e_vlm_sm8850_v3 --device-dir /data/local/tmp/edgevlm_e2e_v3 \
  --results-dir results/v3_opt/opt3_sub_lm_head --bins-subdir qnn_bins_v3 \
  --cases-dir artifacts/e2e_vlm_sm8850_v3/test_cases_100_compact \
  --num-samples 100 --reuse-existing-manifest --output-format compact \
  --max-new-tokens 22 --stop-string ']' \
  --shared-buffer --embed-mode fp16 --lm-head-mode sub_compact --coord-fsm --no-prompt-cache

# 3) 复跑官方 GOT-10k val (180 序列) SM8850 v3 + Opt #3 Compact Init-Only 评测
python3 -m src.referring_sot.vlm_sot_pipeline \
  --got10k-val-dir /path/to/datasets/sot/got10k/val \
  --got10k-query-style object_motion --reanchor-mode init_only \
  --backend qnn --qnn-mode adb --qnn-batched-init \
  --qnn-runtime-dir /data/local/tmp/edgevlm_e2e_v3 --qnn-bins-subdir qnn_bins_v3 \
  --qnn-embed-mode fp16 --qnn-lm-head-mode sub_compact --qnn-shared-buffer \
  --token-budget 256 --output-format compact --max-new-tokens 22 --stop-string ']' \
  --report-path results/v3_opt/opt3_sub_lm_head/got10k_v3_sm8850_compact_sub_head_init_only_report.json
```

---

## 8. 跨领域全版本与开源基线基准评测（RefCOCO / RefCOCO+ / RefCOCOg / Flickr30k / LaSOT / GOT-10k）

为客观检验纯 SOT 指代微调与各代端侧量化方案在通用指代定位（REC）基准上的**正向迁移、潜在遗忘与端侧量化留存率**，并与主流开源指代/检测模型正面同台对照，我们在 `results/v3_opt/refcoco_eval/` 完成了 **10,500 次 VLM A100 BF16 推理 + 9,120 次开源基线 A100 推理 + 1,800 次 SM8850（`<SM8850_DEVICE_SERIAL_2>`, `canoe / SM8850-RefDevice`）五代全量硬件实测**（`refcoco_all_versions_summary.json` & `opensource_vs_vlm_comparison.json`）。所有 1,500 条 RefCOCO/+/g 样本均经本地 COCO2017 `instances_{train,val}2017.json` `ann_id` 零误差核验（`max_coco_bbox_abs_diff_px = 0.0`），500 条 Flickr30k Entities 样本零 XML/PIL 宽高失配。

### 8.1 Stage 1：四大公开 REC 数据集全版本 BF16 横评（`n=500`/集，像素空间 IoU）

| 模型版本（A100 BF16） | RefCOCO `Acc@0.5 / SR75 / mIoU` | RefCOCO+ `Acc@0.5 / SR75 / mIoU` | RefCOCOg `Acc@0.5 / SR75 / mIoU` | Flickr30k `Acc@0.5 / SR75 / mIoU` |
|---|---|---|---|---|
| **Base `tile12` (~9.5 tiles 上界)** | `89.60% / 79.4% / 0.8085` | `80.00% / 71.2% / 0.7287` | `87.60% / 77.2% / 0.7902` | `60.00% / 43.6% / 0.5666` |
| **Base `1-tile` (256 vis tok 公平对照)** | `77.40% / 46.2% / 0.6682` | **`69.60%` / `41.4%` / `0.6014`** | `76.40% / 45.0% / 0.6561` | `49.40% / 27.6% / 0.4758` |
| **`tb256` 1-tile Legacy** (`600` SOT) | `77.00% / 64.8% / 0.7065` | `61.40% / 50.0% / 0.5677` | `76.00% / 63.2% / 0.6845` | `67.20% / 41.8% / 0.5917` |
| **`tb256` 1-tile Compact (0-shot)** | `57.60% / 27.8% / 0.5063` | — | — | — |
| **`v3-mlp1` 1-tile Legacy** (`10k` SOT) | `74.80% / 64.6% / 0.7003` | `56.60% / 48.8% / 0.5549` | `73.60% / 62.8% / 0.6729` | **`68.80%` / `47.8%` / `0.6129`** |
| **`v3-mlp1` 1-tile Compact** (`10k` SOT) | `74.40% / 63.6% / 0.6888` | `55.40% / 46.0% / 0.5366` | `73.20% / 62.4% / 0.6642` | `64.80% / 45.2% / 0.5888` |

> **核心发现（诚实披露正负两面）**：
> 1. **强正向几何迁移（紧致框与小目标）**：跨全部 4 个数据集，SOT 微调将 **SR@0.75 普遍拉升 `+7.4 ~ +20.2 pp`**（RefCOCO `46.2% → 64.6%`, RefCOCOg `45.0% → 62.8%`, Flickr30k `27.6% → 47.8%`）；在开放词表多尺度的 Flickr30k 上，`v3` 1-tile 暴涨 **`+19.4 pp`** 反超 9-tile Base 上界 **`+8.8 pp`**（`<1%` 小目标 `5.1% → 33.3%` `+28.2 pp`、`1–3%` `9.6% → 57.7%` **`+48.1 pp`**、`3–10%` `30.4% → 69.6%` `+39.2 pp`）。
> 2. **纯 SOT 微调在 RefCOCO+ 上存在真实外观遗忘**：因 `train_v3.jsonl` 不含 COCO 拥挤人群衣着/神态样本，RefCOCO+ 递减 `-8.2 pp`（`tb256`）至 `-13.0 pp`（`v3`, Base 胜 120 例 vs `v3` 胜 55 例），直接给出下一代 **v4 配方**：在 SOT SFT 中混入 **20–30% RefCOCO/+/g 重放数据**。
> 3. **双格式跨领域齐平**：`tb256` 零样本 Compact 在 RefCOCO 上大跌 `-19.4 pp`（`77.0% → 57.6%`），而 `v3` 双格式训练在 RefCOCO/+/g 上将 Legacy/Compact 差距收窄至 **`<= 1.2 pp`**。

### 8.2 Stage 2：SM8850 五代已部署版本 RefCOCO `val_200` 同台实测（1,800 次真机推理）

同一 200 条 RefCOCO `val` 嵌套子集（BF16 1-tile 参考：`base_1tile 80.0%`、`tb256 L 72.0% / C0 54.5%`、`v3 L 72.0% / C 71.5%`；4×50 批处理、`--threads 4`、默认 `PromptCache` ON）：

| SM8850 硬件配置（RefCOCO `val_200`） | Acc@0.5 (95% CI) | BF16 留存 (`Δ pp`) | SR75 / mIoU | 解析 / 严格 / 越界 | E2E (`p50`) | Decode / HTP tok/s | `lm_head` | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **v1 `plkv` Legacy** (`fp16+q8`) | `32.50%` `[26.4, 39.3]` | `45.1%` (`-39.5`) | `25.5%` / `0.3113` | `61.5%` / `40.5%` / `30` | `1,398.9 ms` (`1387.5`) | `27.41 / 33.32` | `6.67 ms` | `438.7 MB` |
| **v2 `lpbq_bos` Legacy** (`q8+q4`) | `59.00%` `[52.1, 65.6]` | `81.9%` (`-13.0`) | `41.5%` / `0.5517` | `99.0%` / `85.5%` / `22` | `1,152.0 ms` (`1148.6`) | `33.56 / 54.78` | `11.74 ms` | `494.0 MB` |
| **v2 `lpbq_bos` Compact** (0-shot) | `23.00%` `[17.7, 29.3]` | `42.2%` (`-31.5`) | `12.0%` / `0.2547` | `74.0%` / `58.5%` / `29` | `929.7 ms` (`938.4`) | `32.20 / 54.13` | `12.61 ms` | `496.2 MB` |
| **Opt #1 `tb256_qkeq` Legacy** (`fp16+q8`) | `66.00%` `[59.2, 72.2]` | `91.7%` (`-6.0`) | `52.5%` / `0.6263` | `99.5%` / `99.5%` / **`0`** | `1,258.9 ms` (`1273.0`) | `30.57 / 54.29` | `15.00 ms` | `623.8 MB` |
| **Opt #1 `tb256_qkeq` Legacy** (`q8+q4`) | `65.50%` `[58.7, 71.7]` | `91.0%` (`-6.5`) | `52.0%` / `0.6198` | `99.5%` / `99.5%` / **`0`** | `1,595.5 ms` (`1600.9`) | `21.87 / 53.94` | `27.24 ms` | `494.3 MB` |
| **v3 Full Q8 Legacy** (`fp16+q8`) | `65.00%` `[58.2, 71.3]` | `90.3%` (`-7.0`) | `54.5%` / `0.6178` | `99.5%` / `99.5%` / **`0`** | `1,328.6 ms` (`1317.3`) | `28.13 / 53.68` | `17.06 ms` | `624.2 MB` |
| **v3 Full Q8 Compact** (`fp16+q8`) | `69.00%` `[62.3, 75.0]` | `96.5%` (`-2.5`) | `57.0%` / `0.6411` | `100.0%` / `99.5%` / **`0`** | `909.1 ms` (`908.3`) | `28.21 / 53.26` | `16.93 ms` | `625.8 MB` |
| **v3 + Opt #3 `sub_compact`** (16行 FP32) | **`70.00%`** `[63.3, 75.9]` | **`97.9%`** (`-1.5`) | **`57.5%` / `0.6486`** | `100%` / `99.5%` / **`0`** | **`625.1 ms`** (`631.7`) | **`54.64 / 54.73`** | **`24.4 µs`** | **`332.6 MB`** |
| **v3 + Opt #3 `sub_compact` + `--coord-fsm`** | **`70.00%`** `[63.3, 75.9]` | **`97.9%`** (`-1.5`) | **`57.5%` / `0.6487`** | **`100%` / `100.0%` / `0`** | **`628.4 ms`** (`634.0`) | **`54.39 / 54.46`** | **`18.1 µs`** | **`332.6 MB`** |

> **方法论与亮点注记**：本轮默认开启 `PromptCache`（16 条 KV 缓存），全词表模式因缓存叠加 `lm_head` 使 `q8+q4` 涨至 `494 MB`、`fp16+q8` 达 `624–626 MB`，而 `sub_compact` 全程稳锁 **`332.6 MB`**；同时 `--coord-fsm` 现场修复了 `case 174` 漏方括号输出（`'755,281,971,844' → '[752,279,969,844]'`, IoU `0.9340 → 0.9480`），实现 **`200/200 (100.0%)`** 严格合法输出！

### 8.3 Stage 3：开源指代/检测基线横向对比与 REC `Acc@0.5` vs COCO `mAP` 口径辨析（`opensource_vs_vlm_comparison.json`, 9,120 次推理）

**指标口径辨析**：RefCOCO/+/g 与 Flickr30k Entities 每条查询仅含 **1 个 GT 框**，官方主指标统一为 **`Acc@0.5`（等价 `Prec@0.5`）** + `SR@0.75` + `Mean IoU`。标准 COCO `AP@0.5 / mAP@[0.5:0.95]` 依赖对跨图多框预测按校准置信度排序积分 PR 曲线；对任意 Top-1 单 GT 预测器（`Acc@0.5 = p`），恒有 **`AP@0.5_top1 <= p`**（置信度完美区分 TP/FP 时取等，生成式 VLM 无检测置信度、恒定分将退化为 **`p²`**）。为公平对照，4 款开源基线在 A100 上统一以 `threshold=0.0` 取 Top-1 argmax（消除阈值漏检劣势），同时报告 COCO 101 点 `AP@0.5 / mAP@[0.5:0.95]`（Top-1 与 Multi-Box `NMS@0.7`）及默认 `thr=0.25` 表现：

| 家族 / 模型（`Acc@0.5 % / Mean IoU`） | 参数量 | 分辨率 / 硬件 | RefC-500 | RefC-200 | RefC+-500 | RefCg-500 | Flickr-500 | LaSOT-100 | GOT10k-180 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Base VLM `tile12`** (~9.5 tiles) | 2348.4M | dyn / A100 | **89.6** / `.808` | **89.5** / `.809` | 80.0 / `.729` | **87.6** / `.790` | 60.0 / `.567` | 44.0 / `.444` | 51.1 / `.460` |
| **Base VLM `1-tile`** | 2348.4M | 448 / A100 | 77.4 / `.668` | 80.0 / `.695` | 69.6 / `.601` | 76.4 / `.656` | 49.4 / `.476` | 23.0 / `.282` | 25.0 / `.314` |
| **SAM3** (native 1008, BF16) | 840.5M | 1008 / A100 | 68.2 / `.661` | 72.0 / `.690` | 56.4 / `.566` | 76.8 / `.726` | 73.2 / `.660` | 64.0 / `.607` | 73.3 / `.694` |
| **GroundingDINO-Base** | 232.3M | 800×1333 / A100 | 86.2 / **`.820`** | 85.0 / `.806` | 73.8 / `.707` | 80.2 / `.764` | 69.4 / `.660` | 60.0 / `.560` | 76.1 / `.709` |
| **MM-GroundingDINO-Large** | 343.1M | 800×1333 / A100 | 80.8 / `.769` | 81.0 / `.771` | **80.4** / **`.768`** | 85.0 / **`.802`** | 71.6 / `.670` | 63.0 / `.595` | 77.2 / `.723` |
| **LLMDet-Large** | 343.1M | 800×1333 / A100 | 53.6 / `.543` | 54.0 / `.555` | 51.2 / `.512` | 62.6 / `.611` | **76.4** / **`.705`** | 61.0 / `.573` | **80.6** / **`.743`** |
| **SFT `tb256` Legacy** (1-tile) | 2348.4M | 448 / A100 | 77.0 / `.707` | 72.0 / `.678` | 61.4 / `.568` | 76.0 / `.684` | 67.2 / `.592` | 62.0 / `.558` | 64.4 / `.594` |
| **SFT `v3-mlp1` Legacy / Compact** | 2348.4M | 448 / A100 | 74.8 / 74.4 | 72.0 / 71.5 | 56.6 / 55.4 | 73.6 / 73.2 | 68.8 / 64.8 | 70.0 / **71.0** | 76.7 / 77.2 |
| **SM8850 `v1` / `v2` / `Opt#1` (`fp16+q8`)** | 2348.4M | 448 / Phone NPU | — | 32.5 / 59.0 / 66.0 | — | — | — | 47.0 / 50.0 / 59.0 | — / 52.8 / 63.9 |
| **SM8850 `v3 Q8` Legacy / Compact** | 2348.4M | 448 / Phone NPU | — | 65.0 / 69.0 | — | — | — | 69.0 / 68.0 | 72.8 / 73.9 |
| **SM8850 `v3+Opt#3 sub_compact` (+FSM)** | 2348.4M | 448 / Phone NPU | — | **70.0** / `.649` | — | — | — | **69.0** / `.584` | **73.9** / `.662` |

**开源基线 COCO 101 点检测 `AP@0.5 / mAP@[0.5:0.95]` 与默认阈值 `thr=0.25` 实测汇总**：

| 开源基线 (A100 均延迟) | RefCOCO (`Acc50` / `AP50_t1` / `AP50_nms07` / `mAP_nms07`) | RefCOCO+ (`AP50/mAP` nms07) | RefCOCOg (`AP50/mAP` nms07) | Flickr30k (`AP50/mAP` nms07) | LaSOT-100 (`Acc50` / `AP50_nms07` / `mAP_nms07` / `@thr0.25`) | GOT-10k (`AP50/mAP` nms07) |
|---|---:|---:|---:|---:|---:|---:|
| **SAM3** (`101–165 ms`) | `68.2%` / `55.9%` / `43.1%` / `36.4%` | `34.4% / 28.1%` | `47.4% / 39.6%` | `48.8% / 35.3%` | `64.0%` / `48.2%` / `36.9%` / `52.0%` | `43.3% / 38.3%` |
| **GDINO-Base** (`131–142 ms`) | **`86.2%`** / `82.3%` / **`85.5%`** / **`74.7%`** | `74.3% / 63.7%` | `75.8% / 63.6%` | `66.6% / 50.0%` | `60.0%` / `44.9%` / `28.2%` / **`17.0%`** | `75.6% / 57.7%` |
| **MM-GDINO-L** (`281–362 ms`) | `80.8%` / `73.8%` / `82.8%` / `72.3%` | **`81.2% / 70.4%`** | **`80.3% / 67.6%`** | `70.3% / 53.8%` | `63.0%` / `52.7%` / `34.7%` / **`30.0%`** | **`80.8% / 64.0%`** |
| **LLMDet-L** (`281–310 ms`) | `53.6%` / `36.2%` / `47.4%` / `40.5%` | `47.8% / 37.9%` | `56.1% / 44.5%` | **`73.2% / 53.1%`** | `61.0%` / `47.2%` / `30.1%` / **`21.0%`** | `78.0% / 60.8%` |

> **关键工程结论**：(1) **LaSOT-100 复杂运动/小目标指代**：SM8850 手机 NPU `v3+Opt#3`（`448×448`, `332.6 MB` RSS）以 **`69.0%`** 全面超越全部 4 个 A100 高分辨开源模型 **`+5.0 ~ +9.0 pp`**（且三款 GDINO 系在 `thr=0.25` 下仅剩 `17–30%`）；(2) **GOT-10k-180 Frame-0**：SM8850 `v3+Opt#3`（`73.9%`）击败 A100 `1008×1008` `SAM3`（`73.3%`），`v3` BF16 Compact（`77.2%`）追平 `MM-GDINO-L`；(3) **RefCOCO/+/g 通用 REC**：受 `800×1333` 分辨率与 RefCOCO 训练集直接监督加成，`GDINO-Base`（`86.2%`）与 `MM-GDINO-L`（`80.8%/80.4%/85.0%`）及 9.5-tile Base VLM 居前，而 `448×448` `v3` BF16（`74.8%`）与 SM8850 `v3+Opt#3`（`val_200 70.0%`）仍齐平/领先 `SAM3`（`68.2%` / `val_200 72.0%`）并大幅领先 `LLMDet-L`（`53.6%` / `54.0%`）`+16–21 pp`。
