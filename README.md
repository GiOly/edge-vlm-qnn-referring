# Edge VLM Referring Tracking & Qualcomm QNN HTP Deployment

基于 `InternVL3.5-2B`（InternViT-300M + Qwen3-1.7B, 28 层）打通端侧 VLM 指代定位微调、VLM+SOT 协同追踪、AWQ/LPBQ 混合精度量化、Sim-to-Device 全 28 层对齐，以及 **Qualcomm SM8850（HTP v81）原生 C++ QNN Direct 完整 28 层端到端部署** 的全链路工程实现。

> **硬件实测与口径声明（v1 → v2 → v3 + Opt #3/#4 严格隔离归档）**：
> 1. **最新 SM8850 v3 + Opt #3/#4 全量硬件实测（`results/v3_opt/` 与 `artifacts/e2e_vlm_sm8850_v3/`，设备目录 `/data/local/tmp/edgevlm_e2e_v3/`）**：基于 **Track A/B 双轨法医级瓶颈诊断**，完整落地 **Opt #1（零额外字节无损 RoPE Q/K-Norm 均衡 + 扩展校准）**、**Opt #2（10,000 条零泄漏多域双格式 SFT + 真实解冻 `mlp1`）**、**Opt #3（16 行任务裁剪 FP32 Compact Sub-Head `128.1 KiB` + `MADV_RANDOM` + 可选 `--coord-fsm`）** 与 **Opt #4（无 Python、零 `std::exit` 持久化 Android HAL C ABI 动态库 `libEdgeVLM.so` + 原生 RGB/BGR/NV21/NV12 预处理 + 原生 Qwen3 BPE 分词器 + 可选 Android JNI `libEdgeVLM_jni.so`）**，在 **SM8850（`canoe` / HTP v81 / QAIRT 2.48.1）** 上独立验证：**LaSOT-100 Compact `69.0%`（`+1.0 pp` vs 全词表 Q8，`577.9 ms` / `+FSM 567.2 ms`，`59.45 tok/s` 达 HTP 天花板 `99.93%`，`lm_head 8 µs`，Peak RSS `332.7 MB`，`0` 越界）**、**官方 GOT-10k `val` 180 序列 Init-Only `AO = 0.6336–0.6357`（`588.1 ms`，`57.21 tok/s`，`332.5 MB` RSS，彻底消除 CPU 热节流）**、**LaSOT 8 序列闭环 `88.12%`（`49.46 FPS`, `607.5 ms` VLM）**，以及 **`libEdgeVLM.so` 单次持久化会话无 Python 真机实测（`VlmAlgoInit 2.34 s` 后 20× RGB `653.8 ms` / 20× NV21 `604.7 ms` / PromptCache 热命中 `412.0 ms` [prefill `6.33 ms`, `27.2×`]，`342.6 MB` RSS，LaSOT-10 CLI vs SDK `10/10` 逐字一致）**。详见全链路实战日志 [docs/optimization_log.md](docs/optimization_log.md)。
> 2. **v2 全量基准（`results/v2_tests/`）与 v1 历史基线（`results/`）完整留存未覆盖**：Opt #3 `sub_compact` 已在 Compact 模式下同步化解全词表 Q8 的 `~628 MB` Host RSS 与 CPU `lm_head` 热节流问题（`fp16_embed` 下 Peak RSS 直降至 **`332.5–332.7 MB`**）；开放文本 Legacy 模式若需低内存仍支持 `--embed-mode q8 --lm-head-mode q4`（`332 MB` RSS）。持久化零 Python 引擎已通过 Opt #4 `libEdgeVLM.so` / `libEdgeVLM_jni.so` 完整交付；Python 侧研究脚本 `vlm_sot_pipeline.py --qnn-mode adb` 保留独立 CLI 子进程模式（含 ~15–16 s CDSP 冷启动）以兼容复现实验，上线闭环可直接接入 `libEdgeVLM.so` 持久化句柄享 `0.41–0.65 s` 纯端侧周转。

---

## 目录结构

```text
edge-vlm-qnn-referring/
├── README.md                                 # 项目说明与全链路复现指南
├── .gitignore                                # 排除权重、数据集、ONNX/QNN 产物与本地缓存
├── requirements-train.txt                    # 主机微调 / 量化 / VLM+SOT 评测依赖
├── requirements-qnn.txt                      # ONNX 导出 / Sim-to-Device / QNN 工具链依赖
├── configs/
│   ├── project_env.example.sh                # 环境变量配置模板（SDK / NDK / 模型 / 数据集路径）
│   ├── qnn_htp_v81_std.json                  # SM8850 HTP v81 标准后端配置
│   ├── qnn_htp_v81_weight_share.json         # HTP v81 Prefill/Decode 权重共享后端配置
│   ├── qnn_context_v81_std.json              # QNN Context Binary 标准扩展配置模板
│   ├── qnn_context_v81_weight_share.json     # QNN Context Binary 权重共享扩展配置模板
│   └── ms_swift_lora.sh                      # ms-swift 兼容 LoRA 启动脚本（显式控制 --freeze_vit / --freeze_aligner）
├── cpp/
│   ├── CMakeLists.txt                        # Android NDK (16KB 页对齐, c++_static) 与主机 x86_64 CMake 配置（支持 -DEDGEVLM_BUILD_JNI=ON）
│   ├── build_android_runner.sh               # AArch64 交叉编译脚本（默认编 edgevlm_qnn CLI；--sdk [OUT_DIR] 一键构建 libEdgeVLM.so + libEdgeVLM_jni.so + test_edge_vlm_sdk）
│   ├── ExportApi.map                         # ELF 符号版本脚本（严格仅导出 6 个纯 C ABI 符号，隐藏全部内部符号）
│   ├── include/
│   │   └── EdgeVlmInterface.h                  # 独立 C11/C++17 Android HAL 对齐纯 C ABI 头文件（兼容 EdgeVlmHal 结构布局）
│   ├── vlm_engine.hpp                        # 零 std::exit 持久化 VlmEngine 接口与结构化错误码定义
│   ├── vlm_preprocess.hpp                    # 纯 C++17 图像预处理（Pillow 8-bpc bicubic 逐比特精确 + ImageNet 归一化 + BT.601 NV21/NV12 + stride/旋转 + ARM64 NEON）
│   ├── vlm_bpe_tokenizer.hpp                 # 纯 C++17 Qwen3 字节级 BPE 分词器（HBPE v1 4ms 加载 + UTF-8/NFC + 0.68µs 编码 + Prompt 构造与 Box 解析）
│   ├── edgevlm_qnn.cpp                  # 原生 C++ QNN Direct 核心引擎（4,302 行，全引擎路径零 std::exit：MEMHANDLE 378/378 / 分片直传 / 16 行 FP32 SubCompactLmHead + CoordGrammarFSM / PersistentLmHeadRunner / MADV_RANDOM / PromptCache / 向后兼容 CLI main）
│   ├── edge_vlm_api.cpp                        # libEdgeVLM.so 持久化线程安全 C ABI 实现（VlmAlgoInit/Process/Reset/Deinit/GetVersion/ErrorToString）
│   ├── edge_vlm_jni.cpp                        # 可选轻量 Android JNI 桥接（libEdgeVLM_jni.so，com.edgevlm.EdgeVlmNative 仅调用 EdgeVlmInterface.h）
│   ├── test_edge_vlm_sdk.cpp                   # 无 Python 独立端到端测试程序（支持 .rgb/.bgr/.nv21/.nv12/.ppm、批处理 RESET 与离线/在线负例测试）
│   └── tests/                                # 主机 ASan/UBSan 单元测试（gen_preprocess_cases.py / test_preprocess.cpp / gen_bpe_parity_cases.py / test_bpe_tokenizer.cpp）
├── src/
│   ├── common/
│   │   ├── paths.py                          # 统一路径与环境变量解析
│   │   ├── referring_utils.py                # 图像预处理、视觉 Token 预算（256/64）、legacy/compact Prompt、多格式 Box 解析与 IoU
│   │   └── qwen3_static_block.py             # QNN 静态图 Qwen3（635 行：Conv1x1Linear LPBQ / Zero-Expand 4D GQA / Split-BOS A16 注意力 / 无损 down_proj->up_proj AWQ 折叠 / 无损 RoPE 成对 Q/K-Norm 均衡）
│   ├── referring_sot/
│   │   ├── build_referring_dataset.py        # 序列隔离数据集构建（支持 --mode v1 LaSOT 与 --mode v3 万级 LaSOT+GOT-10k 零泄漏双格式 + URL 去重）
│   │   ├── finetune_referring_lora.py        # LoRA 微调（4×A100 DDP、--train-mlp1 梯度切分与 delta 审计、--output-format dual|compact|legacy、--select-best-val）
│   │   └── vlm_sot_pipeline.py               # 可插拔 PyTorch/QNN/Precomputed/GT VLM + LightTrackM 事件驱动异步追踪 & 官方 GOT-10k val Init-Only 评测
│   ├── quantization/
│   │   ├── quantize_awq_mixed.py             # LPBQ/Per-Row/Groupwise 一致量化 + 真实输出 MSE AWQ 搜索与尺度产物导出 + 敏感层分析
│   │   └── sim_to_device_align.py            # 全 28 层真实多模态输入 Sim-to-Device 对齐 + lm_head Top-1/Top-5/KL 散度评测
│   ├── qnn_deploy/
│   │   ├── profile_qnn_shards.py             # HTP 算子剖析、ViT W8A16/W8A8 对比与 Zero-Expand GQA 验证
│   │   ├── export_finetuned_vlm.py           # 导出微调 ViT+mlp1 ONNX（--vit-and-assets-only, ORT <1e-4）、C++ 词表资产（含 128 KiB 16 行 FP32 lm_head_sub_compact.bin / --sub-compact-only 与 8.09 MB HBPE v1 tokenizer_bpe.bin / --tokenizer-only）与真机测试样例
│   │   ├── export_plkv_llm.py                # 导出 4×7L 静态图 ONNX（Conv1x1Linear LPBQ、AWQ 折叠、--decoupled-bos-kv、--rope-qk-equalize、扩展 A16 校准）
│   │   ├── prepare_bos_kv_calib.py           # 离线预计算 Token-0 恒定 BOS KV、RoPE Q/K 均衡同步、解耦正常 Token INT8 KV 校准与 SQNR 报告
│   │   ├── compile_qnn_sm8850.py             # 编译 ViT W8A16（支持 --vit-only）+ 4×7L 权共享混合精度 Context Binary（LPBQ DLC 路径、--k0-int16 消融）
│   │   └── run_sm8850_e2e_benchmark.py       # SM8850 真机评测（100 样本、compact/legacy 格式、Wilson/Bootstrap 95% CI、v2/v3 目录隔离、离线复算）
│   └── evaluation/                           # 18 个归档评测与法医诊断脚本（`python3 -m src.evaluation.<subpkg>.<mod>`，统一走 EDGE_VLM_ROOT 路径解析）
│       ├── __init__.py                       # 共享 REPO_ROOT / WORKSPACE_ROOT / GOT10K_VAL_ROOT 解析（兼容 src.common.paths）
│       ├── rec_benchmark/                    # 跨领域 REC（RefCOCO/+/g/Flickr30k）与开源基线（SAM3/GDINO/MM-GDINO/LLMDet）横向基准
│       │   ├── build_refcoco_eval_splits.py          # 构建并按 COCO2017 ann_id / Flickr XML 零误差核验 val_500 & val_200 评测集
│       │   ├── run_rec_bf16_worker.py                # 多卡 BF16 REC 评测（--role {base_1tile,base_tile12,tb256,v3}）
│       │   ├── run_refcoco_sm8850_all5.py            # 导出 RefCOCO val_200 并在 SM8850 上同台评测全部五代版本（9 配置）
│       │   ├── run_opensource_baseline_worker.py     # 6 基准开源基线评测（--model {sam3,gdino_base,mm_gdino_large,llmdet_large}，含 Acc@0.5 与 COCO AP/mAP）
│       │   ├── aggregate_refcoco_all_versions.py     # 汇总 Stage 1 BF16（10,500 次）与 Stage 2 SM8850（1,800 次）至 refcoco_all_versions_summary.json
│       │   └── build_opensource_vs_vlm_comparison.py # 汇总 19 行 × 6 基准全家族对照表至 opensource_vs_vlm_comparison.json
│       ├── bottleneck_analysis/              # Track A（BF16 误差分解）与 Track B（量化逐组件/KV/分片法医归因）
│       │   ├── run_track_a_worker.py                 # Track A BF16 消融（Prompt、1-tile vs tile12 动态分辨率、GOT-10k 风格）
│       │   ├── analyze_track_a.py                    # 生成误差瀑布与小目标/尺度偏移报告（track_a_base_vlm_report.json）
│       │   ├── analyze_part1_paired_shift.py         # BF16 vs SM8850 成对失真分类（4 位数越界、尾随 '2'、坐标漂移）
│       │   ├── run_part2_pytorch_ablation.py         # PyTorch 逐组件量化消融（ViT / embed / LPBQ 权重 / lm_head）
│       │   ├── run_part2b_exact_kv_isolation.py      # 精确 chunk-64 Decoupled-BOS 逐层 INT8 KV 隔离仿真
│       │   ├── analyze_part2c_shard_divergence.py    # Layer-0 k_norm→pk_0 尖峰与分片余弦/MSE 偏移诊断（锁定 RoPE Q/K-Eq 根因）
│       │   └── build_track_b_report.py               # 汇总 Part 1–2c 生成 Track B 量化诊断报告
│       └── stage_runners/                    # Stage A/B 与 Opt #1/#2/#3 阶段专项评测与汇总脚本
│           ├── run_stage_a_sm8850_eval.py            # Opt #1（tb256_qkeq）SM8850 LaSOT-100 & GOT-10k-180 实测（fp16+q8 / q8+q4）
│           ├── eval_v3_bf16_and_export.py            # Opt #2（v3-mlp1）BF16 评测（--task {lasot,got10k_major}）与 SM8850 测试样例导出
│           ├── run_sm8850_v3_got10k_init.py          # v3 全词表 Q8 在 SM8850 上批量跑 GOT-10k val 180 序列首帧（legacy/compact）
│           ├── run_opt3_got10k_init.py               # v3 + Opt #3（sub_compact）在 SM8850 上批量跑 GOT-10k val 180 序列首帧
│           └── summarize_opt3.py                     # 汇总 Opt #3 三大基准至 opt3_sub_lm_head_summary.json
├── docs/
│   ├── optimization_log.md                   # v1 → v2 → Track A/B 瓶颈归因 → Opt #1/#2/#3/#4 → v3 SM8850 + 跨领域/开源基线全链路优化实战日志
│   ├── technical_report.md                   # 完整技术报告（v1 基线 + v2 实测 + Track A/B + Opt #1/#2/#3/#4 + RefCOCO/开源基线横向评测）
│   └── interview_review.md                   # 项目核查、架构评估与面试问答复盘（含跨领域遗忘分析与开源基线对比）
└── learn/                                    # 零硬件依赖互动自测与原理实验套件（CPU 合成数据秒跑，无需模型/QAIRT/手机）
    ├── README.md                             # 端侧 VLM 部署与掉点排查自测学习指南
    ├── interview.md                          # 核心机制与高频面试拆解
    ├── edge_lab.py                           # 7 组端到端核心机制自测（boxes / vision / kv / quant / rope / overrides / system）
    ├── granularity.py                        # W4/W8/LPBQ 与 KV 量化粒度对照实验
    ├── fold_scale.py                         # AWQ 尺度折叠与无损性验证实验
    └── trace_drop.py                         # Track B 量化掉点与 post-RoPE K 误差隔离复现
```

---

## 核心真机实测成果速览（v1 → v2 → Opt #1/#2/#3/#4 → v3 SM8850 全量实测）

### 1. SM8850 100 样本端到端全量基准（LaSOT-100, `seed=2481`, `results/{v2_tests,v3_opt}/`）

| 配置（相同 100 条 LaSOT 独立测试样本，0% 序列重叠） | LLM 体积 | Host RSS | Acc@0.5 (95% Wilson CI) | Mean IoU vs GT | 严格解析 / 4位数越界 | TTFT | HTP / E2E tok/s | 端到端均值 (`p50 / p90`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **A100 BF16 参考（`tb256` legacy / compact 0-shot）** | FP16 | - | `62.0%` / `44.0%` | `0.5582` / `0.4033` | `96%` / `0` | - | - | `1,259.9` / `819.3 ms` |
| **A100 BF16 参考（`v3-mlp1` legacy / compact）** | FP16 | - | **`70.0%` / `71.0%`** | **`0.6093` / `0.6173`** | **`100%` / `0`** | - | - | `552.5 ms` (compact, `16.8` tok) |
| **SM8850 v1 `plkv` + W4/Q8（legacy, 168 W8）** | `1,205.0 MiB` | `358.0 MB` | `47.0%` `[37.5, 56.7]` | `0.4271` | `42%` / `22` | `417.1 ms` | `34.9 / 27.7` | `1,533.6 ms` (`1534 / 1726`) |
| **SM8850 v2 `lpbq_bos` + W4/Q8（legacy）** | `752.1 MiB` | `332.2 MB` | `50.0%` `[40.4, 59.6]` | `0.4694` | `71%` / `21` | `352.5 ms` | `53.3 / 35.3` | `1,224.4 ms` (`1193 / 1434`) |
| **SM8850 v2 `lpbq_bos` + W4/Q8（compact 0-shot）** | `752.1 MiB` | `332.5 MB` | `21.0%` `[14.2, 30.0]` | `0.2256` | `57%` / `11` | `372.6 ms` | `52.0 / 31.5` | `986.5 ms` (`992 / 1049`) |
| **SM8850 Opt #1 `tb256_qkeq`（`q8+q4` / `fp16+q8`, legacy）** | **`752.0 MiB`** (`+0 B`) | **`332.1 MB`** | **`59.0%` / `59.0%`** (`fp16+q4`: **`60.0%`**) | `0.5263` / **`0.5334`** | **`96%` / `0`** | `348.9 ms` | **`56.2 / 43.4`** (`fp16+q8`) | **`1,044.9 ms`** (`fp16+q8`) |
| **SM8850 v3 `qnn_bins_v3`（`fp16+q8`, legacy）** | `754.0 MiB` | `627.1 MB` | **`69.0%`** `[59.4, 77.2]` (`-1.0 pp` vs BF16) | **`0.5922`** | **`100%` / `0`** | `366.7 ms` | `51.7 / 38.7` | `1,163.2 ms` (`1137 / 1405`) |
| **SM8850 v3 `qnn_bins_v3`（`fp16+q8`, compact）** | `754.0 MiB` | `628.8 MB` | `68.0%` `[58.3, 76.3]` (`+47.0 pp` vs v2) | `0.5751` | **`100%` / `0`** | `365.0 ms` | `48.5 / 33.9` (`16.75` tok) | `831.2 ms` (`824 / 887`) |
| **SM8850 v3 + Opt #3（`fp16+sub_compact`, 16行FP32）** | `754.0 MiB` | **`332.7 MB`** (`-47.1%`) | **`69.0%`** `[59.4, 77.2]` (**`+1.0 pp`** vs Q8) | **`0.5836`** | **`100%` / `0`** | **`312.8 ms`** | **`59.5 / 59.5`** (`lm_head 8 µs`!) | **`577.9 ms`** (`+FSM` **`567.2 ms`**, `-63%` vs v1) |

- **从 v2 到 v3 + Opt #3 的三大硬核突破（详见 [docs/optimization_log.md](docs/optimization_log.md)）**：
  1. **Opt #1（零字节无损 RoPE 成对 Q/K-Norm 均衡）**：法医诊断锁定 SM8850 `-12.0 pp` 量化掉点的头号元凶既非 ViT W8A16（`0.0 pp`），也非 AWQ-LPBQ W4/W8 权重（`0.0 pp`），而是 Qwen3 Layer 0 `k_norm.weight` 的 3 个极端尖峰（`dim 50 = 65.0` vs 中位 `1.90`）撑爆静态 per-tensor INT8 `pk_0` 步长至 `3.663`、清零 `76.0%` 元素并破坏高频 RoPE 3 位数计数，制造了 `21/100`（LaSOT）和 `19/180`（GOT-10k）的 4 位数尾随 `'2'` 失真！采用数学严格无损的 RoPE 成对均衡（`c_i = c_{i+64}`，`k_norm /= c, q_norm *= c`，0 额外字节/算子）将 `pk_0` 步长压缩 **8.29×（`3.663 → 0.4416`）**，在相同 `tb256` 权重下实现 **`0 / 660` 越界失真**，LaSOT-100 直涨 `+9.0 ~ +10.0 pp`，GOT-10k Frame-0 跃至 `63.89%`（距 BF16 仅 `-0.55 pp`）！
  2. **Opt #2（10,000 条多域零泄漏双格式 SFT + 真实解冻 `mlp1`）**：4× A100 DDP 9.3 分钟训练 `internvl3_5-2b-referring-v3-mlp1`（`mlp1 max_abs_diff = 0.004547`, 11/11 零泄漏审计 + 剔除 305 条共享 YouTube URL 序列），`<1%` 小目标 BF16 精度飙升 `+25.0 pp`（`37.5% → 62.5%`），并与 `v3` ViT+`mlp1` ONNX + 174 W4-LPBQ / 22 W8 + RoPE Q/K-Eq 联合编译至 SM8850（`0 / 560` 越界、`378/378` `MEMHANDLE`）。
  3. **Opt #3（16 行任务裁剪 FP32 `lm_head_sub_compact.bin` + `MADV_RANDOM` + `--coord-fsm`）**：将 298 MiB / `151,936` 行全词表 Q8 头裁剪为 **`128.1 KiB` 16 行无损 FP32 坐标子头**（不 `mmap` 全词表、0 线程唤醒、单线程 NEON `vfmaq_f32`），同步带来四重收益：**`lm_head` 提速 `1,114× ~ 1,625×`（`9.02–16.25 ms → 6–10 µs`）彻底消灭 CPU 热节流**、**Decode 贴顶 HTP 天花板 `59.45 tok/s`（`99.93%` 利用率）**、**端到端飙至 `577.9 ms`（`+FSM` `567.2 ms`，LaSOT `+1.0 pp` 达 `69.0%`）**、**`fp16_embed` 峰值 Host RSS 直降 `-47.1%` 回到 `332.5–332.7 MB`**！此外 C++ `PromptCache` 热命中可将 333-tok Prefill 从 `~278 ms` 压至 **`18.30 ms`**（磁盘重载 **`17.70 ms`**）。

### 2. VLM + LightTrackM 闭环追踪（8 条 LaSOT 序列 / 800 帧，`results/{v2_tests,v3_opt}/`）

| 平台与策略（8 序列 × 100 帧 = 800 帧） | VLM 调用 | Acc@0.5 | Mean IoU | Effective Tracking FPS | 最大单帧阻塞 |
|---|---:|---:|---:|---:|---:|
| **A100 GPU (BF16, `tb256`)** — Periodic Sync (`f%30==0`) | 32 | `89.12%` | `0.7232` | `15.48 FPS` | `1,551.2 ms` |
| **A100 GPU (BF16, `tb256`)** — Adaptive + Async | 16 (`-50%`) | `97.38%` | `0.7742` | `34.49 FPS` | `166.0 ms` |
| **A100 GPU (BF16, `v3-mlp1`)** — Adaptive + Async (legacy / compact) | 16 | **`99.50%` / `99.12%`** | **`0.7965` / `0.8069`** | `23.39 / 36.68 FPS` | `601.3 / 473.5 ms` |
| **SM8850 v2 (`lpbq_bos` via `adb`)** — Periodic Sync / Adaptive+Async | 32 / 16 | `60.00%` / `63.50%` | `0.5515` / `0.5809` | `1.83 / 46.97 FPS` | `18.2 s / 162.9 ms` |
| **SM8850 v3 (`qnn_bins_v3`, Q8)** — Adaptive + Async (legacy / compact) | 16 | `88.00%` / `88.12%` | `0.7581` / `0.7559` | `41.13` / `46.23 FPS` | `210.5` / `324.0 ms` |
| **SM8850 v3 + Opt #3 (`sub_compact`)** — **Adaptive + Async (compact)** | **16** | **`88.12%`** (`+24.62 pp`) | **`0.7591`** | **`49.46 FPS`** (`607.5 ms` VLM) | **`158.3 ms`** (`-51.1%`) |

> **SM8850 闭环诚实说明**：研究侧 Python 脚本 `QnnDeviceVLMBackend --qnn-mode adb` 保留单次 CLI 子进程模式以复现实验（含 ~15–16 s CDSP 冷加载，Opt #3 纯板端推理均值已压至 **`607.5 ms`**）；持久化无 Python C++ 动态库 `libEdgeVLM.so` 与 Android JNI `libEdgeVLM_jni.so` 已通过 **Opt #4** 交付并完成 SM8850 单句柄实测（RGB `653.8 ms` / NV21 `604.7 ms` / PromptCache 热命中 `412.0 ms`），纯手机离线闭环剩余最后一步是将 `LightTrackM` 上 HTP 并绑定至 `libEdgeVLM.so` 持久化句柄。

### 3. 官方 GOT-10k `val`（180 序列、21,007 帧）Init-Only 评测（`results/{v2_tests,v3_opt}/`）

仅由 VLM 预测第 0 帧初始框、后续整段由 `LightTrackM` 追踪（`--reanchor-mode init_only`，零中段重锚；第 0 帧解析失败严格按 `0.0` IoU 计分、绝不回退 GT）：

| 策略（GOT-10k `val` 180 序列，`query_style=object_motion`） | `t>=1` 序列均值 (`AO / SR50 / SR75`, 95% AO CI) | `t>=1` `got10k-toolkit` Cover>0 (`AO`) | Frame-0 定位 (`Acc@0.5 / mIoU / 严格解析 / 越界`) | Frame-0 延迟与板端指标 |
|---|---|---|---|---|
| **(1) GT-Init 上界 (`LightTrackM`)** | `0.7382 / 0.8655 / 0.6598` `[0.711, 0.763]` | `0.7487` | `100.0% / 1.0000 / 100% / 0` | SOT `25.2 FPS` |
| **(2) A100 BF16 `tb256` (v2)** | `0.5900 / 0.6721 / 0.4807` `[0.546, 0.635]` | `0.5910` | `64.44% / 0.5935 / 99.4% / 0` | `995.6 ms` (A100) |
| **(3) SM8850 v2 `lpbq_bos` (`q8+q4`)** | `0.4975 / 0.5642 / 0.3700` `[0.450, 0.543]` | `0.4802` | `52.78% / 0.4727 / 78.3% / 19` | `1,003.0 ms` (`p50 990.2`), `332.2 MB` RSS |
| **(4) SM8850 Opt #1 `tb256_qkeq` (`fp16+q8`)** | **`0.5660 / 0.6494 / 0.4558`** `[0.521, 0.610]` (`+0.0685 AO`) | `0.5741` | **`63.89%`** (`-0.55 pp` vs BF16!) / `0.5580` / **`100%` / `0`** | `1,172.3 ms` (`q8+q4` `AO 0.5616`, `332.5 MB` RSS) |
| **(5) A100 BF16 `v3-mlp1` (legacy / compact)** | **`0.6357 / 0.6456`** (`SR50 0.7380 / 0.7459`) | `0.6579 / 0.6634` | **`76.67% / 77.22%`** / `0.6910 / 0.6957` / `100% / 0` | `994.9 / 654.8 ms` (A100) |
| **(6) SM8850 v3 `qnn_bins_v3` Legacy (`fp16+q8`)** | **`0.6229 / 0.7259 / 0.5203`** `[0.581, 0.662]` | `0.6412` | **`72.78%` / `0.6496` / `100%` / `0`** | `1,265.7 ms`, `46.7` HTP tok/s, `623.0 MB` RSS |
| **(7) SM8850 v3 `qnn_bins_v3` Compact (`fp16+q8`)** | **`0.6357 / 0.7352 / 0.5378`** `[0.597, 0.676]` (**98.5% BF16 / 86.1% GT!**) | **`0.6543`** | **`73.89%` / `0.6620` / `99.4%` / `0`** | `971.0 ms` (`p50 975.3`), `27.0` E2E / `47.8` HTP tok/s, `624.8 MB` RSS |
| **(8) SM8850 v3 + Opt #3 Compact (`fp16+sub_compact`)** | **`0.6336 / 0.7325 / 0.5386`** `[0.594, 0.673]` (**98.1% BF16 / 85.8% GT!**) | **`0.6525`** | **`73.89%` / `0.6617` / `99.4%` / `0`** | **`588.1 ms` (`-39.4%`!)**, **`57.21` E2E / `57.25` HTP tok/s**, `lm_head 10 µs`, **`332.5 MB` RSS (`-46.8%`!)**, 0 CPU 热节流 |

### 4. 跨领域全版本与开源基线横向基准（RefCOCO / RefCOCO+ / RefCOCOg / Flickr30k / LaSOT / GOT-10k，`results/v3_opt/refcoco_eval/`）

在 4 大公开 REC 基准（各 `n=500` 唯一图像，`1,500/1,500` 与 COCO2017 `ann_id` 零像素误差核验）+ LaSOT-100 + GOT-10k-180 上，完成 **10,500 次 VLM BF16 + 9,120 次开源基线（`SAM3` / `GroundingDINO-Base` / `MM-GroundingDINO-Large` / `LLMDet-Large`）+ 1,800 次 SM8850 五代硬件同台实测**（`refcoco_all_versions_summary.json` & `opensource_vs_vlm_comparison.json`）：

| 家族 / 模型（统一像素空间 `Acc@0.5 % / Mean IoU`） | 参数 / 分辨率 / 硬件 | RefC-500 | RefC-200 | RefC+-500 | RefCg-500 | Flickr-500 | LaSOT-100 | GOT10k-180 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Base VLM `tile12`** (~9.5 tiles) / **`1-tile`** | `2348M` / dyn · 448 / A100 | **89.6** / 77.4 | **89.5** / 80.0 | 80.0 / 69.6 | **87.6** / 76.4 | 60.0 / 49.4 | 44.0 / 23.0 | 51.1 / 25.0 |
| **SAM3** (native 1008, `thr=0.0` Top-1) | `840.5M` / 1008 / A100 | 68.2 / `.661` | 72.0 / `.690` | 56.4 / `.566` | 76.8 / `.726` | 73.2 / `.660` | 64.0 / `.607` | 73.3 / `.694` |
| **GroundingDINO-Base** (`thr=0.0` Top-1) | `232.3M` / 800×1333 / A100 | 86.2 / **`.820`** | 85.0 / `.806` | 73.8 / `.707` | 80.2 / `.764` | 69.4 / `.660` | 60.0 / `.560` | 76.1 / `.709` |
| **MM-GroundingDINO-Large** (`thr=0.0` Top-1) | `343.1M` / 800×1333 / A100 | 80.8 / `.769` | 81.0 / `.771` | **80.4** / **`.768`** | 85.0 / **`.802`** | 71.6 / `.670` | 63.0 / `.595` | 77.2 / `.723` |
| **LLMDet-Large** (`thr=0.0` Top-1) | `343.1M` / 800×1333 / A100 | 53.6 / `.543` | 54.0 / `.555` | 51.2 / `.512` | 62.6 / `.611` | **76.4** / **`.705`** | 61.0 / `.573` | **80.6** / **`.743`** |
| **SFT `v3-mlp1` BF16** (1-tile Legacy / Compact) | `2348M` / 448 / A100 | 74.8 / 74.4 | 72.0 / 71.5 | 56.6 / 55.4 | 73.6 / 73.2 | 68.8 / 64.8 | 70.0 / **71.0** | 76.7 / 77.2 |
| **SM8850 `v1` → `v2` → `Opt#1` → `v3 Q8 C`** | `2348M` / 448 / Phone NPU | — | 32.5→59.0→66.0→69.0 | — | — | — | 47.0→50.0→59.0→68.0 | —→52.8→63.9→73.9 |
| **SM8850 `v3 + Opt#3 sub_compact` (+FSM)** | `2348M` / 448 / Phone NPU | — | **70.0** / `.649` (`100%` strict) | — | — | — | **69.0** / `.584` | **73.9** / `.662` |

- **核心对比洞察（诚实披露正负两面）**：
  - **端侧 SOT 全面反超云端开源基线**：仅用 `448×448` 单瓦片与 `332.6 MB` RSS 的 **SM8850 手机 NPU `v3+Opt#3`**，在 **LaSOT-100（`69.0%`）** 上全面击败全部 4 个 A100 开源基线 **`+5.0 ~ +9.0 pp`**（且默认 `thr=0.25` 下 GDINO/MM-GDINO/LLMDet 因长句衰减跌至 `17–30%`）；在 **GOT-10k-180（`73.9%`）** 上击败 A100 `1008×1008` `SAM3`（`73.3%`）；在 **Flickr30k** 上 `v3` BF16 `68.8%` 反超 Base 1-tile **`+19.4 pp`** 与 9-tile 上界 **`+8.8 pp`**（`1–3%` 小目标 `+48.1 pp`）。
  - **RefCOCO+ 诚实遗忘与 v4 方向**：纯 SOT SFT 不含 COCO 拥挤人群外观样本，致 RefCOCO+ 从 Base 1-tile `69.6%` 降至 `v3 56.6%`（`-13.0 pp`）；在 `800×1333` 且含 RefCOCO 监督的 `GDINO-Base`（`86.2%`）与 `MM-GDINO-L`（`80.4%/85.0%`）领先 COCO REC，但 `448×448` `v3+Opt#3`（`val_200 70.0%`）仍齐平/超越 `SAM3`（`72.0%` / 500 集 `68.2%`）与 `LLMDet-L`（`54.0%`）。v4 混入 20–30% RefCOCO/+/g 重放即可补齐。
  - **SM8850 五代硬件与指标口径**：RefCOCO `val_200`（`PromptCache` ON）实现 `v1 32.5% (30 越界, 1,398.9 ms)` → `v3+Opt#3 70.0% (97.9% BF16 留存, 625.1 ms, 54.64 tok/s, 24.4 µs, 332.6 MB RSS 零膨胀)`，开启 `--coord-fsm` 现场修复 `case 174` 达 `100.0%` 严格合法（`628.4 ms, 18.1 µs`）。**REC 指标说明**：RefCOCO 官方采用单 GT `Acc@0.5`（`Prec@0.5`）而非 COCO `mAP`（生成式 VLM 无置信度分，恒定分 `AP@0.5 ≈ Acc@0.5²`）；对 4 个开源检测器亦实测了 COCO 101 点 `AP@0.5 / mAP@[0.5:0.95]`（RefCOCO `nms07`：`GDINO-Base 85.5%/74.7%`, `MM-GDINO-L 82.8%/72.3%`, `LLMDet-L 47.4%/40.5%`, `SAM3 43.1%/36.4%`），详表见 [docs/optimization_log.md](docs/optimization_log.md#84-开源指代分割检测基线横向同台对比与-rec-acc05-vs-coco-map-指标口径opensource_vs_vlm_comparisonjson-9120-次推理)。

### 5. 量化诊断与演进档案速览

| 模块 | 关键配置与平台 | 核心实测指标 | 详细档案 |
|---|---|---|---|
| **Track A/B 瓶颈法医诊断** | 18 组 BF16（2,600 次）+ PyTorch 精确 KV 隔离 + SM8850 2×2 + DLC 反汇编 | 误差瀑布：64% 模型天花板 + 12% 1-tile 分辨率 + 24% 量化（L0 `k_norm` `dim50=65.0` → `pk_0` 4 位数尾随 `'2'` Bug + `embed_q8` 放大） | [docs/optimization_log.md](docs/optimization_log.md#3-stage-2双轨法医级精度瓶颈诊断track-a--track-b) |
| **Opt #2 `v3-mlp1` 4×A100 DDP 训练** | 10,000 条 50/50 双格式零泄漏数据，LoRA `r=32/a=64` + `--train-mlp1` (`mlp1_lr=5e-5`) | 559s 3 epochs（自动回滚 Ep2 `val_loss=0.6586`），`mlp1 max_abs=0.004547`（`vision_model` 严格 0），`<1%` 小目标 `+25.0 pp` | `results/v3_opt/opt2_sft/train_v3_report.json` |
| **v3 ViT+`mlp1` & 4-Shard 编译** | `vit_ft_w8a16_v81.bin` (`318.75 MiB`) + 174 W4-LPBQ / 22 W8 (`753.95 MiB`) | `v3` ViT ONNX vs PyTorch `<1e-4`；`v3` `pk_0` 静态步长 `0.44456`（较 v2 `3.663` 缩 **8.24×**）；BOS+QKEq Key SNR `+3.92 dB` | `results/v3_opt/v3_compile/` |
| **Opt #4 无 Python 持久化 `libEdgeVLM.so` SDK** | SM8850 (`<SM8850_DEVICE_SERIAL>`) `libEdgeVLM.so` (`1.5M`, 16KB 对齐, 6 C ABI, 0 `exit`) + `libEdgeVLM_jni.so` (`450K`) | 预处理 `618/618` bit-exact、BPE `600/600` & `332/332` 精确对齐；真机单句柄 `Init 2.34s` → 20× RGB `653.8 ms` / 20× NV21 `604.7 ms` / PromptCache 热命中 `412.0 ms` (`prefill 6.33 ms`, `27.2×`), RSS `342.6 MB`, LaSOT-10 CLI vs SDK **`10/10` 逐字一致** | [docs/optimization_log.md](docs/optimization_log.md#9-stage-7optimization-4--无-python零-stdexit-持久化-android-hal-c-sdklibedgevlmso--libedgevlm_jniso) |
| **全 28 层真实多模态对齐（v2）** | 微调 `tb256`，真实多模态序列 16 评估 Token | `w4_per_row` (`L27 Cos 0.662, KL 3.38`) → `w4_lpbq` (`0.835, KL 1.55`) → **`mixed_w4w8_lpbq` (`0.976, Top-1 75%, KL 0.25`)** | `results/v2_tests/sim_to_device_28L.json` |

完整时间线演进与全量实验数据请见 [docs/optimization_log.md](docs/optimization_log.md)、[docs/technical_report.md](docs/technical_report.md) 与 [docs/interview_review.md](docs/interview_review.md)。

---

## 快速开始

### 0. 环境准备

```bash
cp configs/project_env.example.sh configs/project_env.sh
# 按本机实际路径修改 QAIRT_ROOT / ANDROID_NDK_HOME / LASOT_ROOT / LIGHTTRACK_ROOT / BASE_MODEL_DIR
source configs/project_env.sh
```

> 说明：`models/`、`data/`、`artifacts/`、`results/` 均为 `.gitignore` 忽略的数据/产物目录，默认通过 `configs/project_env.sh` 统一指向工作区路径（`configs/project_env.example.sh` 中 `FINETUNED_MODEL_DIR` 保留指向历史 `tb256` 基线，下方 v3 命令均显式传入 `--model-dir`）。

### 1. 数据集构建、v3 双格式 + `--train-mlp1` 微调与 VLM+SOT 协同追踪

```bash
# 1) 构建 v3 零泄漏多域双格式数据集（10,000 train = 5k LaSOT + 5k GOT-10k，50/50 legacy/compact + URL 去重）
python3 -m src.referring_sot.build_referring_dataset \
  --mode v3 --out-dir data/referring_v3 \
  --summary-path results/v3_opt/opt2_sft/dataset_v3_summary.json

# 2) 4×A100 DDP 双格式 + 解冻 mlp1 微调（LoRA r=32/a=64 lr=2e-4 + mlp1_lr=5e-5，自动按 val_loss 选优）
torchrun --nproc_per_node=4 -m src.referring_sot.finetune_referring_lora \
  --train-jsonl data/referring_v3/train_v3.jsonl --val-jsonl data/referring_v3/val_v3.jsonl \
  --token-budget 256 --output-format dual --train-mlp1 --mlp1-lr 5e-5 \
  --lora-r 32 --lora-alpha 64 --lr 2e-4 --batch-size 8 --grad-accum 2 \
  --epochs 3 --select-best-val --skip-baseline-eval --skip-post-eval \
  --save-dir models/finetuned/internvl3_5-2b-referring-v3-mlp1 \
  --report-path results/v3_opt/opt2_sft/train_v3_report.json

# 3a) VLM + LightTrackM 协同追踪（主机 PyTorch 异步事件驱动模式）
python3 -m src.referring_sot.vlm_sot_pipeline \
  --backend pytorch --model-dir models/finetuned/internvl3_5-2b-referring-v3-mlp1 \
  --token-budget 256 --reanchor-mode adaptive --async-vlm --output-format compact

# 3b) VLM + LightTrackM 协同追踪（SM8850 v3 + Opt #3 16 行 FP32 子头，实测 607.5 ms VLM / 49.46 FPS）
python3 -m src.referring_sot.vlm_sot_pipeline \
  --backend qnn --qnn-mode adb --qnn-runtime-dir /data/local/tmp/edgevlm_e2e_v3 \
  --qnn-bins-subdir qnn_bins_v3 --qnn-embed-mode fp16 --qnn-lm-head-mode sub_compact \
  --token-budget 256 --reanchor-mode adaptive --async-vlm --output-format compact

# 3c) 官方 GOT-10k val (180 序列) Init-Only 评测（SM8850 v3 + Opt #3 首帧 588 ms / 332.5 MB RSS）
python3 -m src.referring_sot.vlm_sot_pipeline \
  --got10k-val-dir /path/to/datasets/sot/got10k/val \
  --got10k-query-style object_motion --reanchor-mode init_only \
  --backend qnn --qnn-mode adb --qnn-batched-init \
  --qnn-runtime-dir /data/local/tmp/edgevlm_e2e_v3 --qnn-bins-subdir qnn_bins_v3 \
  --qnn-embed-mode fp16 --qnn-lm-head-mode sub_compact --qnn-shared-buffer \
  --token-budget 256 --output-format compact --max-new-tokens 22 --stop-string ']' \
  --report-path results/v3_opt/opt3_sub_lm_head/got10k_v3_sm8850_compact_sub_head_init_only_report.json
```

### 2. LPBQ/AWQ 真实 MSE 搜索与全 28 层 Sim-to-Device 对齐

```bash
# 1) 真实输出 MSE AWQ 搜索（LPBQ block=128）并保存 awq_scales.json 与 sensitive_layers.json
python3 -m src.quantization.quantize_awq_mixed \
  --model-dir models/finetuned/internvl3_5-2b-referring-v3-mlp1 \
  --token-budget 256 --max-eval 80 \
  --quant-granularity lpbq --group-size 128 --decouple-bos-kv \
  --out-dir results/v3_opt/v3_awq_lpbq \
  --save-awq-scales results/v3_opt/v3_awq_lpbq/awq_scales.json

# 2) 全 28 层真实多模态输入 Sim-to-Device 误差对齐 + lm_head Top-1/KL
python3 -m src.quantization.sim_to_device_align \
  --input-mode real --layers all --quant-granularity lpbq --block-size 128 \
  --eval-backend pytorch_sim --num-eval-tokens 16 \
  --output-json results/v2_tests/sim_to_device_28L.json
```

### 3. v3 静态图导出（含无损 RoPE Q/K-Eq）、SM8850 编译与原生 C++ 推理

```bash
# 1) 导出 v3 ViT+mlp1 ONNX 与 CPU 词表资产（默认 fp16 embed + q8 lm_head，同时导出 q8/q4 低内存资产、128.1 KiB 16 行 FP32 lm_head_sub_compact.bin 与 8.09 MB HBPE v1 tokenizer_bpe.bin；可分别用 --sub-compact-only / --tokenizer-only 单独刷新）
python3 -m src.qnn_deploy.export_finetuned_vlm \
  --model-dir models/finetuned/internvl3_5-2b-referring-v3-mlp1 \
  --out-dir artifacts/e2e_vlm_sm8850_v3 --vit-and-assets-only \
  --vit-onnx-dir artifacts/e2e_vlm_sm8850_v3/onnx_vit \
  --vit-calib-dir artifacts/e2e_vlm_sm8850_v3/calib_vit \
  --lm-head-q4-group-size 64

# 2) 导出 4×7L 静态图 ONNX（LPBQ Conv1x1Linear + 完整 AWQ 折叠 + Decoupled BOS + 无损 RoPE Q/K-Eq + 扩展校准）
python3 -m src.qnn_deploy.export_plkv_llm \
  --model-dir models/finetuned/internvl3_5-2b-referring-v3-mlp1 \
  --out-root artifacts/e2e_vlm_sm8850_v3 \
  --vit-onnx-path artifacts/e2e_vlm_sm8850_v3/onnx_vit/vision_encoder_ft.onnx \
  --quant-granularity lpbq --awq-scales results/v3_opt/v3_awq_lpbq/awq_scales.json \
  --awq-fold-mode full --decoupled-bos-kv --rope-qk-equalize --use-conv1x1-proj \
  --num-calib-prompts 8 --calib-decode-steps 36 --max-prefill-calib 16 --max-decode-calib 32

# 3) 预计算 v3 Token-0 BOS KV（同步应用 RoPE Q/K-Eq）并生成 SQNR 诊断报告
python3 -m src.qnn_deploy.prepare_bos_kv_calib \
  --model-dir models/finetuned/internvl3_5-2b-referring-v3-mlp1 \
  --out-root artifacts/e2e_vlm_sm8850_v3 \
  --vit-onnx-path artifacts/e2e_vlm_sm8850_v3/onnx_vit/vision_encoder_ft.onnx \
  --decoupled-bos-kv --rope-qk-equalize --bos-calib-mode decoupled \
  --snr-report-json results/v3_opt/v3_compile/v3_bos_qkeq_snr_report.json

# 4a) 独立编译 v3 ViT+mlp1 W8A16 Context Binary（318.75 MiB）
python3 -m src.qnn_deploy.compile_qnn_sm8850 --vit-only \
  --vit-onnx-path artifacts/e2e_vlm_sm8850_v3/onnx_vit/vision_encoder_ft.onnx \
  --vit-calib-list artifacts/e2e_vlm_sm8850_v3/calib_vit/vit_calib_list.txt \
  --vit-out-bin artifacts/e2e_vlm_sm8850_v3/qnn_bins_v3/vit_ft_w8a16_v81.bin

# 4b) 编译 v3 4×7L 权共享 LPBQ + Decoupled BOS + RoPE Q/K-Eq Context Binaries（753.95 MiB）
python3 -m src.qnn_deploy.compile_qnn_sm8850 --skip-vit \
  --out-root artifacts/e2e_vlm_sm8850_v3 --bin-dir artifacts/e2e_vlm_sm8850_v3/qnn_bins_v3 \
  --quant-granularity lpbq --block-size 128 --decoupled-bos-kv \
  --sensitive-layers-json results/v3_opt/v3_awq_lpbq/sensitive_layers.json

# 5) 交叉编译 Android AArch64 原生 C++ QNN Direct 推理引擎（CLI 输出至 v3 bin/；--sdk 一键编译 libEdgeVLM.so + libEdgeVLM_jni.so + test_edge_vlm_sdk）
bash cpp/build_android_runner.sh artifacts/e2e_vlm_sm8850_v3/bin/edgevlm_qnn
bash cpp/build_android_runner.sh --sdk artifacts/e2e_vlm_sm8850_v3/sdk_arm64

# 6) 部署至 SM8850 运行 100 样本基准评测（Opt #3 16 行 FP32 子头：577.9 ms / 332.7 MB RSS；可加 --coord-fsm 567.2 ms）
python3 -m src.qnn_deploy.run_sm8850_e2e_benchmark \
  --out-root artifacts/e2e_vlm_sm8850_v3 --device-dir /data/local/tmp/edgevlm_e2e_v3 \
  --bins-subdir qnn_bins_v3 --num-samples 100 --output-format compact \
  --max-new-tokens 22 --stop-string ']' \
  --shared-buffer --embed-mode fp16 --lm-head-mode sub_compact --coord-fsm --no-prompt-cache
```

### 4. 可选：单分片 HTP 算子剖析（Zero-Expand GQA & ViT W8A16 vs W8A8）

```bash
python3 -m src.qnn_deploy.profile_qnn_shards --max-kv-len 512
```

### 5. 零硬件依赖本地自测（无需模型、QAIRT 或真机）

```bash
python3 -X utf8 learn/edge_lab.py all
python3 -X utf8 learn/granularity.py
python3 -X utf8 learn/fold_scale.py
python3 -X utf8 learn/trace_drop.py
```
