# 5. 结论

## 5.1 主要结论

本项目在统一确定性 AISHELL-1 200 条短音频清单（1020.286 s，3008 参考字）与冻结 JSON 日志契约下，完成了 SenseVoice-Small（约 2.34 亿参数、FP32 权重 892.64 MiB）在纯 CPU 轻薄本（Fedora ThinkPad，Ryzen 7 PRO 5850U）与 Windows NVIDIA GPU 笔记本（i7-14650HX + RTX 4060 Laptop 8 GiB）上的系统性推理优化，基础版与进阶版全部形成可复现的真实实测结果：

1. **CPU 基础版（成员 A）**：以 PyTorch FP32 基线（纯推理 158.9352 s，RTF 0.15578，P50 748.7 ms，峰值 RSS 2325.26 MiB）为 1.00×，逐级叠加 ONNX Runtime 图优化/MLAS 核、CPU Memory Arena、线程强扩展与 INT8 量化（排除 CTC 输出头与偏置节点）后，`ort-int8-t8` 纯推理降至 **45.5266 s（RTF 0.04462，22.41× 实时，纯推理 3.49×、端到端 3.09× 加速）**，峰值 RSS 降至 **670.34 MiB（-71.2%）**，微平均 CER 由 5.22% 略降至 **5.19%**（156/3008 字）无精度退化。`perf stat` 实测 CPI 由 0.9374 降至 0.5404、`cache-misses` 由 9.514×10⁹ 降至 3.902×10⁹（-59.0%），Roofline 模型下 `ort-int8-t4` 实测 110.02 GOPS 已突破同核 FP32 SGEMM 实测屋顶 107.53 GFLOPS，定量归因了“访存流量压缩 + 整数向量化”的收益来源。
2. **GPU 后端与精度（成员 B）**：同一 FP32 ONNX 模型在 RTX 4060 Laptop 上，`gpu-ort-cuda` 取得单条推理最优 **RTF 0.00646、吞吐 154.68 audio-s/s、P50 33.2 ms、峰值显存 1046.0 MB**，纯推理较 Fedora 基线快 **24.10×**、较 Fedora 最优 CPU 配置再快 **6.90×**、较同机 PyTorch FP32（8.2539 s）快 1.25×。PyTorch autocast FP16 因深层编码器激活溢出导致 **CER 恶化至 21.81%** 且未提速，是必须如实报告的负结果；BF16 数值稳定（CER 5.22%）但在本负载 `batch_size=1` 下同样未提速，说明低精度收益取决于算子路径与数值范围的双重约束。
3. **长度分桶批处理（成员 B）**：组批通过权重复用与 kernel 摊销把吞吐从单条 154.68 提升至 `batch-bucket_bs16` 的 **674.41 audio-s/s（132.20 utt/s，RTF 0.00148，纯推理 1.5129 s，相对 Fedora 基线 105.05×，较单条 ORT-CUDA 4.36×）**；按长度排序分桶将 `bs=16` 的 `valid_frame_ratio` 由随机顺序的 **0.610 提升至 0.950**（填充帧 27 920 → 17 920，-35.8%），同批吞吐提升 **+53.4%**（674.41 vs 439.69 audio-s/s），同时单条均摊延迟由 32.90 ms 降至 7.56 ms；全部批处理配置 CER 保持 5.19%–5.22%。分桶使 `bs=1` 的 P50 也由 33.0 ms 降至 24.5 ms。
4. **流式分块与队列流水线（成员 B）**：2.0 s 固定窗流式把首块输出时间 TTFT 压到 **23.9–26.1 ms**（长音频 60 s 级流同样首块 24 ms 输出），VAD 分块 TTFT 32.9–35.7 ms；有界队列（`maxsize=4`）流水线把前端 Fbank+LFR-CMVN 与 GPU 后端重叠，端到端吞吐相对串行提升 **+7.9% / +6.0%（短音频 fixed/vad）与 +15.0% / +9.1%（长音频 fixed/vad）**，长音频流 P50 总延迟由 788.3 ms 降至 682.4 ms。代价方面：流水线因排队使单块延迟上升（长 fixed P50 24.2 → 124.5 ms）；流式分块的微平均 CER 升至 **13.53%–14.60%**（显著高于非流式 5.22%），暴露了块边界截断与跨块上下文丢失的真实代价。流式场景下“低首块延迟、有限吞吐、准确率折中”的三角关系被完整量化。
5. **课程模型对照**：SenseVoice-Small 权重远超 CPU 缓存、`batch_size=1` 下的算术强度（约 42 FLOP/Byte @85 帧）使其在 CPU 上受限于存储层次与指令/向量效率，在 GPU 上受限于单条权重复用度；由此可以统一解释 INT8 量化（降访存、降指令）、线程/SMT 扩展（Amdahl 与核拓扑）、批处理分桶（提升权重复用度、削减 padding）、流水线重叠（隐藏前端串行占比）与精度取舍（FP16 溢出）等全部实验现象。

## 5.2 不足与下一步

1. **FP16 路径的潜力尚未兑现**：当前 PyTorch autocast FP16 因数值溢出不可用、BF16 未提速。下一步可尝试 FP16 权重静态导出（含必要层 FP32 保留）配合损失缩放/溢出检测、或启用 ONNX Runtime TensorRT ExecutionProvider 与 FP16 引擎，在 GPU Tensor Core 上验证精度与加速能否兼得。
2. **流式准确率偏低（CER 13.5%–14.6%）**：现有实现为无重叠、无上下文的独立块解码。下一步可引入块间重叠窗口（0.2–0.4 s）与重叠区结果合并/对齐、调优 VAD 阈值（提高静音门限、增大最小静音时长以降低过切分）、扩大块长，并在多路流之间对块进行组批以兼顾吞吐；这些改进需要在 TTFT、吞吐与 CER 之间做系统评估。
3. **流水线单块排队延迟**：`queue_size=4` 下生产者远快于消费者，块延迟包含最长约 4 块队列的等待。可针对延迟敏感场景扫描 `queue_size ∈ {1,2,4,8}`、引入背压与滑动窗口输出，量化吞吐-延迟帕累托前沿。
4. **GPU 端体系结构归因深度不足**：Windows 端缺少 `perf stat` 等价工具，GPU 分析主要基于延迟、吞吐与显存指标，未采集 SM 利用率、Tensor Core 占用率与显存带宽利用率（可借助 Nsight Compute/NVML 补测 GPU Roofline）。峰值显存 `cudaMemGetInfo` 增量在 `bs≥4` 均为 2070.0 MB，分辨率不足以刻画批内变化，后续可用 `torch.cuda.max_memory_allocated` 或 NVML 逐批采样。
5. **平台与数据范围有限**：仅测试单一 GPU 型号（RTX 4060 Laptop 8 GiB）、单一模型与 200 条短音频 AISHELL-1（长音频流由其中前 120 条拼接的 10 条流构成）；更长音频、更多语种、不同 CPU/GPU 与更大 batch 的泛化性有待扩展。同时，批处理峰值显存为 `cudaMemGetInfo` 增量且含 ORT 内存池预分配，不是模型最小显存占用。

## 5.3 工程交付与可复现性

- **核心仓库** `Xsean240/SenseVoice`：成员 A（组长）实现 `exp/common.py`、`exp/bench_baseline.py`、`exp/export_onnx.py`、`exp/bench_ort.py`、`exp/profile_hw.py`、`scripts/run_perf_fedora.sh` 与 `scripts/run_fedora_all.sh`（支持 `--smoke` 冒烟与全量 CPU/`perf` 复现），并完善 `utils/model_bin.py` 与 `tests/test_model_bin_batch.py` 内存波形批处理测试；成员 B（组员 1）实现 `exp/prepare_data.py`、`exp/eval_cer.py`、`exp/bench_gpu.py`、`exp/bench_batch.py`、`exp/bench_stream.py`、`tests/test_exp_pipeline.py`（27 项单元与契约校验测试）与 `scripts/run_win_all.ps1`（`-Smoke` 冒烟与全量 20 组 GPU/批处理/流式复现）。仓库核心单元测试（共 46 项 pytest）全部通过。
- **资料仓库** `Xsean240/coa-speech-docs`：`logs/` 保存 CPU 10 份配置日志、`perf` 原始计数、WinB 4 份 GPU 日志 + 8 份批处理日志 + 8 份流式日志及环境清单；`figures/plot_results.py` 直接读取原始日志生成 7 组高分辨率 PNG/PDF 图表（`fig1_cpu_ablation`、`fig2_cpu_thread_scaling`、`fig3_cpu_roofline`、`fig4_cpu_vs_gpu`、`fig5_batch_bucketing`、`fig6_streaming_and_cer`、`fig7_perf_counters`）；所有数值均来自真实运行日志与脚本核算，未使用任何未经实测的估算值。
- **协作方式**：两位成员按平台与模块互斥分工，所有代码与日志经独立功能分支 + 组内 Pull Request 互审合并，全程保留提交历史与 AI 使用核验记录，满足课程对优化效果、代码质量与可复现性、项目报告和提交规范的要求。
