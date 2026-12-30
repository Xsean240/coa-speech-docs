# 统一评测口径与优化计划

所有实验配置在同一测试清单、同一音频采样率（16 kHz 单声道）下运行，便于横向计算相对基线的加速比。

## 1. 测法与计时口径

- **预热（Warmup）**：每次正式计时前固定执行 5 次推理，排除首次图编译、动态库加载与页表冷启动影响。
- **计时方式**：
  - CPU：使用 `time.perf_counter()`，记录“端到端耗时（含音频解码/Fbank）”与“纯推理耗时（仅前向 + CTC 解码）”两项。
  - GPU：每次测量前后执行 `torch.cuda.synchronize()`（或使用 CUDA Event），避免异步发射导致计时偏小。
- **统计口径**：单条短音频统计 P50、P95、均值延迟（ms）与总 RTF（总推理耗时 / 总音频时长）；批处理统计整体吞吐（`audio-sec/s` 与 `utt/s`）；流式模式记录分块延迟与首包输出延迟。
- **准确率核验**：所有配置均输出转写文本，使用统一规范计算微平均 **CER**（复用或对齐 `compute_cer.py` 规则），确保加速不以明显精度退化为代价。

## 2. 递进优化清单

1. **Baseline**：PyTorch FP32 单条串行推理（CPU 在 Fedora ThinkPad，GPU 在 Windows 笔记本）。
2. **Opt 1（运行时与并行/向量化）**：导出 ONNX 并采用 ONNX Runtime，开启图优化（算子融合）与 CPU Memory Arena，调节 `intra_op_num_threads` 与绑核策略（`taskset`），绘制线程强扩展曲线。
3. **Opt 2（低精度量化）**：CPU 侧评测 INT8 动态/静态量化，GPU 侧评测 FP16 与 ONNX Runtime CUDA；记录模型访存缩减与 CER 变化。
4. **Opt 3（短音频批处理与长度分桶）**：按音频时长排序后组 batch，对比随机顺序 batch 与分桶 batch 的有效计算占比和吞吐变化。
5. **Opt 4（流式分块与流水线）**：前端特征提取与后端推理通过有界队列重叠执行，结合固定窗/VAD 分块测试流式延迟。

## 3. 体系结构模型对照（Fedora 实测）

- 通过 `perf stat` 采集 `cycles`、`instructions`、`cache-references`、`cache-misses`、`LLC-load-misses`，计算不同配置下的 CPI 与访存失效率变化。
- 统计 SenseVoice-Small 单次前向的 FLOPs 与权重/激活访存量，结合本机理论峰值算力与实测内存带宽绘制 Roofline 图，解释优化前后从 Memory-Bound 向 Compute-Bound 的移动。
