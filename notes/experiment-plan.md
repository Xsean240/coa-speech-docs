# 统一评测口径与优化计划

所有实验配置在相同的确定性 200 条短音频清单（AISHELL-1 `SLR33` `test` 集，`1.0 <= duration_s <= 10.0`，按 `id` ASCII 升序等步长抽取）与 16 kHz 单声道输入下运行，具体抽样公式与日志格式见 [workflow-and-handoff.md](./workflow-and-handoff.md)。

## 1. 测法与计时口径

- **预热（Warmup）**：每次正式计时前固定执行 5 次推理，排除首次图编译、动态库加载与页表冷启动影响。
- **计时方式**：
  - CPU（Fedora ThinkPad）：使用 `time.perf_counter()`，分别记录端到端耗时（含解码/Fbank）与纯推理耗时（仅前向 + CTC 解码）。
  - GPU（Windows B）：每次测量前后执行 `torch.cuda.synchronize()`，避免异步发射导致计时失真。
- **统计口径**：单条推理统计 P50、P95、均值延迟（ms）与总 RTF；批处理统计吞吐（`audio-sec/s`、`utt/s`）与有效帧占比；流式模式记录分块延迟与首包输出延迟（TTFT）。
- **准确率核验**：各配置均保存 `<id>.txt` 转写结果，按统一规范计算微平均 **CER**，确保优化不引入明显精度退化。

## 2. 分平台递进优化清单

### 基础版（Fedora ThinkPad 纯 CPU，成员 A）
1. **Baseline**：PyTorch FP32 单条串行推理（`exp/bench_baseline.py`）。
2. **Opt 1（ORT 图优化 + 并行/向量化）**：开启 ONNX Runtime 图优化、CPU Memory Arena 与纯 NumPy CTC 解码，在 `taskset` 绑核下测 1/2/4/8 线程强扩展曲线（`exp/bench_ort.py`）。
3. **Opt 2（INT8 量化）**：评测 INT8 量化 ONNX 模型，观察访存流量缩减、延迟加速与 CER 变化（`exp/export_onnx.py` + `exp/bench_ort.py`）。

### 进阶版（Windows B NVIDIA GPU，成员 B）
4. **Opt 3（GPU 加速对比）**：在同一测试集上评测 PyTorch FP32/FP16 与 ONNX Runtime CUDA 推理（`exp/bench_gpu.py`）。
5. **Opt 4（短音频批处理与长度分桶）**：对比随机顺序 batch 与按时长排序分桶（Length Bucketing）的吞吐、padding 比例与有效计算利用率（`exp/bench_batch.py`）。
6. **Opt 5（流式分块与队列流水线）**：对比固定窗分块与前端特征提取/后端推理队列重叠流水线的首包与端到端延迟（`exp/bench_stream.py`）。

## 3. 体系结构模型对照（Fedora 实测，成员 A）

- 通过 `perf stat` 采集 `cycles`、`instructions`、`cache-references`、`cache-misses`、`LLC-load-misses`，计算各配置 CPI 与访存失效率变化（`scripts/run_perf_fedora.sh`）。
- 测算本机峰值算力与实测内存带宽，结合 SenseVoice-Small 前向 FLOPs 与访存量绘制 Roofline 图（`exp/profile_hw.py`、`notes/roofline-analysis.md`）。
