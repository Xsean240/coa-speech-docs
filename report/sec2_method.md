# 2. 方法与系统结构

## 2.1 推理管线与系统数据流

本项目以非自回归端到端语音识别模型 **SenseVoice-Small**（SAN-M 编码器 + CTC 输出头）为优化对象，针对 16 kHz 单声道短音频构建统一评测与分平台优化管线。原始推理链路包含四个阶段：音频解码与重采样、80 维 Fbank 与 LFR-CMVN 帧拼接、深层 SAN-M 编码器前向计算（421 个 `MatMul` 与 70 个 `Conv` 算子）以及 CTC 贪心解码与 SentencePiece 反分词。

```mermaid
flowchart LR
    A["16 kHz WAV 音频"] --> B["前端特征提取 (Fbank + LFR-CMVN)"]
    B --> C{"运行后端选择"}
    C -->|"基线 (PyTorch FP32)"| D["PyTorch 动态图前向 (CPU)"]
    C -->|"成员 A: CPU 优化链路"| E["ONNX Runtime (图优化 + Arena + 绑核 + INT8)"]
    C -->|"成员 B: GPU/批处理/流式链路"| F["GPU FP16 / ORT-CUDA / 长度分桶 / 流式流水线"]
    D --> G["CTC 解码与 BPE 文本还原"]
    E --> H["纯 NumPy CTC 贪心解码 + SentencePiece"]
    F --> G
    G --> I["统一 JSON 日志与 CER 核算"]
    H --> I
```

为保证双平台实验结果可横向对照，系统冻结了 `exp/common.py` 的计时与结果输出接口：统一执行 5 次预热（Warmup）消除冷启动影响，以 `time.perf_counter()` 分别记录端到端耗时（`e2e_time_s`，含音频解码与 Fbank）与纯推理耗时（`infer_time_s`，仅前向计算与 CTC 解码），同时保存逐条转写文本用于 `compute_cer.py` 微平均 CER 核验。

## 2.2 CPU 侧基线与瓶颈分析

CPU 基线（`exp/bench_baseline.py`）直接使用 PyTorch FP32 在单条串行（`batch_size=1`）模式下调用 `SenseVoiceSmall.inference()`。经 `exp/profile_hw.py` 对导出计算图静态统计与 `perf stat` 实测剖析，基线在纯 CPU 上的主要体系结构瓶颈包括：

1. **权重访存压力过大**：FP32 模型参数体积达 892.64 MiB（ONNX 文件 894.18 MiB），远超本机 16 MiB L3 缓存容量；`batch_size=1` 逐句推理时权重复用度低，引发大量缓存缺失（基线 `cache-misses` 达 9.514×10⁹，MPKI 7.45，CPI 高达 0.9374）。
2. **框架调度与算子碎片化**：PyTorch 逐层动态分发带来额外 Python/ATen 调度与中间张量内存分配开销，未能充分发挥底层 AVX2/FMA 向量化吞吐（4 线程实测有效算力仅 49.95 GFLOPS，仅为同核 SGEMM 上限的 46.5%）。
3. **后处理冗余张量转换**：原始 ONNX 推理路径在 CTC 贪心解码环节将 NumPy logits 包装回 PyTorch Tensor 执行 `argmax` 与 `unique_consecutive`，引入不必要的跨运行时封装与内存开销。

## 2.3 CPU 侧分层优化方法（成员 A）

针对上述体系结构瓶颈，我们在 Fedora ThinkPad 纯 CPU 平台上按“计算图与运行时 → 内存与并行调度 → 低精度量化 → 后处理零拷贝”实施递进优化：

1. **ONNX 导出与全图优化（`exp/export_onnx.py`、`exp/bench_ort.py`）**：
   - 将 SenseVoice-Small 导出为静态计算图（`opset=14`，保留动态序列长度维 `dynamic_axes`），使用 ONNX Runtime CPUExecutionProvider 并开启 `ORT_ENABLE_ALL` 图优化（算子融合、常量折叠与 MLAS AVX2/FMA 矩阵核函数替换），减少中间张量写回与缓存抖动。
2. **CPU Memory Arena 与内存复用**：
   - 开启 `enable_cpu_mem_arena` 与 `enable_mem_pattern`，在多次短音频推理间复用中间激活缓冲池，减少频繁 `mmap`/`munmap` 与缺页中断引发的内核态开销；同时设置 `--no-cpu-mem-arena` 对照组以量化其独立收益。
3. **线程并行与 `taskset` 绑核调度**：
   - 固定 `ORT_SEQUENTIAL` 执行模式与 `inter_op_num_threads=1`，仅通过 `intra_op_num_threads` 在单个矩阵/卷积算子内部并行，并配合 Linux `taskset -c 0-(T-1)` 在 1/2/4/8 线程梯度下约束线程迁移，研究缓存亲和性与 SMT 超线程拓扑对强扩展性的影响。
4. **INT8 动态量化与精度保护**：
   - 对 281 个常量权重 `MatMul` 算子执行按通道（`per_channel=True`）无符号 8 位动态量化（`QUInt8`，`MatMulInteger` + `DynamicQuantizeLinear`），同时将名称含 `output`、`bias_encoder`、`bias_decoder` 的 CTC 投影与偏置节点排除在量化之外，在将模型权重压缩 **3.93×**（892.64 MiB → 227.38 MiB）的同时避免 CER 退化。
5. **纯 NumPy CTC 贪心解码**：
   - 在 `exp/bench_ort.py` 中以 `np.argmax` 与相邻布尔掩码直接完成去重与去空白（`blank_id=0`），去除 `torch.from_numpy` 包装与 PyTorch 运行时依赖，实现从 ORT 输出到 SentencePiece 解码的轻量纯 NumPy 链路。

## 2.4 GPU 后端、长度分桶批处理与流式流水线（成员 B）

Windows B（i7-14650HX + RTX 4060 Laptop 8 GiB）平台在保持与 CPU 端相同的确定性 200 条清单、`WavFrontend` 前端（Fbank + LFR-CMVN）与 JSON 日志契约的前提下，从“单条后端 → 批处理 → 流式”三个层级展开优化：

1. **GPU 后端与数值精度对比（`exp/bench_gpu.py`）**：
   - PyTorch 路径直接调用 `SenseVoiceSmall.inference(data_in=..., language="zh", use_itn=True, ban_emo_unk=False)`，`fp32` 为默认精度，`fp16` / `bf16` 在外层包 `torch.amp.autocast("cuda", dtype=...)`；
   - ORT 路径使用 `onnxruntime-gpu` 的 CUDAExecutionProvider，建会话前将虚拟环境中 CUDA 13 运行时 DLL 目录前置到 `PATH` 并断言 `providers[0] == "CUDAExecutionProvider"`（避免静默回退 CPU）；`SessionOptions` 设 `intra/inter_op_num_threads=1`、`ORT_ENABLE_ALL`，输入 `speech [B,T,560] fp32` 与 `speech_lengths`，输出 `ctc_logits` / `encoder_out_lens` 后以纯 NumPy 贪心解码 + SentencePiece 还原文本。GPU 配置每次计时前后调用 `torch.cuda.synchronize()`。
2. **批处理与长度分桶（`exp/bench_batch.py`）**：
   - 在 ORT-CUDA 基础上按 `batch_size = 1/4/8/16` 组批。`--order random` 以固定种子 42 打乱清单；`--order bucket` 按 `(duration_s, id)` 升序排序，使同一批内音频长度接近；每批零填充到批内最长帧数 `(B, Tmax, 560)` 并以真实长度数组喂入，定义 `valid_frame_ratio = sum(lengths) / (B × Tmax)`；转录按原始索引还原清单顺序后再计算 CER，保证与单条结果可比。
3. **流式分块与队列流水线（`exp/bench_stream.py`）**：
   - 先整段读入音频隔离磁盘 I/O，再按分块函数切块：`fixed` 为 2.0 s 无重叠等长窗；`vad` 以 25 ms 帧 / 10 ms 帧移的 RMS 能量（阈值 -35 dB）检测静音，连续静音 ≥ 0.2 s 在静音中点切分，块长限制在 0.5–5.0 s（过短并入后块，超长强制等分）；
   - `serial` 逐块串行执行“前端特征提取 → 后端 ORT-CUDA 推理”；`pipeline` 由生产者线程连续提取 Fbank+LFR-CMVN 并放入有界队列 `queue.Queue(maxsize=4)`，主线程消费并执行 GPU 推理，使 CPU 前端与 GPU 后端重叠；记录首块输出时间 `ttft_ms`、单块延迟（前端 + 排队 + 后端）与单条流总延迟；
   - `--source long` 时由前 120 条短音频确定性拼接生成 10 段约 60 s 的长音频流（句间 0.3 s 静音，`LONG00`–`LONG09`），用于考察稳态流式行为。

三层优化的共同逻辑是：GPU 单条推理受限于权重访存与 kernel 发射开销（`batch_size=1` 时算术强度仅约 42 FLOP/Byte），批处理分桶通过权重复用与削减 padding 提升有效算力利用率；流式则把长序列拆为短块并叠加前后端流水线，以有限的吞吐与准确率代价换取固定且低的首块延迟。
