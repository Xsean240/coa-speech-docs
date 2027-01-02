# 《计算机组成与体系结构》课程项目报告

**题目名称**：语音小模型——SenseVoice-Small 跨平台推理加速与体系结构分析

**队员信息**（贡献份额无需填写，将由教师侧 AI 分析三仓库 commit / PR 历史核定）

| 角色 | 姓名 | 学号 |
| :--- | :--- | :--- |
| 组长（成员 A） | 王俊智 | 2024141530108 |
| 组员 1（成员 B） | 王吉宇 | 2024141530090 |

**仓库信息**（三仓库一律 public，评分结束后方可转私有）

| 项目 | 内容 |
| :--- | :--- |
| 上游原始仓库（fork 来源） | https://github.com/QwenAudio/SenseVoice |
| 核心仓库（代码 + commit 历史） | https://github.com/Xsean240/SenseVoice |
| 资料仓库（文档 / 资料 / 日志） | https://github.com/Xsean240/coa-speech-docs |
| 向上游 PR | 无 |

# 1. 背景与选题

## 1.1 真实负载与问题定义

本项目选取语音识别（ASR）小模型推理作为优化对象：**SenseVoice-Small**（非自回归端到端语音识别模型，SAN-M 编码器 + CTC 输出头，约 2.34 亿参数，FP32 权重 **892.64 MiB**）。其推理链路包含四个阶段：16 kHz 单声道音频解码、80 维 Fbank 与 LFR-CMVN 帧拼接（默认 LFR 7 帧拼接、步长 6 帧，输出 560 维特征）、深层 SAN-M 编码器前向（50 层自注意力与 FFN，静态图含 **421 个 `MatMul`** 与 **70 个 `Conv`**）以及 CTC 贪心解码与 SentencePiece 反分词。与自回归解码器不同，SenseVoice-Small 以单次前向 + CTC 完成整句识别，不存在 KV Cache 与逐 token 自回归循环，因此其推理性能完全取决于**编码器的大矩阵乘/卷积在目标硬件上的计算效率与访存效率**，是一个非常适合用计算机组成与体系结构课程知识剖析的真实负载。

该负载的两个真实部署场景分别对应本项目的基础版与进阶版：

1. **纯 CPU 离线转写**（基础版）：在无独立显卡的轻薄笔记本上批量处理短音频，考验 CPU 计算与访存效率——FP32 权重体积远超 L3 缓存（16 MiB），单条推理时权重复用度低、缓存缺失严重，PyTorch 动态图调度与后处理张量转换又会引入额外开销。
2. **笔记本 GPU 在线/流式识别**（进阶版）：在有 NVIDIA 独立显卡（RTX 4060 Laptop，8 GiB）的笔记本上追求低延迟、高吞吐——既需要比较不同运行后端与数值精度，又需要利用批处理摊销 kernel 发射开销、通过按长度分桶减少 padding 浪费，并以流式分块 + 前后端流水线重叠压低首包延迟。

## 1.2 为什么选择这个题目

- **体系结构知识点覆盖完整**：负载天然对应课程核心概念——存储层次与缓存缺失（权重 892.64 MiB vs L3 16 MiB、算术强度 33.43 FLOP/Byte）、SIMD 向量化与多线程/SMT 核拓扑（`taskset` 绑核强扩展）、低精度量化（INT8 权重压缩 3.93×、FP16/BF16 半精度）、GPU 并行与批处理（有效帧占比）、流水线重叠（前端特征提取与后端推理并发）以及 Roofline/CPI/MPKI 等定量分析模型。
- **可复现、可核验**：模型为公开的 ModelScope `iic/SenseVoiceSmall`（代码 MIT），测试集为公开的 AISHELL-1（OpenSLR SLR33，Apache-2.0）`test` 集按确定性公式抽取的 200 条短音频（总时长 1020.286 s，总参考字数 3008），两位成员独立运行得到完全一致的清单与日志 JSON 契约。
- **优化空间明确且层次清晰**：CPU 侧从 PyTorch 基线 → ORT 图优化/内存 Arena/线程绑核 → INT8 量化 → 纯 NumPy CTC 逐级递进；GPU 侧从精度/后端对比 → 批处理与长度分桶 → 流式分块与队列流水线逐级递进，每一步都有真实日志与 CER 核算支撑，避免“只换运行时、不见体系结构归因”。

## 1.3 基础版与进阶版范围界定

| 版本 | 负责成员与平台 | 优化范围（对应配置） | 核心指标 |
| :--- | :--- | :--- | :--- |
| **基础版** | 成员 A，Fedora ThinkPad 纯 CPU（AMD Ryzen 7 PRO 5850U，8 核 16 线程） | `baseline`（PyTorch FP32）→ `ort-fp32`（ONNX Runtime 图优化 + CPU Memory Arena + `taskset` 绑核线程强扩展 + 纯 NumPy CTC）→ `ort-int8`（按通道 INT8 动态量化，排除 CTC 输出头与偏置）→ `perf stat` 硬件计数 + Roofline 剖析 | 纯推理/端到端耗时、加速比、RTF、P50/P95 延迟、峰值 RSS、CPI/MPKI、CER |
| **进阶版** | 成员 B，Windows B 笔记本 NVIDIA GPU（i7-14650HX + RTX 4060 Laptop 8 GiB） | `gpu-pt-fp32/fp16/bf16` 与 `gpu-ort-cuda` 后端对比 → `batch-{random,bucket}_bs{1,4,8,16}` 随机批处理 vs 长度分桶批处理 → `stream-{short,long}-{serial,pipeline}-{fixed,vad}` 固定窗/VAD 分块 + 有界队列前后端流水线 | RTF、吞吐（audio-s/s、utt/s）、P50/P95 延迟、峰值显存、`valid_frame_ratio`、TTFT、微平均 CER |

两个版本共享同一份 200 条短音频清单、同一套 `exp/common.py` 冻结 JSON 日志契约与同一套微平均 CER 核算脚本（`runtime/llama.cpp/benchmarks/compute_cer.py` 的规范化与编辑距离实现），因此 CPU 与 GPU 结果可以直接横向对比；流式长音频清单则由同一批短音频按固定规则拼接生成，用于检验长时流式场景下的分块与流水线行为。

## 1.4 工程组织与协作方式

- 核心仓库 <https://github.com/Xsean240/SenseVoice> 由上游 [QwenAudio/SenseVoice](https://github.com/QwenAudio/SenseVoice) fork 而来，全部实验脚本位于 `exp/`，一键复现脚本位于 `scripts/`，单元测试位于 `tests/test_exp_pipeline.py`；
- 资料仓库 <https://github.com/Xsean240/coa-speech-docs> 保存环境清单、原始实验日志（`logs/fedora-thinkpad_*.json`、`logs/win-b_*.json`、`logs/perf_fedora_*.txt`）、原始数据来源说明（`data/DATA_SOURCES.md`）与本报告；
- 两位成员模块互斥、所有改动经功能分支 + 组内 Pull Request 合并，约定不向上游仓库提交 PR；本项目严格遵循“所有数值均来自真实运行日志，禁止任何估算或编造”的原则。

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

# 3. 实验设置

## 3.1 软硬件环境

| 项目 | Fedora ThinkPad（成员 A，基础版） | Windows B 笔记本（成员 B，进阶版） |
| :--- | :--- | :--- |
| 操作系统 | Fedora Linux 44（KDE Plasma），内核 7.3.4-200.fc44.x86_64 | Windows 11 家庭中文版（NT 10.0.26300）Build 26300 |
| CPU | AMD Ryzen 7 PRO 5850U（Zen 3），8 物理核 / 16 逻辑线程，基频 1.901 GHz（睿频开启），支持 SSE4.2 / AVX / AVX2 / FMA / F16C | Intel Core i7-14650HX，16 物理核 / 24 逻辑线程 |
| 缓存 | L1d 256 KiB × 8，L1i 256 KiB × 8，L2 4 MiB × 8，L3 16 MiB | L2 24 MiB，L3 30 MiB |
| 内存 | 14.44 GiB 可用（16 GiB 物理内存，核显占用一部分），swap 8 GiB | 15.78 GiB DDR5-5600 |
| GPU | 无独显（仅集显，不参与评测，纯 CPU） | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB 显存，Compute Capability 8.9，驱动 616.56（Windows 32.0.16.1656），CUDA UMD 13.4 |
| Python 环境 | `.venv`（Python 3.12.10，uv 管理；系统 Python 3.14.11） | `.venv-win`（Python 3.12.10，uv 管理；系统 Python 3.13.9） |
| 深度学习框架 | `torch==2.16.0+cpu`、`torchaudio==2.11.1+cpu` | `torch==2.16.0+cu132`（内置 CUDA 13.2 运行时）、`torchaudio==2.11.1+cu132` |
| ONNX Runtime | `onnxruntime 1.32.0`（CPUExecutionProvider） | `onnxruntime-gpu 1.32.0`（CUDAExecutionProvider，可选 TensorRT EP 但实验未启用） |
| 关键依赖 | funasr 1.5.0、modelscope 1.40.3、onnx 1.24.0、numpy 2.5.5、librosa 1.0.1、kaldi_native_fbank 1.24.0、sentencepiece 0.2.3、soundfile 0.14.0、psutil 7.2.2、matplotlib 3.11.2 | 同左，另含 pytest 9.2.0、scipy 1.18.1、pyyaml 6.0.5；模型缓存位于 `D:\modelscope_cache` |

环境记录全文见资料仓库 `logs/env_fedora.txt` 与 `logs/env_win_b.txt`。两点与平台相关的实测注意事项：

- **CUDA EP 的 DLL 路径**：Windows 上 `onnxruntime-gpu` 的 CUDAExecutionProvider 需要先把 venv 内 CUDA 13 运行时目录（`Lib/site-packages/nvidia/cu13/bin/x86_64`、`nvidia/cudnn/bin`）前置到 `PATH` 再 `import onnxruntime`，否则会静默回退到 CPUExecutionProvider；`exp/bench_gpu.py` 的 `setup_cuda_dll_path()` 对此做了自动处理，并在建立会话后断言 `providers[0] == "CUDAExecutionProvider"`。
- **依赖版本约束**：Windows 端固定 `numpy 2.5.5`（`numpy 2.6.0` 移除了 numba 0.68.1 依赖的 `np.row_stack`，导致 librosa 导入失败）；所有脚本在 `PYTHONUTF8=1` 下运行以规避 Windows 中文编码问题。

## 3.2 模型与测试数据来源

- **模型**：ModelScope `iic/SenseVoiceSmall`（HuggingFace `FunAudioLLM/SenseVoiceSmall`），代码许可 MIT，模型权重遵循上游 `MODEL_LICENSE.md`。SenseVoice-Small 约 2.34 亿参数（FP32 权重 892.64 MiB），非自回归 SAN-M 编码器 + CTC 输出头，静态 ONNX 图（`opset=14`，动态序列长度维）在 67 帧代表长度下含 421 个 `MatMul` 与 70 个 `Conv`，单句前向约 31.29 GFLOPs（均值 85 帧下约 39.69 GFLOPs）。
- **GPU 实验用的 FP32 ONNX 模型**：官方 `iic/SenseVoiceSmall-onnx` 仅发布 INT8 量化图 `model_quant.onnx`（230.04 MiB，281 个 `MatMulInteger` 在 CUDA EP 下回退 CPU，试跑 RTF 约 0.077，无法作为 GPU 基线）。为此我们在 Windows 端按上游导出流程从官方 `iic/SenseVoiceSmall` 导出 FP32 `model.onnx`（894.18 MiB，附 `config.yaml`、`am.mvn` 与 BPE 词表）至仓库外目录 `D:\coa-speech\outputs_onnx_win`，供 `bench_gpu.py`/`bench_batch.py`/`bench_stream.py` 共用；不修改成员 A 的导出脚本，也不依赖其产物。
- **测试集**：AISHELL-1（OpenSLR SLR33，Apache-2.0），经 HuggingFace 镜像 `shenyunhang/AISHELL-1` 仅下载转写文件、命中音频与 4 条边界校验音频，存放于仓库外 `local_data/aishell1/data_aishell/`（不入 Git）。抽样规则完全确定：`test` 集共 7176 条 wav，保留有参考文本且 `1.0 <= duration_s <= 10.0` 的 7107 条候选，按 `id` ASCII 升序排序后以 `idx = [int(i * len(items) / 200) for i in range(200)]` 抽取 200 条。清单统计：总时长 **1020.286 s**，均值 **5.101 s**，范围 **2.391–9.733 s**，总参考字数 **3008**；`manifest.jsonl` SHA256 为 `32e3caa0fb989600443c074ac39e146413b92ae6ee85b946419cbedd81767c0b`（两位成员独立生成结果一致，详见 `data/DATA_SOURCES.md`）。
- **长音频流式清单**：`exp/bench_stream.py` 在首次运行 `--source long` 时由 `build_long_audio()` 确定性拼接：顺次读取 200 条短音频（16 kHz PCM_16），句间插入 0.3 s 零静音，每段目标约 60 s，共生成 10 段 `LONG00`–`LONG09`，`ref_text` 为拼接内各句参考文本直接相连；结果写入清单同级 `long/manifest.jsonl`（仓库外）。实测长清单统计：共 10 条流 `LONG00`–`LONG09`，累计使用 200 条短音频清单中的前 120 条，总时长 **616.373 s**（单条 60.512–64.314 s，均值 61.637 s），总参考字数 **1767**。

## 3.3 测法与统一口径

所有配置共享 `exp/common.py` 冻结的日志契约与计时函数，正式实验统一执行 `warmup=5`、`repeats=3`、`batch_size=1`（批处理配置按设定 `batch_size`），数据为同一份 200 条短音频清单（长音频流式配置除外）。

1. **计时口径**：
   - 计时基于 `time.perf_counter()`；GPU 配置在每次测量前后调用 `torch.cuda.synchronize()`（`now_s(device)` 封装），避免 CUDA 异步发射导致的计时失真。
   - `infer_time_s` 为纯推理时间（仅前向计算与 CTC/BPE 解码，扣除音频读取与前端特征提取时间），`e2e_time_s` 为包含音频解码与 Fbank 前端的端到端时间；`RTF = infer_time_s / total_audio_s`。流式配置的 `infer_time_s` 为各块后端推理时间之和，吞吐按端到端墙钟时间计算（`throughput_time_s = e2e_wall`）。
   - 延迟统一给出 `latency_ms` 的 `mean/p50/p95`：单条配置按单句统计；批处理按每批统计（`latency_scope = per_batch`），并另给 `extra.utt_per_s` 与 `extra.per_utt_latency_ms_mean`；流式 `latency_ms` 为单块（前端特征 + 排队 + 后端推理）延迟，`e2e_latency_ms` 为单条流总延迟。
   - 内存/显存峰值：`peak_rss_mb` 为进程峰值 RSS（psutil）；`peak_vram_mb` 对 PyTorch 配置取 `torch.cuda.max_memory_allocated()`，对 ORT-CUDA 配置取推理前后 `cudaMemGetInfo` 已用显存增量（并扣除建会话前基线，`extra.vram_method` 注明）。
2. **各配置实现要点**：
   - **PyTorch GPU**（`exp/bench_gpu.py --backend pt`）：调用 `SenseVoiceSmall.inference(data_in=..., language="zh", use_itn=True, ban_emo_unk=False)`；`fp32` 为默认精度，`fp16`/`bf16` 在推理外层包 `torch.amp.autocast("cuda", dtype=...)`（`extra.amp` 记录）。
   - **ORT-CUDA**（`bench_gpu.py --backend ort`、`bench_batch.py`、`bench_stream.py`）：`SessionOptions` 设定 `intra_op_num_threads=1`、`inter_op_num_threads=1`、`graph_optimization_level=ORT_ENABLE_ALL`；输入 `speech [B,T,560] fp32`、`speech_lengths int32`、`language=3(zh)`、`textnorm=14(withitn)`；输出 `ctc_logits` 与 `encoder_out_lens`，以纯 NumPy 贪心解码（`blank_id=0`）后经 SentencePiece 解码并用正则去除 `<|...|>` 标签；前端使用官方 `utils.frontend.WavFrontend`（含 `am.mvn` CMVN）与 `lfr_cmvn`。
   - **批处理**（`exp/bench_batch.py`）：`--order random` 以固定种子 42 打乱清单顺序，`--order bucket` 按 `(duration_s, id)` 升序排序；每批零填充到批内最长帧数 `(B, Tmax, 560)`，以真实长度数组喂入。定义 `extra.valid_frame_ratio = sum(lengths) / (B * Tmax)`；转录按原始索引还原顺序后计算 CER。梯度 `batch_size = 1/4/8/16`。
   - **流式**（`exp/bench_stream.py`）：先读入整段音频（`extra.audio_preloaded=true`，隔离磁盘 I/O），再按分块函数切块。`--chunking fixed`：窗长 `window_s=2.0 s`、无重叠等长切分；`--chunking vad`：25 ms 帧 / 10 ms 帧移 RMS 能量阈值 `-35 dB`，连续静音 ≥ 0.2 s 时在静音段中点切分，块长下限 0.5 s（过短则并入后块）、上限 5.0 s（超长则强制等分）。`--mode serial` 逐块串行执行“前端特征提取 → 后端推理”；`--mode pipeline` 由生产者线程连续提取 Fbank+LFR-CMVN 并放入有界队列 `queue.Queue(maxsize=4)`，主线程消费并执行 ORT-CUDA 推理，实现前端（CPU）与后端（GPU）重叠。`extra.ttft_ms` 为每条流首块输出时间（首块后端完成时刻 − 流起始时刻），`extra.chunk_frontend_ms`/`chunk_infer_ms`/`frontend_share` 分别记录前端与后端耗时拆分。
3. **准确率口径（微平均 CER）**：`exp/eval_cer.py` 复用 `runtime/llama.cpp/benchmarks/compute_cer.py` 的 `normalize_zh`（去 `<|...|>` 标签、仅保留 `\w` 与 CJK 字符、转大写）与 Levenshtein 编辑距离 `edist`，对 200 条（长音频为 10 条流）逐条计算编辑错误总数与参考字数之比（micro-CER = errors / characters，总参考字数 3008），并在所有配置的转录目录完整后才允许回填 JSON（缺失转录直接报错），确保日志中 `cer` 字段非空且可复现。
4. **JSON 日志契约与文件命名**：字段冻结为 `machine/config/device/dtype/threads/batch_size/warmup_runs/repeat_runs/n_utterances/total_audio_s/e2e_time_s/infer_time_s/rtf/latency_ms{mean,p50,p95}/e2e_latency_ms/throughput_audio_s_per_s/peak_rss_mb/peak_vram_mb/cer/extra`（`save_bench_result()` 追加 UTC `timestamp`）；成员 A 日志命名 `logs/fedora-thinkpad_<config>.json`，成员 B 日志命名 `logs/win-b_<config>.json`，均直接提交至资料仓库。
5. **验证与复现**：
   - 单元测试 `tests/test_exp_pipeline.py`（27 项）覆盖随机/分桶排序与输出还原、固定窗/VAD 分块边界、CER 规范化与计算、冻结 JSON 契约，以及 `logs/win-b_*.json` 实际日志的契约校验；
   - `scripts/run_fedora_all.sh --smoke`（成员 A，内置样例）与 `scripts/run_win_all.ps1 -Smoke`（成员 B，前 8 条短音频、warmup/repeats=1）分别提供两平台的端到端冒烟复现入口，全量模式即可重新生成全部正式日志；`figures/plot_results.py` 直接读取 `logs/` 原始 JSON 与 `perf` 文本生成报告全部图表。

# 4. 结果与分析

本节基于 Fedora ThinkPad（ThinkPad X13 Gen 2a，AMD Ryzen 7 PRO 5850U 8 核 16 线程，Zen 3，AVX2/FMA，L1d 256 KiB / L2 4 MiB / L3 16 MiB，14.44 GiB 可用内存）在 AISHELL-1（SLR33）`test` 集确定性 200 条短音频（总时长 **1020.286 s**，均值 5.101 s，范围 2.391–9.733 s，总参考字数 3008）上的全部实测数据展开分析。所有数据均直接取自 `logs/fedora-thinkpad_*.json` 与 `logs/perf_fedora_*.txt`。

## 4.1 CPU 全量消融数据与加速比汇总

所有配置统一执行 `warmup=5`、`repeats=3`、`batch_size=1`，微平均 CER 统一由仓库内置 `runtime/llama.cpp/benchmarks/compute_cer.py` 核算：

| 配置 | 绑核 / 线程 | 纯推理 (s) | 端到端 (s) | RTF | 纯推理加速比 | 端到端加速比 | P50 / P95 延迟 (ms) | 吞吐 (audio-s/s) | 峰值 RSS (MiB) | CER |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | `0-3` / 4 | 158.9352 | 160.2142 | 0.15578 | 1.00× | 1.00× | 748.68 / 1138.67 | 6.420 | 2325.26 | 5.22% |
| `ort-fp32-noarena` | `0-3` / 4 | 102.0524 | 108.3278 | 0.10002 | 1.56× | 1.48× | 467.69 / 792.99 | 9.998 | 1733.16 | 5.22% |
| `ort-fp32-t1` | `0` / 1 | 188.1798 | 192.7805 | 0.18444 | 0.84× | 0.83× | 863.70 / 1469.35 | 5.422 | 1768.35 | 5.22% |
| `ort-fp32-t2` | `0-1` / 2 | 187.0912 | 193.3832 | 0.18337 | 0.85× | 0.83× | 859.88 / 1466.62 | 5.453 | 1767.77 | 5.22% |
| `ort-fp32-t4` | `0-3` / 4 | 101.8888 | 108.1634 | 0.09986 | 1.56× | 1.48× | 470.25 / 796.59 | 10.014 | 1763.94 | 5.22% |
| `ort-fp32-t8` | `0-7` / 8 | 61.5530 | 67.7826 | 0.06033 | 2.58× | 2.36× | 287.11 / 473.58 | 16.576 | 1759.97 | 5.22% |
| `ort-int8-t1` | `0` / 1 | 128.3384 | 133.0161 | 0.12579 | 1.24× | 1.20× | 588.39 / 1023.85 | 7.950 | 667.19 | 5.19% |
| `ort-int8-t2` | `0-1` / 2 | 126.6851 | 132.9076 | 0.12417 | 1.25× | 1.21× | 582.60 / 1002.30 | 8.054 | 658.18 | 5.19% |
| `ort-int8-t4` | `0-3` / 4 | 72.1604 | 78.4440 | 0.07073 | 2.20× | 2.04× | 331.36 / 566.57 | 14.139 | 660.00 | 5.19% |
| `ort-int8-t8` | `0-7` / 8 | 45.5266 | 51.8463 | 0.04462 | 3.49× | 3.09× | 211.54 / 350.31 | 22.411 | 670.34 | 5.19% |

![图 4.1 CPU 各配置纯推理/端到端耗时、加速比与峰值 RSS 消融对比](../figures/fig1_cpu_ablation.png)

主要结果如下：
- **同线程（`t=4`）逐级优化收益**：PyTorch FP32 基线切换至 `ort-fp32-t4` 后，纯推理耗时由 158.94 s 降至 101.89 s（**1.56×**），P50/P95 延迟由 748.68 / 1138.67 ms 降至 470.25 / 796.59 ms，峰值 RSS 由 2325.26 MiB 降至 1763.94 MiB（降低 1.32×），CER 严格持平（5.22%，157/3008 错字）。
- **INT8 量化带来延迟与内存双收益**：`ort-int8-t4` 较 `ort-fp32-t4` 再加速 **1.41×**（相对基线 **2.20×**，端到端 **2.04×**），峰值 RSS 骤降至 **660.00 MiB**（较基线降低 **3.52×**），微平均 CER 由 5.22% 略降至 **5.19%**（156/3008 错字），验证排除 CTC 输出头与偏置节点后无精度退化。
- **8 线程最佳配置**：`ort-int8-t8` 纯推理总耗时降至 **45.53 s**（RTF **0.04462**，22.41× 实时），相对 4 线程 PyTorch 基线取得 **3.49×** 纯推理加速与 **3.09×** 端到端加速。

## 4.2 线程强扩展、SMT 核拓扑与 Arena 消融分析

以各自单线程配置（`t=1`）为基准，统计 ORT FP32 与 INT8 在 `taskset -c 0-(T-1)` 绑核下的强扩展表现：

| 线程数与绑核 | 实际物理核数（`lscpu -e`） | ORT FP32 纯推理 (s) | FP32 强扩展比 | ORT INT8 纯推理 (s) | INT8 强扩展比 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `t=1` (`0`) | 1 物理核 × 1 | 188.1798 | 1.000× | 128.3384 | 1.000× |
| `t=2` (`0-1`) | 1 物理核 × 2 SMT | 187.0912 | 1.006× | 126.6851 | 1.013× |
| `t=4` (`0-3`) | 2 物理核 × 2 SMT | 101.8888 | 1.847× | 72.1604 | 1.779× |
| `t=8` (`0-7`) | 4 物理核 × 2 SMT | 61.5530 | 3.057× | 45.5266 | 2.819× |

![图 4.2 ORT FP32 与 INT8 线程强扩展加速比与延迟曲线](../figures/fig2_cpu_thread_scaling.png)

1. **SMT 兄弟线程共享执行单元导致 `t=1 → t=2` 平台期**：
   - `lscpu -e` 核拓扑实测表明，本机 AMD Ryzen 7 PRO 5850U 的相邻逻辑 CPU `(0,1)`、`(2,3)`、`(4,5)`、`(6,7)` 为同一物理核上的 SMT 兄弟线程。`taskset -c 0-1` 将 2 个线程全部绑定在同一物理核内，两者竞争同一组 256-bit AVX2/FMA 执行管线，因此 `t=2` 相对 `t=1` 仅获得 **1.006×**（FP32）与 **1.013×**（INT8）的微弱增益；该现象与 OpenBLAS 2048×2048 SGEMM 微基准在 `0`（50.41 GFLOPS）到 `0-1`（54.57 GFLOPS）的结果完全吻合。
2. **跨物理核扩展符合 Amdahl 定律与前端串行约束**：
   - 当物理核数从 1 增至 2（`t=4`，`0-3`）与 4（`t=8`，`0-7`）时，FP32 强扩展比分别为 **1.847×**（物理核效率 92.4%）与 **3.057×**（76.4%）；INT8 强扩展比为 **1.779×** 与 **2.819×**。INT8 扩展效率略低于 FP32，是因为矩阵算子耗时大幅缩短后，单线程同步、非量化算子与动态量化开销的串行占比相对上升。
   - 同时对比 `e2e_time_s - infer_time_s` 可见，音频解码与 Fbank 前端耗时在各 ORT 配置下稳定在 **6.2–6.3 s**（单条约 31 ms）；当 `ort-int8-t8` 纯推理压缩至 45.53 s 时，前端特征提取已占端到端总耗时的 **12.2%**，成为下一阶段流式流水线重叠（成员 B）的直接动机。
3. **CPU Memory Arena 消融（`ort-fp32-t4` vs `ort-fp32-noarena`）**：
   - 关闭 Arena 后纯推理耗时略增（101.89 s → 102.05 s），但 `perf` 实测内核态时间（`sys`）由 **4.08 s** 升至 **4.55 s**（+11.5%）；开启 Arena 仅增加约 30.8 MiB 峰值 RSS（1733.16 → 1763.94 MiB），即可消除大量跨句内存分配/释放系统调用。

## 4.3 `perf stat` 硬件计数与 Roofline 模型归因

### 4.3.1 Linux `perf stat` 微架构指标（`taskset -c 0-3`，200 条，`warmup=2, repeats=1`）

在本机 `kernel.perf_event_paranoid=2`（用户态 `:u` 计数）下采集 4 组关键配置的硬件事件（注：AMD Zen 3 核心 PMU 不支持传统 `LLC-loads`/`LLC-load-misses` 别名，故采用硬件 `cache-references`、`cache-misses` 与每千条指令缓存缺失数 MPKI 衡量访存压力）：

| 配置 | `cycles:u` | `instructions:u` | CPI | IPC | `cache-references:u` | `cache-misses:u` | Miss Rate | MPKI | `user` / `sys` (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 1.197×10¹² | 1.277×10¹² | 0.9374 | 1.0668 | 7.790×10¹⁰ | 9.514×10⁹ | 12.21% | 7.45 | 646.59 / 4.59 |
| `ort-fp32-noarena` | 0.822×10¹² | 1.330×10¹² | 0.6177 | 1.6188 | 1.024×10¹¹ | 5.802×10⁹ | 5.66% | 4.36 | 443.64 / 4.55 |
| `ort-fp32` | 0.816×10¹² | 1.311×10¹² | 0.6221 | 1.6073 | 1.015×10¹¹ | 5.910×10⁹ | 5.82% | 4.51 | 440.28 / 4.08 |
| `ort-int8` | 0.600×10¹² | 1.110×10¹² | 0.5404 | 1.8505 | 3.477×10¹⁰ | 3.902×10⁹ | 11.22% | 3.52 | 323.80 / 1.46 |

![图 4.3 perf stat 硬件计数：CPI、总时钟周期、MPKI 与缓存缺失对比](../figures/fig7_perf_counters.png)

- **ORT 图优化与 MLAS 核函数显著压低 CPI**：`baseline` → `ort-fp32` 总指令数略增 2.7%，但更优的分块与缓存复用使 `cache-misses` 下降 **37.9%**（9.51B → 5.91B），MPKI 由 7.45 降至 4.51，CPI 从 **0.9374** 降至 **0.6221**（-33.6%），总时钟周期缩减 31.8%。
- **INT8 量化实现指令数与访存缺失双降**：`ort-fp32` → `ort-int8` 借助 AVX2 整数点积指令和 3.93× 权重压缩，总指令数再降 **15.3%**，`cache-references` 锐减 **65.7%**（101.5B → 34.8B），绝对 `cache-misses` 再降 **34.0%**（相对基线降低 **59.0%**），MPKI 降至 **3.52**，CPI 进一步降至 **0.5404**（IPC **1.8505**）。`ort-int8` 的缺失率百分比高于 `ort-fp32`（11.22% vs 5.82%）系分母 `cache-references` 大幅萎缩所致，单位指令实际访存停顿为全部配置最低。

### 4.3.2 Roofline 屋顶线模型对照

由 `logs/fedora-thinkpad_roofline.json` 与 2048×2048 OpenBLAS SGEMM 实测可得本机屋顶线参数：
- **内存带宽上限**：STREAM Copy（128 MiB 数组）实测 **27.40 GB/s**。
- **FP32 算力屋顶与脊点**：Zen 3 单物理核在 1.901 GHz 下理论 AVX2+FMA 峰值为 60.83 GFLOPS；实测 SGEMM 算力上限在 `0`（1 核）、`0-3`（2 核 4 线程）、`0-7`（4 核 8 线程）与 8 物理核下分别为 **50.41 / 107.53 / 193.27 / 271.71 GFLOPS**，对应 Roofline 脊点 **1.84 / 3.92 / 7.05 / 9.92 FLOP/Byte**。
- **模型算术强度与实测有效算力**（按 200 条均值 5.101 s 对应 85 LFR 帧，单句 39.69 GFLOPs，200 条总计 7938.90 GFLOPs；67 帧代表长度下为 31.29 GFLOPs）：
  - `model.onnx`（FP32，权重 892.64 MiB）：算术强度 **33.43 FLOP/Byte**（@67 帧）/ **42.41 FLOP/Byte**（@85 帧）。`baseline`（`0-3`）实测有效算力仅 **49.95 GFLOPS**（占 `0-3` 屋顶 46.5%）；`ort-fp32-t4` 提升至 **77.92 GFLOPS**（72.5%），`ort-fp32-t8` 达 **128.98 GFLOPS**（占 `0-7` 屋顶 66.7%）。
  - `model_quant.onnx`（INT8，权重 227.38 MiB）：算术强度跃升至 **131.23 FLOP/Byte**（@67 帧）/ **166.49 FLOP/Byte**（@85 帧）。`ort-int8-t4` 在 `0-3` 上达到 **110.02 GOPS**，已突破同核 FP32 SGEMM 屋顶（107.53 GFLOPS）；`ort-int8-t8` 进一步达 **174.38 GOPS**，体现低精度整数向量化对计算屋顶的抬升与缓存压力缓解。

![图 4.4 Fedora ThinkPad Roofline 屋顶线与各配置实测位置](../figures/fig3_cpu_roofline.png)

本节全部数据取自 Windows B 笔记本（i7-14650HX + RTX 4060 Laptop 8 GiB）的实测日志 `logs/win-b_*.json`，测试集为与前半完全一致的 AISHELL-1 确定性 200 条短音频（总时长 **1020.286 s**，总参考字数 3008），统一 `warmup=5`、`repeats=3`；GPU 后端均使用由官方 `iic/SenseVoiceSmall` 导出的 FP32 ONNX 图（894.18 MiB）与同一套 `WavFrontend` 前端、纯 NumPy CTC 解码，每次计时前后执行 `torch.cuda.synchronize()`。全部日志的 `cer` 字段均已由 `exp/eval_cer.py` 回填真实微平均 CER，且通过 `tests/test_exp_pipeline.py` 契约校验。

## 4.4 GPU 后端与数值精度对比

| 配置 | 纯推理 (s) | 端到端 (s) | RTF | 吞吐 (audio-s/s) | P50 / P95 (ms) | 峰值显存 (MB) | 峰值 RSS (MiB) | 相对 Fedora baseline 加速比 | CER |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-pt-fp32` | 8.2539 | 8.8672 | 0.00809 | 123.61 | 40.4 / 49.0 | 939.2 | 2615.03 | 19.26× | 5.22% |
| `gpu-pt-fp16` | 10.9633 | 11.5986 | 0.01075 | 93.06 | 54.0 / 64.5 | 1384.7 | 2615.63 | 14.50× | **21.81%** |
| `gpu-pt-bf16` | 10.7549 | 11.3792 | 0.01054 | 94.87 | 52.8 / 63.7 | 1400.7 | 2614.39 | 14.78× | 5.22% |
| `gpu-ort-cuda` | 6.5961 | 8.5158 | **0.00646** | **154.68** | **33.2 / 38.9** | 1046.0 | 1602.59 | **24.10×** | 5.22% |

> 对照：Fedora ThinkPad `baseline` 纯推理 158.9352 s、端到端 160.2142 s；Fedora 最优 `ort-int8-t8` 纯推理 45.5266 s（见 4.1 节）。加速比按纯推理时间计算：`158.9352 / infer_time_s`。

![图 4.5 CPU 最优配置与 WinB GPU 后端对比](../figures/fig4_cpu_vs_gpu.png)

主要结论与归因：

1. **ORT-CUDA 是本负载单条推理最快的后端**：`gpu-ort-cuda` RTF 0.00646、吞吐 154.68 audio-s/s、P50 延迟 33.2 ms，纯推理较 Fedora PyTorch 基线快 **24.10×**（端到端 18.81×），较 Fedora 最优 `ort-int8-t8`（45.5266 s）再快 **6.90×**；相对同机 PyTorch FP32（8.2539 s）快 **1.25×**。差异来源是 ONNX Runtime 的图优化（算子融合、常量折叠）与更低的主机侧调度开销——单条推理时每次前向都要发射数百个算子，PyTorch 动态图 + Python/ATen 分发在 GPU 极短的 kernel 执行时间下占比不可忽略。峰值显存 1046.0 MB（`cudaMemGetInfo` 增量，含 FP32 权重约 894 MiB 与 CUDA EP 工作区），峰值 RSS 1602.59 MiB，显著低于 PyTorch 配置的约 2615 MiB。
2. **FP16 在本负载上出现数值溢出，是负结果而非有效优化**：`gpu-pt-fp16` 微平均 CER 由 5.22% 恶化到 **21.81%**（200 条中出现大量空转写/错误转写），原因是 SAN-M 深层编码器激活值幅度超过 FP16 动态范围，autocast 下产生溢出/NaN 并传播到 CTC logits；同时其速度反而慢于 FP32（P50 54.0 ms vs 40.4 ms，纯推理 10.96 s vs 8.25 s）。BF16 作为同精度区间的数值稳定对照：CER 保持 5.22% 无退化，但同样未提速（10.75 s，P50 52.8 ms），原因在于 eager 模式 autocast 只转换部分算子（LayerNorm/Softmax 等仍以 FP32 执行）、每次前向都需要权重精度转换，且 `batch_size=1`、序列较短时无法充分受益于 Tensor Core 的吞吐。该结果说明：**低精度优化必须同时验证数值稳定性与端到端算子路径，不能只看数据类型本身**；BF16 的峰值显存（1400.7 MB）与 FP16（1384.7 MB）也高于 FP32（939.2 MB），来自 autocast 缓存的半精度权重副本。
3. **准确率与随机性说明**：除 FP16 外，所有 GPU 与批处理配置的 CER 均落在 **5.19%–5.22%**（156–157 / 3008 字），与 CPU 端结论一致。0.03 个百分点的波动来自 `WavFrontend` 默认 `dither=1.0` 的 Fbank 随机抖动，并非优化引入的精度差异。

## 4.5 批处理与长度分桶（Length Bucketing）

在 `gpu-ort-cuda` 基础上对 200 条音频按 `batch_size = 1/4/8/16` 组批，比较随机顺序（固定种子 42）与按 `(duration_s, id)` 升序的长度分桶；每批零填充到批内最长帧数，`valid_frame_ratio = sum(lengths) / (B × Tmax)`，转录按原始清单顺序还原后计算 CER：

| 配置 | RTF | 吞吐 (audio-s/s) | 吞吐 (utt/s) | 每批 P50 / P95 (ms) | 单条均摊延迟 (ms) | `valid_frame_ratio` | 峰值显存 (MB) | 相对 Fedora baseline 加速比 | CER |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `batch-random_bs1` | 0.00645 | 155.04 | 30.39 | 33.0 / 38.7 | 32.90 | 1.000 | 1046.0 | 24.15× | 5.22% |
| `batch-random_bs4` | 0.00223 | 449.39 | 88.09 | 44.6 / 56.0 | 11.35 | 0.751 | 2070.0 | 70.00× | 5.22% |
| `batch-random_bs8` | 0.00211 | 473.63 | 92.84 | 84.6 / 106.0 | 10.77 | 0.661 | 2070.0 | 73.78× | 5.19% |
| `batch-random_bs16` | 0.00227 | 439.69 | 86.19 | 175.2 / 213.2 | 11.60 | 0.610 | 2070.0 | 68.49× | 5.19% |
| `batch-bucket_bs1` | 0.00532 | 187.84 | 36.82 | 24.5 / 36.4 | 27.16 | 1.000 | 1046.0 | 29.26× | 5.19% |
| `batch-bucket_bs4` | 0.00197 | 506.67 | 99.32 | 38.8 / 55.1 | 10.07 | 0.989 | 2070.0 | 78.93× | 5.22% |
| `batch-bucket_bs8` | 0.00157 | 635.27 | 124.53 | 60.1 / 97.3 | 8.03 | 0.973 | 2070.0 | 98.96× | 5.22% |
| `batch-bucket_bs16` | **0.00148** | **674.41** | **132.20** | 108.9 / 199.3 | **7.56** | **0.950** | 2070.0 | **105.05×** | 5.22% |

> 批处理延迟口径：`latency_ms` 为单批耗时（`latency_scope = per_batch`），单条均摊延迟 = `infer_time_s × 1000 / 200`。全部 200 条有效帧合计 17 018 帧；随机顺序 `bs=16` 共填充 27 920 帧（有效帧占比 0.6095），长度分桶 `bs=16` 仅填充 17 920 帧（有效帧占比 0.9497）。

![图 4.6 长度分桶批处理 vs 随机批处理](../figures/fig5_batch_bucketing.png)

主要结论与归因：

1. **批处理通过权重复用与 kernel 摊销获得数量级收益**：`batch_size=1 → 4` 时，随机顺序吞吐由 155.04 升至 449.39 audio-s/s（**2.90×**），长度分桶由 187.84 升至 506.67 audio-s/s（2.70×）。`batch_size=1` 时每条都要完整读取 892.64 MiB FP32 权重，算术强度仅约 42 FLOP/Byte（均值 85 帧）；组批后一次权重读取服务 B 条音频，算术强度近似线性提升，GPU 的高带宽与大规模矩阵乘并行性得以释放。长度分桶 `bs=16` 达到 **674.41 audio-s/s（132.20 utt/s）**，RTF 0.00148，纯推理较 Fedora 基线快 **105.05×**，较单条 ORT-CUDA 快 **4.36×**，端到端总耗时 3.3472 s（相对 Fedora baseline 端到端 47.87×）。
2. **长度分桶的核心收益来自削减 padding 浪费**：随机组批下批内长度方差大，`bs=16` 时近 **39.0%** 的帧是无效零填充（`valid_frame_ratio` 0.610），GPU 在这些帧上执行了无效的矩阵乘；按长度排序后同批音频长度接近，`bs=16` 时有效帧占比提升至 **0.950**，填充帧数由 27 920 降至 17 920（**-35.8%**），吞吐由 439.69 提升至 674.41 audio-s/s（**+53.4%**）。对比各档：`bs=4` 提升 +12.7%（506.67 vs 449.39），`bs=8` +34.1%（635.27 vs 473.63），`bs=16` +53.4%。随机顺序的吞吐在 `bs=8` 达到峰值（473.63）后于 `bs=16` 不升反降（439.69，-7.2%），正是因为填充帧继续膨胀（25 736 → 27 920，+8.5%）而有效帧恒为 17 018，计算被无效 padding 抵消；长度分桶下吞吐则随 `bs` 单调上升（155 → 507 → 635 → 674 audio-s/s）。
3. **分桶在 `bs=1` 下也改善延迟**：`batch-bucket_bs1` 的 P50 延迟 24.5 ms、吞吐 187.84 audio-s/s，优于 `batch-random_bs1` 的 33.0 ms 与 155.04 audio-s/s（+21.2%），且 P95 更平稳（36.4 vs 38.7 ms）。在单条模式下长度分桶不改变每次前向的计算量，这一差异主要来自按长度递增的执行顺序令 CUDA 内存池/工作区在短序列阶段逐步增长、减少了大块分配的抖动，以及短音频先执行带来的缓存局部性收益。
4. **吞吐与延迟的经典权衡**：随 `bs` 增大，单批延迟必然上升（`bucket_bs16` 每批 P50 108.9 ms、P95 199.3 ms），但每条音频的均摊延迟由 32.90 ms（random bs1）降至 **7.56 ms**（bucket bs16，4.35× 降低）；在线场景可按 SLA 选择 `bs=4/8`（单批 P50 38.8/60.1 ms 且均摊延迟 10.07/8.03 ms）而非 `bs=16`。
5. **显存与精度**：`batch_size=1` 时峰值显存增量为 1046.0 MB，`bs ≥ 4` 的六个配置实测均为 **2070.0 MB**（ORT CUDA EP 内存池预分配/复用使增量在 `bs=4 → 16` 间不再增长），相对 8188 MiB 显存余量充足；所有批处理配置 CER 保持 5.19%–5.22%，说明零填充与批内并行未改变模型输出语义。

## 4.6 流式分块与前后端队列流水线

流式实验分别使用短音频清单（200 条，1020.286 s，平均块数 3–4 块/条）与长音频清单（10 条流 `LONG00`–`LONG09`，总时长 616.373 s，单条 60.5–64.3 s，由清单前 120 条短音频以 0.3 s 静音拼接生成，参考字数 1767）。块切分：`fixed` 为 2.0 s 无重叠固定窗；`vad` 为能量阈值 -35 dB、最小静音 0.2 s、块长 0.5–5.0 s。执行模式：`serial` 逐块串行“前端→后端”；`pipeline` 由生产者线程提取 Fbank+LFR-CMVN 并写入 `queue.Queue(maxsize=4)`，主线程消费执行 ORT-CUDA 推理，前端与后端重叠。`ttft_ms` 为首块输出时间；`latency_ms` 为单块延迟（前端 + 排队 + 后端）；`e2e_latency_ms` 为单条流总延迟：

| 配置 | RTF | 吞吐 (audio-s/s) | 块 P50 / P95 (ms) | 流 P50 (ms) | TTFT mean / P50 (ms) | 前端占比 | 块数/流 | 块均长 (s) | 峰值显存 (MB) | CER |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stream-short-serial-fixed` | 0.01450 | 61.26 | 26.3 / 34.9 | 81.6 | 25.6 / 24.7 | 0.111 | 3.04 | 1.681 | 1046.0 | 13.76% |
| `stream-short-pipeline-fixed` | 0.01422 | 66.12 | 45.7 / 86.9 | 75.9 | 26.1 / 25.2 | 0.123 | 3.04 | 1.681 | 1046.0 | 13.53% |
| `stream-short-serial-vad` | 0.02008 | 45.65 | 32.3 / 38.6 | 100.8 | 32.9 / 34.0 | 0.083 | 3.60 | 1.417 | 1046.0 | 14.00% |
| `stream-short-pipeline-vad` | 0.01978 | 48.41 | 65.0 / 154.6 | 96.7 | 33.4 / 34.7 | 0.090 | 3.60 | 1.417 | 1046.0 | 13.93% |
| `stream-long-serial-fixed` | 0.01113 | 77.70 | 24.2 / 31.1 | 788.3 | 23.9 / 23.4 | 0.135 | 31.40 | 1.963 | 1046.0 | 14.04% |
| `stream-long-pipeline-fixed` | 0.01111 | 89.35 | 124.5 / 152.8 | 682.4 | 25.5 / 24.4 | 0.170 | 31.40 | 1.963 | 1046.0 | 14.04% |
| `stream-long-serial-vad` | 0.01952 | 46.89 | 32.4 / 38.8 | 1362.6 | 33.7 / 34.8 | 0.084 | 42.20 | 1.461 | 1046.0 | 14.60% |
| `stream-long-pipeline-vad` | 0.01945 | 51.15 | 168.4 / 189.6 | 1248.0 | 34.8 / 35.7 | 0.098 | 42.20 | 1.461 | 1046.0 | 14.54% |

> 说明：流式的 `throughput_audio_s_per_s` 按端到端墙钟时间计算（`e2e_time_s` 为单条流总耗时之和 / repeats）；`frontend_share = 前端总时间 / 端到端总时间`；短音频共 607（fixed）/720（vad）块，长音频共 314（fixed）/422（vad）块；峰值显存与显存增量均为 1046.0 MB（与单条 ORT-CUDA 相同，流式不增加显存驻留）。

![图 4.7 流式分块与队列流水线：TTFT、吞吐与 CER](../figures/fig6_streaming_and_cer.png)

主要结论与归因：

1. **流式切分把首块输出时间压缩到 ~24–35 ms，并消除长音频的整段等待**：非流式 ORT-CUDA 单条 P50/P95 为 33.2/38.9 ms，但需要等整条短音频（均值 5.1 s）推理完成才输出；固定窗流式（2.0 s 块）首块 TTFT 均值仅 **23.9–26.1 ms**（P50 23.4–25.2 ms），与块大小无关，说明首块延迟由单块前向时间决定；长音频 60 s 流若整段送入需等待约 0.6–0.8 s，流式固定窗流 P50 总延迟 682.4–788.3 ms 但首块 24 ms 即可输出，具备增量转写能力。VAD 流式的 TTFT 略高（32.9–35.7 ms），因为首块由能量检测决定，其平均块长（1.417–1.461 s）与首块长度更不稳定，且 VAD 帧能量扫描进入首块延迟前导。
2. **有界队列流水线隐藏前端特征提取，端到端吞吐提升 6%–15%**：`pipeline` 相对同分块配置的 `serial`，端到端吞吐提升：短音频 fixed 61.26 → 66.12 audio-s/s（**+7.9%**）、vad 45.65 → 48.41（**+6.0%**）；长音频 fixed 77.70 → 89.35（**+15.0%**）、vad 46.89 → 51.15（**+9.1%**）。对应的整轮端到端总耗时下降 5.7%–13.0%（短 fixed 16.65 → 15.43 s；长 fixed 7.93 → 6.90 s），流 P50 延迟下降 4.1%–13.4%（长 fixed 788.3 → 682.4 ms）。长音频流块数更多、稳态持续更久，流水线重叠收益（+15.0%）高于只有 3–4 块的短音频，符合 Amdahl 定律——前端（每块约 3 ms 的 Fbank+LFR-CMVN）与 GPU 推理重叠的比例随流水线长度增加而上升；前端占比实测 8.3%–17.0%。TTFT 基本不变（短 fixed 25.6 vs 26.1 ms，长 fixed 23.9 vs 25.5 ms），因为首块仍需完成“前端→后端”完整链路，流水线只重叠后续块。
3. **流水线以单块排队延迟换取吞吐**：`pipeline` 的块延迟 `latency_ms` 明显高于 `serial`（短 fixed P50 26.3 → 45.7 ms；长 fixed 24.2 → 124.5 ms；长 vad 32.4 → 168.4 ms），而流总延迟与端到端吞吐均改善。原因是块延迟口径包含“块进入队列 → 被消费 → 后端完成”的排队时间：生产者特征提取（约 3 ms/块）远快于消费者 GPU 推理（约 22–24 ms/块），有界队列 `maxsize=4` 被迅速填满，后续块需等待前序至多 4 个块完成，于是单块完成时刻被推迟约 4 × 单块推理时间；同时 GPU 始终保持忙碌、前端开销被隐藏，整条流更早结束。这是流式系统中的典型吞吐-延迟权衡：对单块完成延迟敏感时可减小 `queue_size`（如 1–2）或引入背压/滑动窗口输出，对总处理时间敏感时保持队列深度以维持后端饱和。
4. **流式推理的单块效率低于整条/批处理**：短音频 fixed 流式 RTF 0.01450，约为单条 ORT-CUDA（0.00646）的 2.24×（长音频 0.01113，1.72×）；吞吐 61–89 audio-s/s 远低于批处理分桶（最高 674.41）。原因是流式每块都作为独立的 `B=1` 前向：单块平均仅 1.4–2.0 s 音频，序列更短使 GPU 矩阵乘规模变小、kernel 发射次数按块数倍增（短音频 607/720 块 vs 200 条），固定调度与同步开销占比上升。这与流式“低首块延迟、有限吞吐”的定位一致；若需高吞吐可对多路流的块做组批（跨流 batching），本项目未进一步实现。
5. **VAD 分块比固定窗切出更多、更短的块**：VAD 在长音频上的块数 42.20 块/流 vs 固定窗 31.40 块/流（+34.4%），平均块长 1.461 s vs 1.963 s；短音频 3.60 vs 3.04 块/条。原因是拼接长音频在句间插入了 0.3 s 静音（> 0.2 s 最小静音阈值），VAD 几乎每句都触发切分，且句内停顿也会触发；更多块意味着更多独立前向与边界，吞吐较固定窗下降（fixed 61.26 vs vad 45.65 audio-s/s 短音频；77.70 vs 46.89 长音频）。
6. **流式分块的准确率代价（真实负向结果）**：全部 8 个流式配置微平均 CER 为 **13.53%–14.60%**，显著高于非流式的 5.22%。主要原因有两点：其一是**块边界截断**，固定窗 2.0 s 会从词中间切开，每块独立 CTC 解码后在边界处产生重复/遗漏/错字（insertions/deletions）；其二是**跨块上下文丢失**，SAN-M 的非自回归编码器每块只能看到本块 1.4–2.0 s 语音，且 VAD 在能量低谷处切分还会把弱辅音划到相邻块。VAD 的 CER（14.00%/13.93% 短；14.60%/14.54% 长）略高于固定窗（13.76%/13.53% 短；14.04% 长），说明当前 -35 dB/0.2 s 的 VAD 阈值对句内停顿过于敏感，反而增加了切分点。`serial` 与 `pipeline` 在相同分块下 CER 存在约 0.03%–0.2% 的差异（如短 fixed 13.76% vs 13.53%），来源是 Fbank 前端默认 `dither=1.0` 的随机抖动在不同线程时序下抽样不同，与流水线本身无关。改进方向（未来工作）：块间保留 0.2–0.4 s 重叠上下文并在解码时做重叠区合并、提高 VAD 静音阈值/延长最小静音时长、或采用更大的块长（需在 TTFT 与 CER 之间重新权衡）。

## 4.7 跨平台与跨优化层级的综合对比

| 层级 | 代表配置 | 纯推理 (s) | RTF | 吞吐 (audio-s/s) | 延迟口径 | 峰值内存/显存 (MB) | CER | 相对 Fedora baseline 纯推理加速比 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| CPU 基线 | `fedora-thinkpad` `baseline` | 158.9352 | 0.15578 | 6.42 | P50 748.7 ms | RSS 2325.26 | 5.22% | 1.00× |
| CPU 最优 | `fedora-thinkpad` `ort-int8-t8` | 45.5266 | 0.04462 | 22.41 | P50 211.5 ms | RSS 670.34 | 5.19% | 3.49× |
| GPU 单条 | `win-b` `gpu-ort-cuda` | 6.5961 | 0.00646 | 154.68 | P50 33.2 ms | VRAM 1046.0 | 5.22% | 24.10× |
| GPU 批处理 | `win-b` `batch-bucket_bs16` | 1.5129 | 0.00148 | 674.41 | 每批 P50 108.9 ms / 均摊 7.56 ms | VRAM 2070.0 | 5.22% | 105.05× |
| GPU 流式 | `win-b` `stream-short-pipeline-fixed` | 14.5108 | 0.01422 | 66.12 | TTFT 26.1 ms / 块 P50 45.7 ms | VRAM 1046.0 | 13.53% | 10.95×（RTF 0.01422） |

> 注：流式 RTF 的 `infer_time_s` 为 607 个短块的后端推理时间之和（排队与前端时间另计，e2e 墙钟见 4.6）；`batch-bucket_bs16` 纯推理时间 1.5129 s 直接取自日志 `infer_time_s`，加速比 105.05× 按 `158.9352 / 1.5129` 计算。

体系结构层面的统一解释：SenseVoice-Small 的 892.64 MiB 权重远大于 CPU 缓存（Fedora L3 16 MiB / WinB L3 30 MiB），在 `batch_size=1` 下属于**访存受限**负载（算术强度约 42 FLOP/Byte @85 帧），因此 CPU 端通过 ORT 图优化/MLAS 核、Arena 与 INT8 量化降低访存与指令数（CPI 0.9374 → 0.5404，cache-misses -59.0%）；GPU 端凭借高带宽显存承担单条推理，并通过**组批提高权重复用度**（等价于提高每字节权重承载的有效计算量）获得 4.36× 的进一步加速，而长度分桶则减少 padding 带来的无效算力。流式切分把长序列拆为短块，牺牲了前向规模效率与跨块上下文（CER 上升），换来固定且低的首块延迟，并通过前后端异步流水线将串行的前端特征提取时间隐藏。三组实验从存储层次、并行粒度、流水线与精度/准确率权衡四个维度完整验证了课程模型对真实负载的解释力。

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

# 6. AI 使用说明

本项目在工程脚本开发、实验环境排查与数据分析整理环节中合理使用 AI 编程助手提升效率；所有实验设计决策、代码审查以及最终性能与准确率数据均由小组成员独立运行并复验，严禁采纳未经实测的估算数值。

## 6.1 分环节 AI 参与情况（成员 A / Fedora 端）

| 项目环节 | AI 辅助内容 | 人工控制与边界 |
| :--- | :--- | :--- |
| 环境配置与隔离 | 在 Fedora 44（系统 Python 3.14）上排查依赖兼容性，建立 Python 3.12 纯 CPU `.venv`，通过 PyTorch CPU 索引安装 `torch==2.16.0+cpu` / `torchaudio==2.11.1+cpu` 并约束后续安装不覆盖 `+cpu` 版本 | 人工确认不安装 `onnxruntime-gpu`，并复核 `torch.__version__` 与 ORT ExecutionProvider 列表 |
| 测试集确定性抽样 | 按 `notes/workflow-and-handoff.md` 锁定公式编写临时拉取脚本，从 `shenyunhang/AISHELL-1` 仅拉取转写文件、59 条边界时长校验音频与命中的 200 条 `test` 音频生成 `manifest.jsonl` | 抽样公式与区间由组内讨论锁定；数据存放于仓库外部目录，禁止进入 Git |
| 评测脚本与复现入口 | 核验 `exp/export_onnx.py`、`exp/bench_ort.py`、`exp/profile_hw.py`、`scripts/run_perf_fedora.sh` 与 `scripts/run_fedora_all.sh` 在纯 CPU 下的运行；为 `run_fedora_all.sh` 补充 `--smoke` 端到端验证模式并更新 `exp/README.md` | 遵守两人互斥文件边界，未改动成员 B 文件；所有改动经功能分支与组内 PR 互审 |
| 硬件现象诊断与报告整理 | 协助定位 `lscpu -e` SMT 同核拓扑（解释 `t=1→t=2` 平台期）及 AMD Zen 3 核心 PMU 不支持 `LLC-loads` 别名的原因；读取原始日志汇总 `notes/roofline-analysis.md` 与本报告对应章节 | 所有推导指标（加速比、CPI、MPKI、有效 GFLOPS）均由脚本按原始日志重算核对，人工逐项审校 |

## 6.2 实测验证与防幻觉措施

为确保 AI 辅助生成的脚本与分析结论可靠、可复现，所有产出均通过以下四层独立验证：

1. **端到端 `--smoke` 冒烟核验**：
   - 全量评测前先对 `baseline`、`ort-fp32`、`ort-int8` 运行冒烟测试，检查输出 JSON 严格符合 `exp/common.py` 冻结字段契约，并人工核对 `zh.txt`、`en.txt` 转写文本无乱码或截断；收口前再次执行 `bash scripts/run_fedora_all.sh --smoke` 确认零报错。
2. **微平均 CER 独立核算**：
   - 对 200 条 AISHELL-1 正式测试集（总参考字数 3008）的转写目录调用仓库内置 `runtime/llama.cpp/benchmarks/compute_cer.py` 实测微平均 CER，确认 `baseline`（5.22%，157/3008）、`ort-fp32`（5.22%，157/3008）与 `ort-int8`（5.19%，156/3008）无精度退化，并将实测值回填至全部 10 份结果 JSON。
3. **硬件计数器与微基准交叉印证**：
   - 通过 Linux `perf stat` 实测 4 组配置的 `cycles:u`、`instructions:u`、`cache-references:u`、`cache-misses:u` 并保留原始日志（`logs/perf_fedora_*.txt`）；
   - 通过 `exp/profile_hw.py` 实测 STREAM Copy 内存带宽（27.40 GB/s）与 ONNX 图权重/FLOPs（`logs/fedora-thinkpad_roofline.json`），结合 OpenBLAS 2048×2048 SGEMM 微基准（50.41 / 54.57 / 107.53 / 193.27 / 271.71 GFLOPS）交叉验证 Roofline 位置与 SMT 核扩展规律。
4. **版本控制与审计留痕**：
   - 全程按小步原子提交、分支隔离与组内 PR 互审（`Create a merge commit`）推进；每次推送前核查 `git status` 与大文件检查，确保无音频与模型权重误提交。

## 6.3 分环节 AI 参与情况（成员 B / Windows GPU 端）

| 项目环节 | AI 辅助内容 | 人工控制与边界 |
| :--- | :--- | :--- |
| 环境与 CUDA EP 排查 | 定位 `onnxruntime-gpu` 未把 CUDA 13 DLL 目录前置到 `PATH` 导致静默回退 CPU 的问题，在 `exp/bench_gpu.py` 中增加 `setup_cuda_dll_path()` 并在建会话后断言 `providers[0] == "CUDAExecutionProvider"`；固定 `numpy 2.5.5` 规避 `np.row_stack` 移除导致的 librosa 导入失败 | 人工核对 `logs/env_win_b.txt`、`torch.cuda.is_available()` 与 ORT provider 列表；所有命令在 `PYTHONUTF8=1` 下复跑确认 |
| 测试集与指标脚本 | 实现 `exp/prepare_data.py` 确定性 200 条抽样（与成员 A 独立生成结果 SHA256 一致）与 `exp/eval_cer.py` 微平均 CER 核算 | 抽样公式由组内讨论锁定；CER 复用仓库内置 `compute_cer.py` 的 `normalize_zh` 与 `edist`，人工复核与成员 A 的 baseline 数值一致（5.22%，157/3008） |
| GPU 后端、批处理与流式评测 | 编写并运行 `exp/bench_gpu.py`、`exp/bench_batch.py`、`exp/bench_stream.py`，覆盖 PyTorch FP32/FP16/BF16、ORT-CUDA、随机/分桶批处理、固定窗/VAD 分块与串行/队列流水线共 20 组正式配置 | 严格遵守“严禁编造数值”，所有数字来自真实 GPU 运行日志；FP16 数值溢出（CER 21.81%）与流式准确率下降（CER 13.53%–14.60%）等负结果均如实保留并写入报告 |
| 测试、复现与汇总绘图 | 编写 `tests/test_exp_pipeline.py`（27 项 pytest，含日志契约校验）、`scripts/run_win_all.ps1`（`-Smoke` 冒烟与全量复现）、`figures/plot_results.py`（7 组图表直接读取原始日志）与报告 B 侧章节 | 冒烟与全量运行零报错后才提交；图表逐张目视核对；所有报告引用的数值与日志逐项比对（见 `discussions/02-results-review.md`） |

## 6.4 成员 B 侧防幻觉与复核措施

1. **真实运行、禁止估算**：20 份 `logs/win-b_*.json` 全部由正式配置（`warmup=5`、`repeats=3`）真实运行产生，报告与图表脚本不写死任何数值。
2. **单元测试与契约校验**：27 项 pytest 覆盖随机/分桶排序与输出还原、固定窗/VAD 分块边界、CER 规范化与冻结 JSON 契约，并扫描 `logs/win-b_*.json` 全部 20 份确认字段完整、`cer` 非空。
3. **端到端冒烟复现**：`powershell -ExecutionPolicy Bypass -File scripts/run_win_all.ps1 -Smoke` 实测 10 个冒烟配置 + CER 回填零报错。
4. **交叉复核**：`discussions/02-results-review.md` 记录了全部 30 份日志的口径一致性、自洽性检查（`infer_time_s / total_audio_s == rtf` 等）及 6 项异常/权衡的解释。
5. **版本控制留痕**：成员 B 全部代码与日志经功能分支（`feat/data-and-cer`、`feat/gpu-and-batch`、`feat/streaming-and-tests`、`docs/figures-and-report-b`）+ 组内 PR 合并，提交作者与邮箱统一为 `jywang <3495746272@qq.com>`，保留完整提交历史与 AI 使用记录。
