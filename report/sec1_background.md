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
