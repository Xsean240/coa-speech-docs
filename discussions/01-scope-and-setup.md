# 讨论记录 01：选题确认、硬件分工与优化路线

- 日期：2026-12-30
- 参与人：2 人（组长、组员 1）

## 1. 选题与可行性确认

确定以 **SenseVoice-Small** 作为主攻模型，核心代码仓库 Fork 自 `QwenAudio/SenseVoice`。

核对上游代码（`model.py`、`utils/model_bin.py`、`utils/infer_utils.py`）后确认几点可行性依据：
1. 模型参数量约 234M、采用非自回归编码器 + CTC 解码，纯 CPU 单机即可运行，便于在无独显机器上完成基础版评测。
2. 仓库已内置 `SenseVoiceSmallONNX` 与 CER 计算脚本（`runtime/llama.cpp/benchmarks/compute_cer.py`），基线搭建与准确率核算路径清晰。
3. 上游 ONNX 推理封装存在若干明确可优化点：
   - `OrtInferSession` 默认关闭了 `enable_cpu_mem_arena`，且未开放 `inter_op_num_threads` 与绑核配置。
   - `SenseVoiceSmallONNX.__call__` 按输入顺序直接切分 batch，短音频与长音频混在同一 batch 时会产生大量无效 padding 计算。
   - ONNX 推理输出仍通过 `torch.from_numpy` 转回 PyTorch 做 CTC greedy decode，引入额外依赖与拷贝开销。

## 2. 三台机器分工与实验安排

- **Fedora ThinkPad（纯 CPU）**：承担基础版全部评测，利用 Linux `perf stat` 采集指令数、时钟周期（CPI）、L1/LLC Cache Miss，配合理论算力与内存带宽测算完成 Roofline 分析。
- **两台 Windows 笔记本（NVIDIA GPU）**：承担进阶版 GPU 推理对比（PyTorch FP32/FP16、ONNX Runtime CUDA），同时用于日常开发、脚本交叉复现与图表整理。

## 3. 成员职责划分

两人在核心仓库与资料仓库按模块 50/50 拆解，避免代码冲突并保持均衡提交（具体文件归属、JSON 接口与 PR 交接流程见 [../notes/workflow-and-handoff.md](../notes/workflow-and-handoff.md)）：

- **成员 A**：`common.py` 统一计时接口、基线评测、ONNX 导出与 INT8 量化、ORT 线程/Arena 调优、GPU FP16/CUDA 对照、Fedora `perf`/Roofline 剖析与上游 PR。
- **成员 B**：AISHELL-1 数据抽样与 `manifest.jsonl`、CER 评测封装、长度分桶批处理、流式分块与流水线、回归单元测试、一键复现脚本及图表绘制。

## 4. 下一步待办

1. 确认初始目录与 README，完成两仓库首轮提交。
2. 在 Fedora 与 Windows 机器上分别配通基础 Python 环境，跑通官方 demo 样例并记录具体硬件参数。
3. 固定测试集 manifest，采集 Baseline 原始数据存入 `logs/`。
