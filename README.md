# 语音小模型推理优化项目资料库

本仓库用于存放计算机组成与体系结构课程项目（题目：语音小模型）的调研笔记、实验方案、讨论记录、数据来源说明、实验日志与最终报告材料。

## 仓库信息

- 上游原始仓库：<https://github.com/QwenAudio/SenseVoice>
- 核心代码仓库：<https://github.com/Xsean240/SenseVoice>
- 资料仓库：<https://github.com/Xsean240/coa-speech-docs>

## 题目与范围

本项目以开源语音识别模型 **SenseVoice-Small** 为主要研究对象，围绕短音频推理延迟、批处理吞吐与流式分块展开优化与评测，同时核验识别准确率（CER）。

- **基础版（单机 CPU）**：在无独显的 Fedora ThinkPad 上完成 PyTorch FP32 基线、ONNX Runtime 图优化与线程调优、INT8 量化、长度分桶批处理以及流式分块流水线，并使用 `perf` 采集 CPI、Cache Miss 等硬件指标，对照 Roofline 模型分析瓶颈。
- **进阶版（GPU 加速对比）**：在两台配备 NVIDIA 独立显卡的 Windows 笔记本上测试 PyTorch FP32/FP16 与 ONNX Runtime CUDA 推理性能，对比 CPU 与 GPU 在不同 batch 规模下的延迟、吞吐和硬件利用率差异。

## 目录结构

```text
coa-speech-docs/
├── data/          # 模型权重与测试数据集的出处、版本及许可记录
├── discussions/   # 组内选题、分工与方案讨论记录
├── figures/       # 图表绘制脚本与实验结果图
├── logs/          # 原始评测输出（CSV / JSON / perf 摘要）
├── notes/         # 评测口径、实现流程与成员对接规范、Roofline 分析笔记
└── report/        # 课程项目报告源码与导出 PDF
```

## 实验环境概览

| 机器 | 系统 | 硬件角色 | 主要任务 |
| :--- | :--- | :--- | :--- |
| ThinkPad | Fedora Linux | 纯 CPU（无独显） | 基础版评测、`perf` 硬件计数与 Roofline 分析 |
| 笔记本 A | Windows | CPU + NVIDIA GPU | 进阶版 GPU 评测、批处理与量化验证 |
| 笔记本 B | Windows | CPU + NVIDIA GPU | 进阶版复现、流式分块评测与图表整理 |

> 具体 CPU 型号、核数、内存、GPU 型号、驱动及软件版本将在环境就绪后记录于 `logs/` 与实验设置章节。
