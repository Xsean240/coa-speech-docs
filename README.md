# 语音小模型推理优化项目资料库

本仓库用于存放计算机组成与体系结构课程项目（题目：语音小模型）的调研笔记、实验方案、讨论记录、数据来源说明、实验日志与最终报告材料。

## 仓库信息

- 上游原始仓库：<https://github.com/QwenAudio/SenseVoice>
- 核心代码仓库：<https://github.com/Xsean240/SenseVoice>
- 资料仓库：<https://github.com/Xsean240/coa-speech-docs>

## 题目与范围

本项目以开源语音识别模型 **SenseVoice-Small** 为主要研究对象，围绕短音频推理延迟、批处理吞吐与流式分块展开优化与评测，同时核验识别准确率（CER）。

- **基础版（单机 CPU，成员 A 独占 Fedora ThinkPad）**：完成 PyTorch FP32 基线、ONNX Runtime 图优化与 CPU Memory Arena、INT8 量化、纯 NumPy CTC 解码以及 `taskset` 线程强扩展，并使用 `perf` 采集 CPI 与 Cache Miss 对照 Roofline 模型分析瓶颈。
- **进阶版（GPU + 批处理/流式，成员 B 独占 Windows B）**：在配备 NVIDIA 独显的 Windows B 笔记本上完成 PyTorch FP32/FP16 与 ONNX Runtime CUDA 对比、短音频随机 vs 长度分桶批处理、流式分块与队列流水线、回归单元测试及全量图表汇总。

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
| ThinkPad | Fedora Linux | 纯 CPU（成员 A 独占） | 基础版 CPU 评测、`taskset` 线程扩展、`perf` 硬件计数与 Roofline 分析 |
| 笔记本 B | Windows | CPU + NVIDIA GPU（成员 B 独占） | 进阶版 GPU 评测、批处理分桶、流式流水线、单元测试与图表汇总 |
| 笔记本 A | Windows | CPU + NVIDIA GPU（成员 A 备用） | 前期环境与冒烟验证、可选辅助开发，不作为主流程阻塞节点 |

> 具体 CPU 型号、核数、内存、GPU 型号、驱动及软件版本将在环境就绪后记录于 `logs/` 与实验设置章节。
