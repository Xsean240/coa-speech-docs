# 语音小模型推理优化项目资料库

本仓库存放《计算机组成与体系结构》课程项目（题目：语音小模型）的调研笔记、实验方案、讨论记录、原始数据与许可说明、实测日志、图表脚本及最终项目报告。

## 仓库信息

- 上游原始仓库：<https://github.com/QwenAudio/SenseVoice>
- 核心代码仓库：<https://github.com/Xsean240/SenseVoice>
- 资料仓库：<https://github.com/Xsean240/coa-speech-docs>
- 最终报告：[report/project-report.pdf](./report/project-report.pdf)（源码见 [report/project-report.tex](./report/project-report.tex) 与 [report/project-report.md](./report/project-report.md)）

## 题目范围与核心结果速览

项目围绕开源非自回归语音识别模型 **SenseVoice-Small**（约 2.34 亿参数，FP32 权重 892.64 MiB），在 AISHELL-1（SLR33，Apache-2.0）`test` 集确定性抽取的 200 条短音频（1020.286 s，3008 参考字）上完成单机 CPU 基础版与 GPU 进阶版优化：

| 平台与分工 | 代表配置 | 纯推理耗时 (s) | RTF | 相对 CPU 基线 | 峰值内存/显存 | 微平均 CER |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Fedora CPU 基线（成员 A） | `baseline`（PyTorch FP32, t=4） | 158.9352 | 0.15578 | 1.00× | RSS 2325.26 MiB | 5.22% |
| Fedora CPU 最优（成员 A） | `ort-int8-t8`（ORT INT8, t=8） | 45.5266 | 0.04462 | 3.49× | RSS 670.34 MiB | 5.19% |
| WinB GPU 单条（成员 B） | `gpu-ort-cuda`（ORT CUDA FP32） | 6.5961 | 0.00646 | 24.10× | VRAM 1046.0 MB | 5.22% |
| WinB GPU 批处理（成员 B） | `batch-bucket_bs16`（长度分桶） | 1.5129 | 0.00148 | 105.05× | VRAM 2070.0 MB | 5.22% |
| WinB GPU 流式（成员 B） | `stream-short-pipeline-fixed` | 14.5108 | 0.01422 | 10.95×（TTFT 26.1 ms） | VRAM 1046.0 MB | 13.53% |

## 目录结构

```text
coa-speech-docs/
├── data/          # 模型权重与 AISHELL-1 数据出处、抽样统计与许可清单
├── discussions/   # 选题分工、解耦调整与全量日志交叉复核记录
├── figures/       # plot_results.py 绘图脚本与 7 组 PNG/PDF 实验图
├── logs/          # 30 份正式 JSON 日志、4 份 perf 计数、Roofline 探针与三机环境清单
├── notes/         # 评测口径、成员对接规范、Roofline 剖析与 AI 使用验证记录
├── report/        # 分章节 Markdown（sec1–sec6）、合稿 .md/.tex 与最终 PDF
└── scripts/       # build_report.py 报告合稿与 XeLaTeX 编译脚本
```

## 实验环境概览

| 机器 | 系统与硬件 | 归属与职责 | 环境清单 |
| :--- | :--- | :--- | :--- |
| ThinkPad X13 Gen 2a | Fedora Linux 44，AMD Ryzen 7 PRO 5850U（8C/16T，16 GiB，纯 CPU） | 成员 A：基础版 CPU 评测、`taskset` 扩展、`perf` 计数与 Roofline 分析 | [logs/env_fedora.txt](./logs/env_fedora.txt) |
| Windows B 笔记本 | Windows 11，i7-14650HX + RTX 4060 Laptop（8 GiB VRAM） | 成员 B：进阶版 GPU 后端、分桶批处理、流式流水线、单测与出图 | [logs/env_win_b.txt](./logs/env_win_b.txt) |
| Windows A 笔记本 | Windows 11，i9-14900HX + RTX 4070 Laptop（8 GiB VRAM） | 成员 A 备用机：前期环境搭通与冒烟验证 | [logs/env_win_a.txt](./logs/env_win_a.txt) |
