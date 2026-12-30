# 6. AI 工具使用与产出核验说明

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

> **[成员 B 补充位]**：成员 B 可在此补充 Windows B（GPU / 批处理 / 流式 / 绘图）环节中的 AI 使用与验证记录。
