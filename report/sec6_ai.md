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
