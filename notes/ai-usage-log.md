# AI 辅助使用与验证记录（成员 A / Fedora 端）

本文档记录项目实验与分析阶段中 AI 助手的参与环节及人工/脚本核验方式，供课程报告第 6 节汇总使用。

## 1. AI 参与环节

1. **环境配置与隔离**：在 Fedora 44 ThinkPad（系统 Python 3.14）上搭建基于 Python 3.12 的纯 CPU 虚拟环境（`.venv`），使用 PyTorch CPU 索引安装 `torch==2.16.0+cpu` 与 `torchaudio==2.11.1+cpu`，并约束后续依赖安装不覆盖 `+cpu` 版本、不引入 `onnxruntime-gpu`。
2. **测试数据抽样脚本**：依据 `notes/workflow-and-handoff.md` 约定的确定性公式，编写临时拉取脚本从 HuggingFace `shenyunhang/AISHELL-1` 仅下载 `aishell_transcript_v0.8.txt`、59 条边界时长校验音频与等步长命中的 200 条 `test` 音频，存放于仓库外部目录避免大文件进入 Git。
3. **脚本复现与问题定位**：
   - 核验 `export_onnx.py`、`bench_baseline.py`、`bench_ort.py`、`profile_hw.py`、`run_perf_fedora.sh` 与 `run_fedora_all.sh` 在 Fedora 纯 CPU 环境下的运行；
   - 为 `scripts/run_fedora_all.sh` 补充 `--smoke` 端到端冒烟入口，并更新 `exp/README.md`；
   - 定位本机 `lscpu -e` SMT 核拓扑（相邻逻辑 CPU 为同物理核兄弟线程）及 AMD Zen 3 核心 PMU 不支持传统 `LLC-loads`/`LLC-load-misses` 别名的原因。
4. **日志汇总与笔记草拟**：读取真实 JSON 与 `perf` 原始输出，调用脚本核算衍生指标（CPI、IPC、MPKI、有效 GFLOPS/GOPS）并整理 `notes/roofline-analysis.md`。

## 2. 产出验证与防幻觉核查

所有实验结论与数字均经过独立命令复验，未采用任何未经实测的估计值：

- **依赖与硬件核验**：通过 `.venv/bin/python` 直接打印 `torch.__version__`、`torch.cuda.is_available()` 与 `onnxruntime.get_available_providers()`，确认纯 CPU 后端；通过 `lscpu -e`、`/proc/sys/kernel/perf_event_paranoid` 核对硬件拓扑与计数权限。
- **`--smoke` 冒烟校验**：在正式跑 200 条之前，先对 `baseline`、`ort-fp32`、`ort-int8` 运行冒烟测试，逐项检查输出 JSON 字段与冻结契约一致，并人工核对中英文转写文本（`zh.txt`、`en.txt`）无乱码、无截断；收口前再次运行 `scripts/run_fedora_all.sh --smoke` 确认零报错。
- **准确率（CER）核验**：对 200 条正式评测产出的 `outputs_hyps/{baseline,ort-fp32,ort-int8}` 调用仓库内置 `runtime/llama.cpp/benchmarks/compute_cer.py` 核算微平均 CER（基线 5.22%、ORT FP32 5.22%、ORT INT8 5.19%，总参考字数 3008），确认 INT8 量化未引入精度退化后回填各日志 JSON。
- **硬件计数器与微基准实测**：通过 `perf stat` 采集 4 组配置真实 `cycles:u`、`instructions:u`、`cache-references:u`、`cache-misses:u` 原始日志；通过 `profile_hw.py` 实测 STREAM Copy 带宽（27.40 GB/s）及 ONNX 图权重/FLOPs；通过 OpenBLAS 2048×2048 SGEMM 微基准实测 1/2/4/8 线程与物理核绑核算力上限，交叉印证 `t=1→t=2` 几乎无加速的 SMT 现象。
- **Git 边界核查**：检查 `git status` 与文件列表，确认音频与模型权重均未进入 Git，且未修改成员 B 负责的任何文件。
