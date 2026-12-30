# 实现流程、机器分工与成员对接规范

本文档约定两位成员的开发边界、三台机器的使用分工以及代码与数据接口，确保两人并行推进、提交记录均衡且实验日志可直接汇总出图。

## 1. 整体实现流程

```text
阶段 0：环境与数据锁定
  ├─ 成员 A：三机环境基线检查、定义统一计时与结果写入接口 (exp/common.py)
  └─ 成员 B：AISHELL-1 抽样脚本与 manifest.jsonl、CER 评测封装 (exp/eval_cer.py)
          │
          ▼  [对接点 1：锁定 manifest.jsonl 与 JSON 日志字段]
阶段 1：核心优化并行开发（双线独立，避免代码冲突）
  ├─ 成员 A：PyTorch 基线 -> ONNX 导出/INT8 量化 -> ORT 线程与 Arena 调优 -> GPU FP16/CUDA
  └─ 成员 B：长度分桶批处理 (Bucketing) -> 流式分块与流水线 -> 回归单元测试 -> 绘图脚本
          │
          ▼  [对接点 2：各自提 PR 合并至 main，交叉 Review]
阶段 2：全量采集、复现与上游 PR
  ├─ Fedora 统一采集全套 CPU 消融数据 + perf stat 硬件计数 + 带宽/Roofline 测算
  ├─ Windows A/B 采集 GPU 对照数据并完成全流程一键复现校验
  └─ 从 upstream/main 切干净分支提交上游 PR
          │
          ▼  [对接点 3：logs/ 原始数据齐全、figures/ 出图完毕]
阶段 3：报告合写与提交检查
  └─ 按章节分工写入 report/ 并导出 PDF，核对三仓库 Public 状态与复现命令
```

## 2. 三台机器分工（重点明确 Fedora 职责）

| 机器 | 系统与硬件 | 承担角色 | 具体产出 |
| :--- | :--- | :--- | :--- |
| ThinkPad | Fedora Linux，纯 CPU（无独显） | **基础版权威评测机 + 硬件剖析机** | 1. 全套 CPU 消融基准（`baseline` / `ort-fp32` / `ort-int8` / `batch-bucket` / `stream-pipe`）<br>2. `taskset` 绑核下的线程强扩展测试（1/2/4/8 核）<br>3. `perf stat` 硬件计数（cycles、instructions、CPI、LLC-miss）<br>4. 内存带宽与 CPU 峰值算力测算（Roofline 基准）<br>5. 最终提交前的全新虚拟环境一键复现验收 |
| 笔记本 A | Windows + NVIDIA GPU | **成员 A 主力开发机 + GPU 进阶评测机** | 开发模块 A；运行 GPU `baseline`、`fp16`、`ort-cuda` 评测与显存峰值记录 |
| 笔记本 B | Windows + NVIDIA GPU | **成员 B 主力开发机 + 交叉复现机** | 开发模块 B 与单元测试；在 GPU 上交叉复现批处理/流式效果；运行绘图脚本生成图表 |

> **Fedora 协作方式**：Fedora 机器负责全部基础版 CPU 终版数据。为保证两人记录均衡，可在 Fedora 开启 SSH（或按阶段接力）：成员 A 在 Fedora 上运行并提交自己负责模块（`baseline`、`ort`、`perf`）的日志；成员 B 在合并 `batch` 与 `stream` 代码后，使用自己的 Git 身份在 Fedora 上运行并提交对应日志与 `perf` 数据。

## 3. 成员 50/50 职责与提交归属矩阵

两人在**核心仓库（`SenseVoice`）**与**资料仓库（`coa-speech-docs`）**均独立拥有模块、分支与 PR，互相 Review 后合并：

| 维度 | 成员 A（组长） | 成员 B（组员 1） |
| :--- | :--- | :--- |
| 核心代码（`SenseVoice/exp/`） | `common.py`、`bench_baseline.py`、`export_onnx.py`、`bench_ort.py`、`profile_hw.py` | `prepare_data.py`、`eval_cer.py`、`bench_batch.py`、`bench_stream.py`、`run_all.py` |
| 测试与脚本 | `scripts/run_perf_fedora.sh`、上游 PR 分支及对应单测 | `tests/test_exp_pipeline.py`（分桶还原、NumPy CTC、流式边界、CER） |
| 资料仓库（`coa-speech-docs/`） | `logs/env_fedora.txt`、`logs/env_win_a.txt`、基线与 ORT/GPU/perf 日志、`notes/roofline-analysis.md` | `data/DATA_SOURCES.md` 补全、`logs/env_win_b.txt`、批处理与流式日志、`figures/plot_results.py` 及出图、`discussions/02-results-review.md` |
| 项目报告分工 | 第 2 节（方法与架构）、第 4 节前半（总表与 Roofline/CPI）、第 6 节（AI 说明） | 第 1 节（背景与选题）、第 3 节（实验设置）、第 4 节后半（批处理/流式与图表）、第 5 节（结论） |
| 预期提交节奏 | 核心仓 8–10 commits（3–4 PR）；资料仓 6–8 commits（2–3 PR） | 核心仓 8–10 commits（3–4 PR）；资料仓 6–8 commits（2–3 PR） |

## 4. 成员间数据与代码对接契约

### 4.1 测试清单格式（`manifest.jsonl`，由成员 B 产出）

每行一条 JSON，编码 UTF-8，路径相对数据根目录：

```json
{"id": "BAC009S0764W0121", "audio_path": "wav/BAC009S0764W0121.wav", "duration_s": 4.21, "ref_text": "甚至出现交易几乎停滞的情况"}
```

### 4.2 统一评测结果格式（`logs/<machine>_<config>.json`）

成员 A 的 `exp/common.py` 提供 `save_bench_result()`，所有评测脚本均输出同结构 JSON，供成员 B 的 `figures/plot_results.py` 直接读取：

```json
{
  "machine": "fedora-thinkpad",
  "config": "ort-int8",
  "device": "cpu",
  "threads": 4,
  "batch_size": 1,
  "warmup_runs": 5,
  "repeat_runs": 3,
  "n_utterances": 200,
  "total_audio_s": 812.4,
  "e2e_time_s": 28.6,
  "infer_time_s": 24.1,
  "rtf": 0.0297,
  "latency_ms": {"mean": 120.5, "p50": 115.2, "p95": 168.4},
  "throughput_audio_s_per_s": 33.71,
  "peak_rss_mb": 642.0,
  "cer": 0.0312,
  "extra": {"valid_frame_ratio": 1.0, "ttft_ms": null}
}
```

### 4.3 Git 协作与交接规则

1. **账号核验**：两人在各自电脑及 Fedora 上提交前，确认 `git config user.name` 与 `git config user.email` 对应各自 GitHub 账号邮箱。
2. **分支命名**：功能开发用 `feat/<module>`，文档与日志用 `docs/<topic>`，向上游提交的独立修复用 `fix/<issue>`（必须基于 `upstream/main` 切出）。
3. **互审合并**：禁止直接往 `main` 大批量堆砌提交；每完成一个阶段性脚本或实验日志即提 PR，由另一位成员检查并留简短 Review 意见后合并。
4. **交接同步**：遇到接口字段调整（如 `extra` 新增指标）时，先更新本文档再改代码，避免绘图或解析脚本报错。
