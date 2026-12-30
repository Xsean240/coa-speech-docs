# 实现流程、机器分工与成员对接规范（解耦版）

本文档约定两位成员的互斥模块边界、三台机器的独占分工以及确定性数据与日志契约。双方不等待对方 PR 合并即可独立完成正式实验并提交结果，最后统一汇合图表与报告。

## 1. 零阻塞并行流程

```text
统一锁定契约（无需互等）
  ├─ 确定性抽样规则：AISHELL-1 (SLR33) test 集按固定公式各取同 200 条短音频
  ├─ 日志契约冻结：exp/common.py 统一输出 logs/<machine>_<config>.json
  └─ 报告分节隔离：report/sec1..sec6 拆分为独立 .md，末期再汇总排版
          │
          ├─────────────────────────────────────────┐
          ▼                                         ▼
成员 A（独占 Fedora ThinkPad）              成员 B（独占 Windows B GPU）
  1. common.py / bench_baseline.py            1. prepare_data.py / eval_cer.py
  2. export_onnx.py / bench_ort.py            2. bench_gpu.py（FP32/FP16/ORT-CUDA）
  3. profile_hw.py / run_perf_fedora.sh       3. bench_batch.py（随机 vs 长度分桶）
  4. run_fedora_all.sh 全量采集 CPU + perf    4. bench_stream.py（分块 + 队列流水线）
  5. Roofline 分析 + AI 使用验证记录          5. test_exp_pipeline.py + run_win_all.ps1
  6. report/sec2、sec4a、sec6                 6. plot_results.py 出图 + sec1/3/4b/5
          │                                         │
          └──────────────────┬──────────────────────┘
                             ▼
                     末期汇合与终验
  互审合并剩余 PR -> 统一生成对比图 -> 合并 report/ 导出 PDF -> 核对 Public 仓库
```

## 2. 三台机器分工

| 机器 | 系统与硬件 | 归属 | 承担职责 |
| :--- | :--- | :--- | :--- |
| ThinkPad | Fedora Linux，纯 CPU（无独显） | **成员 A 100% 独占** | 基础版全部 CPU 实验（`baseline` / `ort-fp32` / `ort-int8` + 线程强扩展与 `taskset` 绑核）、`perf stat` 硬件计数、内存带宽与 Roofline 测算、Linux 一键复现验收 |
| 笔记本 B | Windows + NVIDIA GPU | **成员 B 100% 独占** | 进阶版全部 GPU 实验（PyTorch FP32/FP16、ORT-CUDA）、短音频随机/分桶批处理、流式分块与流水线、单元测试、CER 评测与全量绘图 |
| 笔记本 A | Windows + NVIDIA GPU | 成员 A 可选备用机 | 辅助开发与前期环境/冒烟验证，不作为主流程阻塞节点 |

## 3. 成员 50/50 互斥文件与任务矩阵

| 维度 | 成员 A（Fedora CPU 基础版 + 硬件剖析） | 成员 B（Windows B GPU 进阶版 + 批处理/流式 + 数据/测试/出图） |
| :--- | :--- | :--- |
| 核心仓 `SenseVoice` | `exp/common.py`、`exp/bench_baseline.py`、`exp/export_onnx.py`、`exp/bench_ort.py`、`exp/profile_hw.py`、`scripts/run_perf_fedora.sh`、`scripts/run_fedora_all.sh` | `exp/prepare_data.py`、`exp/eval_cer.py`、`exp/bench_gpu.py`、`exp/bench_batch.py`、`exp/bench_stream.py`、`tests/test_exp_pipeline.py`、`scripts/run_win_all.ps1` |
| 资料仓 `coa-speech-docs` | `logs/env_fedora.txt`、`logs/env_win_a.txt`、`logs/fedora-thinkpad_*.json`、`logs/perf_fedora_*.txt`、`notes/roofline-analysis.md`、`notes/ai-usage-log.md` | `data/DATA_SOURCES.md` 补全、`logs/env_win_b.txt`、`logs/win-b_*.json`、`figures/plot_results.py` 及汇总图表、`discussions/02-results-review.md` |
| 分章节报告 `report/` | `sec2_method.md`、`sec4a_cpu_roofline.md`、`sec6_ai.md` | `sec1_background.md`、`sec3_setup.md`、`sec4b_gpu_batch_stream.md`、`sec5_conclusion.md` |

## 4. 零同步接口与数据契约

### 4.1 确定性测试集抽样规则（AISHELL-1 / SLR33）

两位成员各自本地下载 AISHELL-1 (`SLR33`) 后，无需互传音频或等待 `prepare_data.py` 合并，按以下完全确定性规则即可得到一模一样的 200 条短音频清单：

1. 扫描 `data_aishell/wav/test/` 下所有 `.wav` 文件，仅保留同时满足以下条件的样本：
   - 在官方转写文件 `aishell_transcript_v0.8.txt` 中存在非空参考文本；
   - 音频时长满足 `1.0 <= duration_s <= 10.0`。
2. 以 `id`（文件名去掉 `.wav` 后缀）按 **ASCII 升序**排序，得到候选列表 `items`。
3. 按等步长公式固定抽取 200 条：`idx = [int(i * len(items) / 200) for i in range(200)]`。
4. 输出 UTF-8 格式 `manifest.jsonl`，每行字段固定为：

```json
{"id": "BAC009S0764W0121", "audio_path": "wav/test/S0764/BAC009S0764W0121.wav", "duration_s": 4.21, "ref_text": "甚至出现交易几乎停滞的情况"}
```

### 4.2 独立运行与冻结的 JSON 日志契约

- **不互相依赖代码产出**：成员 B 的 `bench_gpu.py`、`bench_batch.py`、`bench_stream.py` 直接基于官方发布的 `iic/SenseVoiceSmall` 与 `iic/SenseVoiceSmall-onnx` 运行，不依赖成员 A 的 `export_onnx.py` 或 `bench_ort.py`。
- **冻结结果接口**：`exp/common.py` 的 `save_bench_result()` 与 `save_transcripts()` 保持字段冻结。成员 A 日志统一命名为 `logs/fedora-thinkpad_<config>.json`，成员 B 统一命名为 `logs/win-b_<config>.json`，字段如下：

```json
{
  "machine": "fedora-thinkpad",
  "config": "ort-int8",
  "device": "cpu",
  "dtype": "int8",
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
  "e2e_latency_ms": {"mean": 143.0, "p50": 138.1, "p95": 192.0},
  "throughput_audio_s_per_s": 33.71,
  "peak_rss_mb": 642.0,
  "peak_vram_mb": null,
  "cer": 0.0312,
  "extra": {"valid_frame_ratio": 1.0, "ttft_ms": null}
}
```

### 4.3 分章节报告与 Git 协作约定

1. **分章节写作防冲突**：`coa-speech-docs/report/` 下按成员归属维护独立章节文件（`sec1` 至 `sec6`），最终合稿时再统一汇总到课程 Word/LaTeX 模板导出 PDF。
2. **账号与提交粒度**：双方在各自机器上核对本人 GitHub 对应的 `user.name` / `user.email`，保持小步、原子化提交，commit 信息简明扼要。
3. **分支与互审**：功能用 `feat/<module>`，文档与日志用 `docs/<topic>` / `logs/<topic>`；本项目不向上游 `QwenAudio/SenseVoice` 提交 PR，每完成独立模块即向本 Fork `main` 提组内 PR，由另一位成员 Review 并以 `Create a merge commit` 合并。
