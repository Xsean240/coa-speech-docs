# 3. 实验设置

## 3.1 软硬件环境

| 项目 | Fedora ThinkPad（成员 A，基础版） | Windows B 笔记本（成员 B，进阶版） |
| :--- | :--- | :--- |
| 操作系统 | Fedora Linux 44（KDE Plasma），内核 7.3.4-200.fc44.x86_64 | Windows 11 家庭中文版（NT 10.0.26300）Build 26300 |
| CPU | AMD Ryzen 7 PRO 5850U（Zen 3），8 物理核 / 16 逻辑线程，基频 1.901 GHz（睿频开启），支持 SSE4.2 / AVX / AVX2 / FMA / F16C | Intel Core i7-14650HX，16 物理核 / 24 逻辑线程 |
| 缓存 | L1d 256 KiB × 8，L1i 256 KiB × 8，L2 4 MiB × 8，L3 16 MiB | L2 24 MiB，L3 30 MiB |
| 内存 | 14.44 GiB 可用（16 GiB 物理内存，核显占用一部分），swap 8 GiB | 15.78 GiB DDR5-5600 |
| GPU | 无独显（仅集显，不参与评测，纯 CPU） | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB 显存，Compute Capability 8.9，驱动 616.56（Windows 32.0.16.1656），CUDA UMD 13.4 |
| Python 环境 | `.venv`（Python 3.12.10，uv 管理；系统 Python 3.14.11） | `.venv-win`（Python 3.12.10，uv 管理；系统 Python 3.13.9） |
| 深度学习框架 | `torch==2.16.0+cpu`、`torchaudio==2.11.1+cpu` | `torch==2.16.0+cu132`（内置 CUDA 13.2 运行时）、`torchaudio==2.11.1+cu132` |
| ONNX Runtime | `onnxruntime 1.32.0`（CPUExecutionProvider） | `onnxruntime-gpu 1.32.0`（CUDAExecutionProvider，可选 TensorRT EP 但实验未启用） |
| 关键依赖 | funasr 1.5.0、modelscope 1.40.3、onnx 1.24.0、numpy 2.5.5、librosa 1.0.1、kaldi_native_fbank 1.24.0、sentencepiece 0.2.3、soundfile 0.14.0、psutil 7.2.2、matplotlib 3.11.2 | 同左，另含 pytest 9.2.0、scipy 1.18.1、pyyaml 6.0.5；模型缓存位于 `D:\modelscope_cache` |

环境记录全文见资料仓库 `logs/env_fedora.txt` 与 `logs/env_win_b.txt`。两点与平台相关的实测注意事项：

- **CUDA EP 的 DLL 路径**：Windows 上 `onnxruntime-gpu` 的 CUDAExecutionProvider 需要先把 venv 内 CUDA 13 运行时目录（`Lib/site-packages/nvidia/cu13/bin/x86_64`、`nvidia/cudnn/bin`）前置到 `PATH` 再 `import onnxruntime`，否则会静默回退到 CPUExecutionProvider；`exp/bench_gpu.py` 的 `setup_cuda_dll_path()` 对此做了自动处理，并在建立会话后断言 `providers[0] == "CUDAExecutionProvider"`。
- **依赖版本约束**：Windows 端固定 `numpy 2.5.5`（`numpy 2.6.0` 移除了 numba 0.68.1 依赖的 `np.row_stack`，导致 librosa 导入失败）；所有脚本在 `PYTHONUTF8=1` 下运行以规避 Windows 中文编码问题。

## 3.2 模型与测试数据来源

- **模型**：ModelScope `iic/SenseVoiceSmall`（HuggingFace `FunAudioLLM/SenseVoiceSmall`），代码许可 MIT，模型权重遵循上游 `MODEL_LICENSE.md`。SenseVoice-Small 约 2.34 亿参数（FP32 权重 892.64 MiB），非自回归 SAN-M 编码器 + CTC 输出头，静态 ONNX 图（`opset=14`，动态序列长度维）在 67 帧代表长度下含 421 个 `MatMul` 与 70 个 `Conv`，单句前向约 31.29 GFLOPs（均值 85 帧下约 39.69 GFLOPs）。
- **GPU 实验用的 FP32 ONNX 模型**：官方 `iic/SenseVoiceSmall-onnx` 仅发布 INT8 量化图 `model_quant.onnx`（230.04 MiB，281 个 `MatMulInteger` 在 CUDA EP 下回退 CPU，试跑 RTF 约 0.077，无法作为 GPU 基线）。为此我们在 Windows 端按上游导出流程从官方 `iic/SenseVoiceSmall` 导出 FP32 `model.onnx`（894.18 MiB，附 `config.yaml`、`am.mvn` 与 BPE 词表）至仓库外目录 `D:\coa-speech\outputs_onnx_win`，供 `bench_gpu.py`/`bench_batch.py`/`bench_stream.py` 共用；不修改成员 A 的导出脚本，也不依赖其产物。
- **测试集**：AISHELL-1（OpenSLR SLR33，Apache-2.0），经 HuggingFace 镜像 `shenyunhang/AISHELL-1` 仅下载转写文件、命中音频与 4 条边界校验音频，存放于仓库外 `local_data/aishell1/data_aishell/`（不入 Git）。抽样规则完全确定：`test` 集共 7176 条 wav，保留有参考文本且 `1.0 <= duration_s <= 10.0` 的 7107 条候选，按 `id` ASCII 升序排序后以 `idx = [int(i * len(items) / 200) for i in range(200)]` 抽取 200 条。清单统计：总时长 **1020.286 s**，均值 **5.101 s**，范围 **2.391–9.733 s**，总参考字数 **3008**；`manifest.jsonl` SHA256 为 `32e3caa0fb989600443c074ac39e146413b92ae6ee85b946419cbedd81767c0b`（两位成员独立生成结果一致，详见 `data/DATA_SOURCES.md`）。
- **长音频流式清单**：`exp/bench_stream.py` 在首次运行 `--source long` 时由 `build_long_audio()` 确定性拼接：顺次读取 200 条短音频（16 kHz PCM_16），句间插入 0.3 s 零静音，每段目标约 60 s，共生成 10 段 `LONG00`–`LONG09`，`ref_text` 为拼接内各句参考文本直接相连；结果写入清单同级 `long/manifest.jsonl`（仓库外）。实测长清单统计：共 10 条流 `LONG00`–`LONG09`，累计使用 200 条短音频清单中的前 120 条，总时长 **616.373 s**（单条 60.512–64.314 s，均值 61.637 s），总参考字数 **1767**。

## 3.3 测法与统一口径

所有配置共享 `exp/common.py` 冻结的日志契约与计时函数，正式实验统一执行 `warmup=5`、`repeats=3`、`batch_size=1`（批处理配置按设定 `batch_size`），数据为同一份 200 条短音频清单（长音频流式配置除外）。

1. **计时口径**：
   - 计时基于 `time.perf_counter()`；GPU 配置在每次测量前后调用 `torch.cuda.synchronize()`（`now_s(device)` 封装），避免 CUDA 异步发射导致的计时失真。
   - `infer_time_s` 为纯推理时间（仅前向计算与 CTC/BPE 解码，扣除音频读取与前端特征提取时间），`e2e_time_s` 为包含音频解码与 Fbank 前端的端到端时间；`RTF = infer_time_s / total_audio_s`。流式配置的 `infer_time_s` 为各块后端推理时间之和，吞吐按端到端墙钟时间计算（`throughput_time_s = e2e_wall`）。
   - 延迟统一给出 `latency_ms` 的 `mean/p50/p95`：单条配置按单句统计；批处理按每批统计（`latency_scope = per_batch`），并另给 `extra.utt_per_s` 与 `extra.per_utt_latency_ms_mean`；流式 `latency_ms` 为单块（前端特征 + 排队 + 后端推理）延迟，`e2e_latency_ms` 为单条流总延迟。
   - 内存/显存峰值：`peak_rss_mb` 为进程峰值 RSS（psutil）；`peak_vram_mb` 对 PyTorch 配置取 `torch.cuda.max_memory_allocated()`，对 ORT-CUDA 配置取推理前后 `cudaMemGetInfo` 已用显存增量（并扣除建会话前基线，`extra.vram_method` 注明）。
2. **各配置实现要点**：
   - **PyTorch GPU**（`exp/bench_gpu.py --backend pt`）：调用 `SenseVoiceSmall.inference(data_in=..., language="zh", use_itn=True, ban_emo_unk=False)`；`fp32` 为默认精度，`fp16`/`bf16` 在推理外层包 `torch.amp.autocast("cuda", dtype=...)`（`extra.amp` 记录）。
   - **ORT-CUDA**（`bench_gpu.py --backend ort`、`bench_batch.py`、`bench_stream.py`）：`SessionOptions` 设定 `intra_op_num_threads=1`、`inter_op_num_threads=1`、`graph_optimization_level=ORT_ENABLE_ALL`；输入 `speech [B,T,560] fp32`、`speech_lengths int32`、`language=3(zh)`、`textnorm=14(withitn)`；输出 `ctc_logits` 与 `encoder_out_lens`，以纯 NumPy 贪心解码（`blank_id=0`）后经 SentencePiece 解码并用正则去除 `<|...|>` 标签；前端使用官方 `utils.frontend.WavFrontend`（含 `am.mvn` CMVN）与 `lfr_cmvn`。
   - **批处理**（`exp/bench_batch.py`）：`--order random` 以固定种子 42 打乱清单顺序，`--order bucket` 按 `(duration_s, id)` 升序排序；每批零填充到批内最长帧数 `(B, Tmax, 560)`，以真实长度数组喂入。定义 `extra.valid_frame_ratio = sum(lengths) / (B * Tmax)`；转录按原始索引还原顺序后计算 CER。梯度 `batch_size = 1/4/8/16`。
   - **流式**（`exp/bench_stream.py`）：先读入整段音频（`extra.audio_preloaded=true`，隔离磁盘 I/O），再按分块函数切块。`--chunking fixed`：窗长 `window_s=2.0 s`、无重叠等长切分；`--chunking vad`：25 ms 帧 / 10 ms 帧移 RMS 能量阈值 `-35 dB`，连续静音 ≥ 0.2 s 时在静音段中点切分，块长下限 0.5 s（过短则并入后块）、上限 5.0 s（超长则强制等分）。`--mode serial` 逐块串行执行“前端特征提取 → 后端推理”；`--mode pipeline` 由生产者线程连续提取 Fbank+LFR-CMVN 并放入有界队列 `queue.Queue(maxsize=4)`，主线程消费并执行 ORT-CUDA 推理，实现前端（CPU）与后端（GPU）重叠。`extra.ttft_ms` 为每条流首块输出时间（首块后端完成时刻 − 流起始时刻），`extra.chunk_frontend_ms`/`chunk_infer_ms`/`frontend_share` 分别记录前端与后端耗时拆分。
3. **准确率口径（微平均 CER）**：`exp/eval_cer.py` 复用 `runtime/llama.cpp/benchmarks/compute_cer.py` 的 `normalize_zh`（去 `<|...|>` 标签、仅保留 `\w` 与 CJK 字符、转大写）与 Levenshtein 编辑距离 `edist`，对 200 条（长音频为 10 条流）逐条计算编辑错误总数与参考字数之比（micro-CER = errors / characters，总参考字数 3008），并在所有配置的转录目录完整后才允许回填 JSON（缺失转录直接报错），确保日志中 `cer` 字段非空且可复现。
4. **JSON 日志契约与文件命名**：字段冻结为 `machine/config/device/dtype/threads/batch_size/warmup_runs/repeat_runs/n_utterances/total_audio_s/e2e_time_s/infer_time_s/rtf/latency_ms{mean,p50,p95}/e2e_latency_ms/throughput_audio_s_per_s/peak_rss_mb/peak_vram_mb/cer/extra`（`save_bench_result()` 追加 UTC `timestamp`）；成员 A 日志命名 `logs/fedora-thinkpad_<config>.json`，成员 B 日志命名 `logs/win-b_<config>.json`，均直接提交至资料仓库。
5. **验证与复现**：
   - 单元测试 `tests/test_exp_pipeline.py`（27 项）覆盖随机/分桶排序与输出还原、固定窗/VAD 分块边界、CER 规范化与计算、冻结 JSON 契约，以及 `logs/win-b_*.json` 实际日志的契约校验；
   - `scripts/run_fedora_all.sh --smoke`（成员 A，内置样例）与 `scripts/run_win_all.ps1 -Smoke`（成员 B，前 8 条短音频、warmup/repeats=1）分别提供两平台的端到端冒烟复现入口，全量模式即可重新生成全部正式日志；`figures/plot_results.py` 直接读取 `logs/` 原始 JSON 与 `perf` 文本生成报告全部图表。
