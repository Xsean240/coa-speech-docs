# 模型与测试数据来源清单

为保证实验可复现且符合开源合规要求，本项目所用的模型权重与音频测试集均不直接上传至 Git 仓库，而是通过脚本按固定清单下载与抽样。

## 1. 预训练模型

| 名称 | 来源 | 版本 / 说明 | 许可协议 |
| :--- | :--- | :--- | :--- |
| SenseVoiceSmall | ModelScope `iic/SenseVoiceSmall` / HuggingFace `FunAudioLLM/SenseVoiceSmall` | 上游默认发布权重（非自回归 SAN-M + CTC） | 代码 MIT；模型权重遵循上游 `MODEL_LICENSE.md` |
| SenseVoiceSmall-onnx | ModelScope `iic/SenseVoiceSmall-onnx` | 官方导出 ONNX 与 INT8 量化图（另含本地脚本导出的对照版本） | 同上 |

## 2. 音频测试集

| 数据集 | 出处 | 选用子集与用途 | 许可协议 |
| :--- | :--- | :--- | :--- |
| SenseVoice 内置样例 | `iic/SenseVoiceSmall` 仓库 `example/` | 冒烟测试（`zh.mp3`、`en.mp3` 等，快速验证环境与输出格式） | 遵循上游仓库许可 |
| AISHELL-1 | OpenSLR SLR33 (<https://www.openslr.org/33/>)，HuggingFace 镜像 `shenyunhang/AISHELL-1` | 按确定性规则从 `test` 集抽取 200 条短音频（1.0–10.0 s，规则见 `notes/workflow-and-handoff.md` §4.1），用于延迟、吞吐与中文 CER 评测 | Apache-2.0 |
| FLEURS (`cmn_hans_cn`, 备选) | HuggingFace `google/fleurs` | 若需补充跨语种或不同长度分布样本时使用 | CC-BY-4.0 |

## 3. 复现记录（2026-12-31 补全）

- **抽样脚本**：核心仓库 `exp/prepare_data.py`（确定性规则，无随机种子，见 `notes/workflow-and-handoff.md` §4.1）。
- **数据镜像与下载方式**：HuggingFace dataset `shenyunhang/AISHELL-1`（OpenSLR SLR33 镜像）；仅下载转写文件 `data_aishell/transcript/aishell_transcript_v0.8.txt`、命中 200 条 `test` 音频与 4 条边界时长校验音频，存放于仓库外 `local_data/aishell1/data_aishell/`，音频不进入 Git。
- **抽样过程**：`test` 集共 7176 条 wav；其中存在参考文本且 `1.0 <= duration_s <= 10.0` 的候选 7107 条；按 `id` ASCII 升序排序后以 `idx = [int(i * len(items) / 200) for i in range(200)]` 抽取 200 条。
- **清单统计（200 条）**：总时长 **1020.286 s**，均值 **5.101 s**，范围 **2.391–9.733 s**，总参考字数 **3008**；与 Fedora 端（成员 A）汇总完全一致。
- **测试清单文件（`manifest.jsonl`）**：每行字段为 `id`、`audio_path`（相对 `data_aishell/`）、`duration_s`、`ref_text`，共 200 行，200 个音频文件均存在。
- **清单 SHA256**：`32e3caa0fb989600443c074ac39e146413b92ae6ee85b946419cbedd81767c0b`
