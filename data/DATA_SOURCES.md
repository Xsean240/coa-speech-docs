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
| AISHELL-1 | OpenSLR SLR33 (<https://www.openslr.org/33/>) | 从 `test` 集合按固定随机种子抽取短音频子集（1–10 s），用于延迟、吞吐与中文 CER 评测 | Apache-2.0 |
| FLEURS (`cmn_hans_cn`, 备选) | HuggingFace `google/fleurs` | 若需补充跨语种或不同长度分布样本时使用 | CC-BY-4.0 |

## 3. 复现记录（待数据下载后补全）

- 抽样脚本与固定随机种子：见核心仓库 `exp/` 目录
- 测试清单文件（`manifest.jsonl`）：记录音频相对路径、时长（秒）与参考文本
- 数据集版本号与清单 SHA256：待首轮抽样完成后补充于此处
