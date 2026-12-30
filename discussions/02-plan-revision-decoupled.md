# 讨论记录 02：分工调整为“零同步、零冲突”模式

- 日期：2026-12-30
- 参与人：2 人（组长、组员 1）

## 1. 调整原因

按初版分工，成员 B 需要等待成员 A 合并 `export_onnx.py` 并在 Fedora 上接力跑批处理与流式日志，存在跨机账号切换与 PR 相互等待的阻塞风险。距离提交截止较近，改为按机器与模块彻底解耦的并行方案。

## 2. 核心调整决议

1. **硬件彻底独占，取消跨机接力**：
   - Fedora ThinkPad（纯 CPU）100% 由成员 A 负责，承担基础版全部 CPU 优化、`perf` 硬件计数与 Roofline 分析。
   - Windows B（NVIDIA GPU）100% 由成员 B 负责，承担进阶版 GPU 对照、批处理分桶、流式流水线、测试与汇总绘图。
   - Windows A 降级为成员 A 可选备用机，仅保留前期环境验证记录，不再阻塞主流程。
2. **锁定确定性 200 条测试集抽样规则**：
   - 双方在各自机器上对 AISHELL-1 (`SLR33`) `data_aishell/wav/test/` 筛选存在参考文本且 `1.0 <= duration_s <= 10.0` 的音频，按 `id` ASCII 升序后以 `idx = [int(i * len(items) / 200) for i in range(200)]` 抽取，确保无需等待对方脚本即可得到完全一致的样本集。
3. **冻结接口、消除代码前后置依赖**：
   - `exp/common.py` 输出 JSON 字段冻结；成员 A/B 分别写入 `logs/fedora-thinkpad_*.json` 与 `logs/win-b_*.json`。
   - 成员 B 的 GPU、批处理与流式脚本直接使用官方 `iic/SenseVoiceSmall` 与 `iic/SenseVoiceSmall-onnx`，不依赖成员 A 的导出脚本。
4. **报告目录按章节拆文件**：
   - 成员 A 维护 `report/sec2_method.md`、`sec4a_cpu_roofline.md`、`sec6_ai.md`；
   - 成员 B 维护 `report/sec1_background.md`、`sec3_setup.md`、`sec4b_gpu_batch_stream.md`、`sec5_conclusion.md`。

## 3. 生效与同步

本决议已同步更新至 `notes/workflow-and-handoff.md`、`notes/experiment-plan.md`、`README.md` 及核心仓库 `exp/README.md`，后续开发与提交均按此方案执行。
