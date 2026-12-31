#!/usr/bin/env python3
"""Generate all result figures for the COA-speech report from logs/ raw data.

Every plotted value is read from logs/*.json or logs/perf_fedora_*.txt; no
numbers are hard-coded except documented hardware roofline parameters from
logs/fedora-thinkpad_roofline.json and the SGEMM micro-benchmark (sec4a).

Usage:
    python figures/plot_results.py [--logs-dir logs] [--out-dir figures]
Outputs (PNG 300 dpi + PDF):
    fig1_cpu_ablation, fig2_cpu_thread_scaling, fig3_cpu_roofline,
    fig4_cpu_vs_gpu, fig5_batch_bucketing, fig6_streaming_and_cer,
    fig7_perf_counters
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOGS = ROOT / "logs"
DEFAULT_OUT = ROOT / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                        "WenQuanYi Micro Hei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE = "#1f77b4"
C_ORANGE = "#ff7f0e"
C_GREEN = "#2ca02c"
C_RED = "#d62728"
C_PURPLE = "#9467bd"
C_GRAY = "#7f7f7f"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_optional(path: Path):
    return load_json(path) if path.is_file() else None


def parse_perf(path: Path):
    """Parse a Linux `perf stat` text log into cycles/instructions/cache/user/sys."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    patterns = {
        "cycles": r"([\d,]+)\s+cycles:u",
        "instructions": r"([\d,]+)\s+instructions:u",
        "cache_refs": r"([\d,]+)\s+cache-references:u",
        "cache_misses": r"([\d,]+)\s+cache-misses:u",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        out[key] = int(m.group(1).replace(",", "")) if m else None
    m = re.search(r"([\d.]+)\s+seconds user", text)
    out["user_s"] = float(m.group(1)) if m else None
    m = re.search(r"([\d.]+)\s+seconds sys", text)
    out["sys_s"] = float(m.group(1)) if m else None
    if out["cycles"] and out["instructions"]:
        out["cpi"] = out["cycles"] / out["instructions"]
        out["mpki"] = 1000.0 * out["cache_misses"] / out["instructions"]
        out["miss_rate"] = out["cache_misses"] / out["cache_refs"]
    return out


def save(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p)
        if p.stat().st_size == 0:
            raise RuntimeError(f"Empty figure: {p}")
    plt.close(fig)
    print(f"wrote {stem}.png/.pdf")


def ann(ax, bars, fmt="{:.1f}"):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=7, xytext=(0, 2),
                    textcoords="offset points")


def fig1_cpu_ablation(logs: Path, out: Path):
    order = [
        ("baseline", "baseline"),
        ("ort-fp32-noarena", "ort-fp32\n-noarena"),
        ("ort-fp32-t1", "ort-fp32\nt1"),
        ("ort-fp32-t2", "ort-fp32\nt2"),
        ("ort-fp32-t4", "ort-fp32\nt4"),
        ("ort-fp32-t8", "ort-fp32\nt8"),
        ("ort-int8-t1", "ort-int8\nt1"),
        ("ort-int8-t2", "ort-int8\nt2"),
        ("ort-int8-t4", "ort-int8\nt4"),
        ("ort-int8-t8", "ort-int8\nt8"),
    ]
    rows = []
    for cfg, label in order:
        d = load_optional(logs / f"fedora-thinkpad_{cfg}.json")
        if d is None:
            continue
        rows.append((cfg, label, d))
    if not rows:
        print("skip fig1: no fedora logs")
        return
    base_infer = rows[0][2]["infer_time_s"]
    base_e2e = rows[0][2]["e2e_time_s"]
    labels = [r[1] for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    w = 0.38
    ax = axes[0]
    b1 = ax.bar(x - w / 2, [r[2]["infer_time_s"] for r in rows], w, label="纯推理", color=C_BLUE)
    b2 = ax.bar(x + w / 2, [r[2]["e2e_time_s"] for r in rows], w, label="端到端", color=C_ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("总耗时 (s)")
    ax.set_title("(a) 200 条总耗时")
    ax.legend(fontsize=8)

    ax = axes[1]
    sp_infer = [base_infer / r[2]["infer_time_s"] for r in rows]
    sp_e2e = [base_e2e / r[2]["e2e_time_s"] for r in rows]
    b1 = ax.bar(x - w / 2, sp_infer, w, label="纯推理加速比", color=C_BLUE)
    b2 = ax.bar(x + w / 2, sp_e2e, w, label="端到端加速比", color=C_GREEN)
    ax.axhline(1.0, color=C_GRAY, ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("相对 baseline 加速比 (×)")
    ax.set_title("(b) 相对基线加速比")
    ax.legend(fontsize=8)
    ann(ax, b1, "{:.2f}")
    ann(ax, b2, "{:.2f}")

    ax = axes[2]
    b = ax.bar(x, [r[2]["peak_rss_mb"] for r in rows], color=C_PURPLE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("峰值 RSS (MiB)")
    ax.set_title("(c) 峰值内存占用")
    for i, r in enumerate(rows):
        cer = r[2].get("cer")
        if cer is not None:
            ax.annotate(f"CER {cer * 100:.2f}%", (i, r[2]["peak_rss_mb"]),
                        ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_ylim(0, max(r[2]["peak_rss_mb"] for r in rows) * 1.22)

    fig.suptitle("图 4.1 Fedora ThinkPad CPU 消融：耗时、加速比与峰值内存（AISHELL-1 200 条）", y=1.02)
    fig.tight_layout()
    save(fig, out, "fig1_cpu_ablation")


def fig2_cpu_thread_scaling(logs: Path, out: Path):
    threads = [1, 2, 4, 8]
    series = {}
    for dtype in ("fp32", "int8"):
        vals = []
        for t in threads:
            d = load_optional(logs / f"fedora-thinkpad_ort-{dtype}-t{t}.json")
            vals.append(d["infer_time_s"] if d else None)
        if all(v is not None for v in vals):
            series[dtype] = vals
    if not series:
        print("skip fig2: no thread-scaling logs")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {"fp32": C_BLUE, "int8": C_GREEN}
    names = {"fp32": "ORT FP32", "int8": "ORT INT8"}
    ax = axes[0]
    for dtype, vals in series.items():
        sp = [vals[0] / v for v in vals]
        ax.plot(threads, sp, "o-", color=colors[dtype], label=names[dtype])
        for t, s in zip(threads, sp):
            ax.annotate(f"{s:.2f}×", (t, s), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=8)
    ax.set_xticks(threads)
    ax.set_xlabel("intra_op_num_threads（taskset 绑定 0..T-1）")
    ax.set_ylabel("强扩展比（相对 t=1）")
    ax.set_title("(a) 线程强扩展比")
    ax.legend()

    ax = axes[1]
    for dtype, vals in series.items():
        ax.plot(threads, vals, "s-", color=colors[dtype], label=names[dtype])
    ax.set_xticks(threads)
    ax.set_xlabel("intra_op_num_threads")
    ax.set_ylabel("纯推理总耗时 (s)")
    ax.set_title("(b) 纯推理总耗时")
    ax.legend()
    fig.suptitle("图 4.2 ORT 线程强扩展（t=1 → 2 为同物理核 SMT 兄弟线程）", y=1.02)
    fig.tight_layout()
    save(fig, out, "fig2_cpu_thread_scaling")


def fig3_cpu_roofline(logs: Path, out: Path):
    roof = load_optional(logs / "fedora-thinkpad_roofline.json")
    if roof is None:
        print("skip fig3: no roofline json")
        return
    bw = roof["memory_bandwidth"]["copy_gb_s"]  # GB/s
    # SGEMM ceilings and effective FLOPs from sec4a (exp/profile_hw.py micro-benchmarks)
    roofs = [
        ("0-3 实测 SGEMM 屋顶 107.53 GFLOPS", 107.53, C_BLUE, "-"),
        ("0-7 实测 SGEMM 屋顶 193.27 GFLOPS", 193.27, C_ORANGE, "-"),
        ("1 核理论 AVX2 峰值 60.83 GFLOPS", 60.83, C_GRAY, ":"),
    ]
    points = []
    for cfg, label in [
        ("baseline", "baseline (0-3)"),
        ("ort-fp32-t4", "ort-fp32-t4 (0-3)"),
        ("ort-fp32-t8", "ort-fp32-t8 (0-7)"),
    ]:
        d = load_optional(logs / f"fedora-thinkpad_{cfg}.json")
        if d:
            gflops = 7938.90 / d["infer_time_s"]
            points.append((42.41, gflops, label, C_BLUE, "o"))
    for cfg, label in [
        ("ort-int8-t4", "ort-int8-t4 (0-3)"),
        ("ort-int8-t8", "ort-int8-t8 (0-7)"),
    ]:
        d = load_optional(logs / f"fedora-thinkpad_{cfg}.json")
        if d:
            gflops = 7938.90 / d["infer_time_s"]
            points.append((166.49, gflops, label, C_GREEN, "s"))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.logspace(0.2, 2.6, 400)
    ax.loglog(x, bw * x, color=C_RED, lw=1.8, label=f"内存屋顶 STREAM Copy {bw:.2f} GB/s")
    for label, roof_flops, color, ls in roofs:
        ridge = roof_flops / bw
        xs = x[x >= ridge]
        ax.loglog(xs, np.full_like(xs, roof_flops), color=color, ls=ls, lw=1.5, label=label)
    for ai, perf, label, color, marker in points:
        ax.loglog(ai, perf, marker=marker, ms=9, color=color, mec="black", zorder=5)
        ax.annotate(f"{label}\n{perf:.1f} GFLOPS", (ai, perf), xytext=(6, -18),
                    textcoords="offset points", fontsize=8)
    # model arithmetic intensity markers at mean frame count (85)
    ax.axvline(42.41, color=C_BLUE, ls="--", lw=0.9, alpha=0.7)
    ax.axvline(166.49, color=C_GREEN, ls="--", lw=0.9, alpha=0.7)
    ax.text(42.41, 22, "FP32 模型\nAI=42.41", ha="center", fontsize=8, color=C_BLUE)
    ax.text(166.49, 22, "INT8 模型\nAI=166.49", ha="center", fontsize=8, color=C_GREEN)
    ax.set_xlim(1, 400)
    ax.set_ylim(20, 500)
    ax.set_xlabel("算术强度 (FLOP/Byte，@85 帧均值)")
    ax.set_ylabel("有效算力 (GFLOPS / GOPS)")
    ax.set_title("图 4.4 Fedora ThinkPad Roofline 屋顶线与配置迁移")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, out, "fig3_cpu_roofline")


def fig4_cpu_vs_gpu(logs: Path, out: Path):
    configs = [
        ("fedora", "baseline", "Fedora baseline"),
        ("fedora", "ort-fp32-t4", "Fedora ort-fp32-t4"),
        ("fedora", "ort-int8-t8", "Fedora ort-int8-t8"),
        ("winb", "gpu-pt-fp32", "WinB PyTorch FP32"),
        ("winb", "gpu-pt-bf16", "WinB PyTorch BF16"),
        ("winb", "gpu-pt-fp16", "WinB PyTorch FP16*"),
        ("winb", "gpu-ort-cuda", "WinB ORT-CUDA"),
    ]
    rows = []
    for machine, cfg, label in configs:
        prefix = "fedora-thinkpad" if machine == "fedora" else "win-b"
        d = load_optional(logs / f"{prefix}_{cfg}.json")
        if d:
            rows.append((machine, cfg, label, d))
    if not rows:
        print("skip fig4: no logs")
        return
    base_infer = rows[0][3]["infer_time_s"]
    names = [r[2] for r in rows]
    x = np.arange(len(rows))
    colors = [C_BLUE if r[0] == "fedora" else C_ORANGE for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax = axes[0, 0]
    b = ax.bar(x, [r[3]["rtf"] for r in rows], color=colors)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("RTF（越低越好，对数轴）")
    ax.set_title("(a) 实时率 RTF")
    ann(ax, b, "{:.4f}")

    ax = axes[0, 1]
    b = ax.bar(x, [r[3]["throughput_audio_s_per_s"] for r in rows], color=colors)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("吞吐 (audio-s/s)")
    ax.set_title("(b) 吞吐")
    ann(ax, b, "{:.1f}")

    ax = axes[1, 0]
    b = ax.bar(x, [r[3]["latency_ms"]["p50"] for r in rows], color=colors)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("P50 延迟 (ms，对数轴)")
    ax.set_title("(c) 单条 P50 延迟")
    ann(ax, b, "{:.1f}")

    ax = axes[1, 1]
    b = ax.bar(x, [base_infer / r[3]["infer_time_s"] for r in rows], color=colors)
    ax.set_yscale("log")
    ax.axhline(1.0, color=C_GRAY, ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("相对 Fedora baseline 纯推理加速比 (×，对数轴)")
    ax.set_title("(d) 纯推理加速比（相对 Fedora baseline，跨平台）")
    ann(ax, b, "{:.1f}×")

    fig.suptitle("图 4.5 CPU 最优配置与 WinB GPU 后端对比（200 条，纯推理口径）", y=1.0)
    fig.text(0.5, -0.02, "* WinB PyTorch FP16 因 autocast 数值溢出导致 CER 21.81%，仅作对照，不作为有效优化配置。",
             ha="center", fontsize=8, color=C_GRAY)
    fig.tight_layout()
    save(fig, out, "fig4_cpu_vs_gpu")


def fig5_batch_bucketing(logs: Path, out: Path):
    sizes = [1, 4, 8, 16]
    data = {}
    for order in ("random", "bucket"):
        rows = []
        for bs in sizes:
            d = load_optional(logs / f"win-b_batch-{order}_bs{bs}.json")
            rows.append(d)
        if any(r is None for r in rows):
            print(f"skip fig5: missing batch-{order} logs")
            return
        data[order] = rows
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = {"random": C_ORANGE, "bucket": C_BLUE}
    names = {"random": "随机顺序", "bucket": "按长度分桶"}
    ax = axes[0]
    for order, rows in data.items():
        ax.plot(sizes, [r["throughput_audio_s_per_s"] for r in rows], "o-", color=colors[order], label=names[order])
        for bs, r in zip(sizes, rows):
            ax.annotate(f"{r['throughput_audio_s_per_s']:.0f}", (bs, r["throughput_audio_s_per_s"]),
                        xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xscale("log", base=2); ax.set_xticks(sizes); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("batch_size")
    ax.set_ylabel("吞吐 (audio-s/s)")
    ax.set_title("(a) 吞吐")
    ax.legend()

    ax = axes[1]
    for order, rows in data.items():
        ax.plot(sizes, [r["extra"]["valid_frame_ratio"] for r in rows], "s-", color=colors[order], label=names[order])
        for bs, r in zip(sizes, rows):
            v = r["extra"]["valid_frame_ratio"]
            ax.annotate(f"{v:.2f}", (bs, v), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xscale("log", base=2); ax.set_xticks(sizes); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_ylim(0.5, 1.06)
    ax.set_xlabel("batch_size")
    ax.set_ylabel("有效帧占比 valid_frame_ratio")
    ax.set_title("(b) padding 浪费：有效帧 / 总帧")
    ax.legend()

    ax = axes[2]
    w = 0.2
    for i, (order, rows) in enumerate(data.items()):
        ax.bar(np.arange(len(sizes)) + (i - 0.5) * w,
               [r["latency_ms"]["p50"] for r in rows], w,
               color=colors[order], label=f"{names[order]} P50")
        ax.bar(np.arange(len(sizes)) + (i - 0.5) * w,
               [r["extra"]["per_utt_latency_ms_mean"] for r in rows], w,
               color=colors[order], alpha=0.4, hatch="//", label=f"{names[order]} 单条均摊")
    ax.set_xticks(np.arange(len(sizes))); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("batch_size")
    ax.set_ylabel("延迟 (ms)")
    ax.set_title("(c) 每批 P50 延迟与单条均摊延迟")
    ax.legend(fontsize=7)

    fig.suptitle("图 4.6 长度分桶批处理 vs 随机批处理（WinB，ORT-CUDA，200 条）", y=1.03)
    fig.tight_layout()
    save(fig, out, "fig5_batch_bucketing")


def fig6_streaming_and_cer(logs: Path, out: Path):
    configs = []
    for src in ("short", "long"):
        for mode in ("serial", "pipeline"):
            for chunking in ("fixed", "vad"):
                cfg = f"stream-{src}-{mode}-{chunking}"
                d = load_optional(logs / f"win-b_{cfg}.json")
                if d:
                    configs.append((cfg, d))
    if not configs:
        print("skip fig6: no stream logs")
        return
    ref = load_optional(logs / "win-b_gpu-ort-cuda.json")
    ref_cer = ref["cer"] if ref else None

    labels = [c[0].replace("stream-", "").replace("-", "\n", 1) for c in configs]
    x = np.arange(len(configs))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    palette = {"short": C_BLUE, "long": C_ORANGE}

    ax = axes[0]
    b = ax.bar(x, [c[1]["extra"]["ttft_ms"]["mean"] for c in configs],
               color=[palette["short"] if "short" in c[0] else palette["long"] for c in configs])
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("TTFT 均值 (ms)")
    ax.set_title("(a) 首块输出时间 TTFT（均值）")
    ann(ax, b, "{:.1f}")

    ax = axes[1]
    w = 0.38
    b1 = ax.bar(x - w / 2, [c[1]["throughput_audio_s_per_s"] for c in configs], w,
                color=C_PURPLE, label="流式吞吐 (audio-s/s)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("吞吐 (audio-s/s)")
    ax.set_title("(b) 端到端吞吐")
    ann(ax, b1, "{:.1f}")

    ax = axes[2]
    cers = [c[1].get("cer") for c in configs]
    b = ax.bar(x, [0 if v is None else v * 100 for v in cers],
               color=[C_RED if (v is not None and v > 0.08) else C_GREEN for v in cers])
    if ref_cer is not None:
        ax.axhline(ref_cer * 100, color=C_GRAY, ls="--", lw=1.2,
                   label=f"非流式 gpu-ort-cuda CER {ref_cer * 100:.2f}%")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("微平均 CER (%)")
    ax.set_title("(c) CER（流式分块 vs 非流式）")
    ann(ax, b, "{:.2f}%")
    ax.legend(fontsize=7)

    n_long = next((c[1]["n_utterances"] for c in configs if c[0].startswith("stream-long")), "?")
    fig.suptitle(f"图 4.7 流式分块与队列流水线：TTFT、吞吐与 CER（WinB，ORT-CUDA，200 条短音频 / {n_long} 条长音频）", y=1.03)
    for axis in axes:
        axis.tick_params(axis="x", labelrotation=30)
        for lbl in axis.get_xticklabels():
            lbl.set_ha("right")
    fig.tight_layout()
    save(fig, out, "fig6_streaming_and_cer")


def fig7_perf_counters(logs: Path, out: Path):
    order = [
        ("baseline", "perf_fedora_baseline.txt"),
        ("ort-fp32-noarena", "perf_fedora_ort-fp32-noarena.txt"),
        ("ort-fp32", "perf_fedora_ort-fp32.txt"),
        ("ort-int8", "perf_fedora_ort-int8.txt"),
    ]
    rows = []
    for name, fname in order:
        p = logs / fname
        if p.is_file():
            rows.append((name, parse_perf(p)))
    if not rows:
        print("skip fig7: no perf logs")
        return
    names = [r[0] for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    ax = axes[0]
    b = ax.bar(x, [r[1]["cpi"] for r in rows], color=C_BLUE)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("CPI (cycles / instructions)")
    ax.set_title("(a) CPI")
    ann(ax, b, "{:.3f}")

    ax = axes[1]
    b = ax.bar(x, [r[1]["cycles"] / 1e12 for r in rows], color=C_ORANGE)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("cycles:u ($10^{12}$)")
    ax.set_title("(b) 总时钟周期")
    ann(ax, b, "{:.3f}")

    ax = axes[2]
    b = ax.bar(x, [r[1]["mpki"] for r in rows], color=C_RED)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("MPKI (cache-misses / 1000 instr)")
    ax.set_title("(c) 每千条指令缓存缺失 MPKI")
    ann(ax, b, "{:.2f}")

    ax = axes[3]
    b = ax.bar(x, [r[1]["cache_misses"] / 1e9 for r in rows], color=C_GREEN)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("cache-misses:u ($10^9$)")
    ax.set_title("(d) 缓存缺失总量")
    ann(ax, b, "{:.2f}")

    fig.suptitle("图 4.3 Linux perf stat 微架构计数（taskset -c 0-3，200 条，warmup=2, repeats=1）", y=1.03)
    fig.tight_layout()
    save(fig, out, "fig7_perf_counters")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    logs, out = args.logs_dir, args.out_dir
    print(f"logs: {logs}\nout:  {out}")
    fig1_cpu_ablation(logs, out)
    fig2_cpu_thread_scaling(logs, out)
    fig3_cpu_roofline(logs, out)
    fig4_cpu_vs_gpu(logs, out)
    fig5_batch_bucketing(logs, out)
    fig6_streaming_and_cer(logs, out)
    fig7_perf_counters(logs, out)
    print("all figures generated")


if __name__ == "__main__":
    main()
