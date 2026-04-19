from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf


matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 尽量使用常见中文字体，避免图中中文标签乱码
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False


# ── 中文映射（axes 标签用） ──
_axes_zh = {"time": "时间（秒）", "freq": "频率（Hz）"}

# 近静音判定阈值（RMS 归一化后）
_jingyin_rms_menxian = 0.005


def _shengcheng_kongbai_tu(output_path: Path) -> None:
    """音频信号过弱时生成兜底提示图，避免空白感。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4), dpi=120, facecolor="#0f172a")
    ax.set_facecolor("#0f172a")
    ax.text(
        0.5, 0.5,
        "信号过弱，无法生成有效频谱图\n请检查录音质量后重新分析",
        transform=ax.transAxes, ha="center", va="center",
        fontsize=16, color="#94a3b8", fontfamily="sans-serif",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.savefig(output_path, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)


def shengcheng_pinpu_tu(audio_path: Path, output_path: Path) -> None:
    yinpin, caiyanglv = sf.read(str(audio_path), always_2d=False)
    if isinstance(yinpin, np.ndarray) and yinpin.ndim > 1:
        yinpin = np.mean(yinpin, axis=1)

    yinpin = np.asarray(yinpin, dtype=np.float32)
    if yinpin.size == 0:
        _shengcheng_kongbai_tu(output_path)
        return

    # 去掉直流分量，避免低频偏置导致频谱对比度发灰
    yinpin = yinpin - float(np.mean(yinpin))

    # ── 归一化 ──
    zuida = float(np.max(np.abs(yinpin)))
    if zuida > 0:
        yinpin = yinpin / zuida

    # ── 近静音检测 ──
    rms = float(np.sqrt(np.mean(yinpin ** 2)))
    if rms < _jingyin_rms_menxian:
        _shengcheng_kongbai_tu(output_path)
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4), dpi=120, facecolor="#0f172a")
    ax.set_facecolor("#0f172a")

    # 频谱图
    spectrum, freqs, tings, img = ax.specgram(
        yinpin,
        Fs=caiyanglv,
        NFFT=1024,
        noverlap=768,
        cmap="magma",
        scale="dB",
        mode="psd",
    )

    # 根据当前样本自适应对比度，避免“整图泛白”或“整图发黑”
    gonglv_db = 10.0 * np.log10(np.maximum(spectrum, 1e-12))
    p10 = float(np.percentile(gonglv_db, 10))
    p98 = float(np.percentile(gonglv_db, 98))
    if p98 - p10 < 6:
        p10 -= 8
        p98 += 3
    img.set_clim(p10, p98)

    pinlv_shangxian = min(1200, caiyanglv / 2)
    ax.set_ylim(0, pinlv_shangxian)
    ax.set_xlabel(_axes_zh["time"], color="#cbd5e1", fontsize=11)
    ax.set_ylabel(_axes_zh["freq"], color="#cbd5e1", fontsize=11)
    ax.tick_params(colors="#64748b", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    # ── 色条 ──
    cbar = fig.colorbar(img, ax=ax, pad=0.02, fraction=0.03)
    cbar.set_label("功率谱密度 (dB)", color="#cbd5e1", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#64748b", labelcolor="#94a3b8", labelsize=8)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)


generate_spectrogram_image = shengcheng_pinpu_tu
