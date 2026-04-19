from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fftpack import dct
from scipy.signal import butter, filtfilt, fftconvolve, resample_poly, stft


def _tongji_liang(arry: np.ndarray) -> tuple[float, float]:
    x = np.asarray(arry, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return 0.0, 0.0
    return float(np.mean(x)), float(np.std(x))


def _duqu_yinpin_mono(lujing: Path) -> tuple[np.ndarray, int]:
    """读取音频并转单声道 float32，返回 (归一化音频, 采样率)。"""
    lujing = Path(lujing)
    if not lujing.exists():
        raise FileNotFoundError(f"音频文件不存在: {lujing}")
    if lujing.stat().st_size == 0:
        raise ValueError(f"音频文件为空（0字节）: {lujing}")

    try:
        shengyin, caiyanglv = sf.read(str(lujing), always_2d=False)
    except Exception as e:
        raise ValueError(f"音频读取失败，文件可能损坏或编码不支持: {lujing} ({e})") from e

    # 采样率异常校验
    if not isinstance(caiyanglv, (int, float)):
        raise ValueError(f"音频采样率类型异常（{type(caiyanglv).__name__}）: {lujing}")

    caiyanglv = int(caiyanglv)
    if caiyanglv <= 0:
        raise ValueError(f"音频采样率异常（{caiyanglv}），无法处理: {lujing}")
    if caiyanglv < 1000:
        raise ValueError(f"音频采样率过低（{caiyanglv}Hz），最低需要 1000Hz: {lujing}")
    if caiyanglv > 384000:
        raise ValueError(f"音频采样率异常偏高（{caiyanglv}Hz），请确认音频是否正常: {lujing}")

    # 多声道转单声道
    if isinstance(shengyin, np.ndarray) and shengyin.ndim > 1:
        shengyin = np.mean(shengyin, axis=1)
    shengyin = np.asarray(shengyin, dtype=np.float32)

    # 空音频校验
    if shengyin.size == 0:
        raise ValueError(f"音频数据为空（0采样点）: {lujing}")
    if not np.all(np.isfinite(shengyin)):
        raise ValueError(f"音频数据包含 NaN/Inf，无法提取特征: {lujing}")

    # 归一化到 [-1, 1]
    zuida = float(np.max(np.abs(shengyin)))
    if zuida > 0:
        shengyin = shengyin / zuida

    return shengyin, caiyanglv


def _fenzhen(shengyin: np.ndarray, zhenchang: int = 1024, tiao: int = 512) -> np.ndarray:
    if shengyin.size < zhenchang:
        shengyin = np.pad(shengyin, (0, zhenchang - shengyin.size))

    zhen_shu = 1 + (len(shengyin) - zhenchang) // tiao
    idx = np.tile(np.arange(zhenchang), (zhen_shu, 1)) + np.tile(np.arange(zhen_shu) * tiao, (zhenchang, 1)).T
    return shengyin[idx]


def _guolinglv(frames: np.ndarray) -> np.ndarray:
    fuhao = np.sign(frames)
    guo = np.mean(np.abs(np.diff(fuhao, axis=1)) > 0, axis=1)
    return guo.astype(np.float32)


def _gucelv_bpm(shengyin: np.ndarray, caiyanglv: int) -> float:
    """自相关法估计心率 BPM，异常时返回默认值 72.0。"""
    if shengyin.size < 256 or caiyanglv < 500:
        return 72.0

    # 带通滤波保护：Nyquist 限制
    nyq = caiyanglv / 2.0
    low_hz = min(25.0, nyq * 0.45)
    high_hz = min(180.0, nyq * 0.95)
    if high_hz <= low_hz + 1.0:
        return 72.0

    try:
        b, a = butter(2, [low_hz / nyq, high_hz / nyq], btype="band")
        guolv = filtfilt(b, a, shengyin)
    except Exception:
        return 72.0

    baoluo = np.abs(guolv)
    baoluo = baoluo - np.mean(baoluo)

    jiangcai = max(1, caiyanglv // 250)
    baoluo_ds = baoluo[::jiangcai]
    sr_ds = caiyanglv / jiangcai

    if baoluo_ds.size < 16:
        return 72.0

    zixiangguan = fftconvolve(baoluo_ds, baoluo_ds[::-1], mode="full")[len(baoluo_ds) - 1 :]
    min_lag = int(sr_ds * 60 / 180)
    max_lag = int(sr_ds * 60 / 35)

    if max_lag >= zixiangguan.size:
        max_lag = zixiangguan.size - 1
    if min_lag >= max_lag or min_lag < 0:
        return 72.0

    ding = int(np.argmax(zixiangguan[min_lag:max_lag]) + min_lag)
    bpm = 60.0 * sr_ds / max(ding, 1)
    return float(np.clip(bpm, 35.0, 180.0))


def extract_74_features(audio_path: Path) -> tuple[np.ndarray, dict]:
    """提取 74 维音频特征 + 指标字典。音频须 >= 1s，特征维度固定 74。"""
    shengyin, caiyanglv = _duqu_yinpin_mono(audio_path)

    # 短音频校验：至少 1 秒
    zuiduan_yangbenshu = caiyanglv  # 1 秒采样点数
    if shengyin.size < zuiduan_yangbenshu:
        raise ValueError(
            f"音频时长过短（{shengyin.size / caiyanglv:.2f}s），"
            f"至少需要 1 秒（{zuiduan_yangbenshu} 采样点）"
        )
    if not np.all(np.isfinite(shengyin)):
        raise ValueError("音频数据异常（存在 NaN/Inf），无法计算 74 维特征")

    shichang = float(shengyin.shape[0] / caiyanglv)

    zhen = _fenzhen(shengyin)
    rms = np.sqrt(np.mean(np.square(zhen), axis=1) + 1e-10)
    zcr = _guolinglv(zhen)

    try:
        pinlv, _, fu = stft(shengyin, fs=caiyanglv, window="hann", nperseg=1024, noverlap=512, boundary=None)
    except Exception as e:
        raise ValueError(f"频谱计算失败（STFT）: {e}") from e

    fu = np.abs(fu).astype(np.float32) + 1e-10
    if fu.size == 0 or fu.shape[0] == 0 or fu.shape[1] == 0:
        raise ValueError("频谱计算结果为空，无法提取 74 维特征")
    gonglv = fu ** 2

    gonglv_he = np.sum(gonglv, axis=0) + 1e-10
    zhongxin_pinlv = np.sum(pinlv[:, None] * gonglv, axis=0) / gonglv_he
    pindai_kuan = np.sqrt(
        np.sum(((pinlv[:, None] - zhongxin_pinlv[None, :]) ** 2) * gonglv, axis=0) / gonglv_he
    )

    leiji_gonglv = np.cumsum(gonglv, axis=0) / gonglv_he
    roll_idx = np.argmax(leiji_gonglv >= 0.85, axis=0)
    rolloff = pinlv[roll_idx]

    flatness = np.exp(np.mean(np.log(fu), axis=0)) / (np.mean(fu, axis=0) + 1e-10)

    pinlv_junzhi = np.mean(gonglv, axis=1)
    zhu_freq = float(pinlv[int(np.argmax(pinlv_junzhi))]) if pinlv_junzhi.size else 0.0

    low_mask = (pinlv >= 20) & (pinlv < 150)
    mid_mask = (pinlv >= 150) & (pinlv < 600)
    high_mask = (pinlv >= 600) & (pinlv <= 1200)

    low_neng = float(np.mean(pinlv_junzhi[low_mask])) if np.any(low_mask) else 0.0
    mid_neng = float(np.mean(pinlv_junzhi[mid_mask])) if np.any(mid_mask) else 0.0
    high_neng = float(np.mean(pinlv_junzhi[high_mask])) if np.any(high_mask) else 0.0
    zong_neng = low_neng + mid_neng + high_neng + 1e-10

    fenpin = np.array_split(np.arange(len(pinlv)), 7)
    duibi_hang: list[np.ndarray] = []
    for bufen in fenpin:
        dai_fudu = fu[bufen, :]
        gao = np.percentile(dai_fudu, 90, axis=0)
        di = np.percentile(dai_fudu, 10, axis=0) + 1e-10
        duibi_hang.append(np.log1p(gao / di))
    duibi = np.asarray(duibi_hang, dtype=np.float32)

    log_gonglv = np.log(np.maximum(gonglv, 1e-10))
    mfcc_leisi = dct(log_gonglv, axis=0, norm="ortho")[:12, :]

    secai_yingshe = np.zeros((11, len(pinlv)), dtype=np.float32)
    for i, hz in enumerate(pinlv):
        if hz <= 0:
            continue
        midi = int(round(69 + 12 * np.log2(hz / 440.0)))
        secai_yingshe[midi % 11, i] += 1.0

    secai = secai_yingshe @ gonglv
    secai = secai / (np.sum(secai, axis=0, keepdims=True) + 1e-10)

    bpm = _gucelv_bpm(shengyin, caiyanglv)

    # ── 组装 74 维特征 ──
    tezheng: list[float] = [shichang]
    tezheng.extend(_tongji_liang(rms))
    tezheng.extend(_tongji_liang(zcr))
    tezheng.extend(_tongji_liang(zhongxin_pinlv))
    tezheng.extend(_tongji_liang(pindai_kuan))
    tezheng.extend(_tongji_liang(rolloff))
    tezheng.extend(_tongji_liang(flatness))

    for hang in duibi:
        tezheng.extend(_tongji_liang(hang))
    for hang in secai:
        tezheng.extend(_tongji_liang(hang))
    for hang in mfcc_leisi:
        tezheng.extend(_tongji_liang(hang))

    tezheng.append(float(bpm))

    arr = np.asarray(tezheng, dtype=np.float32)
    if arr.shape[0] != 74:
        raise ValueError(f"特征维度错误：期望 74，实际 {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("特征向量包含 NaN/Inf，无法用于推理")

    # ── 指标元数据 ──
    gaopin = shengyin - np.convolve(shengyin, np.ones(7, dtype=np.float32) / 7, mode="same")
    zaoyin = float(np.clip(np.std(gaopin), 0.0, 1.0))
    zhiliang = float(np.clip(1.0 - zaoyin * 1.6, 0.0, 1.0))

    lvdong_fangcha = float(np.std(np.diff(rms)))
    lvdong_guize = float(np.clip(1.0 - lvdong_fangcha * 4.0, 0.0, 1.0))

    zhibiao = {
        "duration_sec": round(shichang, 2),
        "bpm_estimate": round(float(np.clip(bpm, 35.0, 180.0)), 1),
        "quality_score": round(zhiliang, 3),
        "rhythm_regular_score": round(lvdong_guize, 3),
        "noise_db": round(float(30 * zaoyin), 1),
        "dominant_freq_hz": round(zhu_freq, 1),
        "low_band_ratio": round(low_neng / zong_neng, 3),
        "mid_band_ratio": round(mid_neng / zong_neng, 3),
        "high_band_ratio": round(high_neng / zong_neng, 3),
    }

    return arr, zhibiao


def _safe_bandpass(shengyin: np.ndarray, caiyanglv: int, low_hz: float = 20.0, high_hz: float = 700.0) -> np.ndarray:
    if shengyin.size < 16:
        return shengyin.astype(np.float32)

    nyq = caiyanglv / 2.0
    low = max(5.0, min(low_hz, nyq * 0.45))
    high = min(high_hz, nyq * 0.95)
    if high <= low + 1.0:
        return shengyin.astype(np.float32)

    try:
        b, a = butter(4, [low / nyq, high / nyq], btype="band")
        return filtfilt(b, a, shengyin).astype(np.float32)
    except Exception:
        return shengyin.astype(np.float32)


def _guiyi_robust(shengyin: np.ndarray) -> np.ndarray:
    x = np.asarray(shengyin, dtype=np.float32)
    if x.size == 0:
        return x

    zhongwei = float(np.median(x))
    iqr = float(np.percentile(x, 75) - np.percentile(x, 25))

    if iqr > 1e-6:
        out = (x - zhongwei) / iqr
    else:
        biaozhun = float(np.std(x))
        out = (x - zhongwei) / (biaozhun + 1e-6)

    return np.clip(out, -6.0, 6.0).astype(np.float32)


def _xuan_ener_window(shengyin: np.ndarray, mubiao_len: int) -> np.ndarray:
    if shengyin.size <= mubiao_len:
        return shengyin

    chuang = min(mubiao_len, max(256, mubiao_len // 2))
    he = np.ones(chuang, dtype=np.float32) / float(chuang)
    nengliang = np.convolve(np.square(shengyin).astype(np.float32), he, mode="same")

    zhongxin = int(np.argmax(nengliang))
    start = max(0, zhongxin - mubiao_len // 2)
    end = start + mubiao_len

    if end > shengyin.size:
        end = shengyin.size
        start = end - mubiao_len

    return shengyin[start:end]


def extract_cnn_inference_input(
    audio_path: Path,
    target_sr: int = 2000,
    target_length: int = 8000,
) -> np.ndarray:
    """提取 CNN 推理输入，固定长度 target_length 的 float32 向量。"""
    if int(target_sr) <= 0:
        raise ValueError(f"目标采样率异常（{target_sr}），必须为正整数")
    if int(target_length) <= 0:
        raise ValueError(f"目标输入长度异常（{target_length}），必须为正整数")

    target_sr = int(target_sr)
    target_length = int(target_length)

    shengyin, sr = _duqu_yinpin_mono(audio_path)
    zuiduan_changdu = max(32, int(sr * 0.2))
    if shengyin.size < zuiduan_changdu:
        raise ValueError(
            f"音频时长过短（{shengyin.size / sr:.3f}s），"
            f"CNN 输入至少需要 0.2 秒（{zuiduan_changdu} 采样点）"
        )

    # 重采样到目标采样率
    if sr != target_sr:
        yueshu = int(np.gcd(sr, target_sr))
        if yueshu == 0:
            raise ValueError(
                f"无法计算重采样因子：源采样率={sr}, 目标采样率={target_sr}"
            )
        up = target_sr // yueshu
        down = sr // yueshu
        if down == 0:
            raise ValueError(
                f"重采样下采样因子为 0：源采样率={sr}, 目标采样率={target_sr}, gcd={yueshu}"
            )
        try:
            shengyin = resample_poly(shengyin, up, down).astype(np.float32)
        except Exception as e:
            raise ValueError(
                f"重采样失败（{sr}Hz → {target_sr}Hz, up={up}, down={down}）：{e}"
            ) from e

    if shengyin.size == 0:
        raise ValueError("重采样后音频为空，无法构建 CNN 输入")
    if not np.all(np.isfinite(shengyin)):
        raise ValueError("重采样后音频包含 NaN/Inf，无法构建 CNN 输入")

    shengyin = shengyin - float(np.mean(shengyin))
    shengyin = _safe_bandpass(shengyin, target_sr, low_hz=20.0, high_hz=700.0)
    shengyin = _guiyi_robust(shengyin)
    shengyin = _xuan_ener_window(shengyin, mubiao_len=target_length)

    # 短音频提示：pad 前记录原始长度
    yuanshi_changdu = shengyin.size
    if yuanshi_changdu < target_length:
        shengyin = np.pad(shengyin, (0, target_length - yuanshi_changdu), mode="constant")
    elif yuanshi_changdu > target_length:
        shengyin = shengyin[:target_length]

    shuchu = np.asarray(shengyin, dtype=np.float32)
    if shuchu.shape[0] != target_length:
        raise ValueError(
            f"CNN 输入长度异常：期望 {target_length}，实际 {shuchu.shape[0]}"
        )
    if not np.all(np.isfinite(shuchu)):
        raise ValueError("CNN 输入包含 NaN/Inf，无法用于推理")
    return shuchu
