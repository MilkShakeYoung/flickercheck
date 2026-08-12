"""行剖面提取与谱分析。

卷帘方向不预设：两轴分别评估周期性，取峰/中位比高者。
（已被真实数据验证必要——IMG_2953 的场景结构曾在两轴同时造出低频假峰。）
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class AxisAnalysis:
    axis: str                  # 'row'（3024 采样）或 'col'（4032 采样）
    profile: np.ndarray        # 原始剖面（逐行/逐列绿通道均值）
    ac: np.ndarray             # 去趋势后
    n: int
    peak_bin: float            # 抛物线插值后的主峰位置（bin）
    peak_ratio: float          # 主峰 / 谱中位数 —— 周期性显著度
    period_px: float           # 条纹周期（像素/行）

    @property
    def cycles_in_frame(self) -> float:
        return self.peak_bin


def _detrend(s: np.ndarray, order: int = 3) -> np.ndarray:
    x = np.arange(len(s))
    good = np.isfinite(s)
    base = np.polyval(np.polyfit(x[good], s[good], order), x)
    return s - base


def _dominant_bin(ac: np.ndarray, fmin_bin: int = 3) -> tuple[float, float]:
    """FFT 主峰（抛物线亚 bin 插值）。返回 (peak_bin, peak_ratio)。"""
    n = len(ac)
    win = np.hanning(n)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * win))
    k = int(np.argmax(sp[fmin_bin:])) + fmin_bin
    if 0 < k < len(sp) - 1:
        a, b, c = sp[k - 1], sp[k], sp[k + 1]
        denom = a - 2 * b + c
        delta = 0.5 * (a - c) / denom if denom != 0 else 0.0
    else:
        delta = 0.0
    ratio = float(sp[k] / (np.median(sp[fmin_bin:]) + 1e-12))
    return k + delta, ratio


def analyze_axis(green: np.ndarray, axis: str, detrend_order: int = 3) -> AxisAnalysis:
    a = 1 if axis == "row" else 0
    s = np.nanmean(green, axis=a)
    ac = _detrend(s, detrend_order)
    kb, ratio = _dominant_bin(ac)
    n = len(s)
    return AxisAnalysis(
        axis=axis, profile=s, ac=ac, n=n,
        peak_bin=kb, peak_ratio=ratio,
        period_px=n / kb if kb > 0 else float("inf"),
    )


def pick_rolling_axis(green: np.ndarray) -> tuple[AxisAnalysis, AxisAnalysis]:
    """返回 (选中的轴, 另一轴)。选择依据：peak_ratio 更高者。

    注意：这只是候选判定。cycles_in_frame < 3 时频率估计不稳，
    且需警惕场景结构假阳性（见 quality.py 的守门逻辑）。
    """
    row = analyze_axis(green, "row")
    col = analyze_axis(green, "col")
    return (col, row) if col.peak_ratio > row.peak_ratio else (row, col)
