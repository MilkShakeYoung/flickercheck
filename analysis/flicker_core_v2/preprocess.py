"""v2 预处理：Bayer binning、ROI 提取、频域高通去趋势。

三个步骤都是 WP1/WP2 真实翻车逼出来的必需项，不是可选优化：

1. **2×2 Bayer binning** —— 绿通道在 Bayer 阵列中隔像素分布，直接逐列平均会在
   col 轴造出 period=4.0 px 的固定伪峰（WP2 实测）。binning 后网格伪影消失。

2. **ROI** —— 灯面仅占画面 10% 时，90% 暗背景稀释信号、空间包络主导两轴，
   Mod 读数曾爆到 480%（WP2 Dyson 组）。必须只在发光区内做剖面。

3. **频域高通去趋势** —— order-3 多项式压不平镜头渐晕弧（幅度可达真信号几十倍），
   残差必落最低几个 bin，而 100–200 Hz 恰在那里 —— 这是"126 Hz / 46% PWM"
   这类假信号的来源（手电筒组，已被相位判别器判死）。
"""
from dataclasses import dataclass

import numpy as np

SAT_RAW = 3550          # 绿通道饱和判据（已减黑电平；白电平4095-黑电平528=3567）
BRIGHT_PCTL = 85        # 亮区阈值百分位
ROI_FRAC = 0.5          # 中心 ROI 占画幅比例
MIN_CYCLES_IN_ROI = 1.5 # 高通截止：保留 ROI 内至少这么多周期的成分


@dataclass
class Preprocessed:
    profile: np.ndarray     # ROI 内行剖面（binned 行）
    ac: np.ndarray          # 高通后
    n: int                  # binned 行数
    raw_rows: int           # 对应原始行数 = n*2
    dc: float
    sat_fraction: float
    roi_bbox: tuple         # (y0, y1, x0, x1) in binned coords
    valid: bool
    reason: str


def bayer_bin_green(green_or_bayer: np.ndarray, colors: np.ndarray | None = None) -> np.ndarray:
    """2×2 块内取绿通道均值 → 无 NaN、无隔像素伪影的规则网格。

    输入可以是已提取的 green（非G位为NaN）或原始 bayer+colors。
    输出 shape ≈ (H/2, W/2)，每块一个绿值。
    """
    g = green_or_bayer
    if colors is not None:
        g = np.where((colors == 1) | (colors == 3), g, np.nan)
    H, W = g.shape
    g = g[: H // 2 * 2, : W // 2 * 2]
    with np.errstate(invalid="ignore"):
        return np.nanmean(g.reshape(H // 2, 2, W // 2, 2), axis=(1, 3))


def extract_roi(gb: np.ndarray, frac: float = ROI_FRAC) -> tuple[np.ndarray, tuple]:
    """以亮区质心为中心取矩形 ROI，饱和像素置 NaN。

    注意用【画幅比例】而非亮区 bbox 比例：亮区 bbox 的 50% 可能只容 1.7 个周期，
    基频会被最低 bin 截断（WP3 实测教训）。
    """
    m = np.isfinite(gb) & (gb < SAT_RAW)
    if m.sum() < 1000:
        return None, None
    thr = np.nanpercentile(gb[m], BRIGHT_PCTL)
    ys, xs = np.where((gb >= thr) & m)
    if len(ys) < 500:
        return None, None
    cy, cx = int(ys.mean()), int(xs.mean())
    hy, hx = int(gb.shape[0] * frac / 2), int(gb.shape[1] * frac / 2)
    y0, y1 = max(cy - hy, 0), min(cy + hy, gb.shape[0])
    x0, x1 = max(cx - hx, 0), min(cx + hx, gb.shape[1])
    roi = gb[y0:y1, x0:x1].astype(float).copy()
    roi[roi >= SAT_RAW] = np.nan
    return roi, (y0, y1, x0, x1)


def highpass_detrend(s: np.ndarray, min_cycles: float = MIN_CYCLES_IN_ROI) -> np.ndarray:
    """频域高通：把低于 min_cycles/ROI 的成分置零。

    取代 order-3 多项式 —— 后者对渐晕弧的残差正好落在 100–200 Hz 所在的 bin。
    """
    n = len(s)
    F = np.fft.rfft(s - np.nanmean(s))
    cutoff = int(np.floor(min_cycles))
    F[: cutoff + 1] = 0.0
    return np.fft.irfft(F, n=n)


def preprocess(green: np.ndarray, colors: np.ndarray | None = None) -> Preprocessed:
    gb = bayer_bin_green(green, colors)
    roi, bbox = extract_roi(gb)
    if roi is None:
        return Preprocessed(None, None, 0, 0, np.nan, np.nan, None, False, "ROI 提取失败：亮区不足")

    sat = float(np.mean(~np.isfinite(roi)))
    with np.errstate(invalid="ignore"):
        s = np.nanmean(roi, axis=1)      # 沿列平均 → 行剖面（row 轴 = 卷帘方向）
    x = np.arange(len(s))
    good = np.isfinite(s)
    if good.sum() < 200:
        return Preprocessed(None, None, 0, 0, np.nan, sat, bbox, False, "有效行数不足")
    s = np.interp(x, x[good], s[good])

    dc = float(np.mean(s))
    ac = highpass_detrend(s)
    return Preprocessed(
        profile=s, ac=ac, n=len(s), raw_rows=len(s) * 2, dc=dc,
        sat_fraction=sat, roi_bbox=bbox, valid=True, reason="ok",
    )
