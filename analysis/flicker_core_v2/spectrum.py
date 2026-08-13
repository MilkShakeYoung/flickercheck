"""v2 谱分析：主峰定位（钳位插值）+ 有效性门。

修复 v1 的 BUG-2：抛物线插值缺 |delta|≤0.5 钳位。
数学上真局部极大保证 |delta|≤0.5；argmax 落在边界 bin 且非局部极大时该保证失效，
可产生任意大或负的 peak_bin → period 变负或 inf（WP1 Housing 全组失效机制）。
"""
from dataclasses import dataclass

import numpy as np

FMIN_BIN = 3            # 最低考察 bin（更低的是残余基线）
MIN_CYCLES = 3.0        # 帧内周期数下限
MIN_PEAK_RATIO = 50.0   # 周期性显著度下限


@dataclass
class Spectrum:
    peak_bin: float
    peak_ratio: float
    period_binned: float
    period_raw_rows: float
    amp_fund: float         # 基频单边幅度（DN）
    spectrum: np.ndarray
    is_true_peak: bool      # argmax 是否为真正的局部极大
    valid: bool
    reason: str

    @property
    def cycles_in_frame(self) -> float:
        return self.peak_bin


def analyze(ac: np.ndarray, fmin_bin: int = FMIN_BIN) -> Spectrum:
    n = len(ac)
    win = np.hanning(n)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * win))
    if len(sp) <= fmin_bin + 1:
        return Spectrum(np.nan, np.nan, np.nan, np.nan, np.nan, sp, False, False, "序列过短")

    k = int(np.argmax(sp[fmin_bin : len(sp) - 1])) + fmin_bin

    # 是否真正的局部极大 —— 决定插值是否可信
    is_peak = (k > 0) and (k < len(sp) - 1) and (sp[k] >= sp[k - 1]) and (sp[k] >= sp[k + 1])

    delta = 0.0
    if is_peak:
        a, b, c = sp[k - 1], sp[k], sp[k + 1]
        denom = a - 2 * b + c
        if denom != 0:
            delta = 0.5 * (a - c) / denom
        delta = float(np.clip(delta, -0.5, 0.5))      # ← BUG-2 修复：硬钳位

    kb = k + delta
    ratio = float(sp[k] / (np.median(sp[fmin_bin:]) + 1e-12))
    # hanning 窗相干增益 0.5，单边谱 ×2 → 幅度 = |X| / (n/4)
    amp = float(sp[k] / (n / 4.0))

    valid, reason = True, "ok"
    if not is_peak:
        valid, reason = False, f"主峰落在边界 bin={k} 且非局部极大（单调衰减谱=空间包络残差）"
    elif kb < MIN_CYCLES:
        valid, reason = False, f"帧内周期数 {kb:.2f} < {MIN_CYCLES}"
    elif ratio < MIN_PEAK_RATIO:
        valid, reason = False, f"周期性不足 peak_ratio={ratio:.0f} < {MIN_PEAK_RATIO}"

    return Spectrum(
        peak_bin=kb, peak_ratio=ratio,
        period_binned=n / kb if kb > 0 else np.inf,
        period_raw_rows=(n / kb) * 2 if kb > 0 else np.inf,
        amp_fund=amp, spectrum=sp, is_true_peak=is_peak,
        valid=valid, reason=reason,
    )


def noise_floor_percent(ac: np.ndarray, dc: float) -> float:
    """谱高频尾部中位数折算的等效调制底（幅度口径，与 amp_fund 一致）。"""
    n = len(ac)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * np.hanning(n))) / (n / 4.0)
    tail = sp[int(0.6 * len(sp)) :]
    return float(np.median(tail) / dc * 100) if dc > 0 else float("nan")
