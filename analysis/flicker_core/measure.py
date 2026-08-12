"""频闪测量：频率 f、波动深度 Mod%、双标准判定。

前置条件：t_row 已标定（calibrate.py），且拍摄配置与标定时一致。

Mod 定义（GB/T 9473—2022 §6.6.1 / GB 40070—2021 附录C）：
    Mod = (A - B) / (A + B) × 100%
A、B 为一个周期内光输出最大/最小值。实现上用稳健百分位（99/1）抗噪声尖峰。

sinc 修正：每行在 T_exp 内积分 → 频域 |sinc(π f T_exp)|。
逐谐波反卷积；增益 < 0.3 的谐波标记不可恢复（近零点反解会放大噪声）。
"""
from dataclasses import dataclass

import numpy as np

from .loader import Frame
from .profile import pick_rolling_axis


@dataclass
class Measurement:
    f_hz: float
    mod_percent: float          # sinc 修正后
    mod_raw_percent: float      # 修正前
    sinc_gain: float            # 基频处增益
    axis: str
    cycles_in_frame: float
    noise_floor_percent: float
    verdict_ieee1789: str
    verdict_gbt9473: str
    warnings: list


def _sinc_gain(f_hz: float, t_exp_s: float) -> float:
    x = np.pi * f_hz * t_exp_s
    return 1.0 if x == 0 else abs(float(np.sin(x) / x))


def _noise_floor(ac: np.ndarray, dc: float) -> float:
    """谱高频尾部中位数折算的等效 Mod 底。"""
    n = len(ac)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * np.hanning(n))) / n * 4
    tail = sp[int(0.6 * len(sp)):]
    return float(np.median(tail) / dc * 100) if dc > 0 else float("nan")


def ieee1789_verdict(f: float, mod_pct: float) -> str:
    if f <= 90:
        noel, low = f * 0.01, f * 0.025
    else:
        noel, low = f * 0.0333, f * 0.08
    if mod_pct < noel:
        return f"无可见影响 NOEL（限 {noel:.1f}%）"
    if mod_pct < low:
        return f"低风险（限 {low:.1f}%）"
    return f"超出低风险区（低风险限 {low:.1f}%）"


def gbt9473_verdict(f: float, mod_pct: float) -> str:
    """GB/T 9473—2022 表2 波动深度限值。"""
    if f <= 10:
        lim = 0.1
    elif f <= 90:
        lim = f * 0.01
    elif f <= 3125:
        lim = f * 0.032          # = f × 0.08 / 2.5
    else:
        return "f > 3125 Hz：免除考核"
    return ("合格" if mod_pct <= lim else "超限") + f"（限值 {lim:.1f}%）"


def measure_frame(frame: Frame, t_row_us: float) -> Measurement:
    chosen, _ = pick_rolling_axis(frame.green)
    fs = 1e6 / t_row_us                      # 行采样率 Hz
    f_hz = chosen.peak_bin * fs / chosen.n   # 主峰频率

    dc = float(np.nanmean(chosen.profile))
    A = float(np.nanpercentile(chosen.ac, 99))
    B = float(np.nanpercentile(chosen.ac, 1))
    mod_raw = (A - B) / (2 * dc) * 100 if dc > 0 else float("nan")

    g = _sinc_gain(f_hz, frame.exposure_s)
    mod = mod_raw / g if g >= 0.3 else float("nan")

    floor = _noise_floor(chosen.ac, dc)

    warnings = []
    if chosen.cycles_in_frame < 3:
        warnings.append(f"帧内周期数 {chosen.cycles_in_frame:.1f} < 3，频率估计不稳")
    if mod_raw < 3 * floor:
        warnings.append("调制接近噪声底，读数不可信")
    if g < 0.5:
        warnings.append(f"曝光相对信号周期过长（sinc增益 {g:.2f}），高频被压制")
    if not np.isfinite(mod):
        warnings.append("接近 sinc 零点，Mod 不可反解")
    if dc < 20:
        warnings.append(f"画面过暗（DC={dc:.1f} DN），信噪比不足——请对准更亮的发光面")

    return Measurement(
        f_hz=f_hz,
        mod_percent=mod,
        mod_raw_percent=mod_raw,
        sinc_gain=g,
        axis=chosen.axis,
        cycles_in_frame=chosen.cycles_in_frame,
        noise_floor_percent=floor,
        verdict_ieee1789=ieee1789_verdict(f_hz, mod) if np.isfinite(mod) else "—",
        verdict_gbt9473=gbt9473_verdict(f_hz, mod) if np.isfinite(mod) else "—",
        warnings=warnings,
    )
