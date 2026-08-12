"""t_row 标定：用已知频率的市电光纹波反解行读出时间。

t_row = (1 / f_mains_ripple) / period_rows

电网频率备忘：
  中国全境、日本关东（东京）  50 Hz → 纹波 100 Hz
  日本关西（大阪/京都）       60 Hz → 纹波 120 Hz
  电车/地铁车厢               DC+逆变器，非电网，不可作标定源

恒定性检验（协议 v2.0 的四维）：
  V1 帧内线性   —— 单帧条纹间距均匀性（intra_frame_uniformity）
  V2 帧间稳定   —— 同灯多帧 t_row 离散（calibrate_batch 的 CV）
  V3 跨光源一致 —— 不同灯的 t_row 相对差
  V4 跨时间稳定 —— 异地/异日复测（由使用者组织数据比较）
"""
from dataclasses import dataclass

import numpy as np

from .loader import Frame, load_frame
from .profile import pick_rolling_axis, AxisAnalysis

MIN_CYCLES = 3.0          # 帧内周期数下限（协议判据）
MIN_PEAK_RATIO = 50.0     # 周期性显著度下限（低于此视为无条纹/噪声）


@dataclass
class CalibResult:
    t_row_us: float
    period_rows: float
    cycles_in_frame: float
    axis: str
    peak_ratio: float
    f_ripple_hz: float
    frame_readout_ms: float
    ok: bool
    reason: str


def calibrate_frame(frame: Frame, f_ripple_hz: float = 100.0) -> CalibResult:
    chosen, _ = pick_rolling_axis(frame.green)
    ok, reason = True, "ok"
    if chosen.cycles_in_frame < MIN_CYCLES:
        ok, reason = False, f"帧内周期数 {chosen.cycles_in_frame:.2f} < {MIN_CYCLES}（频率估计不稳）"
    if chosen.peak_ratio < MIN_PEAK_RATIO:
        ok, reason = False, f"周期性不足 peak_ratio={chosen.peak_ratio:.0f}（可能无条纹）"

    t_row_s = (1.0 / f_ripple_hz) / chosen.period_px
    return CalibResult(
        t_row_us=t_row_s * 1e6,
        period_rows=chosen.period_px,
        cycles_in_frame=chosen.cycles_in_frame,
        axis=chosen.axis,
        peak_ratio=chosen.peak_ratio,
        f_ripple_hz=f_ripple_hz,
        frame_readout_ms=chosen.n * t_row_s * 1e3,
        ok=ok,
        reason=reason,
    )


def calibrate_batch(paths: list[str], f_ripple_hz: float = 100.0):
    """V2 帧间稳定检验：多帧独立解 t_row，报告均值与变异系数。"""
    results = [calibrate_frame(load_frame(p), f_ripple_hz) for p in paths]
    vals = np.array([r.t_row_us for r in results if r.ok])
    summary = {
        "n_ok": int(len(vals)),
        "n_total": len(results),
        "t_row_us_mean": float(np.mean(vals)) if len(vals) else float("nan"),
        "t_row_us_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
        "cv_percent": float(np.std(vals, ddof=1) / np.mean(vals) * 100)
        if len(vals) > 1 else float("nan"),
    }
    return results, summary


def intra_frame_uniformity(frame: Frame, f_ripple_hz: float = 100.0) -> dict:
    """V1 帧内线性检验：把剖面分成前/中/后三段，各自解条纹周期。

    行时序若均匀，三段周期应一致（相对差 <2%）。
    """
    from .profile import analyze_axis

    chosen, _ = pick_rolling_axis(frame.green)
    s = chosen.profile
    n = len(s)
    thirds = [s[: n // 3], s[n // 3: 2 * n // 3], s[2 * n // 3:]]
    periods = []
    for seg in thirds:
        seg2d = seg[:, None]  # analyze_axis 期望 2D；构造单列
        aa = analyze_axis(seg2d, "row")
        periods.append(aa.period_px)
    periods = np.array(periods)
    spread = float((periods.max() - periods.min()) / periods.mean() * 100)
    return {
        "segment_periods_px": periods.tolist(),
        "spread_percent": spread,
        "uniform": spread < 2.0,
    }
