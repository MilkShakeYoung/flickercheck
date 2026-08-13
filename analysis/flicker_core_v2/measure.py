"""v2 测量：修正的 Mod 公式 + 双标准判定 + 哨兵。

BUG-1 修复（本轮最重要）：
  v1 文档写 (A−B)/(A+B)，代码却算 (A−B)/(2·DC)。两者仅在波形对称时相等。
  低占空比 PWM 下 v1 严重高估：30%占空 → 167%，10%占空 → 500%。
  这是"mod_raw 破 100%"的直接来源之一（另一来源是空间结构）。
  v2 用原始剖面的稳健百分位算标准 Michelson，物理上界 100%。

已核对的判定阈值（对话早期已核 GB/T 9473—2022 正文）：
  GB/T 9473 表2：f≤10 → 0.1%；10<f≤90 → f×0.01；90<f≤3125 → f×0.032；>3125 免除考核
  IEEE 1789：f≤90 → NOEL f×0.01, 低风险 f×0.025
              f>90 → NOEL f×0.0333, 低风险 f×0.08

sinc 修正的诚实声明：仅修基频，不做逐谐波反卷积。
  对方波各次谐波衰减不同（1/8130 s 快门下 172 Hz 方波前5奇次：0.999…0.941），
  单一增益不严格。本工况衰减 <6%，影响有限，但不得声称"逐谐波"。
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .preprocess import Preprocessed
from .spectrum import Spectrum, noise_floor_percent

SAT_WARN_FRACTION = 0.02    # 饱和率超此值告警（v1 完全没有这条）
MOD_SENTINEL_PCT = 100.5    # A1 哨兵阈值。B 夹 0 后 michelson 已在 [0,100%]，
                            # 此阈值只用于兜住真正的异常（如 A+B 近零导致的数值爆炸）。


@dataclass
class Measurement:
    f_hz: float
    mod_percent: float          # 标准 Michelson，sinc 修正后
    mod_raw_percent: float      # 修正前
    sinc_gain: float
    period_raw_rows: float
    cycles_in_frame: float
    peak_ratio: float
    noise_floor_percent: float
    sat_fraction: float
    verdict_ieee1789: str
    verdict_gbt9473: str
    warnings: list
    valid: bool
    reason: str


def parse_exposure(exif_value) -> float:
    """安全解析 EXIF 快门（BUG-5 修复：不用 eval）。"""
    s = str(exif_value).strip()
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return float("nan")


def _sinc_gain(f_hz: float, t_exp_s: float) -> float:
    x = np.pi * f_hz * t_exp_s
    return 1.0 if x == 0 else abs(float(np.sin(x) / x))


def ieee1789_verdict(f: float, mod_pct: float) -> str:
    noel, low = (f * 0.01, f * 0.025) if f <= 90 else (f * 0.0333, f * 0.08)
    if mod_pct < noel:
        return f"无可见影响 NOEL（限 {noel:.1f}%）"
    if mod_pct < low:
        return f"低风险（限 {low:.1f}%）"
    return f"超出低风险区（低风险限 {low:.1f}%）"


def gbt9473_verdict(f: float, mod_pct: float) -> str:
    if f <= 10:
        lim = 0.1
    elif f <= 90:
        lim = f * 0.01
    elif f <= 3125:
        lim = f * 0.032
    else:
        return "f > 3125 Hz：免除考核"
    return ("合格" if mod_pct <= lim else "超限") + f"（限值 {lim:.1f}%）"


def measure(pre: Preprocessed, spec: Spectrum, t_row_us: float,
            exposure_s: float) -> Measurement:
    warnings = []

    if not pre.valid:
        # A0 修复：此处原先只传 13 个参数给 14 字段的 Measurement，
        # 任何 ROI 提取失败的帧都会抛 TypeError 而不是返回 invalid 读数。
        return Measurement(
            f_hz=np.nan, mod_percent=np.nan, mod_raw_percent=np.nan, sinc_gain=np.nan,
            period_raw_rows=np.nan, cycles_in_frame=np.nan, peak_ratio=np.nan,
            noise_floor_percent=np.nan, sat_fraction=pre.sat_fraction,
            verdict_ieee1789="—", verdict_gbt9473="—",
            warnings=[pre.reason], valid=False, reason=pre.reason,
        )

    # 频率：行采样率 × (周期数/行数)。注意 period 用原始行口径。
    f_hz = 1.0 / (spec.period_raw_rows * t_row_us * 1e-6) if spec.period_raw_rows > 0 else np.nan

    # ── BUG-1 修复：标准 Michelson，取自【原始剖面】而非去趋势后 ──
    # A1 修复：先把 B 夹到 ≥0 再算。
    #   根因——深度 PWM 的暗相位坐在 0 DN 上，减黑电平后读噪声使 1 分位略为负，
    #   于是 (A−B)/(A+B) 超过 100%，把**质量最高**的真 PWM 帧判死。
    #   实测：E2-1(10帧) 100.64–100.75%、E2-3/0(5帧) 100.93–101.10%、
    #        E2-3/40(5帧) 100.99–101.14%、BACCHUS(2帧) 最高 102.90%，
    #        共 22 帧，h/med 高达 961–1561，全部是最干净的方波。
    #   夹 0 后 michelson 天然落在 [0,100%]，哨兵 100.5% 得以留给真正的异常。
    s = pre.profile
    A = float(np.percentile(s, 99))
    B_raw = float(np.percentile(s, 1))
    B = max(B_raw, 0.0)
    mod_raw = (A - B) / (A + B) * 100 if (A + B) > 0 else np.nan

    g = _sinc_gain(f_hz, exposure_s) if np.isfinite(f_hz) else np.nan
    mod = mod_raw / g if (np.isfinite(g) and g >= 0.3) else np.nan

    floor = noise_floor_percent(pre.ac, pre.dc)

    # ── 哨兵 ──
    if np.isfinite(mod_raw) and mod_raw > MOD_SENTINEL_PCT:
        warnings.append(f"⛔ Mod={mod_raw:.1f}% 超物理上限 —— 非时域纹波，读数无效")
    if B_raw < 0:
        warnings.append(f"1 分位为负（{B_raw:.1f} DN），已夹至 0 —— 暗相位触及 0 DN，"
                        "符合深度 PWM 预期；若同时 h/med 低则应怀疑黑电平标定")
    if pre.sat_fraction > SAT_WARN_FRACTION:
        warnings.append(f"⛔ 饱和率 {pre.sat_fraction*100:.1f}% —— 削顶低估 Mod，请降 ISO/缩快门")
    if not spec.valid:
        warnings.append(f"⛔ {spec.reason}")
    if np.isfinite(mod_raw) and np.isfinite(floor) and mod_raw < 3 * floor:
        warnings.append("调制接近噪声底，读数不可信")
    if np.isfinite(g) and g < 0.5:
        warnings.append(f"曝光相对信号周期过长（sinc增益 {g:.2f}），高频被压制")
    if pre.dc < 20:
        warnings.append(f"画面过暗（DC={pre.dc:.1f} DN），请对准更亮的均匀发光面")

    valid = spec.valid and np.isfinite(mod) and mod_raw <= MOD_SENTINEL_PCT
    reason = "ok" if valid else "; ".join(w.lstrip("⛔ ") for w in warnings) or "未通过有效性门"

    return Measurement(
        f_hz=f_hz, mod_percent=mod, mod_raw_percent=mod_raw, sinc_gain=g,
        period_raw_rows=spec.period_raw_rows, cycles_in_frame=spec.cycles_in_frame,
        peak_ratio=spec.peak_ratio, noise_floor_percent=floor,
        sat_fraction=pre.sat_fraction,
        verdict_ieee1789=ieee1789_verdict(f_hz, mod) if valid else "—（未通过有效性门）",
        verdict_gbt9473=gbt9473_verdict(f_hz, mod) if valid else "—（未通过有效性门）",
        warnings=warnings, valid=valid, reason=reason,
    )
