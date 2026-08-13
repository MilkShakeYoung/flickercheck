"""跨帧相位一致性判别器 —— 空间结构 vs 时域调制的唯一可靠判据。

物理原理：
  固定空间图样（渐晕弧、木纹、灯具几何）的相位由【行位置】决定 → 跨帧锁相
  真实时域调制（PWM）的相位由【曝光起始时刻】决定 → 跨帧随机

关键混淆项：帧间配准。固定图样在位移 Δ 下，bin k 的相位按 2πkΔ/n 旋转，
高 bin 即便是固定图样也会被抖动搅成随机。故不能只看 R 低就判时域。

稳健判据（本项目最有价值的可迁移结论）：
  先测帧间位移、算 R_位移预测，再与 R_观测比 ——
    R_观测 ≈ R_预测  → 固定空间图样（否决频闪）
    R_观测 ≪ R_预测  → 真时域调制

已验证：正控 R=0.999（锁相，零位移条件）；手电筒"126Hz/46%PWM"经此判死。

⚠️ 硬性前提：所有帧必须用【同一绝对 ROI】（固定坐标），不可用逐帧质心。
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class PhaseVerdict:
    bin_index: int
    amp_percent: float
    R_observed: float
    R_predicted: float
    verdict: str            # 'spatial' | 'temporal' | 'inconclusive'


@dataclass
class PhaseResult:
    shifts_binned: np.ndarray
    shift_std_raw_rows: float
    per_bin: list
    overall: str
    reason: str


def measure_shifts(profiles: np.ndarray) -> np.ndarray:
    """互相关测帧间位移（binned 行），以第 0 帧为基准。"""
    n = profiles.shape[1]
    ref = profiles[0] - profiles[0].mean()
    shifts = [0.0]
    for k in range(1, len(profiles)):
        cur = profiles[k] - profiles[k].mean()
        cc = np.correlate(cur, ref, "full")
        shifts.append(float(np.argmax(cc) - (n - 1)))
    return np.array(shifts)


def discriminate(profiles: np.ndarray, bins: list[int],
                 r_ratio_temporal: float = 0.5,
                 r_spatial: float = 0.85) -> PhaseResult:
    """profiles: (n_frames, n_samples)，必须来自同一绝对 ROI。

    判据：
      R_obs > r_spatial × R_pred            → spatial（锁相到位移能解释的程度）
      R_obs < r_ratio_temporal × R_pred     → temporal（随机超出位移可解释范围）
      其余                                   → inconclusive
    """
    if len(profiles) < 3:
        return PhaseResult(np.array([]), np.nan, [], "inconclusive", "帧数 <3，相位统计不可靠")

    n = profiles.shape[1]
    shifts = measure_shifts(profiles)
    F = np.array([np.fft.rfft((p - p.mean()) * np.hanning(n)) for p in profiles])
    amp = np.abs(F).mean(axis=0) / (n / 4.0)
    dc = float(np.mean([p.mean() for p in profiles]))

    out = []
    for k in bins:
        if k >= F.shape[1]:
            continue
        ph = np.angle(F[:, k])
        R_obs = float(np.abs(np.exp(1j * ph).mean()))
        ph_pred = -2 * np.pi * k * shifts / n
        R_pred = float(np.abs(np.exp(1j * ph_pred).mean()))
        if R_obs > r_spatial * R_pred:
            v = "spatial"
        elif R_obs < r_ratio_temporal * R_pred:
            v = "temporal"
        else:
            v = "inconclusive"
        out.append(PhaseVerdict(k, float(amp[k] / dc * 100) if dc > 0 else np.nan,
                                R_obs, R_pred, v))

    verdicts = [o.verdict for o in out]
    if "temporal" in verdicts:
        overall = "temporal"
    elif verdicts and all(v == "spatial" for v in verdicts):
        overall = "spatial"
    else:
        overall = "inconclusive"

    std_raw = float(np.std(shifts) * 2)
    reason = "ok" if std_raw < 5 else f"⚠ 帧间位移 std={std_raw:.1f} 原始行，高 bin 判据可靠性下降"
    return PhaseResult(shifts, std_raw, out, overall, reason)
