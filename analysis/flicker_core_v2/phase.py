"""跨帧相位一致性判别器 —— 空间结构 vs 时域调制的唯一可靠判据。

物理原理：
  固定空间图样（渐晕弧、木纹、灯具几何）的相位由【行位置】决定 → 跨帧锁相
  真实时域调制（PWM）的相位由【曝光起始时刻】决定 → 跨帧随机

关键混淆项：帧间配准。固定图样在位移 Δ 下，bin k 的相位按 2πkΔ/n 旋转，
高 bin 即便是固定图样也会被抖动搅成随机。故不能只看 R 低就判时域。

── A2 修复：改用相位域直接校正，取代原来的幅度域比值判据 ──

  原判据：先由实测位移算 R_预测，再比 R_观测/R_预测。
  失效模式：R_预测很小时比值失去意义。E2-1 阳性对照（真 dim PWM）
    手抖 shift_std=220 原始行 → R_预测 掉到 0.40，而 R_观测=0.60，
    比值 >1 反而把真 PWM 判成 spatial。

  新判据：把配准引起的相位斜坡 2πkΔ_i/n **直接从相位里减掉**，
    再算离散度 R_corr：
      固定空间图样 → 补偿后完全对齐 → R_corr ≈ 1
      真时域调制   → 补偿后仍随机   → R_corr ≈ 0.886/√n
    这是同一想法的正确写法：相位域的直接校正，而非幅度域的间接推断。

判决主量是 R_corr 在【基频 + 确有信号的各次谐波】上的幅度加权平均：
真 PWM 的基频与谐波同属一个时域过程，必须全部随机；固定图样则全部锁相。
只并入 amp ≥ 3×高频底 的谐波 —— 空谐波是纯噪声，其 R 随机，
会把近正弦的固定图样（如 paper 的 bin48）误拖进灰区。

配准：两级。先在 4× 降采样的 binned 绿图上做 2-D 互相关拿稳健整数行位移
（用整幅场景，不会被条纹本身劫持），再在全分辨率剖面上于 ±8 行窗内
抛物线插值细化到亚行（保证高 bin 也够精度）。无图像输入时退化为纯 1-D。

统计功效：n 帧随机相位 E[R]≈0.886/√n，Rayleigh 临界 √(2.996/n)。
    n=3 → E[R]=0.51, 临界 1.00（不可能拒绝随机）
    n=5 → E[R]=0.40, 临界 0.77
    n=10→ E[R]=0.28, 临界 0.55
故 n<5 标 low_power，n<3 直接 inconclusive。

⚠️ 硬性前提：所有帧必须用【同一绝对 ROI】（固定坐标），不可用逐帧质心。
   pipeline.py 通过 preprocess(roi_bbox=...) 保证这一点。

铁律：Mod% 高、h/med 高、跨帧周期复现好 —— 三条都不能证明真频闪
（木纹同时满足全部三条）。只有本判别器、波形形态、参数响应能判别。
"""
from dataclasses import dataclass, field

import numpy as np

CONTROL_BINS = (1, 2)       # 配准正控 bin（低频空间包络，必定是空间的）
CONTROL_MIN = 0.80          # 正控 R_corr 下限
REG2D_SHARP_MIN = 2.0       # 2-D 互相关主峰/中位绝对值，超过即认为场景确实配上了
R_HI_FLOOR = 0.70           # spatial 判定的绝对下限
R_CRIT_CAP = 0.85           # Rayleigh 临界封顶（n=3 时临界=1，不封顶则永不可判）
R_LO_MARGIN = 0.12          # temporal 判定相对随机期望的余量
LOW_POWER_N = 5
HARMONIC_ORDERS = (1, 2, 3, 4)


@dataclass
class PhaseVerdict:
    bin_index: int
    amp_percent: float
    R_observed: float           # 未补偿的原始相位一致性
    R_corrected: float          # 配准补偿后 —— 判决量
    verdict: str                # 'spatial' | 'temporal' | 'inconclusive'


@dataclass
class PhaseResult:
    shifts_binned: np.ndarray
    shift_std_raw_rows: float
    per_bin: list
    overall: str
    reason: str
    R_combined: float = np.nan          # 基频+谐波幅度加权 R_corr（判决主量）
    R_hi: float = np.nan
    R_lo: float = np.nan
    harmonic_bins: list = field(default_factory=list)
    control_R: float = np.nan
    reg2d_sharpness: float = np.nan
    registration_ok: bool = False
    low_power: bool = False
    n_frames: int = 0


# ============================ 配准 ============================
def _coarse_shift_2d(imgs, ds: int = 4):
    """4× 降采样 binned 绿图 → 2-D 互相关。返回 (整数 binned 行位移, 最小峰锐度)。"""
    small = []
    for im in imgs:
        mu = np.nanmean(im)
        a = np.nan_to_num(im, nan=float(mu) if np.isfinite(mu) else 0.0)
        H, W = a.shape
        a = a[: H // ds * ds, : W // ds * ds].reshape(H // ds, ds, W // ds, ds).mean(axis=(1, 3))
        small.append(a - a.mean())
    ref = np.fft.rfft2(small[0])
    out, sharp = [], []
    for a in small:
        cc = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(a) * np.conj(ref), s=a.shape))
        dy = int(np.unravel_index(np.argmax(cc), cc.shape)[0]) - a.shape[0] // 2
        out.append(dy * ds)
        sharp.append(float(cc.max() / (np.median(np.abs(cc)) + 1e-12)))
    return np.array(out, dtype=float), float(np.min(sharp))


def _refine_shift_1d(profiles: np.ndarray, coarse, win: int = 8):
    """全分辨率剖面上于 coarse±win 内互相关细化到亚行。"""
    P = np.asarray(profiles, dtype=float)
    n = P.shape[1]
    F = np.fft.rfft(P[0] - P[0].mean())
    out = []
    for sig, c0 in zip(P, coarse):
        cc = np.fft.fftshift(np.fft.irfft(np.fft.rfft(sig - sig.mean()) * np.conj(F), n=n))
        center = int(np.clip(n // 2 + c0, win + 1, n - win - 2))
        lo, hi = center - win, center + win + 1
        k = lo + int(np.argmax(cc[lo:hi]))
        dk = 0.0
        if 0 < k < n - 1:
            a, b, c = cc[k - 1], cc[k], cc[k + 1]
            d = a - 2 * b + c
            dk = float(np.clip(0.5 * (a - c) / d if d != 0 else 0.0, -1, 1))
        out.append((k + dk) - n // 2)
    return np.array(out)


def measure_shifts(profiles: np.ndarray, imgs=None) -> np.ndarray:
    """帧间位移（binned 行），以第 0 帧为基准。有 imgs 时走 2-D + 1-D 两级。"""
    P = np.asarray(profiles, dtype=float)
    coarse = _coarse_shift_2d(imgs)[0] if imgs is not None else np.zeros(len(P))
    return _refine_shift_1d(P, coarse)


def circ_R(phases) -> float:
    return float(np.abs(np.mean(np.exp(1j * np.asarray(phases)))))


# ============================ 主判别 ============================
def discriminate(profiles: np.ndarray, bins: list, imgs=None) -> PhaseResult:
    """profiles: (n_frames, n_samples)，必须来自同一绝对 ROI。

    bins: 要门的 bin 列表；第一个视为基频（谐波由它推出）。
    imgs: 可选，各帧 binned 绿图，用于 2-D 配准。
    """
    P = np.asarray(profiles, dtype=float)
    nfr = len(P)
    if nfr < 3:
        return PhaseResult(np.array([]), np.nan, [], "inconclusive",
                           f"帧数 {nfr} <3，相位统计不可靠", n_frames=nfr, low_power=True)

    n = P.shape[1]
    # 无窗：加窗会在同一 bin 上引入与帧无关的相位偏置，且泄漏到邻 bin，
    # 破坏"同 bin 跨帧相位可比"这一前提。
    C = np.fft.rfft(P - P.mean(axis=1, keepdims=True), axis=1)
    nb = C.shape[1]

    shifts = measure_shifts(P, imgs)
    _, sharp2d = _coarse_shift_2d(imgs) if imgs is not None else (None, np.nan)

    def R_corr(k):
        ph = np.angle(C[:, k]) - 2 * np.pi * k * shifts / n
        return circ_R(ph)

    dcm = max(float(P.mean()), 1e-9)
    amp = np.mean(np.abs(C), axis=0) * 2 / n / dcm * 100
    hf_floor = float(np.median(amp[int(0.6 * nb):]))

    # --- 逐 bin 明细 ---
    per_bin = []
    for k in bins:
        k = int(k)
        if not (0 < k < nb):
            continue
        per_bin.append(PhaseVerdict(k, float(amp[k]), circ_R(np.angle(C[:, k])),
                                    R_corr(k), "—"))

    # --- 判决主量：基频 + 确有信号的谐波，幅度加权 ---
    k0 = int(bins[0])
    harm = [k0 * h for h in HARMONIC_ORDERS
            if 0 < k0 * h < nb and (h == 1 or amp[k0 * h] >= 3 * hf_floor)]
    w = np.array([amp[b] for b in harm], dtype=float)
    w = w / w.sum() if w.sum() > 0 else np.ones(len(harm)) / len(harm)
    R_comb = float(np.sum(w * np.array([R_corr(b) for b in harm])))

    # --- n 相关门限 ---
    r_rand = 0.886 / np.sqrt(nfr)
    R_hi = max(R_HI_FLOOR, min(float(np.sqrt(2.996 / nfr)), R_CRIT_CAP))
    R_lo = r_rand + R_LO_MARGIN / np.sqrt(len(harm))

    # --- 配准可信度 ---
    # 正控（bin1,2）低有两种成因：真配准失败，或该 bin 被强时域调制的
    # 低频泄漏灌满（E2-3/0 在 184Hz 处幅度达 78%DC）。独立证据：2-D 整幅
    # 互相关 —— 位移≈0 或主峰足够锐利，即证明帧确实配上了。
    control = float(np.mean([R_corr(b) for b in CONTROL_BINS if b < nb]))
    max_shift = float(np.max(np.abs(shifts)))
    reg_ok = bool(control >= CONTROL_MIN or max_shift <= 1.0
                  or (np.isfinite(sharp2d) and sharp2d >= REG2D_SHARP_MIN))

    # 正控**只在要下 temporal 结论时**才必需：判 spatial 时配准差只会压低
    # R_corr（保守方向，不造假阳性）；判 temporal 时必须排除"R 低是因为没对齐"。
    hs = f"R̄(bin {'+'.join(map(str, harm))})={R_comb:.3f}"
    if R_comb >= R_hi:
        overall = "spatial"
        reason = f"基频与谐波补偿后全部锁相 {hs} ≥ {R_hi:.2f} → 图样锁在场景上，否决频闪"
    elif R_comb <= R_lo:
        if reg_ok:
            overall = "temporal"
            reason = f"补偿后相位全随机 {hs} ≤ {R_lo:.2f}（随机期望 {r_rand:.2f}）"
        else:
            overall = "inconclusive"
            reason = f"{hs} 低，但配准正控 {control:.2f}<{CONTROL_MIN} 且位移非零 → 无法排除配准失败"
    else:
        overall = "inconclusive"
        reason = f"{hs} 落在 [{R_lo:.2f}, {R_hi:.2f}] 灰区（n={nfr}，功效不足）"

    for v in per_bin:
        v.verdict = ("spatial" if v.R_corrected >= R_hi
                     else "temporal" if v.R_corrected <= R_lo else "inconclusive")

    std_raw = float(np.std(shifts) * 2)
    if std_raw >= 5 and not reg_ok:
        reason += f"；⚠ 帧间位移 std={std_raw:.1f} 原始行"
    return PhaseResult(
        shifts_binned=shifts, shift_std_raw_rows=std_raw, per_bin=per_bin,
        overall=overall, reason=reason, R_combined=R_comb, R_hi=R_hi, R_lo=R_lo,
        harmonic_bins=harm, control_R=control, reg2d_sharpness=sharp2d,
        registration_ok=reg_ok, low_power=bool(nfr < LOW_POWER_N), n_frames=nfr,
    )
