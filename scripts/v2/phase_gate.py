"""相位判别器（v2 强制前置门，A2）。

原理
----
把同一组多帧放在**同一 ROI、同一起始行**上取 row 剖面，在 v2 报出 f 的那个
FFT bin 上比较跨帧相位：

  · 固定空间图样（木纹、渐晕弧、屏幕点阵、织物纹理、灯罩结构）
      图样锁在场景上，帧间只差一个手抖配准位移 Δ_i。
      bin k 上相位差恰为 2πkΔ_i/n —— **把它减掉，相位就完全对齐**。
      → R_corr ≈ 1

  · 真时域调制（PWM / 市电纹波）
      快门与光源自由振荡，帧起始相位由二者拍频决定，与场景位移无关。
      减掉配准项后相位仍散开。
      → R_corr ≈ 0.886/√n（随机游走期望）

判决量是 **配准补偿后的相位一致性 R_corr**，不是原始 R。
（初版用 R_obs/R_pred 比值近似这件事，在手抖大时会失效：E2-1 阳性对照
  shift_std=220 行、R_pred 掉到 0.40，比值 >1 反而把真 PWM 判成 spatial。
  R_corr 是同一想法的正确写法。）

配准
----
两级：先在 4× 降采样的 binned 绿图上做 2-D 互相关拿稳健整数行位移，
再在全分辨率剖面上于 ±8 行窗内做抛物线插值细化到亚行。
2-D 一级用整幅场景，不会被条纹本身劫持；细化一级保证高 bin 也够精度。

配准正控（bin 1–2）
-------------------
低频空间包络（渐晕、灯罩形状）必定是空间的，补偿后 R_corr 应 ≈1。
若正控 < 0.80，说明配准失败或场景在动 → gate_reliable=False，
本组一律判 undetermined（前置门照样拦读数，但不冒充结论）。

统计功效
--------
n 帧随机相位：E[R] ≈ 0.886/√n；Rayleigh 临界 R_crit(p=.05)=√(2.996/n)。
    n=3 → E[R]=0.51, R_crit=1.00（不可能拒绝随机）
    n=5 → E[R]=0.40, R_crit=0.77
    n=10→ E[R]=0.28, R_crit=0.55
故 n<5 标 low_power=True，报告中按"存疑"处理。

铁律
----
Mod% 高、h/med 高、跨帧周期复现好 —— 三条都不能证明真频闪（木纹同时满足）。
只有本判别器（相位一致性）、波形形态、参数响应能判别。
"""
import numpy as np

from .kernel import T_ROW_US, gsafe

CONTROL_BINS = (1, 2)      # 配准正控 bin（低频空间包络）
CONTROL_MIN = 0.80         # 正控 R_corr 下限，低于此 → 门不可信
R_HI_FLOOR = 0.70          # spatial 判定的绝对下限
R_CRIT_CAP = 0.85          # R_crit 上限（n=3 时 R_crit=1，需封顶）
R_LO_MARGIN = 0.12         # temporal 判定相对随机期望的余量
LOW_POWER_N = 5
REG2D_SHARP_MIN = 2.0       # 2-D 互相关主峰/中位绝对值，超过即认为场景确实配上了
                            # （本数据集 43 组全部 ≥1.6，故配准从不是限制因素；
                            #   残留的 undetermined 全部来自统计功效不足，见报告）


def dominant_int(ac, fmin_bin=3):
    """整数主峰 bin（**不做抛物线插值**）。

    ⚠ 已知缺陷（重算中发现，未就地修复，见报告 §缺陷登记 D1）：
      共享内核 dominant() 与冻结 profile._dominant_bin() 的抛物线插值
      delta = 0.5(a-c)/(a-2b+c) 没有夹取。谱平坦（噪声主导、h/med≈1）时分母趋零，
      delta 可达数十 bin，插值后 cyc 会跌破 fmin_bin 甚至变负
      —— v1 在 03_dyson/3a/40 上因此报出 cyc=-11.3、f=-195Hz。
    相位门必须落在一个**合法**的 bin 上，故门内一律用整数 argmax，
    不继承该插值。测量列（v1/v2 的 f、cyc）保持原口径不动，以便如实对拍。
    """
    n = len(ac)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * np.hanning(n)))
    return int(np.argmax(sp[fmin_bin:])) + fmin_bin


def circ_R(phases):
    z = np.exp(1j * np.asarray(phases))
    return float(np.abs(np.mean(z)))


def rayleigh_p(phases):
    n = len(phases)
    return float(np.exp(-n * circ_R(phases) ** 2))


# ============================ 配准 ============================
def _coarse_shift_2d(imgs, ds=4):
    """4× 降采样 binned 绿图 → 2-D 互相关，返回相对帧0的整数 binned 行位移。"""
    small = []
    for im in imgs:
        a = np.nan_to_num(im, nan=float(np.nanmean(im)) if np.isfinite(np.nanmean(im)) else 0.0)
        H, W = a.shape
        a = a[:H // ds * ds, :W // ds * ds].reshape(H // ds, ds, W // ds, ds).mean(axis=(1, 3))
        small.append(a - a.mean())
    ref = np.fft.rfft2(small[0])
    out, sharp = [], []
    for a in small:
        cc = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(a) * np.conj(ref), s=a.shape))
        dy = int(np.unravel_index(np.argmax(cc), cc.shape)[0]) - a.shape[0] // 2
        out.append(dy * ds)
        # 峰锐度：2-D 互相关主峰 / 全场中位绝对值。峰尖锐 = 场景确实配上了。
        sharp.append(float(cc.max() / (np.median(np.abs(cc)) + 1e-12)))
    return np.array(out, dtype=float), float(np.min(sharp))


def _refine_shift_1d(profiles, coarse, win=8):
    """全分辨率剖面上于 coarse±win 内互相关细化到亚行。"""
    P = np.asarray(profiles)
    n = P.shape[1]
    ref = P[0] - P[0].mean()
    F = np.fft.rfft(ref)
    out = []
    for sig, c0 in zip(P, coarse):
        cc = np.fft.fftshift(np.fft.irfft(np.fft.rfft(sig - sig.mean()) * np.conj(F), n=n))
        center = int(np.clip(n // 2 + c0, win + 1, n - win - 2))
        lo, hi = center - win, center + win + 1
        k = lo + int(np.argmax(cc[lo:hi]))
        if 0 < k < n - 1:
            a, b, c = cc[k - 1], cc[k], cc[k + 1]
            d = a - 2 * b + c
            dk = 0.5 * (a - c) / d if d != 0 else 0.0
            dk = float(np.clip(dk, -1, 1))
        else:
            dk = 0.0
        out.append((k + dk) - n // 2)
    return np.array(out)


def _shift_from_phase_slope(C, n, k=2):
    """备用估计：直接由低频 bin 的相位差反解位移（envelope 为刚性平移时精确）。"""
    dphi = np.angle(C[:, k]) - np.angle(C[0, k])
    dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
    return -dphi * n / (2 * np.pi * k)


# ============================ 主判别 ============================
def phase_gate(profiles, gate_bin, imgs=None, t_row_us=T_ROW_US):
    """组级相位判别。

    profiles : (n_frames, n_binned) —— 必须同一 ROI / 同一起始行
    gate_bin : 要门的 FFT bin（= v2 主峰整数 argmax）
    imgs     : 可选，各帧 binned 绿图（供 2-D 配准）；缺省则退化为 1-D 配准
    """
    P = np.asarray(profiles, dtype=np.float64)
    nfr, n = P.shape
    C = np.fft.rfft(P - P.mean(axis=1, keepdims=True), axis=1)   # 无窗，同 bin 跨帧可比
    nb = C.shape[1]
    k = int(max(1, min(round(gate_bin), nb - 1)))

    def R_corr(bin_k, shifts):
        """减掉配准相位斜坡后的跨帧一致性。"""
        ph = np.angle(C[:, bin_k]) - 2 * np.pi * bin_k * np.asarray(shifts) / n
        return circ_R(ph), ph

    # --- 三种位移估计，用配准正控（bin1,2）选优 ---
    coarse, reg2d_sharp = _coarse_shift_2d(imgs) if imgs is not None else (np.zeros(nfr), 0.0)
    cands = {
        "2d+1d": _refine_shift_1d(P, coarse),
        "1d_only": _refine_shift_1d(P, np.zeros(nfr), win=n // 2 - 2),
        "phase_slope": _shift_from_phase_slope(C, n, k=2),
        "none": np.zeros(nfr),
    }

    def control_score(shifts):
        return float(np.mean([R_corr(b, shifts)[0] for b in CONTROL_BINS]))

    reg_method = max(cands, key=lambda m: control_score(cands[m]))
    shifts = cands[reg_method]
    control = control_score(shifts)

    r_corr, ph_corr = R_corr(k, shifts)
    r_raw = circ_R(np.angle(C[:, k]))
    k2 = int(min(2 * k, nb - 1))
    r_corr_h2 = R_corr(k2, shifts)[0]

    dcm = max(float(P.mean()), 1e-9)
    amp = np.mean(np.abs(C), axis=0) * 2 / n / dcm * 100
    hf_floor = float(np.median(amp[int(0.6 * nb):]))

    # --- 谐波合并统计量（判决主量）---
    # 物理约束：真 PWM 的基频与各次谐波是同一个时域过程，**全都**必须相位随机；
    # 固定空间图样则全都锁相。取 {k,2k,3k} 的平均 R_corr，等效样本量 ×3，
    # 把 n=3–5 组从"随机期望 0.4–0.5"的灰区里拉出来。
    # 只并入**确有信号**的谐波（amp ≥ 3×高频底）：空谐波是纯噪声，
    # 其 R 随机，会把近正弦的固定图样（如 paper 的 bin48）误拖进灰区。
    harm = [b for b in (k, 2 * k, 3 * k, 4 * k)
            if b < nb and (b == k or amp[b] >= 3 * hf_floor)]
    w = np.array([amp[b] for b in harm], dtype=float)
    w = w / w.sum() if w.sum() > 0 else np.ones(len(harm)) / len(harm)
    r_multi = float(np.sum(w * np.array([R_corr(b, shifts)[0] for b in harm])))

    # --- n 相关门限 ---
    r_rand = 0.886 / np.sqrt(nfr)
    r_crit = float(np.sqrt(2.996 / nfr))
    R_HI = max(R_HI_FLOOR, min(r_crit, R_CRIT_CAP))
    R_LO = r_rand + R_LO_MARGIN      # 谐波合并后按 n_harm 收紧，见下

    # --- 配准可信度 ---
    # 正控（bin1,2）低有两种成因：真配准失败，或该 bin 本身幅度太小而 R 无意义。
    # 二者可由独立证据分开：2-D 图像互相关给出的位移若 ≈0，帧本就对齐。
    # 正控（bin1,2）低有两种成因：真配准失败，或该 bin 被强时域调制污染
    # （深度 PWM 的低频泄漏会灌满 bin1-2，E2-3/0 在 184Hz 处幅度达 78%DC）。
    # 独立证据：2-D 整幅图像互相关。位移≈0，或主峰足够锐利，即证明帧确实配上了。
    max_shift = float(np.max(np.abs(shifts)))
    reg_ok = bool(control >= CONTROL_MIN or max_shift <= 1.0
                  or reg2d_sharp >= REG2D_SHARP_MIN)

    # 正控**只在要下 temporal 结论时**才必需：
    #   判 spatial 时配准差只会压低 R_corr，属保守方向，不会造假阳性；
    #   判 temporal 时必须排除"R_corr 低是因为没对齐"。
    R_LO = r_rand + R_LO_MARGIN / np.sqrt(len(harm))   # 合并 n_harm 个谐波，方差 ↓
    hs = f"R̄(bin {'+'.join(str(b) for b in harm)})={r_multi:.2f}"
    if nfr < 3:
        verdict, why = "undetermined", f"仅 {nfr} 帧，跨帧相位统计无意义（需 ≥3，推荐 ≥10）"
    elif r_multi >= R_HI:
        verdict, why = "spatial", f"基频与谐波补偿后全部锁相 {hs} ≥ {R_HI:.2f} → 图样锁在场景上"
    elif r_multi <= R_LO:
        if reg_ok:
            verdict, why = "temporal", (f"基频与谐波补偿后相位全随机 {hs} ≤ {R_LO:.2f}"
                                        f"（随机期望 {r_rand:.2f}）")
        else:
            verdict, why = "undetermined", (f"{hs} 低，但配准正控 {control:.2f}"
                                            f"<{CONTROL_MIN} 且位移非零 → 无法排除配准失败")
    else:
        verdict, why = "undetermined", f"{hs} 落在 [{R_LO:.2f}, {R_HI:.2f}] 灰区"
    reliable = bool(reg_ok or verdict == "spatial")

    def bin2f(b):
        return b / (n * 2 * t_row_us * 1e-6)

    # --- 空间图样之下是否还藏着真时域分量？ ---
    # 主峰判 spatial 不等于"这盏灯不闪"。逐 bin 找：相位随机(R_corr≤R_LO)
    # 且幅度显著(≥0.5%DC 且 ≥ 高频噪声底 3×)的 bin —— 这些才是真频闪候选。
    temporal_bins = []
    for b in range(1, min(nb, 200)):
        rb = R_corr(b, shifts)[0]
        if rb <= R_LO and amp[b] >= max(0.5, 3 * hf_floor):
            temporal_bins.append(dict(bin=b, f_hz=gsafe(bin2f(b)),
                                      R_corr=gsafe(rb), amp_pct=gsafe(amp[b])))
    temporal_bins.sort(key=lambda d: -(d["amp_pct"] or 0))

    return dict(
        temporal_candidate_bins=temporal_bins[:8],
        hf_amp_floor_pct=gsafe(hf_floor),
        n_frames=nfr, gate_bin=k, gate_f_hz=gsafe(bin2f(k)),
        verdict=verdict, why=why,
        R_corr_multi=gsafe(r_multi), harmonic_bins=harm,
        harmonic_amp_pct=[gsafe(amp[b]) for b in harm],
        R_corr=gsafe(r_corr), R_raw=gsafe(r_raw), R_corr_h2=gsafe(r_corr_h2),
        R_hi=gsafe(R_HI), R_lo=gsafe(R_LO), R_rand_expect=gsafe(r_rand), R_crit_p05=gsafe(r_crit),
        rayleigh_p_corr=gsafe(rayleigh_p(ph_corr)),
        control_R=gsafe(control), reg2d_sharpness=gsafe(reg2d_sharp), reg_ok=reg_ok, max_abs_shift_binned=gsafe(max_shift),
        gate_reliable=reliable,
        low_power=bool(nfr < LOW_POWER_N),
        reg_method=reg_method,
        shifts_raw_rows=[gsafe(s * 2) for s in shifts],
        shift_std_raw=gsafe(np.std(shifts) * 2),
        shift_ptp_raw=gsafe((shifts.max() - shifts.min()) * 2),
        phases_corr_deg=[gsafe(np.degrees(x)) for x in ph_corr],
        R_spectrum=dict(
            bins=list(range(1, min(41, nb))),
            f_hz=[gsafe(bin2f(b)) for b in range(1, min(41, nb))],
            R_corr=[gsafe(R_corr(b, shifts)[0]) for b in range(1, min(41, nb))],
            R_raw=[gsafe(circ_R(np.angle(C[:, b]))) for b in range(1, min(41, nb))],
            amp_pct=[gsafe(np.mean(np.abs(C[:, b])) * 2 / n / max(P.mean(), 1e-9) * 100)
                     for b in range(1, min(41, nb))],
        ),
    )
