"""WP2 补充诊断（三任务，只读，绝不改冻结代码）。

统一口径 = 已验证的组③ ROI 口径：2×2 Bayer binning + 中心 ROI + 饱和排除
（与 scripts/wp3_roi_diag.py 完全一致的核）。冻结代码只经 load_frame(strict=True)
用于 config 门 + 黑电平，以及 Task2 里对"出厂管线"的复用（measure_frame /
saturation_fraction / pick_rolling_axis）——未改动 analysis/flicker_core 任何一行。

任务：
  T1  2b ISO 阶梯：ISO100/400/800 各 3 帧 → 逐帧 Mod%(时域, michelson) + 噪声底 → 噪声底 vs ISO。
  T2  组4 阴性对照：
        texture     出厂管线 + ROI 口径是否误报频闪；若报，定位环节（选轴/mod公式/峰判定）。
        overexposure 饱和检测是否正确警告。
  T3  2a 全亮 10 帧跨帧相位一致性：同一 ROI、同一起始行，提取 0.1–0.2% 高频分量相位。
        各帧锁相 → 固定空间图样；各帧随机 → 真时域调制。（低频空间弧作配准正控）

输出 JSON → 指定路径；图 → results/figures/wp2_supplement/。
频率均基于暂定 t_row（沿用 WP3 的 14.36μs），标注"暂定"。
"""
import sys, glob, os, json
import numpy as np
import rawpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis.flicker_core.loader import load_frame, saturation_fraction, ConfigMismatch
from analysis.flicker_core.measure import measure_frame
from analysis.flicker_core.profile import pick_rolling_axis

# ---- 与 wp3_roi_diag.py 完全一致的常量 ----
SAT_RAW = 3550
BRIGHT_PCTL = 90
FRAME_FRAC = 0.5
MIN_LIT_PX = 20
T_ROW_US = 14.36                       # 暂定，沿用 WP3；周期(原始行)与之无关，是稳健量

OUTJSON = sys.argv[1]
FIGDIR = "results/figures/wp2_supplement"
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(os.path.dirname(OUTJSON) or ".", exist_ok=True)
ROOT = "data/captures/03_dyson"


# ===================== 共享 ROI 核（复制自 wp3_roi_diag，语义一致） =====================
def bin2x2(a):
    H, W = a.shape
    H2, W2 = H // 2, W // 2
    return np.nanmean(a[:H2 * 2, :W2 * 2].reshape(H2, 2, W2, 2), axis=(1, 3))


def load_green(path):
    """config 门 + 黑电平走冻结 load_frame；raw Bayer 另读做掩膜/binning。"""
    fr = load_frame(path, strict=True)
    raw = rawpy.imread(path)
    bayer = raw.raw_image_visible.astype(np.float64)
    colors = raw.raw_colors_visible
    black = fr.black_level
    clip_dn = float(raw.white_level) - black
    is_green = (colors == 1) | (colors == 3)
    g_full = np.where(is_green, bayer - black, np.nan)
    g_meas = np.where(is_green & (bayer < SAT_RAW), bayer - black, np.nan)
    return bin2x2(g_full), bin2x2(g_meas), fr, float((bayer >= SAT_RAW).mean()), clip_dn


def find_roi(g_full):
    H, W = g_full.shape
    thr = np.nanpercentile(g_full, BRIGHT_PCTL)
    ys, xs = np.where(np.isfinite(g_full) & (g_full >= thr))
    cy, cx = np.median(ys), np.median(xs)
    hy, hx = FRAME_FRAC * H / 2, FRAME_FRAC * W / 2
    r0, r1 = int(np.clip(cy - hy, 0, H - 8)), int(np.clip(cy + hy, 8, H))
    c0, c1 = int(np.clip(cx - hx, 0, W - 8)), int(np.clip(cx + hx, 8, W))
    return r0, r1, c0, c1


def roi_profile(g_meas, roi, clip_dn):
    """ROI 内逐 binned 行对未饱和亮像素求均值；亮相位整行钳顶按 clip_dn 回填。"""
    r0, r1, c0, c1 = roi
    sub = g_meas[r0:r1, c0:c1]
    cnt = np.sum(np.isfinite(sub), axis=1)
    with np.errstate(invalid="ignore"):
        prof = np.nanmean(sub, axis=1)
    sat_rows = ~np.isfinite(prof) | (cnt < MIN_LIT_PX)
    prof = np.where(sat_rows, clip_dn, prof)
    return prof, sat_rows, float(np.mean(sat_rows))


def detrend(s, order=3):
    x = np.arange(len(s))
    return s - np.polyval(np.polyfit(x, s, order), x)


def noise_floor_pct(ac, dc):
    """与冻结 measure.py::_noise_floor 完全同口径：谱高频尾部(60%后)中位数折算 Mod 底。"""
    n = len(ac)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * np.hanning(n))) / n * 4
    tail = sp[int(0.6 * len(sp)):]
    return float(np.median(tail) / dc * 100) if dc > 0 else float("nan")


def michelson_pct(prof):
    p99, p1 = np.nanpercentile(prof, [99, 1])
    return (p99 - p1) / (p99 + p1) * 100 if (p99 + p1) > 0 else float("nan")


def dominant(ac, fmin_bin=3):
    """FFT 主峰(抛物线插值) → (cyc, peak_ratio)。与冻结 profile._dominant_bin 同口径。"""
    n = len(ac)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * np.hanning(n)))
    k = int(np.argmax(sp[fmin_bin:])) + fmin_bin
    if 0 < k < len(sp) - 1:
        a, b, c = sp[k - 1], sp[k], sp[k + 1]
        den = a - 2 * b + c
        k = k + (0.5 * (a - c) / den if den != 0 else 0.0)
    ratio = float(sp[int(round(k))] / (np.median(sp[fmin_bin:]) + 1e-12))
    return float(k), ratio


def roi_measure(path):
    """一帧的 ROI 口径完整读数。"""
    g_full, g_meas, fr, satfrac, clip_dn = load_green(path)
    roi = find_roi(g_full)
    prof, sat_rows, sat_row_frac = roi_profile(g_meas, roi, clip_dn)
    n = len(prof)
    ac = detrend(prof, 3)
    cyc, pr = dominant(ac)
    period_raw = 2 * (n / cyc) if cyc > 0 else float("inf")
    f_hz = 1.0 / (period_raw * T_ROW_US * 1e-6) if np.isfinite(period_raw) and period_raw > 0 else float("nan")
    dc = float(np.nanmean(prof))
    return dict(name=os.path.basename(path).replace(".DNG", "").replace(" ", ""),
                dc=dc, mod_mich=michelson_pct(prof), noise_floor=noise_floor_pct(ac, dc),
                peak_ratio=pr, period_raw=period_raw, f_hz=f_hz,
                satfrac=satfrac * 100, sat_row_frac=sat_row_frac * 100,
                roi_rows_raw=2 * n, iso=fr.iso, exp_s=fr.exposure_s, prof=prof, roi=roi)


def g(x):  # json-safe float
    x = float(x)
    return None if not np.isfinite(x) else x


# ============================== TASK 1 · ISO 阶梯 ==============================
def task1():
    result = {"per_frame": [], "per_iso": []}
    fig, axes = plt.subplots(3, 3, figsize=(15, 9), squeeze=False)
    for row, iso in enumerate(["ISO100", "ISO400", "ISO800"]):
        paths = sorted(glob.glob(f"{ROOT}/2b/{iso}/*.DNG"))[:3]   # 各 3 帧
        recs = [roi_measure(p) for p in paths]
        for col, r in enumerate(recs):
            ax = axes[row][col]
            prof = r.pop("prof"); roi = r.pop("roi")
            xr = np.arange(len(prof)) * 2 + roi[0] * 2
            ax.plot(xr, prof, lw=0.7, color="#1f77b4")
            ax.set_title(f"{iso} {r['name']}  DC={r['dc']:.0f}\n"
                         f"Mod={r['mod_mich']:.2f}%  底={r['noise_floor']:.3f}%  h/med={r['peak_ratio']:.0f}",
                         fontsize=8)
            ax.grid(alpha=.25)
            result["per_frame"].append({**{k: g(v) if isinstance(v, float) else v
                                           for k, v in r.items()}, "iso_folder": iso})
        nf = [x["noise_floor"] for x in recs]
        md = [x["mod_mich"] for x in recs]
        dc = [x["dc"] for x in recs]
        pr = [x["peak_ratio"] for x in recs]
        sat = [x["satfrac"] for x in recs]
        result["per_iso"].append(dict(iso=iso, n=len(recs),
                                      dc_mean=g(np.mean(dc)),
                                      noise_floor_mean=g(np.mean(nf)), noise_floor_std=g(np.std(nf)),
                                      mod_mean=g(np.mean(md)), mod_std=g(np.std(md)),
                                      peak_ratio_mean=g(np.mean(pr)), satfrac_mean=g(np.mean(sat))))
    fig.suptitle("Task1 · 2b ISO 阶梯 ROI row 剖面（2×2 binning, 中心 ROI, 去饱和）", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(f"{FIGDIR}/task1_iso_waveforms.png", dpi=130)
    plt.close(fig)
    return result


# ============================== TASK 2 · 阴性对照 ==============================
def factory_pipeline(path):
    """出厂(冻结)管线逐帧读数，用于判定是否误报。"""
    fr = load_frame(path, strict=True)
    sat = saturation_fraction(fr)
    chosen, other = pick_rolling_axis(fr.green)
    m = measure_frame(fr, T_ROW_US)
    return dict(name=os.path.basename(path).replace(".DNG", "").replace(" ", ""),
                sat_fraction=g(sat * 100),
                chosen_axis=chosen.axis, chosen_peak_ratio=g(chosen.peak_ratio),
                other_axis=other.axis, other_peak_ratio=g(other.peak_ratio),
                f_hz=g(m.f_hz), mod_percent=g(m.mod_percent), mod_raw_percent=g(m.mod_raw_percent),
                noise_floor_percent=g(m.noise_floor_percent), cycles=g(m.cycles_in_frame),
                verdict_ieee=m.verdict_ieee1789, verdict_gbt=m.verdict_gbt9473,
                warnings=list(m.warnings))


def task2():
    out = {"texture": [], "overexposure": []}
    for p in sorted(glob.glob(f"{ROOT}/4/texture/*.DNG")):
        fac = factory_pipeline(p)
        roi = roi_measure(p); roi.pop("prof"); roi.pop("roi")
        out["texture"].append(dict(factory=fac, roi={k: g(v) if isinstance(v, float) else v
                                                     for k, v in roi.items()}))
    for p in sorted(glob.glob(f"{ROOT}/4/overexposure/*.DNG")):
        fac = factory_pipeline(p)
        roi = roi_measure(p); roi.pop("prof"); roi.pop("roi")
        out["overexposure"].append(dict(factory=fac, roi={k: g(v) if isinstance(v, float) else v
                                                          for k, v in roi.items()}))
    return out


# ==================== TASK 3 · 跨帧相位一致性（2a 全亮 10 帧） ====================
def circ_stats(phases):
    """相位数组 → 合成矢量长度 R、循环 std、Rayleigh p。"""
    z = np.exp(1j * np.asarray(phases))
    R = float(np.abs(np.mean(z)))
    n = len(phases)
    circ_std = float(np.sqrt(-2 * np.log(R))) if R > 0 else float("inf")
    rayleigh_p = float(np.exp(-n * R * R))    # 近似：n≥10 时够用
    return R, circ_std, rayleigh_p


def task3():
    paths = sorted(glob.glob(f"{ROOT}/2a/*.DNG"))
    # 逐帧 binned 绿图（定位 + 测量），并求平均 g_full 定一个统一 ROI（同一起始行）
    gm_list, gf_stack, dc_list, clip_list, satf = [], [], [], [], []
    for p in paths:
        g_full, g_meas, fr, sfrac, clip_dn = load_green(p)
        gf_stack.append(g_full); gm_list.append(g_meas); clip_list.append(clip_dn); satf.append(sfrac * 100)
    g_full_mean = np.nanmean(np.stack(gf_stack), axis=0)
    roi = find_roi(g_full_mean)                          # 全 10 帧共用同一 ROI/起始行
    r0, r1, c0, c1 = roi

    profs = []
    for g_meas, clip_dn in zip(gm_list, clip_list):
        prof, _, _ = roi_profile(g_meas, roi, clip_dn)
        profs.append(prof)
        dc_list.append(float(np.nanmean(prof)))
    profs = np.array(profs)
    n = profs.shape[1]
    dc_arr = np.array(dc_list)

    # 换算：每 binned 行含 2 raw 行 → binned 行间隔 = 2·t_row
    def bin2f(k):
        return k / (n * 2 * T_ROW_US * 1e-6)

    # --- 只去 DC（不做多项式去趋势），保留全部空间/时域成分，逐 bin 对齐比相位 ---
    dc_removed = profs - profs.mean(axis=1, keepdims=True)
    C = np.fft.rfft(dc_removed, axis=1)          # (10, n/2+1) 复谱，无窗，同 bin 跨帧可比
    nb = C.shape[1]

    # --- 帧间配准量（关键混淆项）：各帧 vs 帧0 的亚采样行位移（互相关抛物线插值）---
    ref = dc_removed[0]
    Fref = np.fft.rfft(ref)

    def frame_shift(sig):
        cc = np.fft.fftshift(np.fft.irfft(np.fft.rfft(sig) * np.conj(Fref), n=n))
        k = int(np.argmax(cc))
        if 0 < k < len(cc) - 1:
            a, b, c = cc[k - 1], cc[k], cc[k + 1]
            d = a - 2 * b + c
            dk = 0.5 * (a - c) / d if d != 0 else 0.0
        else:
            dk = 0.0
        return (k + dk) - n // 2                  # binned 行位移

    shifts = np.array([frame_shift(s) for s in dc_removed])

    def R_at(k):
        ph = np.angle(C[:, k])
        return circ_stats(ph)[0], ph, np.abs(C[:, k])

    def R_pred_shift(k):
        """若为纯固定空间图样，仅凭实测配准位移预期的 R（相位=2πk·Δ/n）。"""
        return float(np.abs(np.mean(np.exp(1j * 2 * np.pi * k * shifts / n))))

    # R(bin) 相位一致性谱：R→1 锁相(固定空间图样)，R→0 随机(真时域)
    R_spec = np.array([R_at(k)[0] for k in range(nb)])
    R_pred_spec = np.array([R_pred_shift(k) for k in range(nb)])
    amp_spec = np.mean(np.abs(C), axis=0) * 2 / n            # 平均单边幅度(DN)
    amp_spec_pct = amp_spec / np.mean(dc_arr) * 100

    # 关注三个 bin：1=空间弧(配准正控)、3=138Hz 基频候选、HF=基频谐波
    k_arc = 1
    k_fund = int(np.argmax(amp_spec[2:8])) + 2               # 主调制基频(bin~3)
    HF_MIN = 18
    k_hf = int(np.argmax(amp_spec[HF_MIN:])) + HF_MIN         # 最强高频分量

    probes = {}
    for tag, k in [("arc", k_arc), ("fundamental", k_fund), ("hf", k_hf)]:
        R, ph, mag = R_at(k)
        _, cs, pray = circ_stats(ph)
        probes[tag] = dict(bin=int(k), f_hz=g(bin2f(k)), R=g(R), R_pred_from_shift=g(R_pred_shift(k)),
                           circ_std=g(cs), rayleigh_p=g(pray),
                           amp_pct_mean=g(np.mean(mag) * 2 / n / np.mean(dc_arr) * 100),
                           phases_deg=[g(np.degrees(x)) for x in ph])

    nf = np.array([noise_floor_pct(detrend(pr, 3), dc) for pr, dc in zip(profs, dc_list)])

    result = dict(
        n_frames=len(paths), roi=[int(x) for x in roi], roi_rows_raw=2 * n,
        dc_mean=g(np.mean(dc_list)), satfrac_mean=g(np.mean(satf)),
        noise_floor_mean=g(np.mean(nf)),
        registration=dict(shifts_binned=[g(x) for x in shifts], shifts_raw=[g(x * 2) for x in shifts],
                          shift_std_binned=g(np.std(shifts)), shift_std_raw=g(np.std(shifts) * 2),
                          shift_ptp_raw=g((shifts.max() - shifts.min()) * 2)),
        probes=probes,
        R_spectrum=dict(bins=list(range(1, min(41, nb))),
                        f_hz=[g(bin2f(k)) for k in range(1, min(41, nb))],
                        R=[g(R_spec[k]) for k in range(1, min(41, nb))],
                        R_pred_from_shift=[g(R_pred_spec[k]) for k in range(1, min(41, nb))],
                        amp_pct=[g(amp_spec_pct[k]) for k in range(1, min(41, nb))]),
    )

    # --- 图：R(bin) 谱 + 三个 bin 的相位圆盘 ---
    fig = plt.figure(figsize=(15, 8))
    axS = fig.add_subplot(2, 1, 1)
    bins = np.arange(1, min(41, nb))
    axS.axhspan(0.8, 1.05, color="#ff9896", alpha=.25)
    axS.axhspan(-0.05, 0.55, color="#98df8a", alpha=.25)
    axS.plot(bins, R_spec[bins], "o-", color="#1f77b4", label="R observed")
    axS.plot(bins, R_pred_spec[bins], "x--", color="#9467bd", label="R predicted by misregistration alone")
    for k, c, lab in [(k_arc, "#7f7f7f", "arc"), (k_fund, "#d62728", "fund"), (k_hf, "#2ca02c", "HF")]:
        axS.axvline(k, color=c, ls=":", lw=1); axS.text(k, 1.02, lab, color=c, fontsize=8, ha="center")
    axS.set_ylim(-0.05, 1.1); axS.set_xlabel("FFT bin"); axS.set_ylabel("R")
    axS.set_title(f"R(bin): observed vs predicted-by-shift (std={np.std(shifts)*2:.0f} raw rows).  "
                  "obs~=pred -> fixed pattern; obs<<pred -> temporal", fontsize=10)
    axS.grid(alpha=.25); axS.legend(fontsize=8)
    axA = axS.twinx(); axA.plot(bins, amp_spec_pct[bins], "s--", color="#ff7f0e", ms=3, alpha=.6, label="amp %DC")
    axA.set_ylabel("amp (%DC)", color="#ff7f0e"); axA.set_yscale("log")
    for i, (tag, k, c) in enumerate([("arc bin", k_arc, "#7f7f7f"),
                                     ("fund bin", k_fund, "#d62728"), ("HF bin", k_hf, "#2ca02c")]):
        a = fig.add_subplot(2, 3, 4 + i, projection="polar")
        R, ph, _ = R_at(k)
        a.plot(ph, np.ones_like(ph), "o", ms=7, color=c, alpha=.8)
        z = np.mean(np.exp(1j * ph))
        a.annotate("", xy=(np.angle(z), np.abs(z)), xytext=(0, 0),
                   arrowprops=dict(arrowstyle="->", color="#111", lw=2))
        a.set_ylim(0, 1.05); a.set_yticklabels([])
        a.set_title(f"{tag}={k} (~{bin2f(k):.0f}Hz*)\nR={R:.3f}  {'LOCKED' if R>0.8 else 'RANDOM' if R<0.55 else 'mid'}",
                    fontsize=9)
    fig.suptitle("Task3 · 2a full-bright 10 frames, same ROI/start-row  |  phase-consistency discriminant", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(f"{FIGDIR}/task3_phase.png", dpi=130)
    plt.close(fig)
    return result


# ================================= 主流程 =================================
if __name__ == "__main__":
    blob = {"t_row_us_tentative": T_ROW_US,
            "kernel": dict(SAT_RAW=SAT_RAW, BRIGHT_PCTL=BRIGHT_PCTL, FRAME_FRAC=FRAME_FRAC, MIN_LIT_PX=MIN_LIT_PX)}
    print(">> Task1 ISO 阶梯 ..."); blob["task1"] = task1()
    print(">> Task2 阴性对照 ..."); blob["task2"] = task2()
    print(">> Task3 跨帧相位 ..."); blob["task3"] = task3()
    with open(OUTJSON, "w") as f:
        json.dump(blob, f, ensure_ascii=False, indent=2)
    print(f"\nJSON → {OUTJSON}\n图 → {FIGDIR}/")
