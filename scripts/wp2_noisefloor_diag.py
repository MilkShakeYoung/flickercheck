"""WP2 组B 噪声底诊断（只读，绝不改冻结代码）。

光源：iPhone 15 Pro 手电筒最大亮度经白纸漫射（预期恒流 DC）。相机：iPhone 16 Pro
主摄，固定快门 1/8130（与 WP2 补充 2b ISO 阶梯同快门，可直接横比）。

统一口径 = 已验证的组③/补充 ROI 口径：2×2 Bayer binning + 中心 ROI + 饱和排除
（SAT_RAW=3550, bright_pctl=90, frame_frac=0.5, min_lit_px=20）。谱/噪声底/主峰口径
与冻结 measure.py / profile.py 完全一致。冻结代码只经 load_frame(strict=True) 用于
config 门 + 黑电平；出厂管线 measure_frame/saturation_fraction/pick_rolling_axis 原样调用。
未改动 analysis/flicker_core 任何一行。

分组：B1_iso400 ×10、B2_iso100 ×3、B2_iso800 ×3、B3_dark ×3（暗场，光源关闭）。

关键判定：手电筒是否真的是 DC 源？——若测出显著周期性调制（Mod ≫ 噪声底、h/med>10），
则为 PWM，本组不能作 DC 参考，如实报告。

频率均基于暂定 t_row=14.36μs（沿用 WP3，待钨丝灯复核）；周期(原始行)与之无关，是稳健量。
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

# ---- 与 wp3_roi_diag.py / wp2_supplement_diag.py 完全一致的常量 ----
SAT_RAW = 3550
BRIGHT_PCTL = 90
FRAME_FRAC = 0.5
MIN_LIT_PX = 20
T_ROW_US = 14.36

ROOT = "data/captures/05_noisefloor"
OUTJSON = sys.argv[1] if len(sys.argv) > 1 else "results/figures/wp2_noisefloor/wp2_noisefloor.json"
FIGDIR = "results/figures/wp2_noisefloor"
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(os.path.dirname(OUTJSON) or ".", exist_ok=True)


# ===================== 共享 ROI 核（逐字复用已验证 kernel） =====================
def bin2x2(a):
    H, W = a.shape
    H2, W2 = H // 2, W // 2
    return np.nanmean(a[:H2 * 2, :W2 * 2].reshape(H2, 2, W2, 2), axis=(1, 3))


def load_green(path):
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
    """冻结 measure.py::_noise_floor 同口径：谱高频尾部(60%后)中位数折算 Mod 底(%DC)。"""
    n = len(ac)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * np.hanning(n))) / n * 4
    tail = sp[int(0.6 * len(sp)):]
    return float(np.median(tail) / dc * 100) if dc > 0 else float("nan")


def noise_floor_dn(ac):
    """同口径但返回绝对 DN（不除 DC）——用于暗场/绝对底横比。"""
    n = len(ac)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * np.hanning(n))) / n * 4
    tail = sp[int(0.6 * len(sp)):]
    return float(np.median(tail))


def michelson_pct(prof):
    p99, p1 = np.nanpercentile(prof, [99, 1])
    return (p99 - p1) / (p99 + p1) * 100 if (p99 + p1) > 0 else float("nan")


def dominant(ac, fmin_bin=3):
    n = len(ac)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * np.hanning(n)))
    k = int(np.argmax(sp[fmin_bin:])) + fmin_bin
    if 0 < k < len(sp) - 1:
        a, b, c = sp[k - 1], sp[k], sp[k + 1]
        den = a - 2 * b + c
        k = k + (0.5 * (a - c) / den if den != 0 else 0.0)
    ratio = float(sp[int(round(k))] / (np.median(sp[fmin_bin:]) + 1e-12))
    # 基频单边幅度(DN)：hanning 相干增益 2/sum(win)，再×2 转单边峰
    kk = int(round(k))
    win = np.hanning(n)
    fund_amp_dn = float(sp[kk] * 2.0 / np.sum(win) * 2.0)
    return float(k), ratio, fund_amp_dn


def roi_measure(path):
    g_full, g_meas, fr, satfrac, clip_dn = load_green(path)
    roi = find_roi(g_full)
    prof, sat_rows, sat_row_frac = roi_profile(g_meas, roi, clip_dn)
    n = len(prof)
    ac = detrend(prof, 3)
    cyc, pr, fund_amp_dn = dominant(ac)
    period_raw = 2 * (n / cyc) if cyc > 0 else float("inf")
    f_hz = 1.0 / (period_raw * T_ROW_US * 1e-6) if np.isfinite(period_raw) and period_raw > 0 else float("nan")
    dc = float(np.nanmean(prof))
    # 去趋势(去渐晕弧)后的真·闪烁深度：AC 的 p99-p1 相对 DC；及基频单边幅度%DC
    a99, a1 = np.nanpercentile(ac, [99, 1])
    mod_flicker = (a99 - a1) / (2 * dc) * 100 if dc > 0 else float("nan")
    fund_amp_pct = fund_amp_dn / dc * 100 if dc > 0 else float("nan")
    return dict(name=os.path.basename(path).replace(".DNG", "").replace(" ", ""),
                dc=dc, mod_mich=michelson_pct(prof), mod_flicker=float(mod_flicker),
                fund_amp_pct=float(fund_amp_pct), noise_floor=noise_floor_pct(ac, dc),
                nf_dn=noise_floor_dn(ac), peak_ratio=pr, period_raw=period_raw, f_hz=f_hz,
                satfrac=satfrac * 100, sat_row_frac=sat_row_frac * 100,
                roi_rows_raw=2 * n, iso=fr.iso, exp_s=fr.exposure_s, prof=prof, roi=roi)


def factory(path):
    """出厂(冻结)管线逐帧读数——给出"选中轴"等出厂视角。"""
    fr = load_frame(path, strict=True)
    sat = saturation_fraction(fr)
    chosen, other = pick_rolling_axis(fr.green)
    m = measure_frame(fr, T_ROW_US)
    return dict(sat_fraction=sat * 100,
                chosen_axis=chosen.axis, chosen_peak_ratio=float(chosen.peak_ratio),
                other_axis=other.axis, other_peak_ratio=float(other.peak_ratio),
                dc_mean=float(np.nanmean(chosen.profile)),
                f_hz=float(m.f_hz), mod_percent=float(m.mod_percent), mod_raw_percent=float(m.mod_raw_percent),
                noise_floor_percent=float(m.noise_floor_percent), cycles=float(m.cycles_in_frame),
                verdict_ieee=m.verdict_ieee1789, warnings=list(m.warnings))


def g(x):
    x = float(x)
    return None if not np.isfinite(x) else round(x, 6)


# ============================ 照明组逐帧（B1/B2） ============================
def run_group(tag, folder):
    paths = sorted(glob.glob(f"{ROOT}/{folder}/*.DNG"))
    rows = []
    for p in paths:
        r = roi_measure(p)
        f = factory(p)
        r.pop("prof"); r.pop("roi")
        rows.append({"group": tag, **{k: (g(v) if isinstance(v, float) else v) for k, v in r.items()},
                     "factory": {k: (g(v) if isinstance(v, float) else v) for k, v in f.items()}})
    return rows


# ============================ 暗场组（B3）分离传感器噪声 ============================
def run_dark(folder):
    paths = sorted(glob.glob(f"{ROOT}/{folder}/*.DNG"))
    binned, per_frame = [], []
    for p in paths:
        g_full, g_meas, fr, satfrac, clip_dn = load_green(p)
        binned.append(g_full)                                    # 暗场无饱和，g_full=全绿
        # ROI 行剖面（同口径），暗场 DC≈0 → 噪声底%无意义，改报绝对 DN
        roi = find_roi(g_full)
        prof, _, _ = roi_profile(g_meas, roi, clip_dn)
        ac = detrend(prof, 3)
        per_frame.append(dict(name=os.path.basename(p).replace(".DNG", ""),
                              dark_dc_dn=float(np.nanmean(g_full)),       # 减黑后残余暗电平
                              frame_spatial_std_dn=float(np.nanstd(g_full)),  # 单帧空间总噪声(FPN+读)
                              roi_prof_std_dn=float(np.nanstd(prof)),     # 行剖面残余(列平均后)
                              roi_nf_dn=float(noise_floor_dn(ac)),        # 行剖面高频底(绝对DN)
                              iso=fr.iso))
    stack = np.stack(binned)                                     # (3, H2, W2)
    # 逐像素跨帧时域 std = 随机读噪声(去 FPN)；空间 std of 时均 = 固定图样噪声 FPN
    temporal_std_map = np.nanstd(stack, axis=0)
    frame_mean_map = np.nanmean(stack, axis=0)
    read_noise_dn = float(np.nanmean(temporal_std_map))          # 每像素随机读噪声(binned)
    fpn_dn = float(np.nanstd(frame_mean_map))                    # 固定图样噪声
    return dict(n=len(paths), per_frame=per_frame,
                read_noise_dn=read_noise_dn, fpn_dn=fpn_dn,
                dark_dc_mean_dn=float(np.nanmean(frame_mean_map)),
                spatial_std_mean_dn=float(np.mean([pf["frame_spatial_std_dn"] for pf in per_frame])),
                roi_nf_dn_mean=float(np.mean([pf["roi_nf_dn"] for pf in per_frame])))


# ================================= 主流程 =================================
def summarize(rows):
    nf = [r["noise_floor"] for r in rows]
    dc = [r["dc"] for r in rows]
    mod = [r["mod_mich"] for r in rows]
    modf = [r["mod_flicker"] for r in rows]
    fund = [r["fund_amp_pct"] for r in rows]
    pr = [r["peak_ratio"] for r in rows]
    sat = [r["satfrac"] for r in rows]
    nfdn = [r["nf_dn"] for r in rows]
    per = [r["period_raw"] for r in rows]
    fhz = [r["f_hz"] for r in rows]
    return dict(n=len(rows), dc_mean=g(np.mean(dc)),
                nf_mean=g(np.mean(nf)), nf_std=g(np.std(nf)),
                nf_dn_mean=g(np.mean(nfdn)),
                mod_mich_mean=g(np.mean(mod)),
                mod_flicker_mean=g(np.mean(modf)), mod_flicker_std=g(np.std(modf)),
                fund_amp_pct_mean=g(np.mean(fund)),
                period_raw_mean=g(np.mean(per)), f_hz_mean=g(np.mean(fhz)),
                peak_ratio_mean=g(np.mean(pr)), satfrac_mean=g(np.mean(sat)))


if __name__ == "__main__":
    blob = {"t_row_us_tentative": T_ROW_US,
            "kernel": dict(SAT_RAW=SAT_RAW, BRIGHT_PCTL=BRIGHT_PCTL, FRAME_FRAC=FRAME_FRAC, MIN_LIT_PX=MIN_LIT_PX)}
    groups = [("B1_iso400", "B1_iso400"), ("B2_iso100", "B2_iso100"), ("B2_iso800", "B2_iso800")]
    blob["frames"] = {}
    blob["summary"] = {}
    for tag, folder in groups:
        rows = run_group(tag, folder)
        blob["frames"][tag] = rows
        blob["summary"][tag] = summarize(rows)
        s = blob['summary'][tag]
        print(f">> {tag}: n={len(rows)} nf%={s['nf_mean']} mod_flicker%={s['mod_flicker_mean']} "
              f"fund%={s['fund_amp_pct_mean']} h/med={s['peak_ratio_mean']} "
              f"period={s['period_raw_mean']} f*={s['f_hz_mean']}Hz")
    blob["dark"] = run_dark("B3_dark")
    print(f">> B3_dark: read_noise={blob['dark']['read_noise_dn']:.2f}DN fpn={blob['dark']['fpn_dn']:.2f}DN "
          f"dark_dc={blob['dark']['dark_dc_mean_dn']:.2f}DN roi_nf={blob['dark']['roi_nf_dn_mean']:.3f}DN")

    with open(OUTJSON, "w") as f:
        json.dump(blob, f, ensure_ascii=False, indent=2)
    print(f"\nJSON → {OUTJSON}")

    # ---- 波形图：每组代表帧 ROI row 剖面 ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), squeeze=False)
    reps = [("B1_iso400", "B1_iso400"), ("B2_iso100", "B2_iso100"),
            ("B2_iso800", "B2_iso800"), ("B3_dark", "B3_dark")]
    for i, (tag, folder) in enumerate(reps):
        ax = axes[i // 2][i % 2]
        p = sorted(glob.glob(f"{ROOT}/{folder}/*.DNG"))[0]
        g_full, g_meas, fr, satfrac, clip_dn = load_green(p)
        roi = find_roi(g_full)
        prof, _, _ = roi_profile(g_meas, roi, clip_dn)
        xr = np.arange(len(prof)) * 2 + roi[0] * 2
        ax.plot(xr, prof, lw=0.7, color="#1f77b4")
        dc = float(np.nanmean(prof))
        ax.set_title(f"{tag}  {os.path.basename(p).replace('.DNG','')}  DC={dc:.1f}DN  "
                     f"exp={fr.exposure_s*1e6:.0f}us iso={fr.iso}", fontsize=9)
        ax.set_xlabel("raw 行号"); ax.set_ylabel("绿 DN(减黑)"); ax.grid(alpha=.25)
    fig.suptitle("组B 噪声底 · ROI row 剖面（2×2 binning, 中心 ROI, 去饱和）  t_row=14.36us 暂定", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(f"{FIGDIR}/noisefloor_waveforms.png", dpi=130)
    print(f"图 → {FIGDIR}/noisefloor_waveforms.png")
