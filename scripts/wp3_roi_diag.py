"""组③ ROI 独立诊断（只读，绝不改冻结代码）。

针对全画面口径把 10% 灯面信号稀释在 90% 暗背景/空间包络里的问题，改用：
  1) 2×2 Bayer binning —— 消除 col 轴 period=4 的绿通道隔像素伪影；
  2) 中心矩形 ROI —— 亮区(top-10%)质心的中心 50% 矩形，排除边缘；饱和像素(raw≥3550)置 NaN；
  3) ROI 内 row 轴剖面 —— 输出原始波形（方波/正弦/平滑包络肉眼可辨）。

冻结代码只用于 config 门与黑电平：load_frame(strict=True) 会在镜头/分辨率不符时抛 ConfigMismatch。
raw Bayer 由 rawpy 另读，仅供本诊断做 binning/ROI/饱和掩膜，未 import 也未改动任何算法函数。

频率：f = 1 / (period_raw_rows × t_row)，t_row 为暂定值，全部读数标注"暂定"。
"""
import sys, glob, os, re, json
import numpy as np
import rawpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis.flicker_core.loader import load_frame, ConfigMismatch

SAT_RAW = 3550                      # 饱和阈（raw DN），≥ 置 NaN
BRIGHT_PCTL = 90                    # 亮区（灯面 ~10%）质心定位阈
FRAME_FRAC = 0.5                    # ROI = 画面中心 50% 矩形（够高以容纳 ~400 行周期的 ≥3 个周期）
MIN_LIT_PX = 20                     # 每行至少这么多未饱和亮像素才算有效，否则回填
t_row_us = float(sys.argv[1])       # 暂定 t_row
OUTDIR = sys.argv[2]
GLOBS = sys.argv[3:]
os.makedirs(OUTDIR, exist_ok=True)


def bin2x2(a):
    """2×2 块 nanmean。绿通道每块恰 2 个非 NaN → 得无隙绿图。"""
    H, W = a.shape
    H2, W2 = H // 2, W // 2
    return np.nanmean(a[:H2 * 2, :W2 * 2].reshape(H2, 2, W2, 2), axis=(1, 3))


def load_green(path):
    """config 门 + 黑电平走冻结 load_frame；raw Bayer 另读做掩膜/binning。"""
    fr = load_frame(path, strict=True)                 # 抛 ConfigMismatch = 数据作废
    raw = rawpy.imread(path)
    bayer = raw.raw_image_visible.astype(np.float64)
    colors = raw.raw_colors_visible
    black = fr.black_level
    clip_dn = float(raw.white_level) - black           # 饱和钳位后的 DN 上界
    is_green = (colors == 1) | (colors == 3)
    g_full = np.where(is_green, bayer - black, np.nan)          # 定位用（含饱和）
    g_meas = np.where(is_green & (bayer < SAT_RAW), bayer - black, np.nan)  # 测量用（去饱和）
    return bin2x2(g_full), bin2x2(g_meas), fr, float((bayer >= SAT_RAW).mean()), clip_dn


def find_roi(g_full):
    """亮区 top-10% 定质心 → 以质心为中心取画面 50% 矩形（binned 尺度）。返回 (r0,r1,c0,c1)。

    用画面比例(而非灯面 bbox)定 ROI 高度：灯面 ~400 原始行周期需 ≥3 周期才稳，
    画面中心 50% ≈ 1512 原始行 ≈ 756 binned 行，容得下 ~3.8 个周期。
    """
    H, W = g_full.shape
    thr = np.nanpercentile(g_full, BRIGHT_PCTL)
    ys, xs = np.where(np.isfinite(g_full) & (g_full >= thr))
    cy, cx = np.median(ys), np.median(xs)
    hy, hx = FRAME_FRAC * H / 2, FRAME_FRAC * W / 2
    r0, r1 = int(np.clip(cy - hy, 0, H - 8)), int(np.clip(cy + hy, 8, H))
    c0, c1 = int(np.clip(cx - hx, 0, W - 8)), int(np.clip(cx + hx, 8, W))
    return r0, r1, c0, c1


def analyze(path):
    g_full, g_meas, fr, satfrac, clip_dn = load_green(path)
    r0, r1, c0, c1 = find_roi(g_full)
    sub = g_meas[r0:r1, c0:c1]
    cnt = np.sum(np.isfinite(sub), axis=1)               # 每行未饱和亮像素数
    with np.errstate(invalid="ignore"):
        prof = np.nanmean(sub, axis=1)                   # row 轴剖面（去饱和均值）
    n = len(prof)
    # 有效样本不足的行（亮相位整行钳顶或全暗）：按钳位上界回填，保持方波连续并如实标注
    sat_rows = ~np.isfinite(prof) | (cnt < MIN_LIT_PX)
    sat_row_frac = float(np.mean(sat_rows))
    prof = np.where(sat_rows, clip_dn, prof)
    # 去趋势(order-3) + hanning + rfft，与冻结口径一致
    x = np.arange(n)
    base = np.polyval(np.polyfit(x, prof, 3), x)
    ac = prof - base
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * np.hanning(n)))
    k = int(np.argmax(sp[3:])) + 3
    if 0 < k < len(sp) - 1:
        a, b, c = sp[k - 1], sp[k], sp[k + 1]
        den = a - 2 * b + c
        k = k + (0.5 * (a - c) / den if den != 0 else 0.0)
    peak_ratio = float(sp[int(round(k))] / (np.median(sp[3:]) + 1e-12))
    cyc = float(k)
    period_binned = n / cyc if cyc > 0 else float("inf")
    period_raw = 2 * period_binned                     # 每 binned 行 = 2 raw 行
    f_hz = 1.0 / (period_raw * t_row_us * 1e-6) if np.isfinite(period_raw) and period_raw > 0 else float("nan")
    p99, p1 = np.nanpercentile(prof, [99, 1])
    michelson = (p99 - p1) / (p99 + p1) * 100 if (p99 + p1) > 0 else float("nan")
    tmin = float(np.nanmin(prof)); tmax = float(np.nanmax(prof))
    touches0 = tmin <= 0.03 * tmax                     # 谷值 ≤3% 峰值 视为触及 0（灭）
    return dict(name=os.path.basename(path).replace(".DNG", ""), prof=prof,
                roi=(r0, r1, c0, c1), roi_rows_raw=2 * n, sat_row_frac=sat_row_frac,
                sat_rows=sat_rows, cyc=cyc, period_raw=period_raw, peak_ratio=peak_ratio,
                f_hz=f_hz, michelson=michelson, tmin=tmin, tmax=tmax, touches0=bool(touches0),
                satfrac=satfrac, dc=float(np.nanmean(prof)))


def level_of(name):
    m = re.match(r"([A-Za-z0-9]+?)_IMG", name)
    return m.group(1) if m else "?"


# ---- 跑全部帧，按档分组 ----
paths = []
for gpat in GLOBS:
    paths.extend(sorted(glob.glob(gpat)) or [gpat])

recs, by_level = [], {}
for p in paths:
    try:
        r = analyze(p)
    except ConfigMismatch as e:
        print(f"CONFIG FAIL {os.path.basename(p)}: {e}"); continue
    recs.append(r)
    by_level.setdefault(level_of(r["name"]), []).append(r)

ORDER = ["0", "20", "40", "60", "80", "Full", "Cold", "Warm", "Half"]
levels = sorted(by_level, key=lambda x: ORDER.index(x) if x in ORDER else 99)

# ---- 逐帧表 ----
print(f"# 组③ ROI 诊断  t_row={t_row_us}us（暂定）  SAT_RAW={SAT_RAW}  bright_pctl={BRIGHT_PCTL}")
print(f"{'frame':<18}{'lvl':<6}{'ROIrows_raw':>12}{'period_raw':>11}{'cyc':>7}{'peak_ratio':>11}"
      f"{'f_Hz*':>9}{'Mod%(mich)':>11}{'min_DN':>8}{'max_DN':>8}{'->0?':>6}{'satRow%':>8}{'satPx%':>8}")
for lv in levels:
    for r in by_level[lv]:
        print(f"{r['name']:<18}{lv:<6}{r['roi_rows_raw']:>12}{r['period_raw']:>11.1f}{r['cyc']:>7.2f}"
              f"{r['peak_ratio']:>11.0f}{r['f_hz']:>9.0f}{r['michelson']:>11.2f}{r['tmin']:>8.0f}"
              f"{r['tmax']:>8.0f}{str(r['touches0']):>6}{r['sat_row_frac']*100:>8.1f}{r['satfrac']*100:>8.2f}")

# ---- 每档汇总 ----
print("\n# 每档汇总（均值）")
print(f"{'lvl':<6}{'n':>3}{'period_raw':>12}{'f_Hz*':>9}{'Mod%(mich)':>12}{'peak_ratio':>12}{'touches0':>10}")
summary = []
for lv in levels:
    rs = by_level[lv]
    per = np.mean([r["period_raw"] for r in rs if np.isfinite(r["period_raw"])])
    f = np.nanmean([r["f_hz"] for r in rs])
    mod = np.nanmean([r["michelson"] for r in rs])
    pr = np.mean([r["peak_ratio"] for r in rs])
    t0 = sum(r["touches0"] for r in rs)
    print(f"{lv:<6}{len(rs):>3}{per:>12.1f}{f:>9.0f}{mod:>12.2f}{pr:>12.0f}{f'{t0}/{len(rs)}':>10}")
    summary.append(dict(level=lv, n=len(rs), period_raw=float(per), f_hz=float(f),
                        mod=float(mod), peak_ratio=float(pr), touches0=f"{t0}/{len(rs)}"))

with open(os.path.join(OUTDIR, "wp3_roi_summary.json"), "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

# ---- 波形图：每档一代表帧，row 剖面原始波形 ----
ncol = 3; nrow = int(np.ceil(len(levels) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.2 * nrow), squeeze=False)
for i, lv in enumerate(levels):
    ax = axes[i // ncol][i % ncol]
    r = by_level[lv][0]
    prof = r["prof"]
    xr = np.arange(len(prof)) * 2 + r["roi"][0] * 2      # 转回 raw 行号
    ax.plot(xr, prof, lw=0.8, color="#1f77b4")
    sr = r["sat_rows"]
    if sr.any():                                         # 钳顶回填的亮相位行，红点标注
        ax.plot(xr[sr], prof[sr], ".", ms=2, color="#d62728")
    ax.axhline(0, color="#d62728", lw=0.6, ls="--")
    ax.set_title(f"lvl {lv}  ({r['name']})\n"
                 f"period≈{r['period_raw']:.0f} raw行  f≈{r['f_hz']:.0f}Hz*  "
                 f"Mod={r['michelson']:.1f}%  {'→0灭' if r['touches0'] else '未触0'}"
                 f"{'  [亮相位钳顶]' if r['sat_row_frac']>0.02 else ''}",
                 fontsize=9)
    ax.set_xlabel("raw 行号"); ax.set_ylabel("绿 DN(减黑)")
    ax.grid(alpha=0.25)
for j in range(len(levels), nrow * ncol):
    axes[j // ncol][j % ncol].axis("off")
fig.suptitle(f"组③ ROI row-轴原始波形（2×2 binning, 中心ROI, 去饱和）  t_row={t_row_us}us 暂定", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.97])
outpng = os.path.join(OUTDIR, "wp3_roi_waveforms.png")
fig.savefig(outpng, dpi=130); print(f"\n波形图 → {outpng}")
