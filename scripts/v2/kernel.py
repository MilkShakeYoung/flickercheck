"""v2 测量内核（只读；绝不改动 analysis/flicker_core 任何一行）。

来源说明（重要，供复核）：
  本文件不是新发明的口径，而是把今天三个已验证诊断脚本中**逐字相同**的 ROI 内核
  抽出来落成一个模块：
      scripts/wp3_roi_diag.py          （组③ ROI 诊断，已验证）
      scripts/wp2_supplement_diag.py   （WP2 补充三任务）
      scripts/wp2_noisefloor_diag.py   （WP2 组B 噪声底）
  三者的 SAT_RAW / BRIGHT_PCTL / FRAME_FRAC / MIN_LIT_PX / bin2x2 / load_green /
  find_roi / roi_profile / detrend / noise_floor_pct / michelson_pct / dominant
  完全一致。此处保持语义不变地合并，未做任何数值口径改动。

  相位判别器来自 wp2_supplement_diag.py::task3（跨帧相位一致性 R vs 配准预期 R_pred）。

v2 相对 v1（analysis/flicker_core）的差别：
  1. 空间口径：2×2 Bayer binning + 亮区质心中心 50% ROI + 饱和像素排除
     （v1 为全画面绿通道，灯面 ~10% 信号被 90% 暗背景稀释）
  2. Mod 定义：michelson (p99-p1)/(p99+p1)
     （v1 为 (A-B)/(2·DC)，非正弦波形下可 >100%）
  3. 轴：固定 row 轴（卷帘读出轴）
     （v1 在两轴间按 peak_ratio 择优，已知会被场景结构劫持）
  4. 频率换算：每 binned 行 = 2 raw 行 → period_raw = 2·n/cyc

冻结代码的使用范围：仅 load_frame(strict=True) 做 config 门 + 黑电平。
"""
import os

import numpy as np
import rawpy

from analysis.flicker_core.loader import load_frame, ConfigMismatch  # noqa: F401

# ---- 与 wp3_roi_diag.py / wp2_supplement_diag.py / wp2_noisefloor_diag.py 完全一致 ----
SAT_RAW = 3550
BRIGHT_PCTL = 90
FRAME_FRAC = 0.5
MIN_LIT_PX = 20

# 暂定 t_row，沿用 WP1 Wine 组（唯一 5/5 有效且 V2 CV<2% 的锚点）。
# 所有频率读数据此标注"暂定，待 E1 复核"。周期(原始行)与之无关，是稳健量。
T_ROW_US = 14.36

# ---- A1：mod 哨兵。michelson 物理上界 100%（p1≥0）；>100% 说明 p1<0，
#      即黑电平过减 / 负噪声，属伪影。原哨兵卡 100.0% 会把"真 100% 方波 + 一点噪声"
#      误杀，故放宽到 100.5%。 ----
MOD_SENTINEL_PCT = 100.5

# ---- v2 有效性门限（与 v1 measure.py 的告警口径对齐）----
MIN_CYCLES = 3.0
MIN_PEAK_RATIO = 50.0
MIN_DC_DN = 20.0
SNR_FACTOR = 3.0          # mod 需 > 3× 噪声底
SAT_ROW_WARN = 2.0        # 亮相位钳顶行占比 %（Mod 低估）


# ============================ 共享 ROI 内核 ============================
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
    clip_dn = float(raw.white_level) - black
    is_green = (colors == 1) | (colors == 3)
    g_full = np.where(is_green, bayer - black, np.nan)
    g_meas = np.where(is_green & (bayer < SAT_RAW), bayer - black, np.nan)
    return bin2x2(g_full), bin2x2(g_meas), fr, float((bayer >= SAT_RAW).mean()), clip_dn


def find_roi(g_full):
    """亮区 top-10% 定质心 → 以质心为中心取画面 50% 矩形（binned 尺度）。"""
    H, W = g_full.shape
    thr = np.nanpercentile(g_full, BRIGHT_PCTL)
    ys, xs = np.where(np.isfinite(g_full) & (g_full >= thr))
    if len(ys) == 0:                                    # 全 NaN 兜底（暗场）
        cy, cx = H / 2, W / 2
    else:
        cy, cx = np.median(ys), np.median(xs)
    hy, hx = FRAME_FRAC * H / 2, FRAME_FRAC * W / 2
    r0, r1 = int(np.clip(cy - hy, 0, H - 8)), int(np.clip(cy + hy, 8, H))
    c0, c1 = int(np.clip(cx - hx, 0, W - 8)), int(np.clip(cx + hx, 8, W))
    return r0, r1, c0, c1


def find_roi_frac(g_full, frac):
    """find_roi 的显式 frac 版本（不改全局常量，供 ROI 高度诊断变体 D2 使用）。"""
    global FRAME_FRAC
    old = FRAME_FRAC
    FRAME_FRAC = frac
    try:
        return find_roi(g_full)
    finally:
        FRAME_FRAC = old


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


def gsafe(x):
    """json-safe float。"""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else x


# ============================ v2 单帧读数 ============================
def v2_measure(path, t_row_us=T_ROW_US, roi_override=None, keep_profile=False):
    """v2 单帧口径完整读数（不含相位门）。roi_override 用于组内共用 ROI。"""
    return v2_from_green(path, *load_green(path), t_row_us=t_row_us,
                         roi_override=roi_override, keep_profile=keep_profile)


def v2_from_green(path, g_full, g_meas, fr, satfrac, clip_dn,
                  t_row_us=T_ROW_US, roi_override=None, keep_profile=False):
    """同上，但接受已加载的绿图——供组级流程避免重复 I/O。"""
    roi = roi_override if roi_override is not None else find_roi(g_full)
    prof, sat_rows, sat_row_frac = roi_profile(g_meas, roi, clip_dn)
    n = len(prof)
    ac = detrend(prof, 3)
    cyc, pr = dominant(ac)
    period_raw = 2 * (n / cyc) if cyc > 0 else float("inf")
    f_hz = 1.0 / (period_raw * t_row_us * 1e-6) if np.isfinite(period_raw) and period_raw > 0 else float("nan")
    dc = float(np.nanmean(prof))
    mod = michelson_pct(prof)
    floor = noise_floor_pct(ac, dc)
    tmin, tmax = float(np.nanmin(prof)), float(np.nanmax(prof))

    # ---- 有效性判定（blocking = 使 valid=False）----
    warn, block = [], []
    if not np.isfinite(mod):
        block.append("Mod 不可计算（DC≤0）")
    elif mod > MOD_SENTINEL_PCT:
        block.append(f"A1 哨兵：Mod={mod:.2f}% > {MOD_SENTINEL_PCT}%（p1<0，黑电平过减/负噪声）")
    if cyc < MIN_CYCLES:
        block.append(f"帧内周期数 {cyc:.2f} < {MIN_CYCLES}")
    if pr < MIN_PEAK_RATIO:
        block.append(f"周期性不足 h/med={pr:.0f} < {MIN_PEAK_RATIO}")
    if dc < MIN_DC_DN:
        block.append(f"画面过暗 DC={dc:.1f} DN")
    if np.isfinite(mod) and np.isfinite(floor) and mod < SNR_FACTOR * floor:
        block.append(f"调制接近噪声底（Mod {mod:.3f}% < 3×{floor:.3f}%）")
    if sat_row_frac * 100 > SAT_ROW_WARN:
        warn.append(f"亮相位钳顶 {sat_row_frac*100:.1f}% 行 → Mod 低估")
    if satfrac * 100 > 0.5:
        warn.append(f"饱和像素 {satfrac*100:.2f}%")

    return dict(
        name=os.path.basename(path).replace(".DNG", "").replace(" ", ""),
        path=path, iso=fr.iso, exp_s=fr.exposure_s,
        dc=dc, mod=mod, floor=floor, cyc=cyc, peak_ratio=pr,
        period_raw=period_raw, f_hz=f_hz,
        satfrac_pct=satfrac * 100, sat_row_pct=sat_row_frac * 100,
        tmin=tmin, tmax=tmax, touches0=bool(tmin <= 0.03 * tmax),
        roi=list(roi), n_binned=n, roi_rows_raw=2 * n,
        valid=len(block) == 0, block=block, warn=warn,
        prof=prof if keep_profile else None,
    )
