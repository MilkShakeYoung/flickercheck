"""诊断（只读，不改冻结代码）：拆解 Dyson 全亮 mod_raw>100% 的根因。

三问：
  Q1 逐帧 DC 量级 / A(99%)、B(1%)、A-B / 饱和比例，验证"dc 小→爆炸"假设。
  Q2 强制 row 与 col 两轴各自复算（绕过 pick_rolling_axis），对比 peak_ratio、
     ac 幅度(A-B, std)、以及若用该轴得到的 mod_raw。
  Q3 判断 row 轴到底是"无时域信号(Dyson 干净, 期望的 DC 参考)"还是"有信号被 col 假峰压下"。

仅 import 冻结函数：load_frame / analyze_axis / saturation_fraction / _noise_floor / _sinc_gain。
mod_raw、f 均按 measure.py 原式逐字复算，未改动任何算法。
"""
import sys, glob, os
import numpy as np
from analysis.flicker_core.loader import load_frame, saturation_fraction, ConfigMismatch
from analysis.flicker_core.profile import analyze_axis
from analysis.flicker_core.measure import _noise_floor  # 只读复用

t_row = float(sys.argv[1])
fs = 1e6 / t_row

paths = []
for a in sys.argv[2:]:
    paths.extend(sorted(glob.glob(a)) or [a])


def axis_metrics(a):
    """按 measure.py L77-L85 原式逐字复算该轴的 dc / A / B / mod_raw / f / noise_floor。"""
    dc = float(np.nanmean(a.profile))          # measure.py L77
    A = float(np.nanpercentile(a.ac, 99))      # L78
    B = float(np.nanpercentile(a.ac, 1))       # L79
    mod_raw = (A - B) / (2 * dc) * 100 if dc > 0 else float("nan")  # L80
    f = a.peak_bin * fs / a.n                   # L74
    floor = _noise_floor(a.ac, dc)              # L85
    ac_std = float(np.nanstd(a.ac))
    return dict(dc=dc, A=A, B=B, AmB=A - B, ac_std=ac_std, mod_raw=mod_raw,
                f=f, pr=a.peak_ratio, cyc=a.peak_bin, period=a.period_px, floor=floor)


print(f"# t_row={t_row} us  fs={fs:.1f} Hz   (row: n=3024 采样轴; col: n=4032 采样轴)")
print(f"# 冻结 pick_rolling_axis: peak_ratio 高者胜 → 决定 dc/ac 口径\n")
hdr = (f"{'frame':<20} {'axis':<4} {'DC':>8} {'A(99%)':>9} {'B(1%)':>9} {'A-B':>8} "
       f"{'ac_std':>8} {'mod_raw%':>8} {'f_Hz':>8} {'peak_ratio':>10} {'cyc':>7} {'floor%':>7}")
for p in paths:
    try:
        fr = load_frame(p, strict=True)
    except ConfigMismatch as e:
        print(f"{os.path.basename(p):<20} CONFIG FAIL: {e}")
        continue
    row = analyze_axis(fr.green, "row")
    col = analyze_axis(fr.green, "col")
    rm = axis_metrics(row)
    cm = axis_metrics(col)
    chosen = "col" if col.peak_ratio > row.peak_ratio else "row"
    sat = saturation_fraction(fr) * 100
    name = os.path.basename(p).replace(".DNG", "")
    print(hdr if p == paths[0] else "")
    for lab, m in (("row", rm), ("col", cm)):
        star = " <==CHOSEN" if lab == chosen else ""
        print(f"{name:<20} {lab:<4} {m['dc']:>8.1f} {m['A']:>9.1f} {m['B']:>9.1f} {m['AmB']:>8.1f} "
              f"{m['ac_std']:>8.1f} {m['mod_raw']:>8.1f} {m['f']:>8.1f} {m['pr']:>10.0f} {m['cyc']:>7.2f} {m['floor']:>7.2f}{star}")
    print(f"{'':<20} sat={sat:.2f}%  |  ratio col/row: peak_ratio={col.peak_ratio/row.peak_ratio:.1f}x  "
          f"ac_std={cm['ac_std']/rm['ac_std']:.1f}x  (A-B)={cm['AmB']/max(rm['AmB'],1e-9):.1f}x")
