"""诊断：逐帧对比 row / col 两轴的频域特征（只调用冻结 analyze_axis）。

目的：判断 col 轴是否为空间结构假峰、row 轴是否藏有真实时序(PWM)信号。
f 由 measure.py 同式换算：f = peak_bin * (1e6/t_row_us) / n。不改任何冻结代码。
"""
import sys, glob, os
import numpy as np
from analysis.flicker_core.loader import load_frame, ConfigMismatch
from analysis.flicker_core.profile import analyze_axis

t_row = float(sys.argv[1])
fs = 1e6 / t_row
paths = []
for a in sys.argv[2:]:
    paths.extend(sorted(glob.glob(a)) or [a])

print(f"{'frame':<22} | {'ROW(3024) axis: f  cyc  pr  period':<40} | {'COL(4032) axis: f  cyc  pr  period':<40} | chosen")
for p in paths:
    try:
        fr = load_frame(p, strict=True)
    except ConfigMismatch as e:
        print(f"{os.path.basename(p):<22} | CONFIG FAIL: {e}")
        continue
    row = analyze_axis(fr.green, "row")
    col = analyze_axis(fr.green, "col")
    def line(a):
        f = a.peak_bin * fs / a.n
        per = a.period_px
        pers = "inf" if not np.isfinite(per) else f"{per:.0f}"
        return f"f={f:8.1f} cyc={a.peak_bin:6.2f} pr={a.peak_ratio:7.0f} per={pers:>6}"
    chosen = "col" if col.peak_ratio > row.peak_ratio else "row"
    print(f"{os.path.basename(p):<22} | {line(row)} | {line(col)} | {chosen}")
