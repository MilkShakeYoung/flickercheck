"""诊断（只读）：复算两轴 FFT 谱的 top-N 峰，判断 row 轴是否藏有真实时域(flicker)线。

复刻 profile.py 的谱口径（order-3 detrend + hanning + rfft），不 import 私有函数、
不改冻结代码；仅用于把"主峰之外"的谱结构摊开看，回答 Q2。
若 row 轴除低 cycle 的空间包络外，在 100/120 Hz(或其谐波/PWM) 处有干净可分离的线 →
说明有被压下的时域信号；若只有低 cycle 结构峰及其谐波 → Dyson 时域干净(DC 参考)。
"""
import sys, glob, os
import numpy as np
from analysis.flicker_core.loader import load_frame, ConfigMismatch

t_row = float(sys.argv[1]); fs = 1e6 / t_row
paths = []
for a in sys.argv[2:]:
    paths.extend(sorted(glob.glob(a)) or [a])


def detrend(s, order=3):                     # 复刻 profile._detrend
    x = np.arange(len(s)); good = np.isfinite(s)
    return s - np.polyval(np.polyfit(x[good], s[good], order), x)


def topN(green, axis, N=6):
    a = 1 if axis == "row" else 0
    s = np.nanmean(green, axis=a)
    ac = detrend(s); n = len(ac)
    sp = np.abs(np.fft.rfft(np.nan_to_num(ac) * np.hanning(n)))
    med = np.median(sp[3:]) + 1e-12
    order = np.argsort(sp[3:])[::-1] + 3       # 与冻结一致，从 bin>=3 起找
    peaks = []
    for k in order[:N]:
        cyc = k                                # bin≈cycles_in_frame
        f = cyc * fs / n
        peaks.append((int(k), cyc, f, sp[k] / med))
    return n, peaks


for p in paths:
    try:
        fr = load_frame(p, strict=True)
    except ConfigMismatch as e:
        print(f"{os.path.basename(p)} CONFIG FAIL: {e}"); continue
    print(f"\n### {os.path.basename(p)}   fs={fs:.0f}Hz  frame_readout={3024*t_row/1000:.1f}ms")
    print(f"   参考: 若市电 100Hz→cyc≈{100*3024*t_row*1e-6:.2f}; 120Hz→cyc≈{120*3024*t_row*1e-6:.2f}")
    for axis in ("row", "col"):
        n, peaks = topN(fr.green, axis)
        print(f"   [{axis} n={n}] top peaks (bin/cyc, f_Hz, height/median):")
        for k, cyc, f, h in peaks:
            print(f"        bin={k:<4} cyc={cyc:<5} f={f:8.1f}Hz  h/med={h:8.0f}")
