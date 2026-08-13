"""E1 现场验收：一条命令判定这盏灯能不能用来标定 t_row。

    python scripts/e1_field_check.py <目录或glob> [--ripple 100]

**执行顺序不可颠倒**：先过相位门确认条纹是时域的，再反解 t_row。
WP1 就是栽在没做这一步——Wine 组给出 h/med=1388、CV=1.26% 的漂亮谱线，
反解出 14.36 μs 看似完美，实则是 LED 招牌灯管的空间排布，不是市电纹波。
本脚本对判为 spatial / inconclusive 的组**拒绝输出 t_row**。

只读；只调用 analysis/flicker_core_v2 的现成管线，不含任何新算法。
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.flicker_core_v2.pipeline import analyze_group, load_group
from analysis.flicker_core_v2.spectrum import FLOOR_GUARD_BINS, FMIN_BIN, analyze

MIN_FRAMES = 10          # 协议要求；相位门在 n<5 时功效不足
MAX_CV_PCT = 2.0         # V2 帧间稳定判据
MIN_CYCLES_MARGIN = FMIN_BIN + FLOOR_GUARD_BINS   # 主峰须 ≥ 此 bin，否则是地板残差


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="目录 或 glob（如 data/captures/E1_stairwell/*.DNG）")
    ap.add_argument("--ripple", type=float, default=100.0,
                    help="市电纹波频率 Hz：中国全境/日本关东=100，日本关西=120")
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(a.target, "*.DNG"))
                   if os.path.isdir(a.target) else glob.glob(a.target))
    if not paths:
        print(f"✗ 没找到 DNG：{a.target}")
        return 2

    name = os.path.basename(os.path.normpath(a.target))
    print(f"\n{'='*66}\nE1 现场验收 · {name} · {len(paths)} 帧 · 纹波 {a.ripple:.0f} Hz\n{'='*66}")

    loaded, errors = load_group(paths)
    for p, e in errors:
        print(f"  ✗ 配置门拒绝 {os.path.basename(p)}：{e}")
    if not loaded:
        print("\n【结论】✗ NO-GO —— 全部帧配置不符（换镜头=换仪器）")
        return 1

    res = analyze_group(name, loaded)
    ph = res.phase

    # ---------- 第 1 关：帧数 ----------
    print(f"\n[1/4] 帧数        {len(loaded)} 帧", end="  ")
    print("✓" if len(loaded) >= MIN_FRAMES else f"⚠ 少于 {MIN_FRAMES}，相位门功效不足")

    # ---------- 第 2 关：相位门（决定性） ----------
    print(f"[2/4] 相位判别    {res.gate_verdict}", end="  ")
    if ph:
        print(f"(R̄={ph.R_combined:.3f}, 门限 lo={ph.R_lo:.2f} hi={ph.R_hi:.2f}, n={ph.n_frames})")
        print(f"      {ph.reason}")
    else:
        print()
    if res.gate_verdict != "temporal":
        print(f"\n【结论】✗ NO-GO —— 换一盏灯")
        if res.gate_verdict == "spatial":
            print("  条纹锁在场景上，是灯具自身的空间结构（灯管排布/格栅/纹理），不是市电纹波。")
            print("  这正是 WP1 Wine 组的陷阱：谱线可以非常漂亮，但反解出的是几何量不是时间量。")
        else:
            print("  相位判别不确定。多拍几帧（≥10）、保证手动逐张按快门使间隔不规则后重试；")
            print("  若仍不确定，换灯。")
        return 1
    print("      ✓ 条纹相位跨帧随机 → 真时域调制")

    # ---------- 第 3 关：谱质量 ----------
    print(f"[3/4] 谱质量      ", end="")
    specs = [analyze(p.ac) for p in res.per_frame_pre if p.valid]
    if not specs:
        print("✗ 无有效帧")
        print("\n【结论】✗ NO-GO —— 无帧通过预处理")
        return 1
    cyc = np.array([s.peak_bin for s in specs])
    pr = np.array([s.peak_ratio for s in specs])
    nok = sum(s.valid for s in specs)
    print(f"周期数 {np.median(cyc):.2f}（须 ≥{MIN_CYCLES_MARGIN}）  "
          f"h/med {np.median(pr):.0f}  单帧通过 {nok}/{len(specs)}")
    if np.median(cyc) < MIN_CYCLES_MARGIN:
        print(f"      ✗ 主峰贴着 bin 地板 —— 疑为高通残差。让灯面沿条纹排列方向铺满画面，或靠近拍。")
        print("\n【结论】✗ NO-GO —— 周期数不足")
        return 1
    for s in specs[:1]:
        if not s.valid:
            print(f"      ⚠ 首帧未过单帧门：{s.reason}")

    # ---------- 第 4 关：一致性 + 反解 t_row ----------
    print(f"[4/4] 组级一致性  ", end="")
    if not res.consistent:
        print(f"✗\n      {res.note}")
        print("\n【结论】✗ NO-GO —— 读数不自洽")
        return 1
    print(f"✓ 有效 {res.n_valid} 帧，MAD/median {res.f_mad_percent:.1f}%")

    # 相位门已放行 → 此时才允许把条纹当成 a.ripple Hz 来反解 t_row
    good = [s for s in specs if s.valid]
    trow = np.array([(1.0 / a.ripple) / s.period_raw_rows * 1e6 for s in good])
    mean = float(np.mean(trow))
    std = float(np.std(trow, ddof=1)) if len(trow) > 1 else 0.0
    cv = std / mean * 100 if (len(trow) > 1 and mean > 0) else 0.0

    print(f"\n{'-'*66}")
    print(f"  逐帧 t_row (μs): {', '.join(f'{t:.3f}' for t in trow)}")
    print(f"  t_row = {mean:.3f} ± {std:.3f} μs   CV = {cv:.2f}%   "
          f"（判据 CV < {MAX_CV_PCT}%）")
    print(f"  帧读出时间 ≈ {mean * 3024 / 1000:.1f} ms")
    print(f"{'-'*66}")

    if cv < MAX_CV_PCT:
        print(f"\n【结论】✓ GO —— 本组可用于 t_row 标定")
        print(f"  记下 t_row = {mean:.3f} μs。**还需第二盏不同类型的灯交叉验证（V3）**，")
        print(f"  两盏相对差 <2% 才能锁定定值。")
        return 0
    print(f"\n【结论】⚠ 边缘 —— 相位门过了但帧间离散 CV={cv:.2f}% ≥ {MAX_CV_PCT}%")
    print("  多拍几帧再看；若仍不收敛，换一盏更亮/调制更深的灯。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
