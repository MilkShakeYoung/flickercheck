"""命令行入口。

标定（市电灯，中国/东京 100 Hz）：
    python -m analysis.flicker_core.cli --calibrate 100 data/captures/01_mains_calib/*.DNG

测量（用标定得到的 t_row）：
    python -m analysis.flicker_core.cli --trow 5.66 data/captures/03_dyson/dim40/*.DNG
"""
import argparse
import glob

from .loader import load_frame, saturation_fraction, ConfigMismatch
from .calibrate import calibrate_frame, calibrate_batch, intra_frame_uniformity
from .measure import measure_frame


def main():
    p = argparse.ArgumentParser(description="FlickerCheck 分析 CLI")
    p.add_argument("files", nargs="+")
    p.add_argument("--calibrate", type=float, metavar="RIPPLE_HZ",
                   help="标定模式：市电纹波频率（东京/中国=100，关西=120）")
    p.add_argument("--trow", type=float, metavar="US",
                   help="测量模式：t_row（微秒）")
    p.add_argument("--no-strict", action="store_true", help="跳过配置指纹校验")
    a = p.parse_args()

    paths = []
    for f in a.files:
        paths.extend(sorted(glob.glob(f)) or [f])

    if a.calibrate:
        results, summary = calibrate_batch(paths, a.calibrate)
        for path, r in zip(paths, results):
            flag = "✓" if r.ok else "✗"
            print(f"{flag} {path}")
            print(f"    axis={r.axis}  period={r.period_rows:.1f} px  "
                  f"cycles={r.cycles_in_frame:.2f}  peak_ratio={r.peak_ratio:.0f}")
            print(f"    t_row = {r.t_row_us:.3f} μs   帧读出 {r.frame_readout_ms:.1f} ms"
                  + ("" if r.ok else f"   [{r.reason}]"))
        print("\n=== V2 帧间稳定 ===")
        print(f"  有效 {summary['n_ok']}/{summary['n_total']} 帧")
        print(f"  t_row = {summary['t_row_us_mean']:.3f} ± {summary['t_row_us_std']:.3f} μs"
              f"  (CV {summary['cv_percent']:.2f}%)")
        # V1 帧内线性（取第一帧）
        fr = load_frame(paths[0], strict=not a.no_strict)
        u = intra_frame_uniformity(fr, a.calibrate)
        print(f"\n=== V1 帧内线性（首帧三段法）===")
        print(f"  三段周期: {[f'{x:.1f}' for x in u['segment_periods_px']]} px"
              f"  离散 {u['spread_percent']:.2f}%  → {'均匀 ✓' if u['uniform'] else '不均匀 ✗'}")
        return

    if not a.trow:
        p.error("测量模式需要 --trow（先跑 --calibrate）")

    for path in paths:
        try:
            fr = load_frame(path, strict=not a.no_strict)
        except ConfigMismatch as e:
            print(f"✗ {path}: {e}")
            continue
        sat = saturation_fraction(fr)
        m = measure_frame(fr, a.trow)
        print(f"\n{path}")
        print(f"  f = {m.f_hz:.1f} Hz   Mod = {m.mod_percent:.2f}% "
              f"(raw {m.mod_raw_percent:.2f}%, sinc增益 {m.sinc_gain:.3f})")
        print(f"  噪声底 ~{m.noise_floor_percent:.2f}%   饱和 {sat*100:.2f}%")
        print(f"  IEEE 1789 : {m.verdict_ieee1789}")
        print(f"  GB/T 9473 : {m.verdict_gbt9473}")
        for w in m.warnings:
            print(f"  ⚠ {w}")


if __name__ == "__main__":
    main()
