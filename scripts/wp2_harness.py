"""WP2 + 组③ 只读分析 harness。

铁律：不修改 analysis/flicker_core/ 任何一行。本脚本只 import 冻结函数，
逐帧调用 load_frame / measure_frame / saturation_fraction / pick_rolling_axis，
把结果打成 JSON 交上层汇总。DC 均值按 measure.py 第77行同口径取自选中轴的剖面。
"""
import json
import sys
import glob

import numpy as np

from analysis.flicker_core.loader import load_frame, saturation_fraction, ConfigMismatch
from analysis.flicker_core.measure import measure_frame
from analysis.flicker_core.profile import pick_rolling_axis
import exifread


def raw_exif(path):
    with open(path, "rb") as f:
        tags = exifread.process_file(f, details=False)
    exp = tags.get("EXIF ExposureTime")
    iso = tags.get("EXIF ISOSpeedRatings")
    return {
        "lens": str(tags.get("EXIF LensModel", "")),
        "exposure": str(exp) if exp else "",
        "iso_exif": str(iso) if iso else "",
    }


def analyze(path, t_row_us):
    rec = {"path": path}
    ex = raw_exif(path)
    rec.update(ex)
    try:
        fr = load_frame(path, strict=True)
    except ConfigMismatch as e:
        rec["config_ok"] = False
        rec["config_error"] = str(e)
        return rec
    rec["config_ok"] = True
    rec["iso"] = fr.iso
    rec["exposure_s"] = fr.exposure_s
    rec["black_level"] = fr.black_level
    rec["white_level"] = fr.white_level
    rec["shape"] = list(fr.green.shape)

    # DC 均值：与 measure.py L73/L77 同口径（选中轴剖面的 nanmean）
    chosen, other = pick_rolling_axis(fr.green)
    rec["dc_mean"] = float(np.nanmean(chosen.profile))
    rec["chosen_axis"] = chosen.axis
    rec["chosen_peak_ratio"] = float(chosen.peak_ratio)
    rec["other_axis"] = other.axis
    rec["other_peak_ratio"] = float(other.peak_ratio)

    sat = saturation_fraction(fr)
    rec["saturation_fraction"] = float(sat)

    m = measure_frame(fr, t_row_us)
    rec["f_hz"] = _f(m.f_hz)
    rec["mod_percent"] = _f(m.mod_percent)
    rec["mod_raw_percent"] = _f(m.mod_raw_percent)
    rec["sinc_gain"] = _f(m.sinc_gain)
    rec["axis"] = m.axis
    rec["cycles_in_frame"] = _f(m.cycles_in_frame)
    rec["noise_floor_percent"] = _f(m.noise_floor_percent)
    rec["verdict_ieee1789"] = m.verdict_ieee1789
    rec["verdict_gbt9473"] = m.verdict_gbt9473
    rec["warnings"] = list(m.warnings)
    return rec


def _f(x):
    x = float(x)
    if np.isnan(x):
        return None
    if np.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def main():
    t_row = float(sys.argv[1])
    paths = []
    for a in sys.argv[2:]:
        paths.extend(sorted(glob.glob(a)) or [a])
    out = [analyze(p, t_row) for p in paths]
    print(json.dumps(out, ensure_ascii=False, indent=None))


if __name__ == "__main__":
    main()
