"""v2 全量重算管线：[v1 冻结管线] × [v2 单帧] × [v2 + 相位前置门] 三列对拍。

A1  Mod 哨兵 100.0% → 100.5%（见 kernel.MOD_SENTINEL_PCT）
A2  相位判别器接成**强制前置门**：本文件内 v2+gate 列的 f/Mod 只有在
    gate verdict == "temporal" 时才输出；spatial / undetermined 一律抑制读数。
    门是前置的——它先于任何频闪结论运行，且不可绕过（没有开关参数）。

铁律：analysis/flicker_core/ 未改一行；冻结代码仅被调用，不被修改。
所有频率基于暂定 t_row=14.36μs，待 E1 复核。

用法：
    python -m scripts.v2.pipeline results/figures/v2_recompute/full.json
"""
import datetime
import glob
import json
import os
import sys
from multiprocessing import Pool

import exifread
import numpy as np

from analysis.flicker_core.loader import (load_frame, saturation_fraction,
                                          ConfigMismatch)
from analysis.flicker_core.measure import measure_frame
from analysis.flicker_core.profile import pick_rolling_axis

from .kernel import (T_ROW_US, load_green, find_roi, find_roi_frac, roi_profile,
                     detrend, dominant, gsafe, v2_from_green)
from .phase_gate import phase_gate, dominant_int

ROOT = "data/captures"


# ============================ 组清单 ============================
def _g(pat):
    return sorted(glob.glob(pat))


def build_groups():
    """(组名, 分类, [路径]) 列表。空目录如实保留以便报告标注。"""
    G = []
    for name in ["BACCHUS", "Housing", "Moon", "Roppongi", "Roppongi2", "Wine", "WuDong"]:
        G.append((f"01_mains_calib/{name}", "WP1 街灯", _g(f"{ROOT}/01_mains_calib/{name}/*.DNG")))

    G.append(("02_robustness", "鲁棒性", _g(f"{ROOT}/02_robustness/**/*.DNG")))

    G.append(("03_dyson/2a", "Dyson 全亮恒流", _g(f"{ROOT}/03_dyson/2a/*.DNG")))
    for iso in ["ISO100", "ISO200", "ISO300", "ISO400", "ISO800"]:
        G.append((f"03_dyson/2b/{iso}", "Dyson 全亮 ISO 阶梯", _g(f"{ROOT}/03_dyson/2b/{iso}/*.DNG")))
    for lv in ["0", "20", "40", "60", "80", "Full"]:
        G.append((f"03_dyson/3a/{lv}", "Dyson 亮度档", _g(f"{ROOT}/03_dyson/3a/{lv}_*.DNG")))
    for lv in ["Cold", "Warm", "Half"]:
        G.append((f"03_dyson/3b/{lv}", "Dyson 色温/半亮", _g(f"{ROOT}/03_dyson/3b/{lv}_*.DNG")))
    for lv in ["Wall", "Poster", "complex"]:
        G.append((f"03_dyson/4/texture/{lv}", "阴性对照·纹理", _g(f"{ROOT}/03_dyson/4/texture/{lv}_*.DNG")))
    G.append(("03_dyson/4/overexposure", "阴性对照·过曝", _g(f"{ROOT}/03_dyson/4/overexposure/*.DNG")))

    G.append(("04_controls", "对照", _g(f"{ROOT}/04_controls/**/*.DNG")))

    for sub in ["B1_iso400", "B2_iso100", "B2_iso800", "B3_dark"]:
        G.append((f"05_noisefloor/{sub}", "噪声底·手电筒", _g(f"{ROOT}/05_noisefloor/{sub}/*.DNG")))

    G.append(("06_calib_freq", "频率标定", _g(f"{ROOT}/06_calib_freq/**/*.DNG")))

    G.append(("07_phase/E2-1_positive_dyson_dim", "相位判别·阳性",
              _g(f"{ROOT}/07_phase_discriminator/E2-1_positive_dyson_dim/*.DNG")))
    G.append(("07_phase/E2-2_negative_dyson_full", "相位判别·阴性",
              _g(f"{ROOT}/07_phase_discriminator/E2-2_negative_dyson_full/*.DNG")))
    for lv in ["0", "40", "60", "80", "Full"]:
        G.append((f"07_phase/E2-3_threshold/{lv}", "相位判别·阈值",
                  _g(f"{ROOT}/07_phase_discriminator/E2-3_threshold/{lv}_*.DNG")))

    for m in ["cloth", "kindle", "microFiberCloth", "paper", "wood"]:
        G.append((f"08_falsepositive/{m}", "假阳性材料", _g(f"{ROOT}/08_falsepositive/E3-a_{m}/*.DNG")))

    G.append(("09_saturation", "饱和", _g(f"{ROOT}/09_saturation/*.DNG")))
    return G


def capture_times(paths):
    """EXIF 亚秒采集时刻 → 帧间隔。

    相位门的前提：帧间隔不是光源周期的整倍数，否则真时域源也会锁相。
    手动逐张按快门（Δt 不规则、~0.4–2 s）时该混淆自动排除——本函数提供证据。
    """
    ts = []
    for p in paths:
        try:
            t = exifread.process_file(open(p, "rb"), details=False)
            d = str(t.get("EXIF DateTimeOriginal", ""))
            sub = str(t.get("EXIF SubSecTimeOriginal", "0"))
            ts.append(datetime.datetime.strptime(d, "%Y:%m:%d %H:%M:%S")
                      + datetime.timedelta(seconds=float("0." + sub.zfill(2))))
        except Exception:
            ts.append(None)
    dts = [gsafe((b - a).total_seconds()) if (a and b) else None
           for a, b in zip(ts, ts[1:])]
    good = [d for d in dts if d is not None]
    return dict(dt_s=dts, dt_min=gsafe(min(good)) if good else None,
                dt_max=gsafe(max(good)) if good else None,
                dt_std=gsafe(np.std(good)) if len(good) > 1 else None,
                irregular=bool(good and (max(good) - min(good)) > 0.05))


# ============================ v1 冻结管线列 ============================
def v1_measure(path):
    """出厂(冻结)管线逐帧读数。原样调用 analysis/flicker_core，未改动。"""
    try:
        fr = load_frame(path, strict=True)
    except ConfigMismatch as e:
        return dict(name=os.path.basename(path).replace(".DNG", "").replace(" ", ""),
                    config_fail=True, reason=str(e), valid=False)
    sat = saturation_fraction(fr)
    chosen, other = pick_rolling_axis(fr.green)
    m = measure_frame(fr, T_ROW_US)
    # v1 的 valid：与 calibrate.py 判据一致（周期数≥3 且 peak_ratio≥50），
    # 外加 measure_frame 的 Mod 不可解。
    blocking = []
    if chosen.cycles_in_frame < 3:
        blocking.append(f"cyc {chosen.cycles_in_frame:.2f}<3")
    if chosen.peak_ratio < 50:
        blocking.append(f"h/med {chosen.peak_ratio:.0f}<50")
    if not np.isfinite(m.mod_percent):
        blocking.append("Mod 不可反解")
    return dict(name=os.path.basename(path).replace(".DNG", "").replace(" ", ""),
                config_fail=False, axis=chosen.axis, other_axis=other.axis,
                other_peak_ratio=gsafe(other.peak_ratio),
                f_hz=gsafe(m.f_hz), mod=gsafe(m.mod_percent), mod_raw=gsafe(m.mod_raw_percent),
                sinc_gain=gsafe(m.sinc_gain), cyc=gsafe(chosen.cycles_in_frame),
                peak_ratio=gsafe(chosen.peak_ratio), period_rows=gsafe(chosen.n / chosen.peak_bin),
                floor=gsafe(m.noise_floor_percent), satfrac_pct=gsafe(sat * 100),
                valid=len(blocking) == 0, block=blocking, warn=list(m.warnings),
                verdict_ieee=m.verdict_ieee1789, verdict_gbt=m.verdict_gbt9473)


# ============================ 组级三列分析 ============================
def analyze_group(item):
    name, kind, paths = item
    out = dict(group=name, kind=kind, n_files=len(paths),
               files=[os.path.basename(p) for p in paths])
    if not paths:
        out["status"] = "empty"
        return out

    # ---- v1 列（逐帧）----
    out["v1"] = [v1_measure(p) for p in paths]

    # ---- 载入绿图（一次 I/O，供 v2 单帧 + 相位门共用）----
    loaded, cfg_fail = [], []
    for p in paths:
        try:
            loaded.append((p,) + load_green(p))
        except ConfigMismatch as e:
            cfg_fail.append(dict(file=os.path.basename(p), reason=str(e)))
    out["config_fail"] = cfg_fail
    if not loaded:
        out["status"] = "config_rejected"
        out["v2"], out["gate"] = [], None
        return out
    out["status"] = "ok"

    out["timing"] = capture_times([x[0] for x in loaded])

    # ---- v2 单帧列 + 相位门，两套 ROI 变体 ----
    #   std  : FRAME_FRAC=0.5  —— 规范 v2 口径（画面中心 50%，为 Dyson ~400 行周期而定）
    #   tall : FRAME_FRAC=0.98 —— 诊断变体，见缺陷 D2：
    #          100Hz 市电条纹周期 ~700 原始行，在 1512 行 ROI 内只有 2.2 个周期，
    #          主峰被 fmin_bin=3 的地板卡死 → 规范口径结构性看不见市电条纹。
    for tag, frac in (("std", 0.5), ("tall", 0.98)):
        v2 = []
        for p, g_full, g_meas, fr, satfrac, clip_dn in loaded:
            r = v2_from_green(p, g_full, g_meas, fr, satfrac, clip_dn,
                              roi_override=find_roi_frac(g_full, frac))
            r.pop("prof", None)
            v2.append({k: (gsafe(v) if isinstance(v, float) else v) for k, v in r.items()})

        if len(loaded) < 2:
            gate = dict(verdict="undetermined", why="单帧，无法做跨帧相位",
                        n_frames=len(loaded), low_power=True, gate_reliable=False)
        else:
            g_full_mean = np.nanmean(np.stack([x[1] for x in loaded]), axis=0)
            roi = find_roi_frac(g_full_mean, frac)
            profs, cycs, cycs_int = [], [], []
            for p, g_full, g_meas, fr, satfrac, clip_dn in loaded:
                prof, _, _ = roi_profile(g_meas, roi, clip_dn)
                profs.append(prof)
                ac = detrend(prof, 3)
                cycs.append(dominant(ac)[0])
                cycs_int.append(dominant_int(ac))   # 整数 argmax，不继承插值缺陷 D1
            gate = phase_gate(profs, float(np.median(cycs_int)),
                              imgs=[x[1] for x in loaded])
            gate["shared_roi"] = [int(x) for x in roi]
            gate["shared_roi_cyc_per_frame"] = [gsafe(c) for c in cycs]
            gate["shared_roi_cyc_int_per_frame"] = [int(c) for c in cycs_int]
            gate["bin_pinned_at_floor"] = bool(np.median(cycs_int) <= 3)

        if tag == "std":
            out["v2"], out["gate"] = v2, gate
        else:
            out["v2_tall"], out["gate_tall"] = v2, gate

    # ---- v2 + 相位前置门列（A2：门不通过则抑制读数）----
    out["v2_gated"] = _gated(out["v2"], out["gate"])
    out["v2_tall_gated"] = _gated(out["v2_tall"], out["gate_tall"])
    return out


def _gated(v2, gate):
    """A2 强制前置门：只有 verdict=="temporal" 且门可信、且有有效帧，才放行读数。"""
    gv = gate["verdict"]
    n_valid = sum(1 for r in v2 if r["valid"])
    passed = (gv == "temporal") and bool(gate.get("gate_reliable")) and n_valid > 0

    def med(key):
        vals = [r[key] for r in v2 if r["valid"] and r[key] is not None]
        return gsafe(np.median(vals)) if vals else None

    if passed:
        note = "读数放行（相位随机 → 时域调制）"
    elif n_valid == 0:
        note = (f"读数抑制：v2 单帧口径 0/{len(v2)} 帧有效（h/med<50、近噪声底或 A1 哨兵），"
                f"相位门附带判为 {gv}，仅供参考")
    elif gv == "spatial":
        note = "读数抑制：**固定空间图样，非真频闪**"
    elif not gate.get("gate_reliable"):
        note = f"读数抑制：相位门不可信（{gate.get('why')}）"
    else:
        note = f"读数抑制：相位判别不确定（{gate.get('why')}），不得下频闪结论"

    return dict(gate_verdict=gv, gate_reliable=gate.get("gate_reliable"),
                low_power=gate.get("low_power"), reading_released=passed,
                f_hz=med("f_hz") if passed else None,
                mod=med("mod") if passed else None,
                n_valid=n_valid, n_frames=len(v2), note=note)


# ============================ t_row 反解（WP1 街灯专用）============================
def trow_from_group(grp, f_ripple_hz=100.0, key="v2"):
    """v2 口径下由 100Hz 市电纹波反解 t_row：t_row = (1/f)/period_raw。"""
    rows = []
    for r in grp.get(key, []):
        per = r.get("period_raw")
        if per and np.isfinite(per) and per > 0:
            rows.append(dict(name=r["name"], period_raw=per,
                             t_row_us=(1.0 / f_ripple_hz) / per * 1e6,
                             valid=r["valid"], cyc=r["cyc"], peak_ratio=r["peak_ratio"]))
    ok = [x["t_row_us"] for x in rows if x["valid"]]
    allv = [x["t_row_us"] for x in rows]
    def stats(v):
        if not v:
            return dict(n=0, mean=None, std=None, cv=None)
        return dict(n=len(v), mean=gsafe(np.mean(v)),
                    std=gsafe(np.std(v, ddof=1)) if len(v) > 1 else None,
                    cv=gsafe(np.std(v, ddof=1) / np.mean(v) * 100) if len(v) > 1 else None)
    return dict(per_frame=rows, valid_only=stats(ok), all_frames=stats(allv))


# ============================ 主流程 ============================
def main():
    outjson = sys.argv[1] if len(sys.argv) > 1 else "results/figures/v2_recompute/full.json"
    os.makedirs(os.path.dirname(outjson) or ".", exist_ok=True)
    groups = build_groups()
    print(f"共 {len(groups)} 组，{sum(len(g[2]) for g in groups)} 帧")
    with Pool(6) as pool:
        results = []
        for i, r in enumerate(pool.imap(analyze_group, groups), 1):
            print(f"  [{i}/{len(groups)}] {r['group']:<40} {r.get('status')} "
                  f"gate={(r.get('gate') or {}).get('verdict')}", flush=True)
            results.append(r)

    by_name = {r["group"]: r for r in results}
    trow = {}
    for name in ["BACCHUS", "Housing", "Moon", "Roppongi", "Roppongi2", "Wine", "WuDong"]:
        k = f"01_mains_calib/{name}"
        if k in by_name and by_name[k].get("v2"):
            trow[name] = dict(std=trow_from_group(by_name[k], key="v2"),
                              tall=trow_from_group(by_name[k], key="v2_tall"),
                              gate_std=by_name[k]["gate"]["verdict"],
                              gate_tall=by_name[k]["gate_tall"]["verdict"],
                              R_corr_std=by_name[k]["gate"].get("R_corr"),
                              R_corr_tall=by_name[k]["gate_tall"].get("R_corr"))

    blob = dict(t_row_us_tentative=T_ROW_US,
                note="所有频率基于暂定 t_row=14.36μs，待 E1 复核",
                a1_mod_sentinel_pct=100.5,
                a2_phase_gate="强制前置门：gate!=temporal 则抑制 f/Mod 读数",
                groups=results, wp1_trow=trow)
    with open(outjson, "w") as f:
        json.dump(blob, f, ensure_ascii=False, indent=2, default=lambda o: None)
    print(f"\nJSON → {outjson}")


if __name__ == "__main__":
    main()
