"""官方 v2（改前 / 改后）与重建版 三列对拍全量验证。

    # 1) 从 git 重建"改前"快照（顶层包，避免与仓库的 analysis 包冲突）
    SNAP=/tmp/v2_pristine && mkdir -p $SNAP/flicker_core_v2_pristine
    for f in __init__ preprocess spectrum phase measure; do
        git show 74d23da:analysis/flicker_core_v2/$f.py > $SNAP/flicker_core_v2_pristine/$f.py
    done
    # 2) 跑对拍
    python scripts/v2_official_validation.py $SNAP results/figures/v2_recompute/official_validation.json

提交 74d23da = "Add analysis/flicker_core_v2"，即 tar 原样、未做任何修复的状态。
（该提交在 2026-08-13 的历史重写中由 abcb7c7 改号，内容未变。）

三列：
  A  重建版      scripts/v2/（本轮早先据 A1/A2 描述重建）—— 读 full.json
  B  官方v2改前  analysis/flicker_core_v2 的 tar 原样（无 pipeline，无门，
                 ROI 双向裁剪，哨兵 100.0，measure 无效分支必崩）
  C  官方v2改后  A0–A4 修复后（全高 ROI + p1夹0 + R_corr + 强制前置门）

B 列没有编排层，只能逐帧跑 preprocess→spectrum→measure；其 phase.discriminate
另外在**与 C 完全相同的共享 ROI 剖面**上跑一遍，以便公平对比两种相位判据。

铁律：analysis/flicker_core/ 不改一行；本脚本只读。
"""
import glob
import json
import os
import sys

import numpy as np
import rawpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 仓库根
sys.path.append(os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "."))              # pristine 快照

from analysis.flicker_core.loader import ConfigMismatch, load_frame

# ---- C 列：改后的官方 v2 ----
from analysis.flicker_core_v2 import pipeline as fixed_pipeline
from analysis.flicker_core_v2.preprocess import bayer_bin_green
from analysis.flicker_core_v2.measure import measure as fixed_measure
from analysis.flicker_core_v2.spectrum import analyze as fixed_analyze

# ---- B 列：改前的官方 v2（原样快照）----
from flicker_core_v2_pristine import measure as pm
from flicker_core_v2_pristine import phase as pph
from flicker_core_v2_pristine import preprocess as ppre
from flicker_core_v2_pristine import spectrum as pspec

T_ROW = 14.36
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/figures/v2_recompute/official_validation.json"


def g(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else x


def build_groups():
    R = "data/captures"
    G = []
    for n in ["BACCHUS", "Housing", "Moon", "Roppongi", "Roppongi2", "Wine", "WuDong"]:
        G.append((f"01_mains_calib/{n}", sorted(glob.glob(f"{R}/01_mains_calib/{n}/*.DNG"))))
    G.append(("03_dyson/2a", sorted(glob.glob(f"{R}/03_dyson/2a/*.DNG"))))
    for iso in ["ISO100", "ISO200", "ISO300", "ISO400", "ISO800"]:
        G.append((f"03_dyson/2b/{iso}", sorted(glob.glob(f"{R}/03_dyson/2b/{iso}/*.DNG"))))
    for lv in ["0", "20", "40", "60", "80", "Full"]:
        G.append((f"03_dyson/3a/{lv}", sorted(glob.glob(f"{R}/03_dyson/3a/{lv}_*.DNG"))))
    for lv in ["Cold", "Warm", "Half"]:
        G.append((f"03_dyson/3b/{lv}", sorted(glob.glob(f"{R}/03_dyson/3b/{lv}_*.DNG"))))
    for lv in ["Wall", "Poster", "complex"]:
        G.append((f"03_dyson/4/texture/{lv}", sorted(glob.glob(f"{R}/03_dyson/4/texture/{lv}_*.DNG"))))
    G.append(("03_dyson/4/overexposure", sorted(glob.glob(f"{R}/03_dyson/4/overexposure/*.DNG"))))
    for s in ["B1_iso400", "B2_iso100", "B2_iso800", "B3_dark"]:
        G.append((f"05_noisefloor/{s}", sorted(glob.glob(f"{R}/05_noisefloor/{s}/*.DNG"))))
    G.append(("07_phase/E2-1_positive_dyson_dim",
              sorted(glob.glob(f"{R}/07_phase_discriminator/E2-1_positive_dyson_dim/*.DNG"))))
    G.append(("07_phase/E2-2_negative_dyson_full",
              sorted(glob.glob(f"{R}/07_phase_discriminator/E2-2_negative_dyson_full/*.DNG"))))
    for lv in ["0", "40", "60", "80", "Full"]:
        G.append((f"07_phase/E2-3_threshold/{lv}",
                  sorted(glob.glob(f"{R}/07_phase_discriminator/E2-3_threshold/{lv}_*.DNG"))))
    for m in ["cloth", "kindle", "microFiberCloth", "paper", "wood"]:
        G.append((f"08_falsepositive/{m}", sorted(glob.glob(f"{R}/08_falsepositive/E3-a_{m}/*.DNG"))))
    G.append(("09_saturation", sorted(glob.glob(f"{R}/09_saturation/*.DNG"))))
    return [x for x in G if x[1]]


def run_group(name, paths):
    out = {"group": name, "n_files": len(paths)}
    loaded, cfg_fail, pristine = [], [], []

    for p in paths:
        try:
            fr = load_frame(p, strict=True)
        except ConfigMismatch as e:
            cfg_fail.append({"file": os.path.basename(p), "reason": str(e)})
            continue
        raw = rawpy.imread(p)
        bayer = raw.raw_image_visible.astype(np.float64) - fr.black_level
        colors = raw.raw_colors_visible

        # ---- B 列：官方 v2 改前，逐帧、自有 ROI、无门 ----
        rec = {"name": os.path.basename(p).replace(".DNG", "").replace(" ", "")}
        try:
            pre_b = ppre.preprocess(bayer, colors)
            spec_b = pspec.analyze(pre_b.ac) if pre_b.valid else None
            if spec_b is None:
                rec.update(crashed=False, valid=False, reason=pre_b.reason)
            m_b = pm.measure(pre_b, spec_b, T_ROW, fr.exposure_s)
            rec.update(crashed=False, valid=bool(m_b.valid), f_hz=g(m_b.f_hz),
                       mod=g(m_b.mod_percent), cyc=g(m_b.cycles_in_frame),
                       peak_ratio=g(m_b.peak_ratio), sat=g(m_b.sat_fraction * 100
                                                           if np.isfinite(m_b.sat_fraction) else np.nan),
                       roi_raw_rows=pre_b.raw_rows, reason=m_b.reason)
        except Exception as e:
            rec.update(crashed=True, valid=False, reason=f"{type(e).__name__}: {e}")
        pristine.append(rec)

        gb = bayer_bin_green(bayer, colors)
        loaded.append((p, gb, fr.exposure_s, fr.iso))
        del bayer, colors

    out["config_fail"] = cfg_fail
    out["B_pristine"] = pristine
    if not loaded:
        out["status"] = "config_rejected"
        return out
    out["status"] = "ok"

    # ---- C 列：官方 v2 改后（完整编排 + 强制前置门）----
    res = fixed_pipeline.analyze_group(name, loaded, T_ROW, gate=True)
    ph = res.phase
    out["C_fixed"] = {
        "gate_verdict": res.gate_verdict, "gate_passed": bool(res.gate_passed),
        "R_combined": g(ph.R_combined) if ph else None,
        "R_lo": g(ph.R_lo) if ph else None, "R_hi": g(ph.R_hi) if ph else None,
        "harmonic_bins": ph.harmonic_bins if ph else [],
        "control_R": g(ph.control_R) if ph else None,
        "reg_ok": bool(ph.registration_ok) if ph else None,
        "low_power": bool(ph.low_power) if ph else None,
        "shift_std_raw": g(ph.shift_std_raw_rows) if ph else None,
        "f_hz": g(res.f_hz), "mod": g(res.mod_percent),
        "n_valid": res.n_valid, "note": res.note,
        "consistent": bool(res.consistent),
        "f_spread_pct": g(res.f_spread_percent), "f_mad_pct": g(res.f_mad_percent),
        "f_resolution_pct": g(res.f_resolution_percent),
        "roi_bbox": [int(v) for v in res.roi_bbox] if res.roi_bbox else None,
        "roi_raw_rows": res.per_frame_pre[0].raw_rows if res.per_frame_pre else None,
    }
    # 逐帧诊断（即使被门拦下也算，用于看 ROI/周期数/哨兵效果）
    diag = []
    for (p, gb, exp_s, iso), pre in zip(loaded, res.per_frame_pre):
        if not pre.valid:
            diag.append({"name": os.path.basename(p), "valid": False, "reason": pre.reason})
            continue
        sp = fixed_analyze(pre.ac)
        mm = fixed_measure(pre, sp, T_ROW, exp_s)
        diag.append({"name": os.path.basename(p).replace(".DNG", "").replace(" ", ""),
                     "cyc": g(sp.peak_bin), "peak_ratio": g(sp.peak_ratio),
                     "f_hz": g(mm.f_hz), "mod": g(mm.mod_percent),
                     "mod_raw": g(mm.mod_raw_percent), "sat": g(pre.sat_fraction * 100),
                     "roi_raw_rows": pre.raw_rows, "valid": bool(mm.valid),
                     "reason": mm.reason})
    out["C_per_frame"] = diag

    # ---- B 列相位判据：在与 C 完全相同的共享 ROI 剖面上跑，公平对比 ----
    okpre = [p for p in res.per_frame_pre if p.valid]
    if len(okpre) >= 3:
        profiles = np.array([p.profile for p in okpre])
        gate_bin = ph.per_bin[0].bin_index if (ph and ph.per_bin) else 3
        try:
            pr = pph.discriminate(profiles, [gate_bin])
            pb = pr.per_bin[0] if pr.per_bin else None
            out["B_phase_ratio_criterion"] = {
                "overall": pr.overall, "gate_bin": gate_bin,
                "R_observed": g(pb.R_observed) if pb else None,
                "R_predicted": g(pb.R_predicted) if pb else None,
                "shift_std_raw": g(pr.shift_std_raw_rows), "reason": pr.reason,
            }
        except Exception as e:
            out["B_phase_ratio_criterion"] = {"overall": "ERROR", "reason": f"{type(e).__name__}: {e}"}
    return out


if __name__ == "__main__":
    groups = build_groups()
    print(f"{len(groups)} 组 / {sum(len(p) for _, p in groups)} 帧")
    res = []
    for i, (n, p) in enumerate(groups, 1):
        r = run_group(n, p)
        c = r.get("C_fixed", {})
        nb_crash = sum(1 for x in r["B_pristine"] if x.get("crashed"))
        print(f"  [{i}/{len(groups)}] {n:<36} B崩={nb_crash}/{len(r['B_pristine'])} "
              f"C门={c.get('gate_verdict')} R̄={c.get('R_combined')}", flush=True)
        res.append(r)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({"t_row_us_tentative": T_ROW, "groups": res}, f,
                  ensure_ascii=False, indent=2, default=lambda o: None)
    print("JSON →", OUT)
