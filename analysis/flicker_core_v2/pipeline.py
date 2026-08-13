"""v2 编排层：多帧输入 → 相位前置门 → 通过才进单帧测量。

这一层此前不存在（模块只有 preprocess/spectrum/phase/measure 四件，
没有把它们串起来的东西），A4 补上。

强制顺序（不可绕过，无开关参数）：

    load_group          多帧 DNG → binned 绿图
        ↓
    共享绝对 ROI        由组平均图定位一次，全组共用
        ↓               （phase.py 硬性前提：逐帧质心会引入伪位移）
    preprocess ×N       同一 roi_bbox
        ↓
    ┌─ phase.discriminate ──────────────────────┐
    │  overall == 'temporal'  → 放行            │
    │  overall == 'spatial'   → 判定为固定图样  │  ← 前置门
    │  overall == 'inconclusive' → 不下结论     │
    └───────────────────────────────────────────┘
        ↓ 仅 temporal 才继续
    spectrum.analyze + measure ×N → 频闪读数

设计要点：**门在测量之前**。spatial 组根本不产生 f/Mod 读数，
而不是"先测出来再打个标签"—— 后者在 UI 上必然泄漏成假阳性。

铁律：Mod% 高、h/med 高、跨帧周期复现好，三条都不能证明真频闪。
只有相位一致性、波形形态、参数响应能判别。

DNG 读取复用冻结的 analysis.flicker_core.loader.load_frame（仅取 config 门
与黑电平，未修改其任何一行）；raw Bayer 由 rawpy 另读供 binning。
"""
from dataclasses import dataclass, field

import numpy as np

from .measure import Measurement, measure, parse_exposure  # noqa: F401
from .phase import PhaseResult, discriminate
from .preprocess import SAT_RAW, bayer_bin_green, extract_roi, preprocess
from .spectrum import FMIN_BIN, analyze

T_ROW_US_TENTATIVE = 14.36   # 暂定值，待 E1 复核。见 WP1 报告：其物理前提存疑。


@dataclass
class GroupResult:
    name: str
    n_frames: int
    roi_bbox: tuple = None
    phase: PhaseResult = None
    gate_passed: bool = False
    gate_verdict: str = "inconclusive"
    measurements: list = field(default_factory=list)   # 仅在放行时非空
    f_hz: float = np.nan                               # 组代表值（中位数）
    mod_percent: float = np.nan
    n_valid: int = 0
    note: str = ""
    per_frame_pre: list = field(default_factory=list)  # 诊断用，始终填充
    errors: list = field(default_factory=list)


def load_group(paths, strict: bool = True):
    """多帧 DNG → [(path, binned绿图, exposure_s, iso)]。config 门走冻结 loader。"""
    import rawpy
    from analysis.flicker_core.loader import ConfigMismatch, load_frame

    out, errors = [], []
    for p in paths:
        try:
            fr = load_frame(p, strict=strict)
        except ConfigMismatch as e:
            errors.append((p, f"配置不符：{e}"))
            continue
        raw = rawpy.imread(p)
        bayer = raw.raw_image_visible.astype(np.float64) - fr.black_level
        gb = bayer_bin_green(bayer, raw.raw_colors_visible)
        out.append((p, gb, fr.exposure_s, fr.iso))
    return out, errors


def shared_roi(gbs):
    """由组平均图定位一次 ROI，全组共用同一绝对坐标。"""
    mean_img = np.nanmean(np.stack(gbs), axis=0)
    _, bbox = extract_roi(mean_img)
    return bbox


def analyze_group(name, loaded, t_row_us: float = T_ROW_US_TENTATIVE,
                  gate: bool = True) -> GroupResult:
    """loaded: load_group 的输出。gate=False 仅供诊断对拍，正式路径恒为 True。"""
    res = GroupResult(name=name, n_frames=len(loaded))
    if not loaded:
        res.note = "无可用帧"
        return res

    gbs = [x[1] for x in loaded]
    bbox = shared_roi(gbs)
    if bbox is None:
        res.note = "共享 ROI 定位失败：亮区不足"
        return res
    res.roi_bbox = bbox

    pres = [preprocess(gb, roi_bbox=bbox, pre_binned=True) for gb in gbs]
    res.per_frame_pre = pres
    ok = [p for p in pres if p.valid]
    if not ok:
        res.note = "全部帧 ROI 预处理失败"
        return res

    # ── 相位前置门 ──
    profiles = np.array([p.profile for p in ok])
    specs_probe = [analyze(p.ac) for p in ok]
    cand = [int(round(s.peak_bin)) for s in specs_probe
            if np.isfinite(s.peak_bin) and s.peak_bin >= FMIN_BIN]
    gate_bin = int(np.median(cand)) if cand else FMIN_BIN
    ph = discriminate(profiles, [gate_bin], imgs=[g for g, p in zip(gbs, pres) if p.valid])
    res.phase = ph
    res.gate_verdict = ph.overall

    if gate and ph.overall != "temporal":
        res.gate_passed = False
        res.note = ("固定空间图样，非真频闪 —— 读数不产生" if ph.overall == "spatial"
                    else f"相位判别不确定，不得下频闪结论（{ph.reason}）")
        return res
    res.gate_passed = True

    # ── 仅在放行后才做频闪测量 ──
    for (p, gb, exp_s, iso), pre in zip(loaded, pres):
        if not pre.valid:
            continue
        spec = analyze(pre.ac)
        res.measurements.append(measure(pre, spec, t_row_us, exp_s))

    good = [m for m in res.measurements if m.valid]
    res.n_valid = len(good)
    if good:
        res.f_hz = float(np.median([m.f_hz for m in good]))
        res.mod_percent = float(np.median([m.mod_percent for m in good]))
        res.note = f"读数放行（相位随机 → 时域调制），{len(good)}/{len(res.measurements)} 帧有效"
    else:
        res.note = ("相位门放行，但无帧通过单帧质量门："
                    + "; ".join(sorted({m.reason for m in res.measurements})[:2]))
    return res


def analyze_paths(name, paths, t_row_us: float = T_ROW_US_TENTATIVE, gate: bool = True):
    loaded, errors = load_group(paths)
    res = analyze_group(name, loaded, t_row_us, gate)
    res.errors = errors
    if errors and not loaded:
        res.note = f"全部帧被配置门拒绝（{errors[0][1]}）"
    return res
