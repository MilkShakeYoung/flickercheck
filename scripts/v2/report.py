"""生成 results/calibration/full_recompute_2026-08-13.md 的三列对比表部分。

    python -m scripts.v2.report results/figures/v2_recompute/full.json > /tmp/tables.md
"""
import json
import sys

import numpy as np


def med(v, k):
    x = [r[k] for r in v if r.get(k) is not None]
    return float(np.median(x)) if x else float("nan")


def f(x, n=1):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


VMARK = {"spatial": "🔴 spatial", "temporal": "🟢 temporal", "undetermined": "⚪ undet."}


def group_row(g):
    """一组 → 三列对比的一行（v1 / v2单帧 / v2+相位门），取组内中位数。"""
    if g.get("status") == "empty":
        return None
    name = g["group"]
    if g.get("status") == "config_rejected":
        return (f"| `{name}` | {g['n_files']} | **全部作废**（{g['config_fail'][0]['reason']}） "
                f"| — | — | — | — | — | — | — | — | — | — | — | — |")
    v1 = [r for r in g["v1"] if not r.get("config_fail")]
    v2, ga, gd = g["v2"], g["gate"], g["v2_gated"]
    n = g["n_files"]
    v1ok = sum(r["valid"] for r in v1)
    v2ok = sum(r["valid"] for r in v2)
    rel = "" if ga.get("gate_reliable", True) else "⚠"
    lp = "ᴸᴾ" if ga.get("low_power") else ""
    gated_f = f(gd["f_hz"]) if gd["reading_released"] else "**抑制**"
    gated_m = f(gd["mod"]) if gd["reading_released"] else "**抑制**"
    return (f"| `{name}` | {n} "
            f"| {f(med(v1,'f_hz'),0)} | {f(med(v1,'mod'))} | {f(med(v1,'cyc'),2)} | {f(med(v1,'peak_ratio'),0)} | {v1ok}/{len(v1)} "
            f"| {f(med(v2,'f_hz'),0)} | {f(med(v2,'mod'))} | {f(med(v2,'cyc'),2)} | {f(med(v2,'peak_ratio'),0)} | {f(med(v2,'satfrac_pct'),2)} | {v2ok}/{len(v2)} "
            f"| {VMARK[ga['verdict']]}{rel}{lp} | {f(ga['R_corr_multi'],3)} | {gated_f} | {gated_m} |")


HEAD = ("| 组 | 帧 | v1 f\\* | v1 Mod% | v1 cyc | v1 h/med | v1 valid "
        "| v2 f\\* | v2 Mod% | v2 cyc | v2 h/med | 饱和% | v2 valid "
        "| 相位判定 | R̄_corr | 门后 f\\* | 门后 Mod% |\n"
        "|---|--:|--:|--:|--:|--:|:--:|--:|--:|--:|--:|--:|:--:|:--|--:|--:|--:|")

SECTIONS = [
    ("01 · WP1 市电标定街灯", lambda n: n.startswith("01_mains_calib")),
    ("03 · Dyson 2a / 2b（全亮：恒流 vs ISO 阶梯）", lambda n: n.startswith("03_dyson/2a") or n.startswith("03_dyson/2b")),
    ("03 · Dyson 3a / 3b（亮度档 / 色温）", lambda n: n.startswith("03_dyson/3a") or n.startswith("03_dyson/3b")),
    ("03 · Dyson 4（阴性对照：纹理 / 过曝）", lambda n: n.startswith("03_dyson/4")),
    ("05 · 噪声底（iPhone 15 Pro 手电筒 + 暗场）", lambda n: n.startswith("05_noisefloor")),
    ("07 · 相位判别器专项（E2）", lambda n: n.startswith("07_phase")),
    ("08 · 假阳性材料（E3-a）", lambda n: n.startswith("08_falsepositive")),
    ("09 · 饱和", lambda n: n.startswith("09_saturation")),
    ("空组（本轮无数据）", lambda n: n in ("02_robustness", "04_controls", "06_calib_freq")),
]


def main():
    d = json.load(open(sys.argv[1]))
    out = []
    for title, pred in SECTIONS:
        gs = [g for g in d["groups"] if pred(g["group"])]
        if not gs:
            continue
        out.append(f"\n### {title}\n")
        if title.startswith("空组"):
            for g in gs:
                out.append(f"- `{g['group']}` — 目录存在但无 DNG，本轮无法评估。")
            continue
        out.append(HEAD)
        for g in gs:
            r = group_row(g)
            if r:
                out.append(r)
    print("\n".join(out))


if __name__ == "__main__":
    main()
