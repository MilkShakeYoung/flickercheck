"""v2 全量重算配图（只读）。

    python -m scripts.v2.figures results/figures/v2_recompute/full.json
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False

from .kernel import load_green, find_roi_frac, roi_profile, detrend
from .phase_gate import dominant_int, phase_gate

OUT = "results/figures/v2_recompute"
os.makedirs(OUT, exist_ok=True)
COL = {"spatial": "#d62728", "temporal": "#2ca02c", "undetermined": "#7f7f7f"}


def load(js):
    return json.load(open(js))


# ---------------- 图1：全组相位一致性排序（判别器总览） ----------------
def fig_ranking(d):
    rows = [(g["gate"]["R_corr_multi"], g["group"], g["gate"]["verdict"],
             g["gate"]["n_frames"], g["gate"]["R_lo"], g["gate"]["R_hi"])
            for g in d["groups"] if g.get("status") == "ok"]
    rows.sort(key=lambda r: r[0])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(11, 12))
    ax.barh(y, [r[0] for r in rows], color=[COL[r[2]] for r in rows], alpha=.85)
    for i, r in enumerate(rows):
        ax.plot([r[4], r[4]], [i - .4, i + .4], color="#2ca02c", lw=1.4)
        ax.plot([r[5], r[5]], [i - .4, i + .4], color="#d62728", lw=1.4)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r[1]}  (n={r[3]})" for r in rows], fontsize=8)
    ax.set_xlabel("R̄_corr  配准补偿后·基频与谐波合并的跨帧相位一致性")
    ax.set_xlim(0, 1.05)
    ax.grid(axis="x", alpha=.3)
    ax.set_title("v2 相位前置门总览：R̄→1 = 固定空间图样（非频闪）；R̄→0 = 真时域调制\n"
                 "绿竖线 = 该组 temporal 门限，红竖线 = spatial 门限（随帧数 n 变化）", fontsize=11)
    for v, c, lab in [(0, "#2ca02c", "temporal"), (1, "#d62728", "spatial")]:
        ax.barh([0], [0], color=c, label=lab)
    ax.barh([0], [0], color="#7f7f7f", label="undetermined")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_phase_gate_ranking.png", dpi=130)
    plt.close(fig)


# ---------------- 图2：Q4 Dyson 调光轨迹 ----------------
def fig_dimming(d):
    by = {g["group"]: g for g in d["groups"]}
    lv3a = ["0", "20", "40", "60", "80", "Full"]
    lv3b = ["Half", "Cold", "Warm"]

    def pull(key):
        g = by[key]
        v = g["v2"]
        m = lambda k: float(np.median([r[k] for r in v if r[k] is not None]))
        return m("f_hz"), m("mod"), m("peak_ratio"), sum(r["touches0"] for r in v), len(v), \
            g["gate"]["verdict"], g["gate"]["R_corr_multi"], sum(r["valid"] for r in v)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x = np.arange(len(lv3a))
    data = [pull(f"03_dyson/3a/{l}") for l in lv3a]
    d3b = [pull(f"03_dyson/3b/{l}") for l in lv3b]

    ax = axes[0]
    ax.plot(x, [r[0] for r in data], "o-", color="#1f77b4", label="3a 亮度档")
    ax.scatter([len(lv3a) + i for i in range(3)], [r[0] for r in d3b],
               marker="s", color="#ff7f0e", zorder=3, label="3b 色温/半亮")
    ax.axhline(172, color="#d62728", ls="--", lw=1, label="172 Hz（WP3 结论）")
    ax.set_yscale("log")
    ax.set_xticks(list(x) + [len(lv3a) + i for i in range(3)])
    ax.set_xticklabels(lv3a + lv3b, rotation=45)
    ax.set_ylabel("f* (Hz)  *暂定 t_row=14.36μs"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("频率 vs 档位")

    ax = axes[1]
    for i, (r, lab) in enumerate(zip(data, lv3a)):
        ax.bar(i, r[1], color=COL[r[5]], alpha=.85)
    for i, (r, lab) in enumerate(zip(d3b, lv3b)):
        ax.bar(len(lv3a) + i, r[1], color=COL[r[5]], alpha=.85, hatch="//")
    ax.axhline(100, color="#333", ls=":", lw=1)
    ax.set_xticks(list(x) + [len(lv3a) + i for i in range(3)])
    ax.set_xticklabels(lv3a + lv3b, rotation=45)
    ax.set_ylabel("Mod% (michelson)"); ax.grid(axis="y", alpha=.3)
    ax.set_title("调制深度 vs 档位（填色=相位门判定）")

    ax = axes[2]
    allr = data + d3b
    ax.scatter([r[1] for r in allr], [r[6] for r in allr],
               c=[COL[r[5]] for r in allr], s=90,
               marker="o", edgecolors="k", linewidths=.5)
    for r, lab in zip(allr, lv3a + lv3b):
        ax.annotate(lab, (r[1], r[6]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Mod% "); ax.set_ylabel("R̄_corr（相位一致性）")
    ax.axhline(0.7, color="#d62728", ls="--", lw=1)
    ax.grid(alpha=.3)
    ax.set_title("铁律图示：Mod 高 ≠ 真频闪\n只有 R̄ 低（下方）才是真时域调制")
    fig.suptitle("Q4 · Dyson 调光轨迹（v2 std ROI；频率基于暂定 t_row=14.36μs，待 E1 复核）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(f"{OUT}/fig2_q4_dimming_trajectory.png", dpi=130)
    plt.close(fig)


# ---------------- 通用：多帧剖面叠加 ----------------
def overlay(ax, paths, frac, title):
    loaded = [load_green(p) for p in paths]
    gm = np.nanmean(np.stack([x[0] for x in loaded]), axis=0)
    roi = find_roi_frac(gm, frac)
    profs = [roi_profile(x[1], roi, x[4])[0] for x in loaded]
    kb = float(np.median([dominant_int(detrend(p, 3)) for p in profs]))
    g = phase_gate(profs, kb, imgs=[x[0] for x in loaded])
    xr = np.arange(len(profs[0])) * 2 + roi[0] * 2
    for i, pr in enumerate(profs):
        ax.plot(xr, detrend(pr, 3), lw=.7, alpha=.85)
    ax.set_title(f"{title}\nR̄={g['R_corr_multi']:.3f}  → {g['verdict']}", fontsize=9)
    ax.grid(alpha=.25)
    ax.set_xlabel("raw 行号")
    return g


def fig_overlays(d):
    # Q1 街灯 + Q3 手电筒 + Q5 假阳性 + Dyson 阳性，同图对比
    panels = [
        ("data/captures/01_mains_calib/Wine/*.DNG", .98, "Q1 街灯 Wine（v1 的 t_row 锚点）"),
        ("data/captures/01_mains_calib/WuDong/*.DNG", .98, "Q1 街灯 WuDong"),
        ("data/captures/05_noisefloor/B1_iso400/*.DNG", .5, "Q3 手电筒 B1_iso400"),
        ("data/captures/08_falsepositive/E3-a_wood/*.DNG", .5, "Q5 木纹（已知假阳性）"),
        ("data/captures/08_falsepositive/E3-a_kindle/*.DNG", .5, "Q5 Kindle"),
        ("data/captures/03_dyson/3b/Warm_*.DNG", .5, "Dyson 3b/Warm（真 PWM 对照）"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5))
    for ax, (pat, frac, title) in zip(axes.ravel(), panels):
        overlay(ax, sorted(glob.glob(pat)), frac, title)
    fig.suptitle("同组多帧 ROI 剖面叠加 —— 帧间隔不规则（0.4–2.0 s 手动快门）。\n"
                 "若为真时域调制，各帧条纹必然错开；完全重合 = 图样锁在场景上 = 非频闪", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .90])
    fig.savefig(f"{OUT}/fig3_profile_overlays.png", dpi=130)
    plt.close(fig)


# ---------------- 图4：v1 vs v2 对拍散点 ----------------
def fig_v1v2(d):
    f1, f2, m1, m2, cols = [], [], [], [], []
    for g in d["groups"]:
        if g.get("status") != "ok":
            continue
        c = COL[g["gate"]["verdict"]]
        for a, b in zip(g["v1"], g["v2"]):
            if a.get("config_fail"):
                continue
            if a["f_hz"] is not None and b["f_hz"] is not None:
                f1.append(a["f_hz"]); f2.append(b["f_hz"])
                m1.append(a["mod"] if a["mod"] is not None else np.nan)
                m2.append(b["mod"] if b["mod"] is not None else np.nan)
                cols.append(c)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axes[0]
    ax.scatter(f1, f2, c=cols, s=26, alpha=.75, edgecolors="none")
    lim = [-400, 3200]
    ax.plot(lim, lim, "k--", lw=1, label="y=x")
    ax.axvline(0, color="#d62728", lw=.8); ax.axhline(0, color="#d62728", lw=.8)
    ax.set_xlim(lim); ax.set_ylim(-200, 3200)
    ax.set_xlabel("v1 冻结管线 f (Hz)"); ax.set_ylabel("v2 单帧 f (Hz)")
    ax.set_title("逐帧频率对拍：几乎不相关\n（v1 左侧负频率 = 抛物线插值缺陷 D1）")
    ax.grid(alpha=.3); ax.legend(fontsize=8)

    ax = axes[1]
    ax.scatter(m1, m2, c=cols, s=26, alpha=.75, edgecolors="none")
    ax.plot([0, 500], [0, 500], "k--", lw=1)
    ax.axhline(100.5, color="#d62728", ls="--", lw=1.2, label="A1 哨兵 100.5%")
    ax.axhline(100, color="#333", ls=":", lw=1, label="michelson 物理上界 100%")
    ax.set_xlabel("v1 Mod% "); ax.set_ylabel("v2 Mod% (michelson)")
    ax.set_xlim(0, 500); ax.set_ylim(0, 110)
    ax.set_title("调制深度对拍：v1 大量 >100%（最高 829%）\nv2 michelson 收敛，但 22 帧仍撞 A1 哨兵")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    for c, lab in COL.items():
        axes[0].scatter([], [], c=lab, label=c)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("v1 冻结管线 vs v2 单帧（着色 = 该组相位门判定）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, .92])
    fig.savefig(f"{OUT}/fig4_v1_vs_v2.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    d = load(sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/full.json")
    for fn in (fig_ranking, fig_dimming, fig_overlays, fig_v1v2):
        print(">>", fn.__name__, flush=True)
        fn(d)
    print("图 →", OUT)
