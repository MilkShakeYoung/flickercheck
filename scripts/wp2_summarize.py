"""汇总 harness JSON，打印审阅用摘要（只读，不碰冻结代码）。"""
import json
import sys
import os
import re
import numpy as np

SP = sys.argv[1]

def load(name):
    with open(os.path.join(SP, name)) as f:
        return json.load(f)

def num(x):
    if x is None: return float("nan")
    if x == "inf": return float("inf")
    if x == "-inf": return float("-inf")
    return float(x)

def base(p):
    return os.path.basename(p)

def show_frame(r):
    if not r.get("config_ok", False):
        print(f"  ✗CONFIG {base(r['path'])}: {r.get('config_error')}")
        return
    f = num(r["f_hz"]); mod = num(r["mod_percent"]); modr = num(r["mod_raw_percent"])
    g = num(r["sinc_gain"]); nf = num(r["noise_floor_percent"]); dc = num(r["dc_mean"])
    sat = num(r["saturation_fraction"]) * 100
    mods = "nan" if np.isnan(mod) else f"{mod:.2f}"
    print(f"  {base(r['path']):<22} axis={r['chosen_axis']}(pr={r['chosen_peak_ratio']:.0f}/oth={r['other_peak_ratio']:.0f}) "
          f"f={f:7.1f} modraw={modr:6.2f}% mod={mods:>7}% g={g:.3f} nf={nf:5.2f}% DC={dc:8.1f} sat={sat:.2f}% cyc={num(r['cycles_in_frame']):.1f}")
    if r["warnings"]:
        for w in r["warnings"]:
            print(f"      ⚠ {w}")

def stats(vals):
    vals = [v for v in vals if not (isinstance(v,float) and (np.isnan(v) or np.isinf(v)))]
    if not vals: return (float("nan"), float("nan"), 0)
    a = np.array(vals, float)
    return (float(a.mean()), float(a.std(ddof=1)) if len(a)>1 else float("nan"), len(a))

def group_stats(recs, label):
    ok = [r for r in recs if r.get("config_ok")]
    modraw = [num(r["mod_raw_percent"]) for r in ok]
    mod = [num(r["mod_percent"]) for r in ok]
    nf = [num(r["noise_floor_percent"]) for r in ok]
    dc = [num(r["dc_mean"]) for r in ok]
    f = [num(r["f_hz"]) for r in ok]
    sat = [num(r["saturation_fraction"])*100 for r in ok]
    axes = [r["chosen_axis"] for r in ok]
    mr = stats(modraw); mc = stats(mod); nff = stats(nf); ff = stats(f); dcm = stats(dc); sm = stats(sat)
    print(f"--- {label}: n_ok={len(ok)}/{len(recs)}  axes={dict((x,axes.count(x)) for x in set(axes))}")
    print(f"    Mod_raw = {mr[0]:.3f} ± {mr[1]:.3f}%  (n={mr[2]})")
    print(f"    Mod_corr= {mc[0]:.3f} ± {mc[1]:.3f}%  (n={mc[2]})")
    print(f"    noise_floor = {nff[0]:.3f} ± {nff[1]:.3f}%  (n={nff[2]})")
    print(f"    f = {ff[0]:.2f} ± {ff[1]:.2f} Hz    DC = {dcm[0]:.1f}    sat = {sm[0]:.3f}%")
    return {"mod_raw": mr, "mod": mc, "nf": nff, "f": ff, "dc": dcm, "sat": sm, "n_ok": len(ok), "n": len(recs), "axes": axes}

print("\n########## 2a NOISE FLOOR (全亮) ##########")
g2a = load("g2a.json")
for r in g2a: show_frame(r)
group_stats(g2a, "2a")

print("\n########## 2b ISO LADDER ##########")
g2b = load("g2b.json")
# group by ISO folder
byiso = {}
for r in g2b:
    m = re.search(r"ISO(\d+)", r["path"])
    k = m.group(1) if m else "?"
    byiso.setdefault(k, []).append(r)
for iso in sorted(byiso, key=lambda x: int(x)):
    print(f"\n  == ISO{iso} ==")
    for r in byiso[iso]: show_frame(r)
    group_stats(byiso[iso], f"ISO{iso}")

print("\n########## 3a DIMMING SWEEP ##########")
g3a = load("g3a.json")
bylvl = {}
for r in g3a:
    m = re.match(r"(\w+?)_IMG", base(r["path"]))
    k = m.group(1) if m else "?"
    bylvl.setdefault(k, []).append(r)
order = ["0","20","40","60","80","Full"]
for lvl in sorted(bylvl, key=lambda x: order.index(x) if x in order else 99):
    print(f"\n  == level {lvl} ==")
    for r in bylvl[lvl]: show_frame(r)
    group_stats(bylvl[lvl], f"lvl{lvl}")

print("\n########## 3b COLD/WARM/HALF ##########")
g3b = load("g3b.json")
bytemp = {}
for r in g3b:
    m = re.match(r"(\w+?)_IMG", base(r["path"]))
    k = m.group(1) if m else "?"
    bytemp.setdefault(k, []).append(r)
for t in sorted(bytemp):
    print(f"\n  == {t} ==")
    for r in bytemp[t]: show_frame(r)
    group_stats(bytemp[t], t)

print("\n########## 4 OVEREXPOSURE (阴性对照-过曝) ##########")
g4o = load("g4over.json")
for r in g4o: show_frame(r)

print("\n########## 4 TEXTURE (阴性对照-纹理) ##########")
g4t = load("g4tex.json")
bytex = {}
for r in g4t:
    m = re.match(r"(\w+?)_IMG", base(r["path"]))
    k = m.group(1) if m else "?"
    bytex.setdefault(k, []).append(r)
for t in sorted(bytex):
    print(f"\n  == {t} ==")
    for r in bytex[t]: show_frame(r)
