"""Generates forge_kick_study.ipynb. Usage: python build_notebook.py out.ipynb"""
import json, sys

cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

md(r'''
# Kick detection on real rig data: Utah FORGE well 78B-32

The DataDRILL models were built on a near noise-free simulator. This notebook tests the kick detector on **real
drilling data**: Utah FORGE geothermal well 78B-32, Pason rig sensors at 10-second intervals, about 37 days
(322,646 rows). Data: DOE Geothermal Data Repository, submission 1330, CC-BY-4.0.

**No kicks were recorded in this well**, so the study has two halves:
1. **False alarms**, measured on held-out real drilling and circulating time, where every alarm is false.
2. **Detection**, measured by injecting simulated influxes into real data: a pit-volume ramp plus a flow-out
   step sized with the rig's *measured* flow-paddle sensitivity.

Every detector gets its threshold tuned for the same false-alarm budget on earlier data, then is judged on later data.

> ⚠️ Synthetic kicks are a first-order signature (pit ramp + flow-out step). Real kicks also change standpipe
> pressure, gas readings and more, and there is no operations log here (mud transfers, additions), so some
> "false alarms" may be events a driller would recognise. One well only.
''')

code(r'''
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, ".")
import kick_realdata as kr
try:
    from IPython.display import display
except ImportError:
    display = print
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 200)
DATA = "../../forge/78B-32_10s.csv.gz"   # present on the data-pipeline branch; otherwise kr.load() downloads it
from pathlib import Path
df = kr.load(DATA if Path(DATA).exists() else None)
df["state"] = kr.rig_state(df)
print(df.shape, f"= {len(df) * kr.DT / 86400:.1f} days of 10 s data")
share = df["state"].value_counts()
display(pd.DataFrame({"hours": (share * kr.DT / 3600).round(1), "share %": (100 * share / len(df)).round(1)}))
''')

md(r'''
## 1. How noisy are real rig sensors?
Measured during steady pumping (pumps on, bit near bottom, pump rate within 2% of its 10-min median),
compared with the floors assumed for the simulator app.
''')
code(r'''
W = kr.windows(df)
tr, ca, te = kr.split_by_time(W)
print(f"{len(W)} pumps-on windows, {kr.hours(W):.1f} h | train {kr.hours(tr):.1f} h, calibration {kr.hours(ca):.1f} h, test {kr.hours(te):.1f} h")
print("depth ranges (ft):", [(round(float(df.hole_depth.iloc[ws[0][0]])), round(float(df.hole_depth.iloc[ws[-1][1] - 1]))) for ws in (tr, ca, te)])
rows = []
assumed = {"pit_vol": "0.1 bbl", "flow_out_pct": "1% of flow", "spp": "5 psi", "flow_in_gpm": "-"}
for col in ["pit_vol", "flow_out_pct", "spp", "flow_in_gpm"]:
    d = pd.concat([df[col].iloc[s:e].diff() for s, e in W]).dropna()
    rows.append({"signal": col, "app's assumed floor": assumed[col], "typical noise (robust)": kr.robust_sigma(d) / np.sqrt(2),
                 "noise incl. bursts (std)": d.std() / np.sqrt(2)})
display(pd.DataFrame(rows).set_index("signal").round(3))
''')

md(r'''
## 2. Why pit volume alone fails on a real rig
Ten-minute spans with the pit rising > 5 bbl at steady pump rate, during normal operation (calibration + test):
''')
code(r'''
rows = []
for s, e in ca + te:
    w = df.iloc[s:e].reset_index(drop=True)
    x, f, q = (w[c].ffill().to_numpy() for c in ("pit_vol", "flow_out_pct", "flow_in_gpm"))
    for t in range(60, len(w), 30):
        if x[t] - x[t - 60] > 5 and abs(q[t] - q[t - 60]) < 0.03 * max(q[t - 60], 100):
            rows.append({"pit_rise_bbl": x[t] - x[t - 60], "flow_out_change_pts": np.nanmedian(f[t - 12:t]) - np.nanmedian(f[t - 72:t - 60]),
                         "largest_single_step_bbl": np.max(np.abs(np.diff(x[t - 60:t + 1])))})
P = pd.DataFrame(rows)
print(f"{len(P)} spans | median rise {P.pit_rise_bbl.median():.1f} bbl | gradual (no single step > 50% of rise): "
      f"{(P.largest_single_step_bbl <= 0.5 * P.pit_rise_bbl).mean():.0%} | flow-out rose > 3 pts: {(P.flow_out_change_pts > 3).mean():.1%}")
''')
md(r'''
Almost all of these are gradual increases **without** extra flow out of the well: the signature of mud transfers or
additions, not kicks. A kick pushes formation fluid into the well, so **flow out rises**. That motivates the
flow-confirmed detector below.
''')

md(r'''
## 3. Detectors compared
| Detector | Alarm quantity |
|---|---|
| PCA-SPE (current app) | DataDRILL-style PCA reconstruction error on baseline-deviation features, refitted on this rig with measured noise floors |
| Fixed pit-gain alarm | pit volume above its 15-min low (bbl) |
| Fixed flow-out alarm | flow-out paddle above its 5-min low (points) |
| Flow-out CUSUM | one-sided CUSUM of flow-out level above a 30-min median baseline (lagged 5 min) |
| Flow-out CUSUM + pit confirm | same, but the alarm can only start if pit volume is ≥ 1 or 2 bbl above its 10-min low |

All alarms: 30-s debounce, 3-min inhibit after pump-rate changes, hysteresis (one excursion = one alarm).
''')
code(r'''
floors = {c: max(kr.robust_sigma(pd.concat([df[c].iloc[s:e].diff() for s, e in tr])) / np.sqrt(2), 1e-3)
          for c in ["pit_vol", "flow_out_pct", "spp", "flow_in_gpm"]}
pca = kr.PCASPE(floors).fit(pd.concat([kr.pca_features(df.iloc[s:e])[~kr.pump_inhibit(df.iloc[s:e])] for s, e in tr]))
sigL = kr.robust_sigma(kr.flow_level_residuals(df, tr))
K = kr.paddle_sensitivity(df, tr + ca)
print(f"flow-out level noise (robust) {sigL:.2f} pts | paddle sensitivity {K:.4f} %/gpm -> 1 bbl/min kick = +{42 * K:.2f} pts")

cus = lambda w: kr.level_cusum(w["flow_out_pct"].ffill().bfill().to_numpy(), sigL)
DET = {
    "PCA-SPE (current app)": (pca.score, lambda s, w, t: kr.hysteresis_alarm(s, w, t), np.geomspace(9, 3e4, 14), ca),
    "Fixed pit-gain alarm": (lambda w: kr.rise_above_min(w, "pit_vol", 90), lambda s, w, t: kr.hysteresis_alarm(s, w, t, release=.99),
                             np.array([3, 5, 8, 10, 15, 20, 30, 45, 60, 90, 120.]), tr + ca),
    "Fixed flow-out alarm": (lambda w: kr.rise_above_min(w, "flow_out_pct", 30), lambda s, w, t: kr.hysteresis_alarm(s, w, t, release=.99),
                             np.array([2, 3, 5, 8, 10, 15, 20, 30, 45.]), tr + ca),
    "Flow-out CUSUM": (cus, lambda s, w, t: kr.hysteresis_alarm(s, w, t), np.array([5, 10, 15, 20, 30, 40, 60, 80, 120, 160.]), tr + ca),
    "Flow-out CUSUM + pit confirm 2 bbl": (cus, lambda s, w, t: kr.hysteresis_alarm(s, w, t, pit_confirm_bbl=2.0),
                                           np.array([5, 10, 15, 20, 30, 40, 60, 80, 120, 160.]), tr + ca),
}
''')

md("## 4. False alarms vs detection of injected kicks (101 sites in the test period, 5 influx rates)")
code(r'''
RATES = [0.25, 0.5, 1.0, 2.0, 5.0]
sites = [(s, e, t0) for s, e in te for t0 in range(80, (e - s) - 360, 60)]
rng = np.random.default_rng(0); rng.shuffle(sites); sites = sites[:160]
inj = {q: [(kr.inject(df.iloc[s:e].reset_index(drop=True), t0, q, K), t0) for s, e, t0 in sites] for q in RATES}
cache = {}
def score(name, s, e):
    return cache.setdefault((name, s), DET[name][0](df.iloc[s:e].reset_index(drop=True)))
def n_alarms(name, ws, t):
    return sum(len(kr.starts(DET[name][1](score(name, s, e), df.iloc[s:e].reset_index(drop=True), t))) for s, e in ws)
def detect(name, t, q):
    d = []
    for w, t0 in inj[q]:
        a = DET[name][1](DET[name][0](w), w, t)
        if a[t0 - 1]:                        # a false alarm already in progress is not a detection
            d.append(np.nan); continue
        st = kr.starts(np.r_[False, a[t0:t0 + 360]])[:]  # alarm starts within 60 min
        d.append((st[0] - 1) * kr.DT / 60 if len(st) else np.nan)
    d = np.array(d)
    return 100 * np.isfinite(d).mean(), (np.nanmedian(d) if np.isfinite(d).any() else np.nan)
rows = []
for name, (_, _, grid, tune) in DET.items():
    for t in grid:
        r = {"detector": name, "thr": t, "FA/12h tune": 12 * n_alarms(name, tune, t) / kr.hours(tune), "FA/12h test": 12 * n_alarms(name, te, t) / kr.hours(te)}
        for q in RATES:
            r[f"det% {q}"], r[f"delay {q}"] = detect(name, t, q)
        rows.append(r)
C = pd.DataFrame(rows)
print(len(sites), "injection sites per rate")
''')

code(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for name, g in C.groupby("detector", sort=False):
    g = g.sort_values("FA/12h test")
    for a, q in zip(ax, (1.0, 2.0)):
        a.plot(g["FA/12h test"], g[f"det% {q}"], marker="o", ms=4, label=name)
for a, q in zip(ax, (1.0, 2.0)):
    a.set_xscale("symlog", linthresh=1); a.set_xlim(-0.1, 60); a.set_ylim(-3, 103)
    a.set_xlabel("false alarms per 12 h (real test data)"); a.set_ylabel(f"% of {q:g} bbl/min kicks caught within 60 min")
    a.axvspan(-0.1, 2, color="green", alpha=.06); a.set_title(f"Influx {q:g} bbl/min")
ax[0].legend(fontsize=8, loc="lower right"); plt.tight_layout(); plt.show()
''')

md(r'''
### Operating point: threshold tuned for ≤ 1 false alarm per 12 h on the *earlier* data, judged on the later data
''')
code(r'''
op = C[C["FA/12h tune"] <= 1.0].sort_values("thr").groupby("detector").head(1).set_index("detector")
missing = [n for n in DET if n not in op.index]
cols = ["thr", "FA/12h tune", "FA/12h test"] + [f"det% {q}" for q in RATES] + [f"delay {q}" for q in RATES]
display(op[cols].sort_values("det% 2.0", ascending=False).round(1))
if missing:
    print("never reached <= 1 false alarm / 12 h on tuning data:", missing)
print("\nAt about 2 false alarms per 12 h of test time (closest threshold per detector):")
near2 = C.assign(gap=(C["FA/12h test"] - 2).abs()).sort_values("gap").groupby("detector").head(1).set_index("detector")
display(near2[["thr", "FA/12h test", "det% 0.5", "det% 1.0", "det% 2.0", "delay 1.0", "delay 2.0"]].sort_values("det% 1.0", ascending=False).round(1))
''')

md("## 5. One injected 1 bbl/min kick, seen by the recommended detector")
code(r'''
best = C[(C.detector == "Flow-out CUSUM + pit confirm 2 bbl")].assign(gap=lambda d: (d["FA/12h test"] - 2).abs()).sort_values("gap").iloc[0]
thr = best.thr
for w, t0 in inj[1.0]:
    a = DET["Flow-out CUSUM + pit confirm 2 bbl"][1](cus(w), w, thr)
    st = kr.starts(np.r_[False, a[t0:t0 + 360]])
    if not a[t0 - 1] and len(st):
        break
x = np.arange(len(w)) * kr.DT / 60
fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
for a_, col, lab in zip(axs, ["pit_vol", "flow_out_pct"], ["pit volume (bbl)", "flow out (paddle %)"]):
    a_.plot(x, w[col], lw=.8, color="#374151"); a_.set_ylabel(lab)
axs[2].semilogy(x, np.maximum(cus(w), 1e-2), lw=.9); axs[2].axhline(thr, color="#d97706", ls="--", label=f"threshold {thr:g}")
axs[2].set_ylabel("flow-out CUSUM"); axs[2].legend(loc="upper left")
for a_ in axs:
    a_.axvline(t0 * kr.DT / 60, color="k", ls=":")
    a_.fill_between(x, 0, 1, where=a, transform=a_.get_xaxis_transform(), color="#dc2626", alpha=.15, lw=0)
axs[-1].set_xlabel("minutes into the pumps-on window (dotted = kick starts, red = alarm)")
plt.tight_layout(); plt.show()
print(f"alarm {(st[0] - 1) * kr.DT / 60:.1f} min after the influx started, pit gain then {1.0 * (st[0] - 1) * kr.DT / 60:.1f} bbl")
''')

md(r'''
## 6. Conclusions
- **Real sensors are much noisier than the simulator**, and pit volume has frequent multi-bbl gradual rises from
  surface operations. A detector tuned on DataDRILL does not transfer: the PCA-SPE approach the app uses today
  catches very few injected kicks at a usable false-alarm rate.
- **Flow-out is the discriminating signal.** A one-sided CUSUM on the flow-out level, with a small pit-gain
  confirmation, gives the best trade-off on this well. See the curve and tables above for exact numbers.
- **Fixed pit-gain alarms** must be set very high to avoid alarming on transfers, which makes them slow or blind
  to moderate kicks.

**Limitations:** synthetic kick signature, a single well with no recorded kicks, no operations or transfer log,
and thresholds tuned on about 60 h of data. Next steps: add an operations/transfer log, use standpipe pressure
and gas, and validate on wells with documented kicks.
''')

nb = {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(True), **({"execution_count": None, "outputs": []} if t == "code" else {})}
                for t, s in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:03d}"
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
