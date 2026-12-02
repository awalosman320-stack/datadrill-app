"""Kick detection on real rig data: Utah FORGE well 78B-32 (Pason, 10 s), CC-BY-4.0.

Used by research/forge/forge_kick_study.ipynb. No kicks were recorded in this well, so:
  * false alarms are measured on held-out real drilling/circulating time, and
  * detection is measured by injecting simulated influxes (pit-volume ramp + flow-out step) into real data.
"""
from __future__ import annotations

import gzip
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

DT = 10.0                                    # seconds per row
NULL = -999.25
COLS = {"Hole Depth (feet)": "hole_depth", "Bit Depth (feet)": "bit_depth", "Hook Load (klbs)": "hookload",
        "Standpipe Pressure (psi)": "spp", "Rotary RPM (RPM)": "rpm", "Weight on Bit (klbs)": "wob",
        "On Bottom ROP (ft_per_hr)": "rop", "Flow (flow_percent)": "flow_out_pct",
        "Total Mud Volume (barrels)": "pit_vol", "Total Pump Output (gal_per_min)": "flow_in_gpm",
        "PVT Total Mud Gain/Loss (barrels)": "pvt_gain"}
SOURCES = [
    "https://github.com/awalosman320-stack/datadrill-app/raw/data-pipeline/forge/78B-32_10s.csv.gz",
    "https://gdr.openei.org/files/1330/78B-32%2010%20sec%20data%2027200701.csv",
]
# detector settings (rows of 10 s)
LAG, WIN, SLOPE = 6, 30, 6                   # PCA baseline features: 1 min lag, 5 min window, 1 min slope
DEBOUNCE = 3                                 # 30 s of consecutive exceedances
PUMP_INHIBIT = 18                            # 3 min after a pump-rate change > 3 %
CUSUM_LAG, CUSUM_WIN, KAPPA, CLIP = 30, 180, 0.5, 4.0


# ------------------------------------------------------------------ data
def load(path: str | Path | None = None, cache_dir: str | Path = ".") -> pd.DataFrame:
    """Read the 78B-32 10 s Pason CSV (local .csv/.csv.gz, else download) -> tidy float32 frame."""
    path = Path(path) if path else Path(cache_dir) / "78B-32_10s.csv.gz"
    if not path.exists():
        for url in SOURCES:
            try:
                print("downloading", url)
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
                    if url.endswith(".csv"):
                        with gzip.open(f, "wb") as g:
                            shutil.copyfileobj(r, g)
                    else:
                        shutil.copyfileobj(r, f)
                break
            except Exception as e:                                  # try the next mirror
                print("  failed:", e)
        else:
            raise RuntimeError("Could not download the FORGE file; see SOURCES.")
    df = pd.read_csv(path, usecols=list(COLS), na_values=[NULL, str(NULL)], low_memory=False)
    return df.rename(columns=COLS)[list(COLS.values())].astype("float32")


def rig_state(df: pd.DataFrame) -> pd.Series:
    pumps = df["flow_in_gpm"].fillna(0) > 100
    gap = df["hole_depth"] - df["bit_depth"]
    drilling = (gap < 2) & pumps & (df["rop"].fillna(0) > 1) & (df["wob"].fillna(0) > 2)
    return pd.Series(np.select([drilling, pumps & (gap < 30), pumps & (gap >= 30), ~pumps & (df["bit_depth"].diff().abs() > 0.5)],
                               ["drilling", "circulating near bottom", "circulating off bottom", "tripping (pumps off)"],
                               "static / pumps off"), index=df.index)


def windows(df: pd.DataFrame, min_rows: int = LAG + WIN + 10) -> list[tuple[int, int]]:
    """Contiguous pumps-on, bit-near-bottom stretches: where flow-based kick detection applies."""
    act = ((df["flow_in_gpm"].fillna(0) > 100) & ((df["hole_depth"] - df["bit_depth"]) < 30)).to_numpy()
    st = np.flatnonzero(act & ~np.r_[False, act[:-1]])
    en = np.flatnonzero(act & ~np.r_[act[1:], False]) + 1
    return [(int(s), int(e)) for s, e in zip(st, en) if e - s >= min_rows]


def split_by_time(W, fractions=(0.30, 0.15)):
    lens = np.array([e - s for s, e in W])
    cum = np.cumsum(lens) / lens.sum()
    a, b = fractions[0], fractions[0] + fractions[1]
    return ([w for w, c in zip(W, cum) if c <= a], [w for w, c in zip(W, cum) if a < c <= b], [w for w, c in zip(W, cum) if c > b])


def hours(W) -> float:
    return sum(e - s for s, e in W) * DT / 3600


def robust_sigma(x) -> float:
    x = pd.Series(x).dropna()
    return float(1.4826 * (x - x.median()).abs().median())


# ------------------------------------------------------------------ alarm plumbing
def debounce(flag, m=DEBOUNCE):
    flag = np.asarray(flag, bool)
    return np.convolve(flag.astype(int), np.ones(m, int))[: len(flag)] >= m


def pump_inhibit(w: pd.DataFrame) -> np.ndarray:
    q = w["flow_in_gpm"].ffill().to_numpy()
    ref = pd.Series(q).shift(PUMP_INHIBIT).bfill().to_numpy()
    changed = np.abs(q - ref) > 0.03 * np.maximum(ref, 100)
    out = pd.Series(changed).rolling(PUMP_INHIBIT, min_periods=1).max().to_numpy().astype(bool)
    out[: LAG + 10] = True
    return out


def hysteresis_alarm(score, w, thr, pit_confirm_bbl=None, confirm_win=60, release=0.5):
    """ON when score > thr (debounced, outside pump inhibit) [and pit >= pit_confirm_bbl above its 10-min low];
    stays ON until score < release * thr, so one excursion = one alarm."""
    on = debounce((np.nan_to_num(score, nan=0) > thr) & ~pump_inhibit(w))
    if pit_confirm_bbl is not None:
        p = w["pit_vol"].ffill().bfill().to_numpy()
        on &= (p - pd.Series(p).rolling(confirm_win, min_periods=1).min().to_numpy()) >= pit_confirm_bbl
    a = np.zeros(len(score), bool)
    s = np.nan_to_num(score, nan=0)
    for i in range(len(s)):
        a[i] = on[i] or (i > 0 and a[i - 1] and s[i] >= release * thr)
    return a


def starts(a) -> np.ndarray:
    a = np.asarray(a, bool)
    return np.flatnonzero(a & ~np.r_[False, a[:-1]])


# ------------------------------------------------------------------ detectors
def pca_features(w: pd.DataFrame) -> pd.DataFrame:
    x = w[["pit_vol", "flow_out_pct", "spp", "flow_in_gpm"]].ffill()
    base = x.shift(LAG).rolling(WIN, min_periods=10).median()
    return pd.concat([(x - base).add_suffix("_dev"), ((x - x.shift(SLOPE)) / SLOPE).add_suffix("_sl")], axis=1)


class PCASPE:
    """The DataDRILL-style detector (what the app uses today), refitted on real data with measured noise floors."""
    def __init__(self, floors: dict):
        self.floors = floors

    def fit(self, F: pd.DataFrame):
        F = F.dropna()
        self.cols = list(F.columns)
        self.mu = F.median().to_numpy()
        fl = np.array([self.floors[c.rsplit("_", 1)[0]] * (1 if c.endswith("_dev") else 0.5) for c in self.cols])
        self.sc = np.maximum(1.4826 * (F - F.median()).abs().median().to_numpy(), fl)
        self.pca = PCA(n_components=0.95, svd_solver="full", random_state=0).fit(np.clip((F.to_numpy() - self.mu) / self.sc, -50, 50))
        return self

    def score(self, w: pd.DataFrame) -> np.ndarray:
        X = pca_features(w)[self.cols].to_numpy()
        ok = np.isfinite(X).all(1)
        s = np.full(len(X), np.nan)
        Z = (X[ok] - self.mu) / self.sc
        s[ok] = ((Z - self.pca.inverse_transform(self.pca.transform(Z))) ** 2).sum(1)
        return s


def rise_above_min(w: pd.DataFrame, col: str, n: int) -> np.ndarray:
    """Conventional alarm quantity: rise of a channel above its minimum over the last n rows."""
    x = w[col].ffill().bfill()
    return (x - x.rolling(n, min_periods=1).min()).to_numpy()


def level_cusum(x, sigma, kappa=KAPPA, clip=CLIP, lag=CUSUM_LAG, win=CUSUM_WIN) -> np.ndarray:
    """One-sided CUSUM of the standardised level above a lagged 30-min median baseline (5-min lag)."""
    x = np.asarray(x, float)
    base = pd.Series(x).shift(lag).rolling(win, min_periods=30).median().to_numpy()
    z = np.clip(np.nan_to_num((x - base) / sigma, nan=0.0), -clip, clip)
    S = np.zeros(len(z))
    for i in range(1, len(z)):
        S[i] = max(0.0, S[i - 1] + z[i] - kappa)
    return S


def flow_level_residuals(df, W):
    res = []
    for s, e in W:
        f = df["flow_out_pct"].iloc[s:e].ffill().reset_index(drop=True)
        res.append(f - f.shift(CUSUM_LAG).rolling(CUSUM_WIN, min_periods=30).median())
    return pd.concat(res).dropna()


# ------------------------------------------------------------------ synthetic kicks
def paddle_sensitivity(df, W) -> float:
    """Flow-out paddle response (% per gpm) measured from pump-rate steps within pumps-on windows."""
    r = []
    for s, e in W:
        w = df.iloc[s:e]
        dq, dp = w["flow_in_gpm"].diff(12), w["flow_out_pct"].diff(12)
        m = dq.abs() > 80
        r += list((dp[m] / dq[m]).dropna())
    return float(np.median(r))


def inject(w: pd.DataFrame, t0: int, q_bbl_min: float, k_pct_per_gpm: float) -> pd.DataFrame:
    """Influx of q bbl/min from row t0: pit volume ramps by q per minute; flow-out paddle steps up by
    k * 42 * q (1 bbl/min = 42 gpm). Other channels unchanged (a first-order kick signature)."""
    w = w.copy()
    t_min = np.clip((np.arange(len(w)) - t0) * DT / 60.0, 0, None)
    w["pit_vol"] = w["pit_vol"] + q_bbl_min * t_min
    w["flow_out_pct"] = np.clip(w["flow_out_pct"] + (t_min > 0) * k_pct_per_gpm * 42.0 * q_bbl_min, 0, 100)
    return w
