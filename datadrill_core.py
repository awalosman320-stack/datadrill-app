"""Core logic for the DataDRILL Streamlit app: data loading, kick detection, formation-pressure prediction.

Pure Python (numpy / pandas / scikit-learn), no Streamlit imports, so it can be tested and reused on its own.
Model choices mirror the analysis notebook (datadrill_pressure_and_kick.ipynb):
  * kick detector  = PCA reconstruction error (SPE) on well-control signals, "adaptive" view
                     (deviation from a lagged trailing median + causal slopes), debounced threshold
  * pressure model = ExtraTrees on drilling-response features (no depth), with 90% intervals taken from
                     out-of-fold residuals for "known layer" and "new layer" protocols
Data: DataDRILL, Arifeen et al. 2024, Zenodo 10.5281/zenodo.12759014, CC-BY-4.0.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline

SEED = 42
DATA_DIR = Path(__file__).parent / "data"
SAMPLE_FILES = {"kick": DATA_DIR / "Kick_Detection.csv", "fp": DATA_DIR / "Formation_Pressure_Prediction.csv"}

EXPECTED_COLS = ["CircFlow", "FRate", "FDensity", "SMSpeed", "BDepth", "BSize", "MVis", "FPress", "DPPress", "CPress",
                 "FIn", "FOut", "MRFlow", "ActiveGL", "ATVolume", "RoPen", "WoBit", "HLoad", "WBoPress", "BTBR",
                 "MPS1", "MPS2", "MPS3", "AMTD", "ATMPV", "ATMYP", "STP", "WellDepth"]
OPTIONAL_COLS = ["FPress"]          # simulator ground truth; a real rig cannot measure it
MAX_ROWS = 200_000
APPROX_SEC_PER_SAMPLE = 0.36   # no timestamps in the data; ~14 min per run / ~2,300 rows (paper)

# ---------------- kick-detector settings (from the notebook) ----------------
KICK_TRIGGER_DEPTH_FT = 12650.0     # bit enters the permeable, over-pressured gas zone in the DataDRILL kick run
PRE_ONSET_BUFFER = 50
NORMAL_SPLIT = (0.6, 0.2, 0.2)      # train / threshold calibration / validation, chronological
GAP_K = 40
ALPHA, THR_MARGIN = 0.001, 1.5
DEBOUNCE = 5
ROLL_K, BASE_LAG, BASE_WIN = 15, 20, 200
FIRST_VALID = BASE_LAG + 30         # rows before the trailing-median baseline exists
WELL_CONTROL = ["CircFlow", "FRate", "FIn", "FOut", "FlowDiff", "MRFlow", "ActiveGL", "ATVolume", "DPPress", "WBoComp"]
SLOPE_COLS = ["FlowDiff", "MRFlow", "ActiveGL", "ATVolume", "DPPress"]
FLOW_COLS = ["CircFlow", "FRate", "FIn", "FOut", "FlowDiff", "MRFlow"]
# Sensor-resolution floors (assumptions, typical of rig instrumentation). The simulator is almost noise-free, so
# without them the detector reacts to drifts no real gauge could resolve (e.g. 0.01 bbl of pit volume).
NOISE_FLOOR_ABS = {"ActiveGL": 0.1, "ATVolume": 0.1, "DPPress": 5.0, "WBoComp": 5.0}   # bbl, bbl, psi, psi
FLOW_FLOOR_REL = 0.01               # flows: 1% of the typical flow-in rate
KICK_FLOW_FRAC = 0.03               # kick evidence: flow out exceeds flow in by > 3% of flow-in ...
KICK_PIT_BBL = 0.3                  # ... or pit volume rises by > 0.3 bbl within the episode window
KICK_EVIDENCE_WIN = 30              # rows after an episode starts in which to look for that evidence
MIN_SCORE = 9.0                     # alarm needs a residual of at least ~one signal at 3x its sensor resolution

# ---------------- pressure-model settings (from the notebook) ----------------
RPM_FP = 80.0                       # top-drive speed of the DataDRILL formation-pressure run
ROLL_W, GAP, K_INTERP = 30, 60, 20
DYN_COLS = ["RoPen", "WoBit", "HLoad", "DPPress", "WBoPress", "FlowDiff", "d_exp"]
PRESSURE_FEATURES = (["RoPen", "WoBit", "HLoad", "DPPress", "WBoPress", "CPress", "FlowDiff", "d_exp", "dxc", "WOB_per_ROP"]
                     + [f"{c}_{s}{ROLL_W}" for c in DYN_COLS for s in ("rm", "rs", "sl")])


class DataError(ValueError):
    """Raised for user-facing data problems (message is safe to show in the UI)."""


# =====================================================================================
# Loading & validation
# =====================================================================================
def load_csv(source, max_rows: int = MAX_ROWS) -> tuple[pd.DataFrame, list[str]]:
    """Read a DataDRILL-format CSV (path, bytes or file-like). Returns (clean frame, notes).

    Checks the 28-column schema (FPress optional), coerces to numbers, drops leading simulator warm-up rows,
    forward-fills isolated gaps. Raises DataError with a readable message on failure."""
    notes: list[str] = []
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        df = pd.read_csv(source, encoding="utf-8-sig", nrows=max_rows + 1)
    except Exception as e:                                       # malformed file
        raise DataError(f"Could not read the file as CSV ({type(e).__name__}: {e}).") from e
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in EXPECTED_COLS if c not in df.columns and c not in OPTIONAL_COLS]
    if missing:
        raise DataError("Missing required DataDRILL columns: " + ", ".join(missing)
                        + ". Download the template from the sidebar to see the expected format.")
    if len(df) > max_rows:
        raise DataError(f"File has more than {max_rows:,} rows; split it or downsample first.")
    keep = [c for c in EXPECTED_COLS if c in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLS]
    if extra:
        notes.append(f"Ignored {len(extra)} extra column(s): {', '.join(extra[:8])}{'...' if len(extra) > 8 else ''}")
    df = df[keep].apply(pd.to_numeric, errors="coerce")
    bad = df.isna().all()
    if bad.any():
        raise DataError("These columns have no numeric values: " + ", ".join(bad.index[bad]))
    ok = (df["BDepth"].to_numpy() > 0) & (df["FDensity"].to_numpy() > 0)
    if not ok.any():
        raise DataError("No valid rows: BDepth and FDensity are zero or missing everywhere.")
    first = int(np.argmax(ok))
    if first:
        notes.append(f"Dropped {first} leading warm-up row(s) (BDepth or FDensity = 0).")
    df = df.iloc[first:].reset_index(drop=True)
    n_nan = int(df.isna().sum().sum())
    if n_nan:
        df = df.ffill().bfill()
        notes.append(f"Filled {n_nan} missing value(s) by carrying the previous reading forward.")
    if len(df) < 300:
        raise DataError(f"Only {len(df)} usable rows; at least 300 are needed (detector needs history to calibrate).")
    return df, notes


def template_csv() -> bytes:
    """A 5-row template with the expected header, taken from the sample kick run."""
    df, _ = load_csv(SAMPLE_FILES["kick"])
    return df.head(5).to_csv(index=False).encode()


# =====================================================================================
# Kick detection
# =====================================================================================
def prep_kick(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.reset_index(drop=True).copy()
    d["FlowDiff"] = d["FOut"] - d["FIn"]
    mw_ppg = (d["FDensity"] / 7.48052).where(d["FDensity"] > 0)               # lb/ft3 -> ppg
    d["WBoComp"] = d["WBoPress"] - 0.052 * mw_ppg * d["BTBR"]                  # remove hydrostatic depth trend
    return d


def build_adaptive_view(d: pd.DataFrame, signals=WELL_CONTROL, slope_cols=SLOPE_COLS,
                        w=ROLL_K, lag=BASE_LAG, win=BASE_WIN) -> pd.DataFrame:
    """Causal features: signal minus lagged trailing median, plus slopes over w samples."""
    slopes = pd.DataFrame({f"{c}_sl{w}": (d[c] - d[c].shift(w)) / w for c in slope_cols}, index=d.index)
    base = d[signals].shift(lag).rolling(win, min_periods=30).median()
    return pd.concat([(d[signals] - base).add_suffix("_dev"), slopes], axis=1)


class FloorScaler:
    """Standardise, never dividing by less than a relative floor or a per-feature absolute floor
    (sensor resolution), so near-constant simulated signals do not turn tiny drifts into alarms."""
    def __init__(self, rel_floor=1e-3, abs_floor=None):
        self.rel_floor, self.abs_floor = rel_floor, abs_floor

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(0)
        self.scale_ = np.maximum(X.std(0), self.rel_floor * np.maximum(np.abs(self.mean_), 1.0))
        if self.abs_floor is not None:
            self.scale_ = np.maximum(self.scale_, np.asarray(self.abs_floor, float))
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.scale_


def base_signal(feature: str) -> str:
    """'FlowDiff_dev' -> 'FlowDiff', 'DPPress_sl15' -> 'DPPress'."""
    return feature.rsplit("_", 1)[0]


def feature_floors(features, raw_train: pd.DataFrame) -> np.ndarray:
    typical_flow = max(float(np.median(np.abs(raw_train["FIn"]))), 1e-6)
    out = []
    for f in features:
        b = base_signal(f)
        fl = FLOW_FLOOR_REL * typical_flow if b in FLOW_COLS else NOISE_FLOOR_ABS.get(b, 0.0)
        out.append(fl / ROLL_K if f.endswith(f"_sl{ROLL_K}") else fl)   # slope = change per row over ROLL_K rows
    return np.array(out)


def debounce(flag, m: int) -> np.ndarray:
    """Causal: True only after m consecutive exceedances."""
    flag = np.asarray(flag, bool)
    return flag if m <= 1 else np.convolve(flag.astype(int), np.ones(m, int))[: len(flag)] >= m


def latch(alarm) -> np.ndarray:
    """Once raised, the alarm stays on (until a human acknowledges it, i.e. the end of the record)."""
    a = np.asarray(alarm, bool)
    return np.maximum.accumulate(a) if a.size else a


def set_threshold(s_calib, alpha=ALPHA, margin=THR_MARGIN) -> float:
    s = np.asarray(s_calib, float)
    s = s[np.isfinite(s)]
    if s.size < 20:
        raise DataError("Not enough calibration rows to set an alarm threshold.")
    med, q = np.median(s), np.quantile(s, 1 - alpha)
    return float(max(med + margin * (q - med), MIN_SCORE))     # never alarm on sub-resolution drift


@dataclass
class KickDetector:
    """PCA-SPE anomaly detector fitted on normal drilling data."""
    features: list[str]
    scaler: FloorScaler
    pca: PCA
    threshold: float
    debounce: int = DEBOUNCE
    train_rows: tuple[int, int] = (0, 0)
    calib_rows: tuple[int, int] = (0, 0)
    source: str = ""
    typical_flow: float = 1.0

    def raw_score(self, raw: pd.DataFrame) -> np.ndarray:
        return _score_view(self, build_adaptive_view(prep_kick(raw)))

    def run(self, raw: pd.DataFrame, latch_alarm: bool = True, inhibit_rows: int = 0) -> pd.DataFrame:
        """Per-row score, threshold and alarm flags. inhibit_rows suppresses alarms at the start (warm-up)."""
        s = self.raw_score(raw)
        exceed = np.nan_to_num(s, nan=0.0) > self.threshold
        if inhibit_rows > 0:
            exceed[:inhibit_rows] = False
        alarm = debounce(exceed, self.debounce)
        shown = latch(alarm) if latch_alarm else alarm
        out = pd.DataFrame({"score": s, "threshold": self.threshold, "alarm_raw": alarm, "alarm": shown})
        out.index = raw.index
        return out


def _score_view(det: KickDetector, V: pd.DataFrame) -> np.ndarray:
    Vf = V[det.features]
    ok = np.isfinite(Vf.to_numpy()).all(axis=1)
    s = np.full(len(Vf), np.nan)
    if ok.any():
        Z = det.scaler.transform(Vf[ok])
        s[ok] = ((Z - det.pca.inverse_transform(det.pca.transform(Z))) ** 2).sum(1)
    return s


def fit_detector_on_rows(raw: pd.DataFrame, tr: slice, ca: slice, source: str) -> KickDetector:
    """Fit on rows `tr`, set the threshold on rows `ca` (both must be normal drilling)."""
    V = build_adaptive_view(prep_kick(raw))
    sd = V.iloc[tr].std()
    feats = list(sd.index[sd > 1e-9])
    if len(feats) < 3:
        raise DataError("Too few varying well-control signals in the normal period to build a detector.")
    Xtr = V.iloc[tr][feats]
    if not np.isfinite(Xtr.to_numpy()).all():
        raise DataError("The normal period starts before enough history exists; use a longer normal period.")
    raw_tr = raw.iloc[tr]
    scaler = FloorScaler(abs_floor=feature_floors(feats, raw_tr)).fit(Xtr)
    pca = PCA(n_components=0.99, svd_solver="full", random_state=SEED).fit(scaler.transform(Xtr))
    det = KickDetector(features=feats, scaler=scaler, pca=pca, threshold=np.inf,
                       train_rows=(tr.start, tr.stop), calib_rows=(ca.start, ca.stop), source=source,
                       typical_flow=max(float(np.median(np.abs(raw_tr["FIn"]))), 1e-6))
    det.threshold = set_threshold(_score_view(det, V)[ca])
    return det


def locate_onset(raw: pd.DataFrame, trigger_ft: float = KICK_TRIGGER_DEPTH_FT) -> int | None:
    hits = np.flatnonzero(raw["BDepth"].to_numpy() >= trigger_ft)
    return int(hits[0]) if hits.size else None


def reference_splits(n_normal_end: int) -> tuple[slice, slice, slice]:
    """Chronological train / calibration / validation split of rows [FIRST_VALID, n_normal_end)."""
    span = n_normal_end - FIRST_VALID
    n_tr, n_ca = int(span * NORMAL_SPLIT[0]), int(span * NORMAL_SPLIT[1])
    tr = slice(FIRST_VALID, FIRST_VALID + n_tr)
    ca = slice(tr.stop + GAP_K, tr.stop + GAP_K + n_ca)
    va = slice(ca.stop + GAP_K, n_normal_end)
    return tr, ca, va


@dataclass
class KickReference:
    detector: KickDetector
    onset: int
    validation_rows: tuple[int, int]
    validation_false_alarms: int
    delay_samples: int | None


def train_reference_kick_detector(kick_raw: pd.DataFrame) -> KickReference:
    """Reproduce the notebook's detector on the DataDRILL kick run (onset = bit reaches 12,650 ft)."""
    t0 = locate_onset(kick_raw)
    if t0 is None:
        raise DataError("Reference kick file never reaches the trigger depth.")
    tr, ca, va = reference_splits(t0 - PRE_ONSET_BUFFER)
    det = fit_detector_on_rows(kick_raw, tr, ca, source="Pretrained on the DataDRILL kick run")
    res = det.run(kick_raw, latch_alarm=False)
    a = res["alarm_raw"].to_numpy()
    post = a[t0:]
    return KickReference(detector=det, onset=t0, validation_rows=(va.start, va.stop),
                         validation_false_alarms=count_events(a[va]),
                         delay_samples=int(np.argmax(post)) if post.any() else None)


def calibrate_on_prefix(raw: pd.DataFrame, n_normal: int) -> KickDetector:
    """Self-calibration for a new file: rows [FIRST_VALID, n_normal) are assumed to be normal drilling.
    75% of them fit the model, the last 25% (after a gap) set the threshold."""
    if n_normal > len(raw):
        raise DataError("The normal period is longer than the file.")
    span = n_normal - FIRST_VALID - GAP_K
    if span < 150:
        raise DataError(f"Normal period too short: need at least {FIRST_VALID + GAP_K + 150} rows, got {n_normal}.")
    n_tr = int(span * 0.75)
    tr = slice(FIRST_VALID, FIRST_VALID + n_tr)
    ca = slice(tr.stop + GAP_K, n_normal)
    return fit_detector_on_rows(raw, tr, ca, source=f"Calibrated on rows {FIRST_VALID}-{n_normal} of this file")


def count_events(flag) -> int:
    f = np.asarray(flag, bool)
    return int(np.sum(f & ~np.r_[False, f[:-1]]))


def contributions(det: KickDetector, raw: pd.DataFrame) -> pd.DataFrame:
    """Per-row, per-signal share of the anomaly score (squared reconstruction residual, grouped by signal)."""
    V = build_adaptive_view(prep_kick(raw))[det.features]
    ok = np.isfinite(V.to_numpy()).all(axis=1)
    R = np.full(V.shape, np.nan)
    if ok.any():
        Z = det.scaler.transform(V[ok])
        R[ok] = (Z - det.pca.inverse_transform(det.pca.transform(Z))) ** 2
    C = pd.DataFrame(R, columns=det.features, index=raw.index)
    return C.T.groupby([base_signal(f) for f in det.features]).sum().T


SIGNAL_NAMES = {"FlowDiff": "flow out - flow in", "MRFlow": "return flow", "ActiveGL": "pit gain/loss",
                "ATVolume": "pit volume", "DPPress": "standpipe pressure", "WBoComp": "wellbore pressure (depth-corr.)",
                "FOut": "flow out", "FIn": "flow in", "CircFlow": "circulation flow", "FRate": "pump flow rate"}


def alarm_events(alarm_raw, raw: pd.DataFrame, det: KickDetector | None = None) -> pd.DataFrame:
    """One row per alarm episode, with kick evidence and the signals that drove it.

    kick_like = within KICK_EVIDENCE_WIN rows of the start, flow out exceeds flow in (relative to the level just
    before the episode) by > KICK_FLOW_FRAC of the flow rate, or pit volume rises by > KICK_PIT_BBL bbl."""
    a = np.asarray(alarm_raw, bool)
    starts = np.flatnonzero(a & ~np.r_[False, a[:-1]])
    ends = np.flatnonzero(a & ~np.r_[a[1:], False])
    flow = (raw["FOut"] - raw["FIn"]).to_numpy()
    pit = raw["ActiveGL"].to_numpy()
    typical_flow = det.typical_flow if det is not None else max(float(np.median(np.abs(raw["FIn"]))), 1e-6)
    contrib = contributions(det, raw) if (det is not None and len(starts)) else None
    rows = []
    for st_, en in zip(starts, ends):
        pre = slice(max(0, st_ - 30), max(1, st_ - 5))
        win = slice(st_, min(len(raw), st_ + KICK_EVIDENCE_WIN))
        flow_excess = float(np.max(flow[win]) - np.median(flow[pre]))
        pit_rise = float(np.max(pit[win]) - np.median(pit[pre]))
        kick_like = flow_excess > KICK_FLOW_FRAC * typical_flow or pit_rise > KICK_PIT_BBL
        drivers = ""
        if contrib is not None:
            top = contrib.iloc[st_: min(len(raw), st_ + 10)].mean().sort_values(ascending=False)
            top = top[top > 0.1 * top.iloc[0]].head(2)
            drivers = ", ".join(SIGNAL_NAMES.get(k, k) for k in top.index)
        rows.append({"start_row": int(st_), "end_row": int(en), "duration_rows": int(en - st_ + 1),
                     "type": "KICK-LIKE" if kick_like else "other anomaly", "main_signals": drivers,
                     "bit_depth_ft": float(raw["BDepth"].iloc[st_]),
                     "flow_excess_pct": 100 * flow_excess / typical_flow, "pit_rise_bbl": pit_rise})
    return pd.DataFrame(rows, columns=["start_row", "end_row", "duration_rows", "type", "main_signals",
                                       "bit_depth_ft", "flow_excess_pct", "pit_rise_bbl"])


# =====================================================================================
# Formation pressure
# =====================================================================================
def engineer(df: pd.DataFrame, rpm: float = RPM_FP) -> pd.DataFrame:
    out = df.copy()
    out["FlowDiff"] = out["FOut"] - out["FIn"]
    rop, wob = out["RoPen"].clip(lower=1e-3), out["WoBit"].clip(lower=1.0)
    bit = out["BSize"].where(out["BSize"] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["d_exp"] = np.log10(rop / (60.0 * rpm)) / np.log10(12.0 * wob / (1e6 * bit))   # Jorden & Shirley
    mw_ppg = (out["FDensity"] / 7.48052).where(out["FDensity"] > 0)
    out["dxc"] = out["d_exp"] * (8.6 / mw_ppg)
    out["WOB_per_ROP"] = wob / rop
    return out.replace([np.inf, -np.inf], np.nan)


def pressure_features(raw: pd.DataFrame) -> pd.DataFrame:
    df = engineer(raw.reset_index(drop=True))
    new = {}
    for c in DYN_COLS:
        r = df[c].rolling(ROLL_W, min_periods=max(3, ROLL_W // 5))          # trailing => causal
        new[f"{c}_rm{ROLL_W}"], new[f"{c}_rs{ROLL_W}"] = r.mean(), r.std()
        new[f"{c}_sl{ROLL_W}"] = (df[c] - df[c].shift(ROLL_W)) / ROLL_W
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)[PRESSURE_FEATURES]


def segment_plateaus(y, w=25, jump=100.0, min_len=60) -> np.ndarray:
    """Label formation-layer plateaus of the target; transition zones get -1."""
    y = pd.Series(np.asarray(y, float))
    trans = ((y.shift(-w) - y.shift(w)).abs() > jump).fillna(False).to_numpy(bool)
    seg, sid, start = np.full(len(y), -1), -1, None
    for i in range(len(y) + 1):
        inrun = i < len(y) and not trans[i]
        if inrun and start is None:
            start = i
        if not inrun and start is not None:
            if i - start >= min_len:
                sid += 1
                seg[start:i] = sid
            start = None
    return seg


def _blocked_splits(n, k, gap):
    edges = np.linspace(0, n, k + 1).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        yield np.r_[0:max(0, lo - gap), min(n, hi + gap):n], np.arange(lo, hi)


def _layer_splits(seg, gap):
    n = len(seg)
    for s in np.unique(seg[seg >= 0]):
        te = np.flatnonzero(seg == s)
        lo, hi = te.min(), te.max()
        yield np.r_[0:max(0, lo - gap), min(n, hi + 1 + gap):n], te


def _oof(model, X, y, splits):
    oof = np.full(len(y), np.nan)
    for tr, te in splits:
        oof[te] = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    return oof


def make_pressure_model(n_estimators=200):
    return make_pipeline(SimpleImputer(strategy="median"),
                         ExtraTreesRegressor(n_estimators=n_estimators, min_samples_leaf=3, max_features=0.5,
                                             n_jobs=-1, random_state=SEED))


@dataclass
class PressureModel:
    model: object
    hw_known: float
    hw_new: float
    metrics: dict
    oof_known: np.ndarray
    oof_new: np.ndarray
    layers: pd.DataFrame
    train_range: tuple[float, float]
    feature_ranges: pd.DataFrame = field(default=None)

    def predict(self, raw: pd.DataFrame) -> pd.DataFrame:
        X = pressure_features(raw)
        p = self.model.predict(X)
        out = pd.DataFrame({"FPress_pred": p,
                            "lo90_known": p - self.hw_known, "hi90_known": p + self.hw_known,
                            "lo90_new": p - self.hw_new, "hi90_new": p + self.hw_new})
        out["out_of_range_features"] = self.out_of_range_count(X)
        out.index = raw.index
        return out

    def out_of_range_count(self, X: pd.DataFrame) -> np.ndarray:
        """How many raw drilling inputs lie outside the training range (simple extrapolation check)."""
        cols = [c for c in self.feature_ranges.index if c in X.columns]
        lo, hi = self.feature_ranges.loc[cols, "min"], self.feature_ranges.loc[cols, "max"]
        span = (hi - lo).abs().clip(lower=1e-9)
        Xc = X[cols]
        return ((Xc < lo - 0.05 * span) | (Xc > hi + 0.05 * span)).sum(axis=1).to_numpy()


def train_pressure_model(fp_raw: pd.DataFrame, n_estimators: int = 200, cv_estimators: int = 100) -> PressureModel:
    """Fit on the DataDRILL formation-pressure run and derive honest 90% intervals from out-of-fold residuals."""
    X, y = pressure_features(fp_raw), fp_raw["FPress"].reset_index(drop=True)
    seg = segment_plateaus(y)
    cv_model = make_pressure_model(cv_estimators)
    oof_known = _oof(cv_model, X, y, _blocked_splits(len(y), K_INTERP, GAP))
    oof_new = _oof(cv_model, X, y, _layer_splits(seg, GAP)) if seg.max() >= 1 else np.full(len(y), np.nan)

    def q90(o):
        r = np.abs(y.to_numpy() - o)
        r = r[np.isfinite(r)]
        return float(np.quantile(r, 0.90, method="higher")) if r.size else float("nan")

    def metr(o):
        m = np.isfinite(o)
        if not m.any():
            return {"MAE": float("nan"), "R2": float("nan")}
        return {"MAE": float(mean_absolute_error(y[m], o[m])), "R2": float(r2_score(y[m], o[m]))}

    dummy = float(np.mean(np.abs(y - y.mean())))
    layers = (pd.DataFrame({"layer": seg, "FPress": y, "BDepth": fp_raw["BDepth"].to_numpy()})
              .query("layer >= 0").groupby("layer")
              .agg(rows=("FPress", "size"), depth_from_ft=("BDepth", "min"), depth_to_ft=("BDepth", "max"),
                   FPress_psi=("FPress", "mean")).round(1))
    raw_inputs = ["RoPen", "WoBit", "HLoad", "DPPress", "WBoPress"]
    model = make_pressure_model(n_estimators).fit(X, y)
    return PressureModel(model=model, hw_known=q90(oof_known), hw_new=q90(oof_new),
                         metrics={"known_layer": metr(oof_known), "new_layer": metr(oof_new), "dummy_MAE": dummy},
                         oof_known=oof_known, oof_new=oof_new, layers=layers,
                         train_range=(float(y.min()), float(y.max())),
                         feature_ranges=X[raw_inputs].agg(["min", "max"]).T)
