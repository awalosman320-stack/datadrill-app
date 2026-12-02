"""DataDRILL demo: kick detection & formation-pressure estimation.   Run:  streamlit run app.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import datadrill_core as dc  # noqa: E402

st.set_page_config(page_title="DataDRILL: kick & pressure demo", page_icon="🛢️", layout="wide")

SRC_KICK, SRC_FP, SRC_UP = "Sample: kick run", "Sample: formation-pressure run", "Upload my CSV"
MODE_PRE, MODE_CAL = "Pretrained (DataDRILL rig)", "Calibrate on this file"
COLORS = {"score": "#1f5aa6", "thr": "#d97706", "alarm": "#dc2626", "train": "#16a34a", "calib": "#7c3aed", "truth": "#111827"}


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Training models on the DataDRILL runs (first load only, about 10 s)...")
def load_models():
    kick, _ = dc.load_csv(dc.SAMPLE_FILES["kick"])
    fp, _ = dc.load_csv(dc.SAMPLE_FILES["fp"])
    return dc.train_reference_kick_detector(kick), dc.train_pressure_model(fp), kick, fp


@st.cache_data(show_spinner=False, max_entries=5)
def read_upload(data: bytes):
    return dc.load_csv(data)


@st.cache_data(show_spinner=False)
def template_bytes():
    return dc.template_csv()


def fig_done(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def fmt(x, nd=0, unit=""):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.{nd}f}{unit}"


kick_ref, pmodel, kick_sample, fp_sample = load_models()

# ------------------------------------------------------------------ sidebar
st.sidebar.header("1. Data")
source = st.sidebar.radio("Data source", [SRC_KICK, SRC_FP, SRC_UP], index=0)
st.sidebar.download_button("Download CSV template", template_bytes(), "datadrill_template.csv", "text/csv",
                           help="The app expects the 28 DataDRILL columns, one row per sample, in time order.")
df, notes = None, []
if source == SRC_KICK:
    df = kick_sample
elif source == SRC_FP:
    df = fp_sample
else:
    up = st.sidebar.file_uploader("CSV in DataDRILL format", type=["csv"])
    if up is not None:
        try:
            df, notes = read_upload(up.getvalue())
        except dc.DataError as e:
            st.sidebar.error(str(e))

st.sidebar.header("2. Kick-alarm settings")
mode = st.sidebar.radio("Detector", [MODE_PRE, MODE_CAL], index=0 if source == SRC_KICK else 1,
                        help="The pretrained detector only knows the simulated rig it was fitted on. For any other "
                             "data, calibrate on a stretch of normal drilling at the start of the file.")
n_rows = len(df) if df is not None else 1000
min_normal = dc.FIRST_VALID + dc.GAP_K + 150
n_normal = None
if mode == MODE_CAL:
    hi = max(min_normal, n_rows - 50)
    default = min(hi, max(min_normal, int(0.4 * n_rows) if source != SRC_KICK else 1300))
    n_normal = st.sidebar.slider("Rows of normal drilling at the start", min_normal, hi, default, step=10,
                                 help="Must contain NO kick. 75% fits the model, the last 25% sets the alarm threshold.")
inhibit = st.sidebar.slider("Ignore alarms in the first N rows (start-up)", 0, min(1000, n_rows), 0, step=10,
                            help="Real systems inhibit alarms during pump start-up and pipe connections.")
latch_on = st.sidebar.checkbox("Latch kick alarm until acknowledged", value=True,
                               help="Keep a kick alarm on once raised (the detector's own signal may fade as it adapts).")
st.sidebar.caption("Data: DataDRILL (Arifeen et al., 2024), Zenodo 10.5281/zenodo.12759014, CC-BY-4.0.")

# ------------------------------------------------------------------ header
st.title("🛢️ DataDRILL: kick detection & formation-pressure estimation")
st.warning("**Research prototype.** Models are trained on one run of a drilling simulator. "
           "Do not use for real well-control decisions.", icon="⚠️")
for n in notes:
    st.info(n)
if df is None:
    st.info("Upload a CSV in DataDRILL format (see the template in the sidebar), or pick a sample run.")
    st.stop()

tab_kick, tab_fp, tab_about = st.tabs(["🚨 Kick detection", "📈 Formation pressure", "ℹ️ About & limitations"])

# ------------------------------------------------------------------ kick tab
with tab_kick:
    try:
        det = kick_ref.detector if mode == MODE_PRE else dc.calibrate_on_prefix(df, n_normal)
        res = det.run(df, latch_alarm=latch_on, inhibit_rows=inhibit)
    except dc.DataError as e:
        st.error(str(e))
        det, res = None, None
    if res is not None:
        events = dc.alarm_events(res["alarm_raw"], df, det)
        kicks = events[events["type"] == "KICK-LIKE"]
        onset = kick_ref.onset if source == SRC_KICK else None
        first = int(kicks["start_row"].iloc[0]) if len(kicks) else None
        pit_rel = df["ActiveGL"].to_numpy() - np.median(df["ActiveGL"].to_numpy()[: min(100, len(df))])
        n = len(df)
        kick_band = np.zeros(n, bool)
        other_band = np.zeros(n, bool)
        for _, e in events.iterrows():
            (kick_band if e["type"] == "KICK-LIKE" else other_band)[e["start_row"]: e["end_row"] + 1] = True
        if latch_on and first is not None:
            kick_band[first:] = True
        st.caption(f"Detector: {det.source}. Threshold fitted on rows {det.calib_rows[0]}-{det.calib_rows[1]}.")
        if mode == MODE_PRE and source != SRC_KICK:
            st.warning("The pretrained detector was fitted on a different (simulated) rig; expect constant alarms "
                       "on other data. Switch to **Calibrate on this file** in the sidebar.")

        status = "🔴 KICK ALARM" if len(kicks) else ("🟠 Anomaly, no kick signs" if len(events) else "🟢 No alarm")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Status", status, help="Kick alarm = anomaly with flow out > flow in or rising pit volume. "
                                         "Other anomalies (e.g. a rock-layer change) are listed but not latched.")
        c2.metric("First kick alarm at row", fmt(first))
        c3.metric("Bit depth at kick alarm", fmt(float(df["BDepth"].iloc[first]), 2, " ft") if first is not None else "n/a")
        c4.metric("Pit gain at kick alarm", fmt(float(pit_rel[first]), 2, " bbl") if first is not None else "n/a")
        if onset is not None:
            after = kicks[kicks["start_row"] >= onset]
            before = events[events["start_row"] < onset]
            delay = int(after["start_row"].iloc[0]) - onset if len(after) else None
            d1, d2, d3 = st.columns(3)
            d1.metric("Kick onset (bit reaches 12,650 ft)", f"row {onset}")
            d2.metric("Detection delay", fmt(delay, 0, " samples") + (f" (~{delay * dc.APPROX_SEC_PER_SAMPLE:.0f} s)" if delay is not None else ""))
            d3.metric("Alarms before the kick", str(len(before)),
                      help="False alarms after the start-up inhibit. Rows before the onset are normal drilling.")
            idx = np.flatnonzero(pit_rel[onset:] >= 1.0)
            if delay is not None and idx.size:
                st.success(f"The detector alarmed **{delay} samples** after the kick started. A conventional "
                           f"1 bbl pit-gain alarm would have needed **{int(idx[0])} samples**.")

        # chart
        x = np.arange(n)
        fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1, 1]})
        s = res["score"].to_numpy()
        ax[0].semilogy(x, np.where(np.isfinite(s), np.maximum(s, 1e-12), np.nan), color=COLORS["score"], lw=0.9, label="anomaly score")
        ax[0].axhline(det.threshold, color=COLORS["thr"], ls="--", lw=1.2, label="threshold")
        ax[0].set_ylabel("score (log)")
        series = [("flow out - flow in", (df["FOut"] - df["FIn"]).to_numpy()), ("pit gain (bbl)", pit_rel),
                  ("bit depth (ft)", df["BDepth"].to_numpy())]
        for a, (lab, v) in zip(ax[1:], series):
            a.plot(x, v, color="#374151", lw=0.9)
            a.set_ylabel(lab)
        for a in ax:
            a.fill_between(x, 0, 1, where=kick_band, transform=a.get_xaxis_transform(), color=COLORS["alarm"], alpha=0.13, lw=0)
            a.fill_between(x, 0, 1, where=other_band, transform=a.get_xaxis_transform(), color=COLORS["thr"], alpha=0.18, lw=0)
            a.axvspan(*det.train_rows, color=COLORS["train"], alpha=0.07)
            a.axvspan(*det.calib_rows, color=COLORS["calib"], alpha=0.07)
            if inhibit:
                a.axvspan(0, inhibit, color="#9ca3af", alpha=0.12)
            if onset is not None:
                a.axvline(onset, color="k", ls=":", lw=1)
            a.grid(alpha=0.25)
            a.spines[["top", "right"]].set_visible(False)
        ax[0].legend(loc="upper left", frameon=False)
        ax[0].set_title("Red = kick alarm · orange = other anomaly · green = model fit rows · purple = threshold rows · grey = inhibited"
                        + (" · dotted = kick onset" if onset is not None else ""), fontsize=10, loc="left")
        ax[-1].set_xlabel("sample (row in file)")
        fig.tight_layout()
        fig_done(fig)

        st.subheader("Alarm episodes")
        if len(events):
            st.dataframe(events.round(2), hide_index=True)
        else:
            st.write("No alarms.")
        out = pd.DataFrame({"row": x, "BDepth": df["BDepth"].to_numpy(), "score": s, "threshold": det.threshold,
                            "kick_alarm": kick_band, "other_anomaly": other_band})
        st.download_button("Download per-row results (CSV)", out.to_csv(index=False).encode(), "kick_alarms.csv", "text/csv")

        with st.expander("How the detector works"):
            st.markdown(
                "- **Signals:** flow in/out and their difference, return flow, pit volume and gain, standpipe "
                "pressure and depth-compensated wellbore pressure. Bit depth is *not* an input.\n"
                "- **Features:** each signal minus its own trailing median (lagged 20 rows, so a developing kick is "
                "not absorbed) plus short-term slopes. Everything uses past rows only, so it can run live.\n"
                "- **Model:** PCA fitted on normal drilling; the score is the reconstruction error (the paper's method). "
                f"The threshold is set from the calibration rows; an alarm needs {dc.DEBOUNCE} consecutive exceedances.\n"
                "- **Sensor resolution:** each signal is scaled by at least a realistic gauge resolution (0.1 bbl pit "
                "volume, 5 psi pressure, 1% of flow rate), and the threshold never drops below the level of one signal "
                "at 3x its resolution. Without this, the near noise-free simulator data triggers alarms on invisible drift.\n"
                f"- **Kick vs other anomaly:** an episode is a *kick alarm* if, within {dc.KICK_EVIDENCE_WIN} rows, flow out "
                f"exceeds flow in by more than {dc.KICK_FLOW_FRAC:.0%} of the flow rate or pit volume rises by more than "
                f"{dc.KICK_PIT_BBL} bbl. Other anomalies (e.g. a change of rock layer) are shown in orange and not latched.")

# ------------------------------------------------------------------ pressure tab
with tab_fp:
    m = pmodel.metrics
    st.markdown(
        f"The training run has only **{len(pmodel.layers)} formation layers**, so this model recognises *which known "
        f"layer* the bit is in from drilling response (weight on bit, hook load, ROP, pressures). It cannot infer "
        f"the pressure of a layer it has never seen.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Error on known layers", fmt(m["known_layer"]["MAE"], 0, " psi"), help="Blocked cross-validation, 20 blocks")
    c2.metric("Error on a new layer", fmt(m["new_layer"]["MAE"], 0, " psi"), help="Leave-one-layer-out")
    c3.metric("Error of always guessing the mean", fmt(m["dummy_MAE"], 0, " psi"))

    if source == SRC_FP:
        view = st.radio("Show predictions as if the model had...", ["seen this layer before (known layer)",
                                                                    "never seen this layer (new layer)"], horizontal=True)
        known = view.startswith("seen")
        pred = pmodel.oof_known if known else pmodel.oof_new
        hw = pmodel.hw_known if known else pmodel.hw_new
        st.caption("On the sample run, predictions are **out-of-fold**: each row is predicted by a model that never "
                   "saw that block (or that whole layer). In-sample predictions would look perfect and mean nothing.")
        truth = df["FPress"].to_numpy()
    else:
        pr = pmodel.predict(df)
        known = st.radio("Uncertainty band", ["new layer (honest for new data)", "known layer"], horizontal=True).startswith("known")
        pred, hw = pr["FPress_pred"].to_numpy(), (pmodel.hw_known if known else pmodel.hw_new)
        truth = df["FPress"].to_numpy() if "FPress" in df.columns else None
        oor = float((pr["out_of_range_features"] > 0).mean())
        if oor > 0.05:
            st.warning(f"{oor:.0%} of rows have drilling inputs outside the range seen in training. "
                       "Predictions there are extrapolations and are not reliable.")

    fig, ax = plt.subplots(figsize=(12, 4.2))
    xx = np.arange(len(pred))
    ax.fill_between(xx, pred - hw, pred + hw, color=COLORS["score"], alpha=0.15, lw=0, label=f"90% band (±{hw:,.0f} psi)")
    ax.plot(xx, pred, color=COLORS["score"], lw=1, label="predicted formation pressure")
    if truth is not None:
        ax.plot(xx, truth, color=COLORS["truth"], lw=1.6, label="simulator formation pressure")
        mask = np.isfinite(pred)
        st.metric("Mean absolute error on this data", fmt(float(np.mean(np.abs(truth[mask] - pred[mask]))), 0, " psi"))
    ax.set_ylabel("psi")
    ax.set_xlabel("sample (row in file)")
    ax.legend(loc="best", frameon=False, ncol=3)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig_done(fig)

    with st.expander("Formation layers in the training run"):
        st.dataframe(pmodel.layers)
    out = pd.DataFrame({"row": xx, "BDepth": df["BDepth"].to_numpy(), "FPress_pred": pred,
                        "lo90": pred - hw, "hi90": pred + hw})
    st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode(), "formation_pressure.csv", "text/csv")

# ------------------------------------------------------------------ about tab
with tab_about:
    st.markdown(f"""
### What this app does
- **Kick detection:** flags an influx of formation fluid from surface signals, earlier than a fixed pit-gain alarm.
  On the DataDRILL kick run the pretrained detector alarms **{kick_ref.delay_samples} samples** after the kick
  starts, with **{kick_ref.validation_false_alarms}** false alarms on held-out normal drilling.
- **Formation pressure:** estimates the pressure of the rock being drilled from drilling response.
  Known-layer error **{m['known_layer']['MAE']:,.0f} psi**; new-layer error **{m['new_layer']['MAE']:,.0f} psi**.

### Limitations (please read)
- One simulated run per task, an almost noise-free simulator and a single kick event. Performance on real rigs is unknown.
- The pressure model only recognises the {len(pmodel.layers)} layers it was trained on.
- The kick label is derived from the scenario design (bit enters the gas zone at 12,650 ft), not annotated by a person.
- No timestamps in the data; seconds are approximate (about {dc.APPROX_SEC_PER_SAMPLE} s per sample, from the paper's 13-15 min per run).

### Expected input
CSV with the 28 DataDRILL columns (`FPress` optional), one row per sample in time order, at least 300 rows.
Download the template from the sidebar.

### Data & citation
Arifeen, Petrovski, Hasan, Kotenko, Sletov, Hassard (2024). *DataDRILL: Formation Pressure Prediction and Kick
Detection for Drilling Rigs.* arXiv:2409.19724. Data: Zenodo 10.5281/zenodo.12759014, CC-BY-4.0.
""")
