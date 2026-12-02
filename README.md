# DataDRILL: kick detection & formation-pressure demo (Streamlit)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://datadrill-app-8j3ajrpyvnqmhjemlhcy2r.streamlit.app/)

**Live app:** https://datadrill-app-8j3ajrpyvnqmhjemlhcy2r.streamlit.app/

Interactive demo of two models trained on the public **DataDRILL** drilling-simulator dataset:

- **Kick detection**: flags an influx of formation fluid from surface signals (flows, pit volume, pressures).
  On the sample kick run it alarms **9 samples (~3 s) after the kick starts**, versus 33 samples for a
  conventional 1 bbl pit-gain alarm, with **no false alarms** on normal drilling.
- **Formation-pressure estimation**: estimates the pressure of the rock being drilled from drilling response.
  Error **~128 psi on known layers**, **~900 psi on a layer it has never seen** (the honest number).

> ⚠️ **Research prototype.** Trained on one run of a simulator. Not for real well-control decisions.

---

## Deploy on Streamlit Community Cloud (free, ~5 minutes)

1. **Create a GitHub repository** (public or private), e.g. `datadrill-app`.
2. **Upload this folder's contents** to the repository root: on the repo page, choose
   *Add file → Upload files*, drag in everything (including the `data/`, `tests/` and `.streamlit/` folders),
   then *Commit changes*. Or from a terminal:
   ```bash
   cd datadrill-app
   git init && git add . && git commit -m "DataDRILL Streamlit app"
   git branch -M main
   git remote add origin https://github.com/<you>/datadrill-app.git
   git push -u origin main
   ```
3. Go to **https://share.streamlit.io**, sign in with GitHub, click **Create app → Deploy a public app from GitHub**.
4. Pick your repository, branch `main`, main file path **`app.py`**.
   Under *Advanced settings* choose **Python 3.11, 3.12 or 3.13**. Click **Deploy**.
5. The first load trains both models (about 10-20 s, then cached). You get a shareable `*.streamlit.app` link.

Updating: push a new commit; the app redeploys automatically.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                   # opens http://localhost:8501
```

Tests: `pip install -r requirements-dev.txt && pytest -q` (21 tests: loading, causality, false alarms, metrics).

## Using your own data

Upload a CSV with the 28 DataDRILL columns (`FPress` optional), one row per sample in time order, at least
300 rows. Download the template from the app's sidebar.

For anything other than the sample kick run, choose **Detector → Calibrate on this file** and set how many rows at
the start are normal drilling (no kick). 75% of those rows fit the model, the last 25% set the alarm threshold.
The pretrained detector only knows the simulated rig it was fitted on.

## How it works

| | Kick detector | Pressure model |
|---|---|---|
| Inputs | flow in/out & difference, return flow, pit volume/gain, standpipe pressure, depth-corrected wellbore pressure | ROP, weight on bit, hook load, pressures, d-exponent, rolling stats |
| Features | deviation from a lagged trailing median + 15-row slopes (causal) | 30-row trailing mean/std/slope (causal) |
| Model | PCA reconstruction error (SPE), as in the DataDRILL paper | ExtraTrees (200 trees) |
| Decision | threshold from calibration rows, floored at sensor resolution; 5 consecutive exceedances | 90% band from out-of-fold residuals |
| Bit depth used? | **No** (it defines the kick label) | No |

**Sensor-resolution floors** (assumptions in `datadrill_core.py`): 0.1 bbl pit volume, 5 psi pressure, 1% of flow
rate. The simulator is almost noise-free; without these floors the detector alarms on drift no real gauge can see.

**Kick vs other anomaly**: an alarm episode counts as a kick if, within 30 rows, flow out exceeds flow in by more
than 3% of the flow rate or pit volume rises by more than 0.3 bbl. Other anomalies (e.g. entering a new rock layer)
are shown in orange and not latched. Each episode lists the signals that drove it.

**Models train at app start-up** (cached) instead of loading pickled files, so there are no scikit-learn
version-mismatch problems on the hosting platform.

The full analysis (model comparison, leakage checks, stress tests) is in
`notebooks/datadrill_pressure_and_kick_executed.ipynb`. The app's detector adds the sensor-resolution floors and
kick/anomaly classification on top of the notebook's detector (delay 9 instead of 7 samples, in exchange for no
false alarms at all).

## Limitations

- One simulated run per task, near noise-free sensors, a single kick event. Real-rig performance is unknown.
- The pressure model only recognises the 4 formation layers in its training run.
- The kick onset is derived from the scenario design (bit enters the gas zone at 12,650 ft), not hand-labelled.
- No timestamps in the data; seconds are approximate (~0.36 s per sample).

## Repository layout

```
app.py                 Streamlit UI (thin layer)
datadrill_core.py      all data handling and model logic (no Streamlit imports)
data/                  DataDRILL sample CSVs (CC-BY-4.0, see data/README.md)
tests/test_core.py     pytest suite
notebooks/             analysis notebook (executed)
.streamlit/config.toml theme and upload limit
```

## Citation

Arifeen, Petrovski, Hasan, Kotenko, Sletov, Hassard (2024). *DataDRILL: Formation Pressure Prediction and Kick
Detection for Drilling Rigs.* arXiv:2409.19724. Data: Zenodo 10.5281/zenodo.12759014 (CC-BY-4.0).
