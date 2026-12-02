"""Run with:  pytest -q"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import datadrill_core as dc  # noqa: E402


@pytest.fixture(scope="module")
def kick():
    return dc.load_csv(dc.SAMPLE_FILES["kick"])[0]


@pytest.fixture(scope="module")
def fp():
    return dc.load_csv(dc.SAMPLE_FILES["fp"])[0]


@pytest.fixture(scope="module")
def pressure(fp):
    return dc.train_pressure_model(fp, n_estimators=50, cv_estimators=30)


# ---------------- loading ----------------
def test_load_drops_warmup_and_bom(kick):
    assert list(kick.columns) == dc.EXPECTED_COLS
    assert len(kick) == 2336 and (kick["BDepth"] > 0).all()


def test_load_missing_columns_message():
    with pytest.raises(dc.DataError, match="Missing required DataDRILL columns"):
        dc.load_csv(io.BytesIO(b"a,b\n1,2\n"))


def test_load_not_a_csv():
    with pytest.raises(dc.DataError):
        dc.load_csv(io.BytesIO(b"\x00\x01\x02binary"))


def test_load_too_short(kick):
    buf = kick.head(100).to_csv(index=False).encode()
    with pytest.raises(dc.DataError, match="at least 300"):
        dc.load_csv(buf)


def test_load_without_fpress_and_with_extra_and_gaps(kick):
    d = kick.drop(columns=["FPress"]).head(800).copy()
    d["Comment"] = "x"
    d.loc[10, "FIn"] = np.nan
    df, notes = dc.load_csv(d.to_csv(index=False).encode())
    assert "FPress" not in df.columns and df.isna().sum().sum() == 0
    assert any("extra" in n for n in notes) and any("Filled" in n for n in notes)


def test_template_roundtrip():
    df, _ = dc.load_csv(dc.template_csv() + dc.SAMPLE_FILES["kick"].read_bytes().split(b"\n", 1)[1])
    assert len(df) > 300


# ---------------- kick detection ----------------
def test_reference_detector_matches_notebook(kick):
    ref = dc.train_reference_kick_detector(kick)
    assert ref.onset == 1492
    assert ref.validation_false_alarms == 0
    assert ref.delay_samples is not None and ref.delay_samples <= 10


def test_detector_is_causal(kick):
    """Scores up to row t must not change when future rows are removed."""
    det = dc.train_reference_kick_detector(kick).detector
    full = det.raw_score(kick)
    part = det.raw_score(kick.iloc[:1400])
    assert np.allclose(full[:1400], part, equal_nan=True)


def test_latch_and_inhibit(kick):
    det = dc.train_reference_kick_detector(kick).detector
    res = det.run(kick, latch_alarm=True, inhibit_rows=len(kick))
    assert not res["alarm"].any()
    res = det.run(kick, latch_alarm=True)
    a = res["alarm"].to_numpy()
    first = int(np.argmax(a))
    assert a[first:].all()                                 # latched stays on


def test_self_calibration_finds_kick(kick):
    det = dc.calibrate_on_prefix(kick, 1300)
    res = det.run(kick, latch_alarm=False, inhibit_rows=300)
    ev = dc.alarm_events(res["alarm_raw"], kick)
    kick_ev = ev[ev["start_row"] >= 1492]
    assert len(kick_ev) >= 1 and kick_ev["start_row"].min() - 1492 <= 20


def test_self_calibration_too_short(kick):
    with pytest.raises(dc.DataError, match="too short"):
        dc.calibrate_on_prefix(kick, 150)


def test_alarm_events_shape():
    raw = pd.DataFrame({"ActiveGL": np.zeros(10), "BDepth": np.arange(10.0), "FIn": np.ones(10), "FOut": np.ones(10)})
    ev = dc.alarm_events([0, 1, 1, 0, 0, 1, 0, 0, 0, 1], raw)
    assert ev["start_row"].tolist() == [1, 5, 9] and ev["duration_rows"].tolist() == [2, 1, 1]
    assert (ev["type"] == "other anomaly").all()                      # no flow excess, no pit rise


def test_kick_is_classified_and_explained(kick):
    det = dc.train_reference_kick_detector(kick).detector
    ev = dc.alarm_events(det.run(kick, latch_alarm=False)["alarm_raw"], kick, det)
    kick_ev = ev[ev["type"] == "KICK-LIKE"]
    assert len(kick_ev) == 1 and kick_ev["start_row"].iloc[0] >= 1492
    assert "flow" in kick_ev["main_signals"].iloc[0]


@pytest.mark.parametrize("n_normal", [934, 1300])
def test_no_false_alarms_before_kick(kick, n_normal):
    det = dc.calibrate_on_prefix(kick, n_normal)
    ev = dc.alarm_events(det.run(kick, latch_alarm=False)["alarm_raw"], kick, det)
    assert (ev["start_row"] >= 1492).all() and len(ev) >= 1


def test_no_alarms_on_normal_drilling_or_layer_change(kick, fp):
    for raw, n in ((kick.head(1400), 560), (fp, int(0.4 * len(fp)))):
        det = dc.calibrate_on_prefix(raw, n)
        assert not det.run(raw, latch_alarm=False)["alarm_raw"].any()


def test_threshold_never_below_sensor_resolution():
    assert dc.set_threshold(np.full(100, 1e-6)) == dc.MIN_SCORE


def test_debounce_and_count():
    assert dc.debounce([1, 1, 1, 0, 1, 1, 1, 1], 3).tolist() == [False, False, True, False, False, False, True, True]
    assert dc.count_events([0, 1, 1, 0, 1]) == 2


# ---------------- pressure ----------------
def test_pressure_model_honest_metrics(pressure):
    m = pressure.metrics
    assert m["known_layer"]["MAE"] < 0.5 * m["dummy_MAE"]          # real skill on known layers
    assert m["new_layer"]["MAE"] > 3 * m["known_layer"]["MAE"]     # and much worse on unseen layers
    assert pressure.hw_new > pressure.hw_known > 0
    assert len(pressure.layers) == 4


def test_pressure_predict_shape_and_causality(pressure, fp):
    p_full = pressure.predict(fp)
    p_part = pressure.predict(fp.iloc[:1000])
    assert len(p_full) == len(fp) and p_full["FPress_pred"].notna().all()
    assert np.allclose(p_full["FPress_pred"].to_numpy()[:1000], p_part["FPress_pred"].to_numpy())


def test_pressure_extrapolation_flag(pressure, kick):
    """The kick run drills at very different ROP / hook load, so inputs should be flagged as out of range."""
    p = pressure.predict(kick)
    assert (p["out_of_range_features"] > 0).mean() > 0.5
