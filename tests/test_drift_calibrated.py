import numpy as np
import pandas as pd

from aeroai.monitoring.drift import drift_report, noise_threshold


def _frame(seed=0, years=4, shift=0.0):
    idx = pd.date_range("2021-01-01", periods=365 * years, freq="D")
    rng = np.random.default_rng(seed)
    cols = {}
    for k in range(6):
        ar = np.zeros(len(idx))
        for i in range(1, len(idx)):
            ar[i] = 0.9 * ar[i - 1] + rng.normal()
        cols[f"f{k}"] = 50 + 10 * np.sin(2 * np.pi * idx.day_of_year / 365.25) + ar
    X = pd.DataFrame(cols, index=idx)
    X.iloc[-60:] += shift
    return X


def test_stationary_autocorrelated_series_is_not_declared_drifted():
    rep = drift_report(_frame(seed=3))
    assert rep["reference"] == "same-season earlier years"
    assert rep["share_flagged"] < 0.5 and not rep["drift_detected"]


def test_level_shift_in_every_feature_is_detected():
    rep = drift_report(_frame(seed=3, shift=25.0))
    assert rep["share_flagged"] >= 0.5 and rep["drift_detected"]


def test_noise_threshold_exceeds_the_classic_0_25_for_autocorrelated_data():
    x = _frame(seed=1)["f0"].to_numpy()
    assert noise_threshold(x, window=60) > 0.25   # why a fixed 0.25 gave false alarms
