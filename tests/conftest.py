import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def hourly():
    idx = pd.date_range("2024-01-01", periods=24 * 40, freq="h")
    rng = np.random.default_rng(1)
    pm25 = 60 + 20 * np.sin(np.arange(len(idx)) / 50) + rng.normal(0, 3, len(idx))
    return pd.DataFrame({"PM2.5": pm25, "PM10": pm25 * 1.8, "NO2": 30.0, "CO": 0.8,
                         "Ozone": 40.0, "SO2": 10.0}, index=idx)
