import subprocess
import sys
from pathlib import Path

from aeroai.ingest.cpcb import load_cpcb_file

ROOT = Path(__file__).resolve().parents[1]


def test_parse_cpcb_like_csv_with_preamble(tmp_path):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/make_synthetic.py"), str(tmp_path)],
        check=True,
        capture_output=True,
    )
    df = load_cpcb_file(tmp_path / "synthetic_station.csv")
    assert {"PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone", "AT", "RH"} <= set(df.columns)
    assert df.index.is_monotonic_increasing
    assert df["PM2.5"].isna().any()  # "None" strings became NaN
