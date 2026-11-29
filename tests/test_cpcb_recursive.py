from pathlib import Path

import pandas as pd
import pytest

from aeroai.ingest.cpcb import load_cpcb_dir


def _write_export(path: Path, rows: list[tuple[str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["From Date,PM2.5 (ug/m3),PM10 (ug/m3)"]
    lines.extend(f"{stamp},{pm25},{pm10}" for stamp, pm25, pm10 in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_nested_year_exports_are_all_loaded(tmp_path):
    _write_export(
        tmp_path / "2019" / "Raw_Data_2019_site_5594_doon_15M.csv",
        [("01-01-2019 00:00", "10", "20"), ("01-01-2019 01:00", "11", "21")],
    )
    _write_export(
        tmp_path / "2026" / "November" / "Raw_Data_2026_site_5594_doon_15M.csv",
        [("01-11-2026 00:00", "30", "40"), ("01-11-2026 01:00", "31", "41")],
    )

    result = load_cpcb_dir(tmp_path)

    assert result.index.min() == pd.Timestamp("2019-01-01 00:00")
    assert result.index.max() == pd.Timestamp("2026-11-01 01:00")
    assert result.loc["2019-01-01 00:00", "PM2.5"] == pytest.approx(10)
    assert result.loc["2026-11-01 01:00", "PM10"] == pytest.approx(41)
    assert result.index.is_unique


def test_overlapping_exports_merge_last_non_null_per_column(tmp_path):
    _write_export(
        tmp_path / "a" / "Raw_Data_2023_site_5594_a_15M.csv",
        [("07-07-2023 00:00", "10", "20")],
    )
    _write_export(
        tmp_path / "b" / "Raw_Data_2023_site_5594_b_15M.csv",
        [("07-07-2023 00:00", "", "25")],
    )

    result = load_cpcb_dir(tmp_path)

    assert result.loc["2023-07-07 00:00", "PM2.5"] == pytest.approx(10)
    assert result.loc["2023-07-07 00:00", "PM10"] == pytest.approx(25)
    assert result.index.is_unique


def test_recursive_loader_errors_when_no_supported_files_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match="No csv/xlsx/xls/parquet files"):
        load_cpcb_dir(tmp_path)
