"""Audit all Raw_Data_*site_5594*15M.csv exports recursively, across all years."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from aeroai.ingest.cpcb import _read_raw, load_cpcb_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", default="data/raw/cpcb")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    root = Path(args.directory)
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.name.lower().startswith("raw_data_")
        and "site_5594" in p.name.lower()
        and "15m" in p.name.lower()
        and p.suffix.lower() == ".csv"
    )
    if not files:
        message = f"No Raw_Data_*site_5594*15M.csv files found under {root}"
        if args.allow_missing:
            print("WARNING:", message)
            return 0
        print("ERROR:", message)
        return 2

    total_raw = 0
    total_hourly = 0
    years: set[int] = set()
    print("FILE | RAW ROWS | HOURLY ROWS | START | END")
    print("-" * 110)
    for path in files:
        raw = _read_raw(path)
        header_row = next(
            (
                i
                for i in range(min(len(raw), 40))
                if any(
                    re.sub(r"[^a-z0-9]", "", str(v).lower())
                    in {"fromdate", "timestamp", "datetime", "date", "fromdatetime", "from"}
                    for v in raw.iloc[i].tolist()
                )
            ),
            None,
        )
        if header_row is None:
            raise SystemExit(f"No timestamp header in {path}")
        raw_rows = max(0, len(raw) - header_row - 1)
        hourly = load_cpcb_file(path)
        match = re.search(r"raw_data_(\d{4})", path.name, flags=re.IGNORECASE)
        if match:
            years.add(int(match.group(1)))
        total_raw += raw_rows
        total_hourly += len(hourly)
        print(f"{path} | {raw_rows} | {len(hourly)} | {hourly.index.min()} | {hourly.index.max()}")

    print("-" * 110)
    print(
        f"FILES={len(files)} YEARS={sorted(years)} RAW_ROWS={total_raw} HOURLY_ROWS={total_hourly}"
    )
    if total_hourly == 0:
        raise SystemExit("No usable hourly observations were produced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
