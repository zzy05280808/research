#!/usr/bin/env python3
"""
Build per-bin metadata from the full Ubidots historical CSV (semicolon-separated).

Outputs multibin/bin_meta.csv with n_records, time span, lat/lon, cv_interval,
pct_interval_gt_1h, data_group (high/mid/low) per MULTIBIN_SPATIAL_IMPLEMENTATION.md §2.3.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path("new_data/bin-sensors-ubidots-historical.csv")
DEFAULT_OUTPUT = Path("multibin/bin_meta.csv")

HIGH_MIN = 3000
MID_MIN = 500


def parse_geolocation(s: str | float) -> tuple[float, float]:
    if pd.isna(s) or not isinstance(s, str):
        return np.nan, np.nan
    s = s.strip()
    if not s:
        return np.nan, np.nan
    parts = [p.strip() for p in s.split(",")]
    if len(parts) < 2:
        return np.nan, np.nan
    try:
        lat, lon = float(parts[0]), float(parts[1])
        return lat, lon
    except ValueError:
        return np.nan, np.nan


def main() -> None:
    ap = argparse.ArgumentParser(description="Build bin_meta.csv from full historical CSV")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Semicolon-separated master CSV")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output bin_meta.csv path")
    ap.add_argument("--high-min", type=int, default=HIGH_MIN, help="high if n_records >= this")
    ap.add_argument("--mid-min", type=int, default=MID_MIN, help="mid if n_records in [mid-min, high-min)")
    args = ap.parse_args()

    high_min, mid_min = args.high_min, args.mid_min

    def group_label(n: int) -> str:
        if n >= high_min:
            return "high"
        if n >= mid_min:
            return "mid"
        return "low"

    print(f"Reading {args.input} ...")
    df = pd.read_csv(args.input, delimiter=";", low_memory=False)
    if "Time" not in df.columns or "Description" not in df.columns:
        raise SystemExit(f"Expected columns Time, Description; got {list(df.columns)[:15]}...")

    df["Time"] = pd.to_datetime(df["Time"], utc=True, errors="coerce")
    df = df.dropna(subset=["Time", "Description"])

    rows = []
    for desc, g in df.groupby("Description", sort=True):
        g = g.sort_values("Time")
        n = len(g)
        t0, t1 = g["Time"].iloc[0], g["Time"].iloc[-1]
        duration_days = (t1 - t0).total_seconds() / 86400.0 if n > 1 else 0.0

        lats, lons = [], []
        if "Geolocation" in g.columns:
            for v in g["Geolocation"].dropna().unique():
                la, lo = parse_geolocation(str(v))
                if np.isfinite(la) and np.isfinite(lo):
                    lats.append(la)
                    lons.append(lo)
        lat = float(np.median(lats)) if lats else np.nan
        lon = float(np.median(lons)) if lons else np.nan

        loc_area = ""
        if "Location Area" in g.columns:
            mode = g["Location Area"].dropna().astype(str).mode()
            loc_area = str(mode.iloc[0]) if len(mode) else ""

        diffs = g["Time"].diff().dt.total_seconds().iloc[1:]
        diffs = diffs[np.isfinite(diffs) & (diffs >= 0)]
        if len(diffs) > 0:
            m = float(diffs.mean())
            s = float(diffs.std())
            cv_interval = (s / m) if m > 1e-6 else np.nan
            pct_gt_1h = float((diffs > 3600.0).mean())
        else:
            cv_interval = np.nan
            pct_gt_1h = np.nan

        rows.append(
            {
                "bin_id": len(rows),
                "description_raw": str(desc).strip(),
                "n_records": int(n),
                "time_start": t0.isoformat(),
                "time_end": t1.isoformat(),
                "duration_days": round(duration_days, 4),
                "lat": lat,
                "lon": lon,
                "location_area": loc_area,
                "cv_interval": cv_interval if np.isfinite(cv_interval) else np.nan,
                "pct_interval_gt_1h": pct_gt_1h if np.isfinite(pct_gt_1h) else np.nan,
                "data_group": group_label(n),
            }
        )

    out_df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"Wrote {args.output} ({len(out_df)} bins)")
    print(out_df["data_group"].value_counts().to_string())


if __name__ == "__main__":
    main()
