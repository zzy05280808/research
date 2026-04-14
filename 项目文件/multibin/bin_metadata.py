"""Load bin_meta.csv and query bins by data_group."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_bin_meta(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"bin_id", "description_raw", "n_records", "data_group"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"bin_meta missing columns: {missing}")
    return df


def descriptions_for_groups(meta: pd.DataFrame, groups: set[str]) -> list[str]:
    m = meta[meta["data_group"].isin(groups)]
    return m["description_raw"].astype(str).tolist()


def bin_id_for_description(meta: pd.DataFrame) -> dict[str, int]:
    return dict(
        zip(meta["description_raw"].astype(str).str.strip(), meta["bin_id"].astype(int))
    )
