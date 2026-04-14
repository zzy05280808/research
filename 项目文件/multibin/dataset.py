"""
Multi-bin sliding-window dataset: same feature engineering as tise_lstm.py,
time-ordered 70/15/15 split per bin, optional filter by data_group.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


MAX_FULL_LEVEL = 950.0
SENSOR_FEATURES = ["prev_fillrate", "prev_battery", "Hour", "DayOfWeek", "Change in Volume"]


@dataclass
class BinArrays:
    description: str
    bin_id: int
    data_group: str
    features: np.ndarray  # (T, F) scaled
    time_diff_norm: np.ndarray  # (T,)
    targets: np.ndarray  # (T,)
    n_train: int
    n_val: int
    n_test: int


def engineer_bin_frame(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("Time").reset_index(drop=True)
    g = g.copy()
    g["Full Level"] = g["Full Level"].clip(lower=0, upper=MAX_FULL_LEVEL)
    g["fillrate"] = g["Full Level"] / MAX_FULL_LEVEL
    g["time_diff"] = g["Time"].diff().dt.total_seconds().fillna(0)
    g["prev_fillrate"] = g["fillrate"].shift(1)
    g["prev_battery"] = g["Battery"].shift(1)
    g["Hour"] = g["Time"].dt.hour
    g["DayOfWeek"] = g["Time"].dt.dayofweek
    if "Change in Volume" in g.columns:
        g["Change in Volume"] = pd.to_numeric(g["Change in Volume"], errors="coerce").fillna(0.0)
    # Do not dropna() on the whole row: other Ubidots columns are often all-NaN.
    need = ["fillrate", "time_diff", "prev_fillrate", "prev_battery", "Hour", "DayOfWeek"]
    g = g.dropna(subset=need)
    return g


def load_master_csv(path: str | Path, delimiter: str = ";") -> pd.DataFrame:
    df = pd.read_csv(path, delimiter=delimiter, low_memory=False)
    df["Time"] = pd.to_datetime(df["Time"], utc=True, errors="coerce")
    df = df.dropna(subset=["Time", "Description", "Full Level"])
    df = df[df["Full Level"] >= 0]
    return df


class MultiBinWindowDataset(Dataset):
    """
    Indices refer to windows across selected bins; each item returns
    x_feat (L, F), delta_t (L,), y (1,), bin_id (scalar int).
    """

    def __init__(
        self,
        bins: list[BinArrays],
        look_back: int,
        split: str,
        indices: list[tuple[int, int]] | None = None,
    ):
        """
        bins: list of BinArrays in arbitrary order
        split: 'train' | 'val' | 'test'
        indices: optional precomputed list of (bin_list_idx, start_idx)
        """
        self.bins = bins
        self.look_back = look_back
        self.split = split
        if indices is not None:
            self._indices = indices
        else:
            self._indices = []
            for bi, b in enumerate(bins):
                for start in windows_for_bin_split(b, look_back, split):
                    self._indices.append((bi, start))

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, idx):
        bi, start = self._indices[idx]
        b = self.bins[bi]
        sl = slice(start, start + self.look_back)
        x = torch.from_numpy(b.features[sl].astype(np.float32))
        td = torch.from_numpy(b.time_diff_norm[sl].astype(np.float32))
        t_end = start + self.look_back
        y = torch.tensor([b.targets[t_end]], dtype=torch.float32)
        bid = torch.tensor(b.bin_id, dtype=torch.long)
        return x, td, y, bid


def windows_for_bin_split(b: BinArrays, look_back: int, split: str) -> list[int]:
    """Return list of valid `start` indices for this bin and split."""
    n = len(b.targets)
    if n <= look_back:
        return []
    n_tr, n_va = b.n_train, b.n_val
    starts: list[int] = []
    if split == "train":
        j_hi = n_tr
        for start in range(0, n - look_back):
            j = start + look_back
            if j < j_hi:
                starts.append(start)
    elif split == "val":
        lo, hi = n_tr, n_tr + n_va
        for start in range(0, n - look_back):
            j = start + look_back
            if lo <= j < hi:
                starts.append(start)
    elif split == "test":
        lo = n_tr + n_va
        hi = n
        for start in range(0, n - look_back):
            j = start + look_back
            if lo <= j < hi:
                starts.append(start)
    else:
        raise ValueError(split)
    return starts


def _data_group_for_desc(meta_by_desc: pd.DataFrame, desc: str) -> str:
    if desc not in meta_by_desc.index:
        return "unknown"
    sub = meta_by_desc.loc[desc]
    if isinstance(sub, pd.DataFrame):
        return str(sub["data_group"].iloc[0])
    return str(sub["data_group"])


def prepare_bins_raw(
    df: pd.DataFrame,
    meta: pd.DataFrame,
    desc_to_id: dict[str, int],
    group_filter: set[str] | None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> list[BinArrays]:
    meta = meta.copy()
    meta["description_raw"] = meta["description_raw"].astype(str).str.strip()
    meta_by_desc = meta.set_index("description_raw")
    bins: list[BinArrays] = []
    for desc, g in df.groupby("Description"):
        desc = str(desc).strip()
        if desc not in desc_to_id:
            continue
        if group_filter is not None:
            grp = _data_group_for_desc(meta_by_desc, desc)
            if grp not in group_filter:
                continue
        g2 = engineer_bin_frame(g)
        if len(g2) < 10:
            continue
        n = len(g2)
        n_tr = int(n * train_ratio)
        n_va = int(n * val_ratio)
        n_te = n - n_tr - n_va
        n_tr = max(1, min(n_tr, n - 2))
        n_va = max(1, min(n_va, n - n_tr - 1))
        n_te = n - n_tr - n_va
        feats = [c for c in SENSOR_FEATURES if c in g2.columns]
        raw_feat = g2[feats].values.astype(np.float64)
        raw_td = g2["time_diff"].values.astype(np.float64)
        y = g2["fillrate"].values.astype(np.float64)
        dg = _data_group_for_desc(meta_by_desc, desc)
        bins.append(
            BinArrays(
                description=desc,
                bin_id=int(desc_to_id[desc]),
                data_group=dg,
                features=raw_feat,
                time_diff_norm=raw_td,
                targets=y,
                n_train=n_tr,
                n_val=n_va,
                n_test=n_te,
            )
        )
    return bins


def collect_train_features_for_scaler(bins: list[BinArrays], look_back: int) -> np.ndarray:
    rows = []
    for b in bins:
        for start in windows_for_bin_split(b, look_back, "train"):
            sl = slice(start, start + look_back)
            rows.append(b.features[sl])
    if not rows:
        return np.zeros((0, bins[0].features.shape[1] if bins else 0))
    return np.vstack(rows)


def collect_train_td_for_norm(bins: list[BinArrays], look_back: int) -> np.ndarray:
    vals = []
    for b in bins:
        for start in windows_for_bin_split(b, look_back, "train"):
            sl = slice(start, start + look_back)
            vals.append(b.time_diff_norm[sl])
    if not vals:
        return np.array([])
    return np.concatenate(vals)


def apply_minmax_and_td_log(
    bins: list[BinArrays],
    feat_min: np.ndarray,
    feat_max: np.ndarray,
    td_log_min: float,
    td_log_max: float,
) -> None:
    denom_f = feat_max - feat_min
    denom_f = np.where(denom_f < 1e-12, 1.0, denom_f)
    denom_td = td_log_max - td_log_min + 1e-8
    for b in bins:
        x = (b.features - feat_min) / denom_f
        b.features = np.clip(x, 0, 1).astype(np.float64)
        log_td = np.log1p(np.maximum(b.time_diff_norm, 0))
        b.time_diff_norm = ((log_td - td_log_min) / denom_td).astype(np.float64)


def build_dataset_for_bins(
    bins: list[BinArrays],
    look_back: int,
    split: str,
) -> MultiBinWindowDataset:
    indices = []
    for bi, b in enumerate(bins):
        for start in windows_for_bin_split(b, look_back, split):
            indices.append((bi, start))
    return MultiBinWindowDataset(bins, look_back, split, indices=indices)
