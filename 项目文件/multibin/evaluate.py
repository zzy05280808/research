"""Stratified MAE/RMSE: per-bin then macro; by data_group."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    x_mean: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    preds, targets, bin_ids = [], [], []
    for x_feat, delta_t, y, bid in loader:
        x_feat = x_feat.to(device)
        delta_t = delta_t.to(device)
        y = y.to(device)
        bid = bid.to(device)
        p = model(x_feat, delta_t, x_mean, bid)
        preds.append(p.cpu().numpy().flatten())
        targets.append(y.cpu().numpy().flatten())
        bin_ids.append(bid.cpu().numpy().flatten())
    return (
        np.concatenate(preds),
        np.concatenate(targets),
        np.concatenate(bin_ids),
    )


def per_bin_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    bin_ids: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for b in np.unique(bin_ids):
        m = bin_ids == b
        if m.sum() == 0:
            continue
        pe, ta = preds[m], targets[m]
        mae = float(np.mean(np.abs(pe - ta)))
        rmse = float(np.sqrt(np.mean((pe - ta) ** 2)))
        rows.append({"bin_id": int(b), "mae": mae, "rmse": rmse, "n": int(m.sum())})
    return pd.DataFrame(rows)


def macro_by_group(
    per_bin: pd.DataFrame,
    meta: pd.DataFrame,
) -> pd.DataFrame:
    m = per_bin.merge(meta[["bin_id", "data_group"]], on="bin_id", how="left")
    out_rows = []
    for g, sub in m.groupby("data_group"):
        out_rows.append(
            {
                "data_group": g,
                "macro_mae": float(sub["mae"].mean()),
                "macro_rmse": float(sub["rmse"].mean()),
                "n_bins": len(sub),
            }
        )
    # global weighted by per-bin sample count
    w = per_bin["n"].values
    wmae = float(np.average(per_bin["mae"], weights=w))
    wrmse = float(np.sqrt(np.average(per_bin["rmse"] ** 2, weights=w)))
    return pd.DataFrame(out_rows), {"weighted_mae": wmae, "weighted_rmse": wrmse}


def save_results(path: str | Path, per_bin: pd.DataFrame, by_group: pd.DataFrame, global_stats: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    per_bin.to_csv(path.with_name(path.stem + "_per_bin.csv"), index=False)
    by_group.to_csv(path.with_name(path.stem + "_by_group.csv"), index=False)
    pd.DataFrame([global_stats]).to_csv(path.with_name(path.stem + "_global.csv"), index=False)
