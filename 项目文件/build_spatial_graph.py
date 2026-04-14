#!/usr/bin/env python3
"""
Build spatial edges from multibin/bin_meta.csv (KNN + optional max distance).

Outputs multibin/edges.csv per MULTIBIN_SPATIAL_IMPLEMENTATION.md §2.4.
Optional: graph_visualization.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_META = Path("multibin/bin_meta.csv")
DEFAULT_EDGES = Path("multibin/edges.csv")


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in meters (arrays broadcast)."""
    r = 6371000.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))
    return r * c


def build_edges(
    meta: pd.DataFrame,
    k: int,
    max_dist_m: float | None,
    sigma_m: float,
) -> pd.DataFrame:
    n = len(meta)
    ids = meta["bin_id"].astype(int).values
    lat = meta["lat"].values.astype(float)
    lon = meta["lon"].values.astype(float)
    valid = np.isfinite(lat) & np.isfinite(lon)

    dist = np.full((n, n), np.inf, dtype=np.float64)
    for i in range(n):
        if not valid[i]:
            continue
        for j in range(n):
            if i == j or not valid[j]:
                continue
            dist[i, j] = haversine_m(lat[i], lon[i], lat[j], lon[j])

    src, dst, w = [], [], []
    for i in range(n):
        if not valid[i]:
            continue
        drow = dist[i].copy()
        drow[i] = np.inf
        order = np.argsort(drow)
        taken = 0
        for j in order:
            if taken >= k:
                break
            if not np.isfinite(drow[j]) or drow[j] <= 0:
                continue
            if max_dist_m is not None and drow[j] > max_dist_m:
                continue
            dij = float(drow[j])
            weight = math.exp(-dij / sigma_m)
            bi, bj = int(ids[i]), int(ids[j])
            src.append(bi)
            dst.append(bj)
            w.append(weight)
            taken += 1

    return pd.DataFrame({"src_id": src, "dst_id": dst, "weight": w})


def plot_graph(meta: pd.DataFrame, edges: pd.DataFrame, out_png: Path) -> None:
    meta = meta.reset_index(drop=True)
    lat = meta["lat"].values
    lon = meta["lon"].values
    id_to_pos = {int(r["bin_id"]): pos for pos, r in meta.iterrows()}
    plt.figure(figsize=(10, 8))
    plt.scatter(lon, lat, c="steelblue", s=20, alpha=0.8, zorder=2)
    for _, e in edges.iterrows():
        si, di = int(e["src_id"]), int(e["dst_id"])
        if si not in id_to_pos or di not in id_to_pos:
            continue
        i, j = id_to_pos[si], id_to_pos[di]
        if not (np.isfinite(lat[i]) and np.isfinite(lon[i]) and np.isfinite(lat[j]) and np.isfinite(lon[j])):
            continue
        plt.plot([lon[i], lon[j]], [lat[i], lat[j]], "k-", alpha=0.15, linewidth=0.5, zorder=1)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Bins + spatial edges (KNN)")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build edges.csv from bin_meta.csv")
    ap.add_argument("--meta", type=Path, default=DEFAULT_META)
    ap.add_argument("--output", type=Path, default=DEFAULT_EDGES)
    ap.add_argument("--k", type=int, default=5, help="K nearest neighbors (per directed edge)")
    ap.add_argument("--max-dist-m", type=float, default=50000.0, help="Drop edges longer than this (m); use none for no cap")
    ap.add_argument("--no-max-dist", action="store_true", help="Ignore max distance cap")
    ap.add_argument("--sigma-m", type=float, default=5000.0, help="Gaussian kernel scale for weight exp(-d/sigma)")
    ap.add_argument("--plot", type=Path, default=Path("multibin/graph_visualization.png"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    meta = pd.read_csv(args.meta)
    max_d = None if args.no_max_dist else args.max_dist_m
    edges = build_edges(meta, k=args.k, max_dist_m=max_d, sigma_m=args.sigma_m)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    edges.to_csv(args.output, index=False)
    print(f"Wrote {args.output} ({len(edges)} directed edges)")

    if not args.no_plot:
        plot_graph(meta, edges, args.plot)
        print(f"Wrote {args.plot}")


if __name__ == "__main__":
    main()
