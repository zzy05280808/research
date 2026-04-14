"""Haversine helpers and dense normalized adjacency from edges.csv."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_edges_as_adj(
    n_nodes: int,
    edges_path: str | Path,
    device: torch.device | None = None,
    self_loop: float = 1.0,
    symmetric: bool = True,
) -> torch.Tensor:
    """
    Build (N, N) adjacency with optional symmetrization, add self-loop, then symmetric norm:
    D^{-1/2} (A + I) D^{-1/2}. Zeros mean no edge (masked in GAT).
    """
    edges = pd.read_csv(edges_path)
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for _, r in edges.iterrows():
        i, j = int(r["src_id"]), int(r["dst_id"])
        w = float(r.get("weight", 1.0))
        if 0 <= i < n_nodes and 0 <= j < n_nodes:
            adj[i, j] = max(adj[i, j], w)
    if symmetric:
        adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, self_loop)
    deg = adj.sum(axis=1, keepdims=True)
    deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    deg_inv_sqrt[~np.isfinite(deg_inv_sqrt)] = 0.0
    norm = deg_inv_sqrt * adj * deg_inv_sqrt.T
    t = torch.from_numpy(norm.astype(np.float32))
    if device is not None:
        t = t.to(device)
    return t


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return r * c
