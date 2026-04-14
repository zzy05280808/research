"""
TISE + LSTM + one-layer GAT over full bin graph (N small, dense adjacency).

Ablations: use_tise=False, use_gat=False (see train.py flags).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tise_module import TISE, DecayGating


class GATLayer(nn.Module):
    """Single-head GAT; adj mask: 0 -> -inf before softmax."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.att = nn.Parameter(torch.empty(2 * out_dim))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.uniform_(self.att, -0.1, 0.1)
        self.leaky_alpha = 0.2
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x (N, in_dim), adj (N, N) non-negative
        Wh = self.W(x)
        out_dim = Wh.size(1)
        a1, a2 = self.att[:out_dim], self.att[out_dim:]
        e = (Wh @ a1).unsqueeze(1) + (Wh @ a2).unsqueeze(0)
        e = F.leaky_relu(e, negative_slope=self.leaky_alpha)
        e = e.masked_fill(adj <= 0, float("-inf"))
        att = torch.softmax(e, dim=-1)
        att = torch.nan_to_num(att, nan=0.0, posinf=0.0, neginf=0.0)
        att = self.dropout(att)
        return att @ Wh


class TISELSTMGAT(nn.Module):
    def __init__(
        self,
        n_bins: int,
        n_features: int,
        adj: torch.Tensor,
        d_periodic: int = 8,
        d_decay: int = 4,
        d_linear: int = 4,
        d_time: int = 16,
        hidden_size: int = 48,
        num_layers: int = 1,
        dropout: float = 0.25,
        node_emb_dim: int = 16,
        gat_dim: int = 64,
        use_tise: bool = True,
        use_gat: bool = True,
    ):
        super().__init__()
        self.n_bins = n_bins
        self.use_tise = use_tise
        self.use_gat = use_gat
        self.register_buffer("adj", adj)

        self.tise = TISE(d_periodic, d_decay, d_linear, d_time)
        self.decay_gating = DecayGating(d_decay, n_features)
        lstm_in = n_features + d_time
        self.lstm = nn.LSTM(
            input_size=lstm_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.node_emb = nn.Embedding(n_bins, node_emb_dim)
        obs_in = hidden_size + node_emb_dim
        self.obs_mlp = nn.Sequential(
            nn.Linear(obs_in, gat_dim),
            nn.LayerNorm(gat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.base_v = nn.Linear(node_emb_dim, gat_dim)
        self.gat = GATLayer(gat_dim, gat_dim, dropout=dropout) if use_gat else None
        head_in = gat_dim if use_gat else gat_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def _scatter_obs_to_nodes(
        self, obs: torch.Tensor, bin_ids: torch.Tensor, n_nodes: int
    ) -> torch.Tensor:
        B, D = obs.shape
        acc = torch.zeros(n_nodes, D, device=obs.device, dtype=obs.dtype)
        cnt = torch.zeros(n_nodes, 1, device=obs.device, dtype=obs.dtype)
        acc.index_add_(0, bin_ids, obs)
        cnt.index_add_(0, bin_ids, torch.ones(B, 1, device=obs.device, dtype=obs.dtype))
        mask = (cnt.squeeze(-1) > 0)
        upd = acc / cnt.clamp(min=1e-6)
        V0 = self.base_v(self.node_emb.weight)
        V = V0.clone()
        V[mask] = upd[mask]
        return V

    def forward(self, x_feat: torch.Tensor, delta_t: torch.Tensor, x_mean: torch.Tensor, bin_ids: torch.Tensor):
        B, L, F = x_feat.shape
        if self.use_tise:
            time_enc, decay = self.tise(delta_t)
            x_g = self.decay_gating(x_feat, decay, x_mean)
        else:
            d_tm = self.tise.d_model
            time_enc = torch.zeros(B, L, d_tm, device=x_feat.device, dtype=x_feat.dtype)
            x_g = x_feat
        lstm_in = torch.cat([x_g, time_enc], dim=-1)
        out, _ = self.lstm(lstm_in)
        h = out[:, -1, :]
        emb = self.node_emb(bin_ids)
        obs = self.obs_mlp(torch.cat([h, emb], dim=-1))
        if self.use_gat and self.gat is not None:
            V = self._scatter_obs_to_nodes(obs, bin_ids, self.n_bins)
            Z = self.gat(V, self.adj)
            z_b = Z[bin_ids]
        else:
            z_b = obs
        return self.head(z_b)
