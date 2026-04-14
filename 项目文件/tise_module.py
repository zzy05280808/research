"""
Shared TISE (Time-aware Irregular Sampling Encoding) building blocks.

Used by: tise_lstm.py, tise_transformer.py, multibin/model_tise_gat.py

References: Time2Vec (Kazemi et al., 2019); GRU-D decay (Che et al., 2018).
"""

import torch
import torch.nn as nn


class TISE(nn.Module):
    """Periodic + decay + linear encoding of normalized inter-arrival intervals Δt."""

    def __init__(self, d_periodic=16, d_decay=8, d_linear=8, d_model=32):
        super().__init__()
        self.d_periodic = d_periodic
        self.d_decay = d_decay
        self.d_linear = d_linear
        self.d_model = d_model

        self.omega = nn.Parameter(torch.randn(d_periodic) * 0.1)
        self.phi = nn.Parameter(torch.zeros(d_periodic))

        init_alphas = torch.linspace(-3, 1, d_decay)
        self.alpha_raw = nn.Parameter(init_alphas)

        self.linear_w = nn.Parameter(torch.randn(d_linear) * 0.01)
        self.linear_b = nn.Parameter(torch.zeros(d_linear))

        self.proj = nn.Sequential(
            nn.Linear(d_periodic + d_decay + d_linear, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, delta_t):
        dt = delta_t.unsqueeze(-1)
        periodic = torch.sin(self.omega * dt + self.phi)
        alpha = nn.functional.softplus(self.alpha_raw)
        decay = torch.exp(-alpha * dt)
        linear = self.linear_w * dt + self.linear_b
        raw = torch.cat([periodic, decay, linear], dim=-1)
        encoding = self.proj(raw)
        return encoding, decay


class DecayGating(nn.Module):
    """gate * x + (1-gate) * x_mean from decay channels (GRU-D style)."""

    def __init__(self, d_decay, d_features):
        super().__init__()
        self.gate_proj = nn.Linear(d_decay, d_features)

    def forward(self, x, decay, x_mean):
        gate = torch.sigmoid(self.gate_proj(decay))
        return gate * x + (1 - gate) * x_mean
