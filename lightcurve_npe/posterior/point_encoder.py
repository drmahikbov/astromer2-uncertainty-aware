"""Permutation-invariant encoder for per-observation features (DeepSets).

    points: (B, L, F)  ->  phi applied to every point  ->  mean over L  ->  (B, output_dim)
"""

import torch
from torch import nn


class PointSetEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 64,
    ):
        super().__init__()

        self.output_dim = output_dim

        self.phi = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        points: torch.Tensor,
    ) -> torch.Tensor:

        return self.phi(points).mean(dim=1)