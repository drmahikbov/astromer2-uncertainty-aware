"""Trainable aggregation of frozen ASTROMER representations across depth.

Every aggregator maps

    representations: (B, K, D)  ->  aggregated: (B, output_dim)

where K is the number of depths (initial embedding + transformer blocks).
Representations are expected to be standardised already.
"""

import torch
from torch import nn


class GammaAggregator(nn.Module):
    """Softmax-weighted average over depth.

    z = sum_k softmax(gamma)_k R_k,   output_dim = D.
    """

    def __init__(
        self,
        n_layers: int = 7,
        embedding_dim: int = 256,
    ):
        super().__init__()

        self.n_layers = n_layers
        self.output_dim = embedding_dim

        self.gamma = nn.Parameter(
            torch.zeros(n_layers)
        )

    @property
    def weights(self) -> torch.Tensor:
        """Normalised aggregation weights."""

        return torch.softmax(
            self.gamma,
            dim=0,
        )

    def forward(
        self,
        representations: torch.Tensor,
    ) -> torch.Tensor:

        return torch.einsum(
            "k,bkd->bd",
            self.weights,
            representations,
        )


class ConcatAggregator(nn.Module):
    """Concatenate all depths and project linearly.

    z = W vec(R) + b,   vec(R) in R^{K D},   output_dim = projection_dim.
    """

    def __init__(
        self,
        n_layers: int = 7,
        embedding_dim: int = 256,
        projection_dim: int = 256,
    ):
        super().__init__()

        self.n_layers = n_layers
        self.output_dim = projection_dim

        self.projection = nn.Linear(
            n_layers * embedding_dim,
            projection_dim,
        )

    def forward(
        self,
        representations: torch.Tensor,
    ) -> torch.Tensor:

        return self.projection(
            representations.flatten(start_dim=1)
        )


AGGREGATORS = {
    "gamma": GammaAggregator,
    "concat": ConcatAggregator,
}