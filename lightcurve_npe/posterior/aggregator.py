"""Trainable aggregation of frozen ASTROMER representations."""

import torch
from torch import nn


class GammaAggregator(nn.Module):
    """Aggregate intermediate representations across depth.

    Input:
        representations: (B, K, D)

    Output:
        aggregated: (B, D)

    K denotes the number of representation depths,
    including the initial embedding.
    """

    def __init__(self, n_layers: int = 7):
        super().__init__()

        if n_layers < 1:
            raise ValueError("n_layers must be positive.")

        self.n_layers = n_layers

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

        if representations.ndim != 3:
            raise ValueError(
                "Expected representations of shape (B, K, D)."
            )

        if representations.shape[1] != self.n_layers:
            raise ValueError(
                f"Expected {self.n_layers} representation depths."
            )

        return torch.einsum(
            "k,bkd->bd",
            self.weights,
            representations,
        )