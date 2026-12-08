"""Gaussian Neural Posterior Estimation for periodic light curves."""

import torch

from torch import nn
from torch.nn import functional as F
from torch.distributions import MultivariateNormal

from .aggregator import GammaAggregator


class GaussianNPE(nn.Module):
    """Conditional Gaussian posterior with trainable depth aggregation."""

    def __init__(
        self,
        n_layers: int = 7,
        embedding_dim: int = 256,
        hidden_dim: int = 128,
        metadata_dim: int = 2,
        epsilon: float = 1e-4,
    ):
        super().__init__()

        self.epsilon = epsilon
        self.metadata_dim = metadata_dim

        self.aggregator = GammaAggregator(
            n_layers=n_layers,
        )

        self.network = nn.Sequential(

            nn.Linear(
                embedding_dim + metadata_dim,
                hidden_dim,
            ),

            nn.SiLU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),

            nn.SiLU(),

            nn.Linear(hidden_dim, 5),
        )

    def forward(
        self,
        representations: torch.Tensor,
        metadata: torch.Tensor,
    ) -> MultivariateNormal:

        z = self.aggregator(representations)

        z = torch.cat(
            [z, metadata],
            dim=-1,
        )

        output = self.network(z)

        mean = output[:, :2]

        l11 = F.softplus(
            output[:, 2]
        ) + self.epsilon

        l21 = output[:, 3]

        l22 = F.softplus(
            output[:, 4]
        ) + self.epsilon

        zero = torch.zeros_like(l11)

        row_1 = torch.stack(
            [l11, zero],
            dim=-1,
        )

        row_2 = torch.stack(
            [l21, l22],
            dim=-1,
        )

        scale_tril = torch.stack(
            [row_1, row_2],
            dim=-2,
        )

        return MultivariateNormal(
            loc=mean,
            scale_tril=scale_tril,
        )

    def loss(
        self,
        representations: torch.Tensor,
        metadata: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:

        posterior = self(
            representations,
            metadata,
        )

        return -posterior.log_prob(theta).mean()