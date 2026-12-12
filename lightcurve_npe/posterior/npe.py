"""Gaussian NPE with gamma depth aggregation and built-in standardisation.

The model takes raw representations and returns the posterior in the
original units of theta. Standardisation statistics are stored as buffers,
so they are saved and restored with the weights.
"""

import torch

from torch import nn
from torch.nn import functional as F
from torch.distributions import MultivariateNormal

from .aggregator import GammaAggregator


class GaussianNPE(nn.Module):
    """Conditional Gaussian posterior q(theta | R, m)."""

    def __init__(
        self,
        n_layers: int = 7,
        embedding_dim: int = 256,
        hidden_dim: int = 256,
        metadata_dim: int = 2,
        theta_dim: int = 2,
        epsilon: float = 1e-4,
        R_mean=None,
        R_std=None,
        theta_mean=None,
        theta_std=None,
    ):
        super().__init__()

        if theta_dim != 2:
            raise ValueError("This head is written for theta_dim = 2.")

        self.epsilon = epsilon

        # Standardisation statistics (not trained).
        # Defaults are placeholders, overwritten when a checkpoint is loaded.
        self.register_buffer(
            "R_mean",
            torch.zeros(n_layers, embedding_dim)
            if R_mean is None
            else torch.as_tensor(R_mean, dtype=torch.float32),
        )

        self.register_buffer(
            "R_std",
            torch.ones(n_layers, embedding_dim)
            if R_std is None
            else torch.as_tensor(R_std, dtype=torch.float32),
        )

        self.register_buffer(
            "theta_mean",
            torch.zeros(theta_dim)
            if theta_mean is None
            else torch.as_tensor(theta_mean, dtype=torch.float32),
        )

        self.register_buffer(
            "theta_std",
            torch.ones(theta_dim)
            if theta_std is None
            else torch.as_tensor(theta_std, dtype=torch.float32),
        )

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

        # 1. Standardise R.
        representations = (
            representations - self.R_mean
        ) / self.R_std

        # 2. Depth aggregation, 3. MLP on [z, m].
        z = self.aggregator(representations)

        z = torch.cat(
            [z, metadata],
            dim=-1,
        )

        output = self.network(z)

        # 4. Posterior in standardised theta units.
        mean_tilde = output[:, :2]

        l11 = F.softplus(
            output[:, 2]
        ) + self.epsilon

        l21 = output[:, 3]

        l22 = F.softplus(
            output[:, 4]
        ) + self.epsilon

        zero = torch.zeros_like(l11)

        scale_tril_tilde = torch.stack(
            [
                torch.stack([l11, zero], dim=-1),
                torch.stack([l21, l22], dim=-1),
            ],
            dim=-2,
        )

        # 5. Back to original units: mu = m + s * mu_tilde, L = diag(s) L_tilde.
        mean = self.theta_mean + self.theta_std * mean_tilde

        scale_tril = self.theta_std[:, None] * scale_tril_tilde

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