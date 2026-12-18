"""Gaussian NPE with optional representation and per-point inputs.

Inputs to the head: [ z (aggregated R, optional), DeepSets(points) (optional), metadata ].
The model returns the posterior in the original units of theta.
"""

import torch

from torch import nn
from torch.nn import functional as F
from torch.distributions import MultivariateNormal

from .aggregators import AGGREGATORS
from .point_encoder import PointSetEncoder


class GaussianNPE(nn.Module):
    """Conditional Gaussian posterior q(theta | inputs)."""

    def __init__(
        self,
        n_layers: int = 7,
        embedding_dim: int = 256,
        hidden_dim: int = 256,
        metadata_dim: int = 2,
        theta_dim: int = 2,
        epsilon: float = 1e-4,
        aggregator: str = "gamma",
        projection_dim: int = 256,
        mean_head: str = "mlp",
        use_representation: bool = True,
        point_dim: int = 0,
        point_hidden_dim: int = 64,
        point_output_dim: int = 64,
        R_mean=None,
        R_std=None,
        theta_mean=None,
        theta_std=None,
    ):
        super().__init__()

        if theta_dim != 2:
            raise ValueError("This head is written for theta_dim = 2.")

        if mean_head not in ("mlp", "linear"):
            raise ValueError(f"Unknown mean_head {mean_head!r}.")

        self.epsilon = epsilon
        self.mean_head = mean_head
        self.use_representation = use_representation

        # Standardisation statistics (not trained).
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

        input_dim = metadata_dim

        if use_representation:

            aggregator_kwargs = {
                "n_layers": n_layers,
                "embedding_dim": embedding_dim,
            }

            if aggregator == "concat":
                aggregator_kwargs["projection_dim"] = projection_dim

            self.aggregator = AGGREGATORS[aggregator](
                **aggregator_kwargs,
            )

            input_dim += self.aggregator.output_dim

        if point_dim > 0:

            self.point_encoder = PointSetEncoder(
                input_dim=point_dim,
                hidden_dim=point_hidden_dim,
                output_dim=point_output_dim,
            )

            input_dim += self.point_encoder.output_dim

        else:
            self.point_encoder = None

        if input_dim == 0:
            raise ValueError("The model has no inputs.")

        n_outputs = 5 if mean_head == "mlp" else 3

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim,
            ),

            nn.SiLU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),

            nn.SiLU(),

            nn.Linear(hidden_dim, n_outputs),
        )

        if mean_head == "linear":

            self.mean_layer = nn.Linear(
                input_dim,
                theta_dim,
            )

    def forward(
        self,
        representations: torch.Tensor,
        metadata: torch.Tensor,
        points: torch.Tensor = None,
    ) -> MultivariateNormal:

        parts = []

        if self.use_representation:

            representations = (
                representations - self.R_mean
            ) / self.R_std

            parts.append(
                self.aggregator(representations)
            )

        if self.point_encoder is not None:

            parts.append(
                self.point_encoder(points)
            )

        parts.append(metadata)

        z = torch.cat(
            parts,
            dim=-1,
        )

        output = self.network(z)

        if self.mean_head == "linear":
            mean_tilde = self.mean_layer(z)
            scale_raw = output
        else:
            mean_tilde = output[:, :2]
            scale_raw = output[:, 2:]

        l11 = F.softplus(
            scale_raw[:, 0]
        ) + self.epsilon

        l21 = scale_raw[:, 1]

        l22 = F.softplus(
            scale_raw[:, 2]
        ) + self.epsilon

        zero = torch.zeros_like(l11)

        scale_tril_tilde = torch.stack(
            [
                torch.stack([l11, zero], dim=-1),
                torch.stack([l21, l22], dim=-1),
            ],
            dim=-2,
        )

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
        points: torch.Tensor = None,
    ) -> torch.Tensor:

        posterior = self(
            representations,
            metadata,
            points,
        )

        return -posterior.log_prob(theta).mean()