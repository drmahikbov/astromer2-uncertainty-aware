"""Gaussian NPE with observation-wise mean fusion and noise-only covariance."""

import torch
from torch import nn
from torch.distributions import MultivariateNormal
from torch.nn import functional as F

from .aggregator import GammaAggregator


class StructuredGaussianNPE(nn.Module):
    """Estimate a posterior for two coefficients with a standard normal prior.

    Curves have shape (batch, observations, 3) in time, magnitude, sigma order.
    An optional boolean mask marks valid rows. Fixed scales keep network inputs
    well conditioned while preserving absolute timestamps and observation counts.
    Optional RMS scaling divides the learned precision factor by the curve’s
    reported uncertainty scale before adding the prior precision.
    """

    def __init__(
        self,
        n_layers: int = 7,
        embedding_dim: int = 256,
        metadata_dim: int = 2,
        time_scale: float = 100.0,
        pooling_scale: float = 200.0,
        sigma_floor: float = 1e-8,
        scale_precision_by_noise: bool = False,
    ):
        super().__init__()
        self.time_scale = time_scale
        self.pooling_scale = pooling_scale
        self.sigma_floor = sigma_floor
        self.scale_precision_by_noise = scale_precision_by_noise
        self.aggregator = GammaAggregator(n_layers)
        self.noise_encoder = nn.Sequential(
            nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU()
        )
        self.fusion_encoder = nn.Sequential(
            nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU()
        )
        self.mean_head = nn.Sequential(
            nn.Linear(embedding_dim + metadata_dim + 64, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )
        self.precision_head = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 3))

    def mean_and_noise(
        self,
        representations: torch.Tensor,
        metadata: torch.Tensor,
        *,
        curves: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the direct mean and the pooled features shared with the precision head."""
        if mask is not None:
            keep = mask.unsqueeze(-1)
            curves = torch.where(keep, curves, 0.0)

        time, magnitude, sigma = curves.unbind(dim=-1)
        time = time / self.time_scale
        log_sigma = sigma.clamp_min(self.sigma_floor).log()
        noise = self.noise_encoder(torch.stack((time, log_sigma), dim=-1))
        fusion = self.fusion_encoder(torch.stack((time, magnitude, log_sigma), dim=-1))
        if mask is not None:
            noise = torch.where(keep, noise, 0.0)
            fusion = torch.where(keep, fusion, 0.0)
        noise = noise.sum(dim=-2) / self.pooling_scale
        fusion = fusion.sum(dim=-2) / self.pooling_scale
        signal = self.aggregator(representations)
        mean = self.mean_head(torch.cat((signal, fusion, noise, metadata), dim=-1))
        return mean, noise

    def forward(self, representations, metadata, *, curves, mask=None) -> MultivariateNormal:
        mean, noise = self.mean_and_noise(representations, metadata, curves=curves, mask=mask)
        d1, offdiag, d2 = self.precision_head(noise).unbind(dim=-1)
        factor = torch.stack((
            torch.stack((F.softplus(d1), torch.zeros_like(d1)), dim=-1),
            torch.stack((offdiag, F.softplus(d2)), dim=-1),
        ), dim=-2)
        if self.scale_precision_by_noise:
            sigma = curves[..., 2]
            if mask is not None:
                sigma = torch.where(mask, sigma, 0.0)
            count = sigma.shape[-1] if mask is None else mask.sum(dim=-1).clamp_min(1)
            mean_variance = sigma.square().sum(dim=-1) / count
            rms_sigma = mean_variance.clamp_min(self.sigma_floor**2).sqrt()
            factor = factor / rms_sigma[:, None, None]

        identity = torch.eye(2, dtype=factor.dtype, device=factor.device)
        precision = identity + factor @ factor.transpose(-1, -2)
        # Reverse the coordinate order so that the triangular solve produces
        # a lower-triangular covariance factor after reversing both axes.
        upper = torch.linalg.cholesky(precision.flip((-2, -1))).transpose(-1, -2)
        scale_tril = torch.linalg.solve_triangular(
            upper, identity.expand_as(upper), upper=True
        ).flip((-2, -1))
        return MultivariateNormal(mean, scale_tril=scale_tril)
