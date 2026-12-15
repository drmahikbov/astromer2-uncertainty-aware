"""Observation-wise natural-parameter estimation from frozen ASTROMER tokens."""

import torch
from torch import nn
from torch.distributions import MultivariateNormal
from torch.nn import functional as F


class EvidenceGaussianNPE(nn.Module):
    """Estimate a two-coefficient posterior using aligned tokens and (time, sigma).

    The optional mask marks valid observations. Absolute timestamps are divided
    by a fixed scale. Valid uncertainties are floored before taking their log
    and inverse variance. Inputs contain no magnitude channel.
    """

    def __init__(self, embedding_dim=256, time_scale=100.0,
                 pooling_scale=200.0, sigma_floor=1e-8):
        super().__init__()
        self.time_scale = time_scale
        self.pooling_scale = pooling_scale
        self.sigma_floor = sigma_floor
        self.evidence_encoder = nn.Sequential(
            nn.Linear(embedding_dim + 2, 32), nn.GELU(), nn.Linear(32, 2)
        )
        # Match the structured NPE's RMS-scaled covariance branch, with its own weights.
        self.noise_encoder = nn.Sequential(
            nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU()
        )
        self.precision_head = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 3))
        # Start with small evidence and precision of order observation count / variance.
        nn.init.normal_(self.evidence_encoder[-1].weight, std=1e-3)
        nn.init.zeros_(self.evidence_encoder[-1].bias)
        with torch.no_grad():
            self.precision_head[-1].bias.copy_(torch.tensor([10.0, 0.0, 10.0]))

    def forward(self, representations, metadata=None, *, observations, mask=None):
        """Return a Gaussian for tokens of shape (batch, positions, features).

        The unused positional metadata argument preserves compatibility with
        the existing NPE loss utility.
        """
        if representations.ndim != 3 or observations.shape != (*representations.shape[:-1], 2):
            raise ValueError("Expected one time and sigma pair per token.")
        if mask is not None and (mask.shape != observations.shape[:-1] or mask.dtype != torch.bool):
            raise ValueError("Expected a boolean mask with one entry per token.")

        # Keep weighting, covariance factorization and the posterior outside AMP.
        with torch.autocast(device_type=representations.device.type, enabled=False):
            dtype = self.evidence_encoder[0].weight.dtype
            if dtype not in (torch.float32, torch.float64):
                raise TypeError("Keep EvidenceGaussianNPE parameters in float32 or float64.")
            representations = representations.to(dtype)
            observations = observations.to(dtype)
            if mask is not None:
                keep = mask.unsqueeze(-1)
                representations = torch.where(keep, representations, 0.0)

            features, weight, scale_tril = self.measurement_geometry(observations, mask)
            evidence = self.evidence_encoder(torch.cat((representations, features), dim=-1))
            natural_mean = (evidence * weight.unsqueeze(-1)).sum(dim=-2)
            mean = (scale_tril @ (scale_tril.transpose(-1, -2)
                                  @ natural_mean.unsqueeze(-1))).squeeze(-1)
            return MultivariateNormal(mean, scale_tril=scale_tril)

    def measurement_geometry(self, observations, mask=None):
        """Time/noise features, weights and covariance factor without running the evidence head."""
        if mask is not None:
            observations = torch.where(mask.unsqueeze(-1), observations, 0.0)
        time, sigma = observations.unbind(dim=-1)
        safe_sigma = sigma.clamp_min(self.sigma_floor)
        features = torch.stack((time / self.time_scale, safe_sigma.log()), dim=-1)
        weight = safe_sigma.reciprocal().square()
        noise = self.noise_encoder(features)
        if mask is not None:
            weight = torch.where(mask, weight, 0.0)
            noise = torch.where(mask.unsqueeze(-1), noise, 0.0)
        return features, weight, self._covariance_factor(noise, sigma, mask, weight)

    def _covariance_factor(self, noise, sigma, mask, weight):
        pooled = noise.sum(dim=-2) / self.pooling_scale
        d1, offdiag, d2 = self.precision_head(pooled).unbind(dim=-1)
        factor = torch.stack((
            torch.stack((F.softplus(d1), torch.zeros_like(d1)), dim=-1),
            torch.stack((offdiag, F.softplus(d2)), dim=-1),
        ), dim=-2)
        count = sigma.shape[-1] if mask is None else mask.sum(dim=-1).clamp_min(1)
        mean_variance = sigma.square().sum(dim=-1) / count
        rms_sigma = mean_variance.clamp_min(self.sigma_floor**2).sqrt()
        factor = factor / rms_sigma[:, None, None]
        if mask is not None:
            factor = torch.where(mask.any(dim=-1)[:, None, None], factor, 0.0)

        identity = torch.eye(2, dtype=factor.dtype, device=factor.device)
        precision = identity + factor @ factor.transpose(-1, -2)
        return _inverse_precision_factor(precision, identity)


def _inverse_precision_factor(precision, identity):
    # Reverse axes so that the inverse factor is lower triangular.
    upper = torch.linalg.cholesky(precision.flip((-2, -1))).transpose(-1, -2)
    return torch.linalg.solve_triangular(
        upper, identity.expand_as(upper), upper=True
    ).flip((-2, -1))


class RadiusBoundedEvidenceGaussianNPE(EvidenceGaussianNPE):
    """Bound precision shape relative to the total observation precision.

    The default shape eigenvalues lie between 0.05 and 0.95. Consequently
    credible radii track the total inverse variance up to bounded factors.
    """

    def __init__(self, embedding_dim=256, time_scale=100.0, pooling_scale=200.0,
                 sigma_floor=1e-8, shape_center=0.5, shape_radius=0.45):
        super().__init__(embedding_dim, time_scale, pooling_scale, sigma_floor)
        if not 0 < shape_radius < shape_center:
            raise ValueError("Require a positive radius smaller than the shape center.")
        self.shape_center = shape_center
        self.shape_radius = shape_radius
        nn.init.zeros_(self.precision_head[-1].weight)
        nn.init.zeros_(self.precision_head[-1].bias)

    def _covariance_factor(self, noise, sigma, mask, weight):
        entries = self.precision_head(noise.sum(dim=-2) / self.pooling_scale)
        return bounded_scale_tril(entries, weight.sum(dim=-1), self.shape_center, self.shape_radius)


def bounded_scale_tril(entries, strength, center=0.5, radius=0.45):
    """Covariance factor for I + strength * bounded_shape as the precision."""
    d1, offdiag, d2 = entries.unbind(dim=-1)
    residual = torch.stack((d1, offdiag, offdiag, d2), dim=-1).unflatten(-1, (2, 2))
    norm = torch.linalg.vector_norm(residual, dim=(-2, -1), keepdim=True)
    identity = torch.eye(2, dtype=entries.dtype, device=entries.device)
    shape = center * identity + radius * (residual / (1 + norm))
    total_weight = strength[..., None, None]
    scale = 1 + total_weight
    # Divide out the scalar scale before factorization for numerical stability.
    scaled_precision = identity / scale + (total_weight / scale) * shape
    return _inverse_precision_factor(scaled_precision, identity) / scale.sqrt()
