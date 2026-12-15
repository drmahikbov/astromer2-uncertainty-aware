"""Gaussian NPE with analytical measurement scaling and prior shrinkage."""


import torch
from torch import nn
from torch.distributions import MultivariateNormal
from torch.nn import functional as F


class PrecisionFactorizedNPE(nn.Module):
    """Infer two coefficients from aligned frozen tokens and (time, sigma) pairs.

    A boolean mask marks valid observations. Empty curves return the prior.
    Use float32 or float64 network weights and a device supporting float64 solves.
    """

    def __init__(self, embedding_dim=256, time_scale=100.0, pooling_scale=200.0):
        super().__init__()
        self.time_scale = time_scale
        self.pooling_scale = pooling_scale
        self.signal_encoder = nn.Sequential(nn.Linear(embedding_dim + 1, 32), nn.GELU())
        self.signal_head = nn.Sequential(
            nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2)
        )
        # StructuredGaussianNPE's observation encoder, sum pooling and factor head.
        self.noise_encoder = nn.Sequential(
            nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU()
        )
        self.precision_head = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 3))
        nn.init.zeros_(self.precision_head[-1].weight)
        nn.init.zeros_(self.precision_head[-1].bias)

    def measurement_geometry(self, observations, mask=None):
        """Return total precision, relative precisions and a unit-Frobenius Cholesky factor."""
        if observations.ndim != 3 or observations.shape[-1] != 2:
            raise ValueError("Expected time and sigma pairs of shape (batch, observations, 2).")
        if mask is not None and (mask.shape != observations.shape[:-1] or mask.dtype != torch.bool):
            raise ValueError("Expected a boolean mask with one entry per observation.")
        time, sigma = observations.unbind(dim=-1)
        if mask is not None:
            time = time.masked_fill(~mask, 0)
            sigma = sigma.masked_fill(~mask, 1)
        if not ((sigma > 0) & sigma.isfinite()).all():
            raise ValueError("Valid measurements require positive, finite uncertainties.")

        precision = sigma.double().reciprocal().square()
        if mask is not None:
            precision = precision.masked_fill(~mask, 0)
        total = precision.sum(dim=-1)
        relative = precision / torch.where(total > 0, total, 1)[:, None]

        dtype = self.noise_encoder[0].weight.dtype
        design = torch.stack((time.to(dtype) / self.time_scale, relative.to(dtype)), dim=-1)
        encoded = self.noise_encoder(design)
        if mask is not None:
            encoded = encoded.masked_fill(~mask[..., None], 0)
        d1, off, d2 = self.precision_head(encoded.sum(dim=-2) / self.pooling_scale).double().unbind(-1)
        # A small diagonal floor preserves representable positive factors.
        entries = torch.stack((F.softplus(d1) + 1e-6, off, torch.zeros_like(off),
                               F.softplus(d2) + 1e-6), dim=-1)
        factor = F.normalize(entries, dim=-1).unflatten(-1, (2, 2))
        return total, relative, factor

    def forward(self, representations, metadata=None, *, observations, mask=None):
        if representations.ndim != 3 or representations.shape[:2] != observations.shape[:2]:
            raise ValueError("Expected one frozen representation per observation.")

        with torch.autocast(device_type=representations.device.type, enabled=False):
            total, relative, factor = self.measurement_geometry(observations, mask)
            dtype = self.signal_encoder[0].weight.dtype
            tokens = representations.to(dtype)
            if mask is not None:
                tokens = tokens.masked_fill(~mask[..., None], 0)
            features = self.signal_encoder(torch.cat((tokens, relative[..., None].to(dtype)), dim=-1))
            weighted = (features * relative[..., None].to(dtype)).sum(dim=-2)
            if mask is not None:
                features = features.masked_fill(~mask[..., None], 0)
            pooled = features.sum(dim=-2) / self.pooling_scale
            estimate = self.signal_head(torch.cat((pooled, weighted), dim=-1)).double()

            # Work with precision divided by 1 + S. In two dimensions the
            # determinant of the scaled precision is a sum of nonnegative terms.
            # This avoids subtracting nearly equal terms in the Cholesky pivot.
            geometry = factor @ factor.transpose(-1, -2)
            scale = 1 + total
            prior = scale.reciprocal()
            weight = total / scale
            det_factor = factor[:, 0, 0] * factor[:, 1, 1]
            a = (prior + weight * geometry[:, 1, 1]).sqrt()
            b = weight * geometry[:, 0, 1] / a
            c = torch.hypot(prior.sqrt(), weight * det_factor) / a
            upper = torch.stack((a, b, torch.zeros_like(a), c), dim=-1).unflatten(-1, (2, 2))
            # upper.T @ upper is the scaled precision with both axes reversed.
            natural = weight[:, None, None] * (geometry @ estimate.unsqueeze(-1))
            mean = torch.cholesky_solve(natural.flip((-2,)), upper, upper=True).flip((-2,)).squeeze(-1)
            identity = torch.eye(2, dtype=factor.dtype, device=factor.device)
            scale_tril = torch.linalg.solve_triangular(
                upper, identity.expand_as(upper), upper=True
            ).flip((-2, -1)) / scale.sqrt()[:, None, None]
            return MultivariateNormal(mean, scale_tril=scale_tril)
