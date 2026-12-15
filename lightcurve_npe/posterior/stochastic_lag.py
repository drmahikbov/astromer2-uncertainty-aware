"""Learn joint grid probabilities using ASTROMER and empirical lag evidence."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .aggregator import GammaAggregator


def lag_features(curves, theta_grid):
    """Summarize observed pair products against each candidate's phase and decay.

    The inputs are raw observations and the ordered parameter grid. First bin
    observed products by lag, then evaluate simple phase and decay filters on
    those bins. This shares the pairwise work across all grid points. Measurement
    variances enter the pair weights alongside the observed curve variance.
    """
    curves = np.asarray(curves)
    grid = np.asarray(theta_grid, dtype=np.float64)
    if curves.ndim != 3 or curves.shape[-1] != 3 or curves.shape[1] < 2:
        raise ValueError("Expected (curves, observations, 3) with at least two observations.")
    if grid.ndim != 2 or grid.shape[1] != 2 or len(grid) == 0:
        raise ValueError("Expected a grid of (period, coherence) pairs.")
    if not np.isfinite(grid).all() or np.any(grid <= 0):
        raise ValueError("Periods and coherence times must be finite and positive.")

    period, coherence = grid.T
    log_coordinates = np.column_stack((np.log(period), np.log(coherence / period)))
    midpoint = (log_coordinates.max(axis=0) + log_coordinates.min(axis=0)) / 2
    radius = np.maximum(np.ptp(log_coordinates, axis=0) / 2, 1e-6)
    coordinates = (log_coordinates - midpoint) / radius

    # Bin centers are fixed by the grid. Allocate only the bins that can receive
    # a pair in this call, so splitting a dataset preserves each curve's features.
    span = np.ptp(curves[..., 0], axis=1)
    if not np.isfinite(span).all():
        raise ValueError("Observation times must be finite.")
    bin_width = period.min() / 24
    max_lag = min(span.max(initial=0), 8 * coherence.max())
    n_bins = int(np.floor(max_lag / bin_width)) + 1
    centers = ((np.arange(n_bins) + 0.5) * bin_width)[:, None]
    phase = 2 * np.pi * centers / period
    scaled_lag = centers / coherence
    envelope = np.exp(-scaled_lag)
    short_envelope = np.exp(-2 * scaled_lag)
    long_envelope = np.exp(-0.5 * scaled_lag)
    cos_phase, sin_phase = np.cos(phase), np.sin(phase)
    broad_envelope = np.ones_like(envelope)
    windows = np.concatenate(
        (short_envelope, envelope, long_envelope, envelope, broad_envelope), axis=1,
    ).astype(np.float32)
    filters = np.concatenate(
        (short_envelope * cos_phase, envelope * cos_phase, long_envelope * cos_phase,
         envelope * sin_phase, cos_phase),
        axis=1,
    ).astype(np.float32)

    n_candidates = len(grid)
    features = np.empty((len(curves), n_candidates, 13), dtype=np.float32)
    left, right = np.triu_indices(curves.shape[1], k=1)
    for start in range(0, len(curves), 64):
        stop = min(start + 64, len(curves))
        times, magnitudes, sigma = np.moveaxis(curves[start:stop].astype(np.float32), -1, 0)
        if not np.isfinite(magnitudes).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0):
            raise ValueError("Magnitudes and positive measurement uncertainties must be finite.")

        residuals = magnitudes - magnitudes.mean(axis=1, keepdims=True)
        variance = np.maximum(np.mean(residuals**2, axis=1), 1e-8)
        sigma_squared = sigma**2
        weight = variance[:, None] / (variance[:, None] + sigma_squared[:, left] + sigma_squared[:, right])
        products = residuals[:, left] * residuals[:, right] / variance[:, None]
        lags = np.abs(times[:, left] - times[:, right])
        bins = (lags / bin_width).astype(np.intp)
        weight[bins >= n_bins] = 0.0
        np.minimum(bins, n_bins - 1, out=bins)
        bins += np.arange(stop - start)[:, None] * n_bins
        binned_weights = np.bincount(
            bins.ravel(), weights=weight.ravel(), minlength=(stop - start) * n_bins,
        ).reshape(-1, n_bins).astype(np.float32)
        binned_products = np.bincount(
            bins.ravel(), weights=(weight * products).ravel(), minlength=(stop - start) * n_bins,
        ).reshape(-1, n_bins).astype(np.float32)

        window_weight = binned_weights @ windows
        projection = (binned_products @ filters) / np.maximum(window_weight, 1e-6)
        projection = projection.reshape(-1, 5, n_candidates).transpose(0, 2, 1)
        coverage = window_weight[:, n_candidates:2 * n_candidates] / np.maximum(
            binned_weights.sum(axis=1, keepdims=True), 1e-6,
        )
        broad_score = projection[..., -1]
        relative_broad = (broad_score - broad_score.mean(axis=1, keepdims=True)) / (
            broad_score.std(axis=1, keepdims=True) + 0.02
        )

        output = features[start:stop]
        output[..., :2] = coordinates
        output[..., 2] = 0.5 * np.log(variance[:, None])
        output[..., 3] = 0.5 * np.log(
            sigma_squared.mean(axis=1, keepdims=True) / variance[:, None]
        )
        output[..., 4] = np.log1p(span[start:stop, None] / period)
        output[..., 5] = np.log1p(span[start:stop, None] / coherence)
        output[..., 6] = coverage
        output[..., 7:12] = projection
        output[..., 12] = relative_broad
    return features


class LagAwareCategoricalNPE(nn.Module):
    """Score each grid candidate with shared parameters and curve-level context."""

    def __init__(self, feature_dim, n_layers=7, embedding_dim=256, hidden_dim=128, metadata_dim=2):
        super().__init__()
        self.aggregator = GammaAggregator(n_layers)
        self.context = nn.Sequential(
            nn.Linear(embedding_dim + metadata_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 32),
        )
        self.lag_projection = nn.Linear(feature_dim, 32)
        self.score = nn.Linear(32, 1)

    def logits(self, representations, metadata, lag_features):
        pooled = self.aggregator(representations)
        context = self.context(torch.cat((pooled, metadata), dim=-1))
        combined = self.lag_projection(lag_features) + context.unsqueeze(1)
        return self.score(F.silu(combined)).squeeze(-1)

    def forward(self, representations, metadata, lag_features):
        return Categorical(logits=self.logits(representations, metadata, lag_features))
