"""Stationary Gaussian model for stochastic long-period stellar variability."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve
from scipy.special import logsumexp

from .base import BaseSimulator


@dataclass(frozen=True)
class StochasticLPVConfig:
    """Model and synthetic observing design in days and magnitudes.

    The period grid, stationary component RMS values, and distribution of
    observation gaps and uncertainties are configurable modeling assumptions.
    """

    n_observations: int = 200
    n_period: int = 12
    n_coherence: int = 8
    period_bounds: tuple[float, float] = (20.0, 180.0)
    coherence_cycles_bounds: tuple[float, float] = (0.7, 8.0)
    primary_rms: float = 0.15
    secondary_rms: float = 0.07
    secondary_period_ratio: float = 0.63
    secondary_coherence_ratio: float = 0.75
    background_rms: float = 0.04
    background_coherence: float = 300.0
    magnitude_mean: float = -7.0
    sigma_scale_bounds: tuple[float, float] = (0.018, 0.10)
    sigma_log_spread: float = 0.30
    gap_medians: tuple[float, ...] = (1.0, 9.0, 150.0)
    gap_log_spreads: tuple[float, ...] = (0.65, 0.55, 0.55)
    gap_probabilities: tuple[float, ...] = (0.920, 0.074, 0.006)

    def __post_init__(self) -> None:
        if min(self.n_observations, self.n_period, self.n_coherence) < 2:
            raise ValueError("At least two observations and two values per grid axis are required.")
        for bounds in (self.period_bounds, self.coherence_cycles_bounds, self.sigma_scale_bounds):
            low, high = bounds
            if not np.isfinite(bounds).all() or not 0.0 < low < high:
                raise ValueError("Period, coherence and sigma bounds must be positive and increasing.")
        positive = (self.secondary_period_ratio, self.secondary_coherence_ratio,
                    self.background_coherence)
        nonnegative = (self.primary_rms, self.secondary_rms, self.background_rms,
                       self.sigma_log_spread)
        if not np.isfinite((*positive, *nonnegative, self.magnitude_mean)).all():
            raise ValueError("Model parameters must be finite.")
        if min(positive) <= 0 or min(nonnegative) < 0:
            raise ValueError("Timescale ratios must be positive and scales nonnegative.")
        if not (len(self.gap_medians) == len(self.gap_log_spreads) == len(self.gap_probabilities)):
            raise ValueError("Provide a median, log spread and probability per gap component.")
        if not np.isfinite((*self.gap_medians, *self.gap_log_spreads, *self.gap_probabilities)).all():
            raise ValueError("Gap mixture parameters must be finite.")
        if (not self.gap_medians or min(self.gap_medians) <= 0
                or min(self.gap_log_spreads) < 0 or min(self.gap_probabilities) < 0
                or not np.isclose(sum(self.gap_probabilities), 1)):
            raise ValueError("Invalid observation gap mixture.")


def _oscillator_covariance(lag, period, coherence, rms):
    """Covariance of a stationary white-noise-driven damped oscillator."""
    phase = 2 * np.pi * lag / period
    return rms**2 * np.exp(-lag / coherence) * (
        np.cos(phase) + period / (2 * np.pi * coherence) * np.sin(phase)
    )


class StochasticLPVSimulator(BaseSimulator):
    """Simulate a sum of independent oscillators and an OU background."""

    parameter_names = ("period_days", "coherence_days")

    def __init__(self, config: StochasticLPVConfig | None = None, seed=None):
        self.config = StochasticLPVConfig() if config is None else config
        cfg = self.config
        self.n_observations = cfg.n_observations
        self.rng = np.random.default_rng(seed)
        periods = np.geomspace(*cfg.period_bounds, cfg.n_period)
        cycles = np.geomspace(*cfg.coherence_cycles_bounds, cfg.n_coherence)
        self.theta_grid = np.column_stack((
            np.repeat(periods, cfg.n_coherence),
            (periods[:, None] * cycles).ravel(),
        ))
        self.theta_grid.setflags(write=False)

    def sample_prior(self, n: int) -> NDArray[np.float64]:
        indices = self.rng.integers(len(self.theta_grid), size=n)
        return self.theta_grid[indices]

    def log_prior(self, theta: ArrayLike):
        """Evaluate the categorical log prior mass on the physical grid."""
        theta = np.asarray(theta)
        if theta.ndim == 0 or theta.shape[-1] != self.parameter_dim:
            raise ValueError("Expected theta ending in (period, coherence).")
        on_grid = np.isclose(theta[..., None, :], self.theta_grid, rtol=1e-7, atol=0)
        return np.where(on_grid.all(axis=-1).any(axis=-1), -np.log(len(self.theta_grid)), -np.inf)

    def _sample_design(self, n: int):
        cfg = self.config
        counts = (n, self.n_observations - 1)
        components = self.rng.choice(len(cfg.gap_medians), size=counts, p=cfg.gap_probabilities)
        log_medians = np.log(cfg.gap_medians)[components]
        log_spreads = np.asarray(cfg.gap_log_spreads)[components]
        gaps = self.rng.lognormal(log_medians, log_spreads)
        times = np.concatenate((np.zeros((n, 1)), gaps.cumsum(axis=1)), axis=1)
        log_scale = self.rng.uniform(*np.log(cfg.sigma_scale_bounds), size=(n, 1))
        uncertainties = np.exp(log_scale + cfg.sigma_log_spread * self.rng.standard_normal(times.shape))
        return times, uncertainties

    def _covariance(self, theta, times, uncertainties=None):
        cfg = self.config
        period = theta[..., 0, None, None]
        coherence = theta[..., 1, None, None]
        lag = np.abs(times[..., :, None] - times[..., None, :])
        covariance = _oscillator_covariance(lag, period, coherence, cfg.primary_rms)
        covariance += _oscillator_covariance(
            lag,
            period * cfg.secondary_period_ratio,
            coherence * cfg.secondary_coherence_ratio,
            cfg.secondary_rms,
        )
        covariance += cfg.background_rms**2 * np.exp(-lag / cfg.background_coherence)
        if uncertainties is not None:
            diagonal = np.arange(times.shape[-1])
            covariance[..., diagonal, diagonal] += uncertainties**2
        return covariance

    @staticmethod
    def _validate_theta(theta: ArrayLike, ndim: int) -> NDArray[np.float64]:
        values = np.asarray(theta, dtype=np.float64)
        if values.ndim != ndim or values.shape[-1] != 2:
            raise ValueError("Expected theta with one period and coherence per curve.")
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Periods and coherence times must be finite and positive.")
        return values

    def simulate(self, theta: ArrayLike) -> NDArray[np.float64]:
        values = self._validate_theta(theta, ndim=1)
        return self.simulate_batch(values[None])[0]

    def simulate_batch(self, theta: ArrayLike) -> NDArray[np.float64]:
        """Draw exactly at the sampled observation times, returning (N, L, 3)."""
        theta = self._validate_theta(theta, ndim=2)
        times, uncertainties = self._sample_design(len(theta))
        curves = np.stack((times, np.empty_like(times), uncertainties), axis=-1)
        standard_normal = self.rng.standard_normal((*times.shape, 1))
        # Bound memory used by the dense covariance and its Cholesky factor.
        for first in range(0, len(theta), 64):
            rows = slice(first, first + 64)
            matrices = self._covariance(theta[rows], times[rows], uncertainties[rows])
            draws = np.linalg.cholesky(matrices) @ standard_normal[rows]
            curves[rows, :, 1] = self.config.magnitude_mean + draws[..., 0]
        return curves

    def _log_likelihood(self, theta, curve):
        times, magnitudes, uncertainties = curve.T
        residual = magnitudes - self.config.magnitude_mean
        matrices = self._covariance(theta, times, uncertainties)
        factors = np.linalg.cholesky(matrices)
        quadratics = np.array([
            residual @ cho_solve((factor, True), residual, check_finite=False)
            for factor in factors
        ])
        log_determinants = 2 * np.log(np.diagonal(factors, axis1=-2, axis2=-1)).sum(axis=-1)
        return -0.5 * (quadratics + log_determinants + len(curve) * np.log(2 * np.pi))

    def log_likelihood(self, theta: ArrayLike, light_curve: ArrayLike) -> float:
        values = self._validate_theta(theta, ndim=1)
        return float(self._log_likelihood(values[None], self.validate_curve(light_curve))[0])

    def reference_log_probs(self, curves: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the exact log posterior for each curve in grid order."""
        curves = np.asarray(curves)
        if curves.ndim != 3 or curves.shape[-1] != 3:
            raise ValueError("Expected light curves of shape (N, L, 3).")
        log_posterior = np.empty((len(curves), len(self.theta_grid)), dtype=np.float64)
        for row, curve in enumerate(curves):
            likelihood = self._log_likelihood(self.theta_grid, self.validate_curve(curve))
            log_posterior[row] = likelihood - logsumexp(likelihood)
        return log_posterior

    def reference_posterior(self, light_curve: ArrayLike) -> NDArray[np.float64]:
        """Return the exact posterior probability for each row of theta_grid."""
        return np.exp(self.reference_log_probs(np.asarray(light_curve)[None])[0])
