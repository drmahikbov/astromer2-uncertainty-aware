"""Validation and paired-check utilities for ``harmonic_v1`` (NumPy only).

* ``grid_convergence``: default adaptive grid vs a strictly finer one.
* ``brute_force_period_marginal``: an independent dense uniform grid.
* ``rescale_errors`` / ``posterior_response``: the fixed-observation
  error-rescaling check (paired check 2). Paired check 1 lives on the
  simulator as ``simulate_noise_pair``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .harmonic import (
    GridSettings,
    HarmonicPeriodSimulator,
    HarmonicReferencePosterior,
    _Observations,
)


def _cdf_on(freqs: NDArray, log_density: NDArray, x: NDArray) -> NDArray:
    """Exact CDF of the piecewise-linear density (trapezoid) evaluated at x.

    Within an interval the CDF is quadratic; linearly interpolating it would
    add an O(spacing^2) error that is unrelated to the posterior itself.
    """
    d = np.exp(log_density)
    dx = np.diff(freqs)
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * dx)))
    x = np.clip(x, freqs[0], freqs[-1])
    i = np.clip(np.searchsorted(freqs, x, side="right") - 1, 0, len(dx) - 1)
    s = x - freqs[i]
    slope = (d[i + 1] - d[i]) / dx[i]
    return (cum[i] + d[i] * s + 0.5 * slope * s * s) / cum[-1]


def ks_distance(a_freqs, a_logd, b_freqs, b_logd) -> float:
    """Kolmogorov distance between two period marginals on different grids."""
    x = np.union1d(a_freqs, b_freqs)
    return float(np.max(np.abs(_cdf_on(a_freqs, a_logd, x) - _cdf_on(b_freqs, b_logd, x))))


def _matched_mode_masses(p: HarmonicReferencePosterior, q: HarmonicReferencePosterior,
                         min_mass: float = 0.01) -> float:
    """Largest mass difference over p's modes with mass >= min_mass,
    matching each to q's nearest mode in log period (unmatched -> mass 0)."""
    worst = 0.0
    for u, m in zip(p.mode_log_periods, p.mode_masses):
        if m < min_mass:
            continue
        j = np.argmin(np.abs(q.mode_log_periods - u))
        mq = q.mode_masses[j] if abs(q.mode_log_periods[j] - u) < 1e-3 else 0.0
        worst = max(worst, abs(m - mq))
    return worst


def compare_posteriors(p: HarmonicReferencePosterior, q: HarmonicReferencePosterior) -> dict:
    sd = np.sqrt(np.diag(q.cov))
    return {
        "ks_period": ks_distance(p.freqs, p.log_density_freq, q.freqs, q.log_density_freq),
        "d_log_evidence": abs(p.log_evidence - q.log_evidence),
        "d_mean_over_sd": float(np.max(np.abs(p.mean - q.mean) / sd)),
        "d_sd_rel": float(np.max(np.abs(np.sqrt(np.diag(p.cov)) / sd - 1.0))),
        "d_entropy": abs(p.entropy - q.entropy),
        "d_mode_mass": max(_matched_mode_masses(p, q), _matched_mode_masses(q, p)),
    }


def grid_convergence(sim: HarmonicPeriodSimulator, curve: NDArray,
                     base: GridSettings | None = None) -> dict:
    """Compare the default grid with ``base.refined()`` on one curve."""
    base = sim.grid if base is None else base
    p = sim.reference_posterior(curve, grid=base)
    q = sim.reference_posterior(curve, grid=base.refined())
    return compare_posteriors(p, q)


def brute_force_period_marginal(sim: HarmonicPeriodSimulator, curve: NDArray,
                                spacing: float, chunk: int = 200_000):
    """Uniform frequency grid over the whole prior range (no adaptivity).

    Returns (freqs, log p(f | X), log evidence). Memory is bounded by chunking.
    """
    curve = sim.validate_curve(curve)
    obs = _Observations.from_curve(curve, sim.prior_variance)
    f_lo, f_hi = 1.0 / sim.period_max, 1.0 / sim.period_min
    n = int(np.ceil((f_hi - f_lo) / spacing)) + 1
    freqs = np.linspace(f_lo, f_hi, n)
    logg = np.concatenate([
        sim.log_period_integrand(obs, freqs[i:i + chunk]) for i in range(0, n, chunk)
    ])
    top = logg.max()
    d = np.exp(logg - top)
    log_z = top + np.log(np.sum(0.5 * (d[1:] + d[:-1]) * np.diff(freqs)))
    return freqs, logg - log_z, float(log_z)


# --------------------------------------------------------------------------- #
# Paired check 2: fixed observations, rescaled reported errors.
# --------------------------------------------------------------------------- #

def rescale_errors(curve: NDArray, factors) -> NDArray:
    """Copies of ``curve`` with column 2 multiplied by each factor.

    Times and magnitudes are bit-identical across the copies, so any change
    in a posterior or representation is caused by the error channel alone.
    Note that for factors != 1 the curve is generally *off* the simulator's
    support for the original noise draw (the magnitudes were generated with
    the original sigmas); this is a sensitivity diagnostic, not a simulation.
    """
    curve = np.asarray(curve, dtype=np.float64)
    out = np.repeat(curve[None], len(factors), axis=0)
    out[:, :, 2] *= np.asarray(factors, dtype=np.float64)[:, None]
    return out


def posterior_summary(post: HarmonicReferencePosterior, theta_true: NDArray | None = None) -> dict:
    sd = np.sqrt(np.diag(post.cov))
    s = {
        "mean_log_period": float(post.mean[0]),
        "sd_log_period": float(sd[0]),
        "sd_amplitudes": sd[1:].copy(),
        "entropy": post.entropy,
        "n_modes": post.n_modes(),
        "top_mode_period": float(np.exp(post.mode_log_periods[0])),
        "top_mode_mass": float(post.mode_masses[0]),
        "gaussian_kl_floor": post.gaussian_kl_floor,
    }
    if theta_true is not None:
        u = theta_true[0]
        # Posterior mass within +-1% in period of the truth.
        near = np.abs(-np.log(post.freqs) - u) < 0.01
        s["mass_near_true_period"] = float(post.weights[near].sum())
    return s


def posterior_response(sim: HarmonicPeriodSimulator, curves: NDArray,
                       theta_true: NDArray | None = None) -> list[dict]:
    return [posterior_summary(sim.reference_posterior(c), theta_true) for c in curves]
