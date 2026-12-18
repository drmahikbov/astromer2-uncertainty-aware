"""Unknown-period light curves with a second harmonic (simulator ID ``harmonic_v1``).

Generative model
----------------
With ``u = log P`` (natural log, days), ``f = exp(-u)`` and ``phi_i = 2 pi f t_i``,

    y_i = a1 sin(phi_i) + c1 cos(phi_i) + a2 sin(2 phi_i) + c2 cos(2 phi_i) + sigma_i eps_i,

    u ~ U(log P_min, log P_max),
    (a1, c1) ~ N(0, s1^2 I),  (a2, c2) ~ N(0, s2^2 I),  independent of u,
    eps_i ~ N(0, 1) i.i.d.

theta = (log_period, a1, c1, a2, c2). Times and reported uncertainties are drawn
independently of theta, so they cancel from the posterior (as in ``periodic_v1``).

Observing schedules are a per-curve mixture: either uniform over ``[0, T]`` (as in
``periodic_v1``) or "nightly" -- a few nights at integer days, observed in the same
short time-of-day window, which produces the 1 c/d aliases familiar from
single-site ground-based photometry. Uncertainties follow the ``periodic_v1``
scheme (log-uniform global scale times a per-point heterogeneity factor).

Sources of posterior multimodality
----------------------------------
* Sampling aliases: f and f + k c/d are nearly indistinguishable under nightly
  schedules; uniform sampling of finite length leaves weaker sidelobes.
* Harmonic ambiguity: if |(a1, c1)| is small, the curve is a sinusoid at period
  P/2 and "P with only the 2nd harmonic" competes with "P/2 with only the
  fundamental"; if |(a2, c2)| is small, P competes with 2P. The amplitude prior
  (s2 < s1) weighs these hypotheses.
* Low signal-to-noise: the period posterior spreads over many sidelobes.

Reference posterior
-------------------
Conditional on the frequency the model is linear-Gaussian in beta = (a1, c1, a2, c2),
so beta is integrated out analytically (Woodbury identity + matrix determinant
lemma, only 4x4 linear algebra) and

    p(theta | X) = p(u | X) N(beta; m_f, C_f).

The one-dimensional period marginal is evaluated on an adaptive frequency grid:
a uniform coarse grid oversampled relative to the observing baseline, plus dense
local grids around every likelihood peak that can carry non-negligible mass. See
``HarmonicPeriodSimulator.reference_posterior`` and the simulator README.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json

import numpy as np
from numpy.typing import NDArray

from .base import BaseSimulator

TWO_PI = 2.0 * np.pi
N_COEFFICIENTS = 4

SCHEDULE_UNIFORM = 0
SCHEDULE_NIGHTLY = 1


# --------------------------------------------------------------------------- #
# Linear-Gaussian core shared by the simulator and its reference posterior.
# --------------------------------------------------------------------------- #

def harmonic_design(times: NDArray, freqs: NDArray) -> NDArray:
    """Design matrices of shape (*freqs.shape, L, 4).

    Columns are sin(phi), cos(phi), sin(2 phi), cos(2 phi) with phi = 2 pi f t.
    """
    phase = TWO_PI * np.asarray(freqs)[..., None] * np.asarray(times)
    s, c = np.sin(phase), np.cos(phase)
    return np.stack((s, c, 2.0 * s * c, c * c - s * s), axis=-1)


@dataclass(frozen=True)
class _Observations:
    """Observed columns plus the beta-prior precision, for the conditional algebra."""

    times: NDArray
    magnitudes: NDArray
    weights: NDArray          # 1 / sigma^2
    prior_precision: NDArray  # (4,) diagonal of C0^{-1}
    log_const: float          # frequency-independent part of log p(y | f, t, sigma)

    @classmethod
    def from_curve(cls, curve: NDArray, prior_variance: NDArray) -> "_Observations":
        t, y, sigma = curve.T
        w = 1.0 / sigma**2
        log_const = -0.5 * (
            np.sum(w * y * y)
            + np.sum(np.log(TWO_PI * sigma**2))
            + np.sum(np.log(prior_variance))
        )
        return cls(t, y, w, 1.0 / prior_variance, float(log_const))

    def conditional(
        self, freqs: NDArray, *, moments: bool = False, chunk: int = 2048,
    ):
        """log p(y | f) for each frequency, and optionally beta | f, y moments.

        log N(y; 0, D + F C0 F^T)
            = log_const + 1/2 b^T Lam^{-1} b - 1/2 log|Lam|,
        Lam = C0^{-1} + F^T D^{-1} F,  b = F^T D^{-1} y.
        """
        freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
        n = len(freqs)
        log_ml = np.empty(n)
        means = np.empty((n, N_COEFFICIENTS)) if moments else None
        covs = np.empty((n, N_COEFFICIENTS, N_COEFFICIENTS)) if moments else None
        wy = self.weights * self.magnitudes
        for start in range(0, n, chunk):
            sl = slice(start, start + chunk)
            F = harmonic_design(self.times, freqs[sl])              # (k, L, 4)
            Fw = F * self.weights[:, None]
            lam = np.swapaxes(Fw, -1, -2) @ F                       # (k, 4, 4)
            lam[:, np.arange(4), np.arange(4)] += self.prior_precision
            b = np.einsum("kli,l->ki", F, wy)                       # (k, 4)
            chol = np.linalg.cholesky(lam)
            # z = L^{-1} b, so b^T Lam^{-1} b = |z|^2
            z = np.linalg.solve(chol, b[..., None])[..., 0]
            logdet = 2.0 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(-1)
            log_ml[sl] = self.log_const + 0.5 * np.sum(z * z, -1) - 0.5 * logdet
            if moments:
                cov = np.linalg.inv(lam)
                cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
                covs[sl] = cov
                means[sl] = (cov @ b[..., None])[..., 0]
        if moments:
            return log_ml, means, covs
        return log_ml


# --------------------------------------------------------------------------- #
# Reference posterior container.
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class GridSettings:
    """Numerical settings of the adaptive period grid (see README for meaning)."""

    oversampling: float = 20.0      # coarse spacing = 1 / (oversampling * baseline)
    peak_threshold: float = 40.0    # refine peaks within this many nats of the best
    local_halfwidth: float = 8.0    # local grid half-width, in peak std devs
    local_points: int = 97          # points per local grid
    weight_floor: float = 60.0      # nodes this far below the max get zero weight
    bisection_tol: float = 1e-6     # max trapezoid error per interval, as a fraction of the mass
    max_bisections: int = 30

    def refined(self) -> "GridSettings":
        """A strictly finer configuration used for convergence checks."""
        return GridSettings(
            oversampling=2.0 * self.oversampling,
            peak_threshold=self.peak_threshold + 20.0,
            local_halfwidth=1.5 * self.local_halfwidth,
            local_points=2 * self.local_points + 1,
            weight_floor=self.weight_floor + 20.0,
            bisection_tol=0.1 * self.bisection_tol,
            max_bisections=self.max_bisections,
        )


@dataclass
class HarmonicReferencePosterior:
    """Grid representation of p(theta | X) = p(u | X) N(beta; m_f, C_f).

    ``freqs`` are sorted grid nodes in cycles/day; ``weights`` are normalised
    trapezoid node weights for integrals over the frequency (equivalently
    log-period) marginal; ``log_density_freq`` is log p(f | X) at the nodes.
    """

    freqs: NDArray
    weights: NDArray
    log_density_freq: NDArray
    cond_means: NDArray
    cond_covs: NDArray
    log_evidence: float
    mean: NDArray
    cov: NDArray
    entropy: float
    mode_log_periods: NDArray     # sorted by decreasing mass
    mode_masses: NDArray
    _obs: _Observations = field(repr=False)

    parameter_names = ("log_period", "a1", "c1", "a2", "c2")

    @property
    def log_periods(self) -> NDArray:
        return -np.log(self.freqs)

    @property
    def log_density_log_period(self) -> NDArray:
        """log p(u | X) at the nodes (Jacobian |df/du| = f)."""
        return self.log_density_freq + np.log(self.freqs)

    @property
    def gaussian_kl_floor(self) -> float:
        """KL(p || N(mean, cov)): the smallest forward KL any Gaussian can reach.

        For the moment-matched Gaussian, E_p[log N] = -1/2 log|2 pi e cov|.
        """
        _, logdet = np.linalg.slogdet(TWO_PI * np.e * self.cov)
        return 0.5 * logdet - self.entropy

    def n_modes(self, min_mass: float = 0.01) -> int:
        return int(np.sum(self.mode_masses >= min_mass))

    def sample(self, n: int, rng: np.random.Generator) -> NDArray:
        """Draw n samples of theta (shape (n, 5)).

        u is drawn from the piecewise-linear interpolation of p(f | X) between
        grid nodes (the density whose integral the trapezoid rule computes),
        then beta from the exact conditional Gaussian at the drawn frequency.
        """
        f = self.freqs
        dens = np.exp(self.log_density_freq)
        mass = 0.5 * (dens[1:] + dens[:-1]) * np.diff(f)
        idx = rng.choice(len(mass), size=n, p=mass / mass.sum())
        a, b = dens[idx], dens[idx + 1]
        v = rng.uniform(size=n)
        x = v * (a + b) / (a + np.sqrt(a * a + v * (b * b - a * a)))
        x = np.where(a + b > 0, x, v)
        freqs = f[idx] + x * (f[idx + 1] - f[idx])

        _, m, C = self._obs.conditional(freqs, moments=True)
        chol = np.linalg.cholesky(C)
        beta = m + (chol @ rng.standard_normal((n, N_COEFFICIENTS, 1)))[..., 0]
        return np.column_stack((-np.log(freqs), beta))


# --------------------------------------------------------------------------- #
# Simulator.
# --------------------------------------------------------------------------- #

class HarmonicPeriodSimulator(BaseSimulator):

    simulator_id = "harmonic_v1"
    parameter_names = ("log_period", "a1", "c1", "a2", "c2")

    def __init__(
        self,
        n_observations: int = 200,
        time_span: float = 100.0,
        period_min: float = 0.5,
        period_max: float = 50.0,
        amplitude_scale_1: float = 1.0,
        amplitude_scale_2: float = 0.5,
        scale_min: float = 0.05,
        scale_max: float = 2.0,
        heterogeneity: float = 1.0,
        nightly_fraction: float = 0.5,
        nights_min: int = 3,
        nights_max: int = 15,
        night_duration: float = 0.2,
        grid: GridSettings | None = None,
        seed: int | np.random.SeedSequence | None = None,
    ):
        self.n_observations = n_observations
        self.time_span = float(time_span)
        self.period_min = float(period_min)
        self.period_max = float(period_max)
        self.amplitude_scale_1 = float(amplitude_scale_1)
        self.amplitude_scale_2 = float(amplitude_scale_2)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.heterogeneity = float(heterogeneity)
        self.nightly_fraction = float(nightly_fraction)
        self.nights_min = int(nights_min)
        self.nights_max = int(nights_max)
        self.night_duration = float(night_duration)
        self.grid = GridSettings() if grid is None else grid
        self._validate_config()

        self.log_period_min = np.log(self.period_min)
        self.log_period_max = np.log(self.period_max)
        self.prior_variance = np.array([
            self.amplitude_scale_1**2, self.amplitude_scale_1**2,
            self.amplitude_scale_2**2, self.amplitude_scale_2**2,
        ])

        # Separate streams: simulation draws never depend on whether or how
        # many reference-posterior samples are drawn.
        seed_seq = (
            seed if isinstance(seed, np.random.SeedSequence)
            else np.random.SeedSequence(seed)
        )
        self.seed_entropy = seed_seq.entropy
        sim_seq, ref_seq = seed_seq.spawn(2)
        self.rng = np.random.default_rng(sim_seq)
        self.reference_rng = np.random.default_rng(ref_seq)

    # ------------------------------------------------------------------ config

    def config(self) -> dict:
        """JSON-serialisable configuration (recorded in every dataset split)."""
        return {
            "simulator_id": self.simulator_id,
            "parameter_names": list(self.parameter_names),
            "n_observations": self.n_observations,
            "time_span": self.time_span,
            "period_min": self.period_min,
            "period_max": self.period_max,
            "amplitude_scale_1": self.amplitude_scale_1,
            "amplitude_scale_2": self.amplitude_scale_2,
            "scale_min": self.scale_min,
            "scale_max": self.scale_max,
            "heterogeneity": self.heterogeneity,
            "nightly_fraction": self.nightly_fraction,
            "nights_min": self.nights_min,
            "nights_max": self.nights_max,
            "night_duration": self.night_duration,
            "grid": asdict(self.grid),
            "seed_entropy": str(self.seed_entropy),
        }

    # ------------------------------------------------------------------ prior

    def sample_prior(self, n: int) -> NDArray[np.float64]:
        u = self.rng.uniform(self.log_period_min, self.log_period_max, size=n)
        beta = self.rng.normal(size=(n, N_COEFFICIENTS)) * np.sqrt(self.prior_variance)
        return np.column_stack((u, beta))

    def log_prior(self, theta: NDArray) -> NDArray:
        theta = np.asarray(theta, dtype=np.float64)
        u, beta = theta[..., 0], theta[..., 1:]
        inside = (u >= self.log_period_min) & (u <= self.log_period_max)
        log_u = np.where(inside, -np.log(self.log_period_max - self.log_period_min), -np.inf)
        log_beta = -0.5 * np.sum(
            beta**2 / self.prior_variance + np.log(TWO_PI * self.prior_variance), axis=-1
        )
        return log_u + log_beta

    # ------------------------------------------------------------------ signal

    def signal(self, theta: NDArray, times: NDArray) -> NDArray:
        """Noise-free magnitudes; theta (..., 5), times (L,) -> (..., L)."""
        theta = np.asarray(theta, dtype=np.float64)
        F = harmonic_design(times, np.exp(-theta[..., 0]))
        return np.einsum("...li,...i->...l", F, theta[..., 1:])

    # ------------------------------------------------------------------ observing process

    def sample_times(self) -> tuple[NDArray[np.float64], int]:
        """Sorted observation times and the schedule kind (0 uniform, 1 nightly)."""
        L, T = self.n_observations, self.time_span
        if self.rng.uniform() >= self.nightly_fraction:
            return np.sort(self.rng.uniform(0.0, T, size=L)), SCHEDULE_UNIFORM

        n_days = int(np.floor(T - self.night_duration)) + 1
        n_nights = int(self.rng.integers(self.nights_min, self.nights_max + 1))
        n_nights = min(n_nights, n_days)
        nights = self.rng.choice(n_days, size=n_nights, replace=False)
        # Every night shares the same window start (same site, same season).
        window_start = self.rng.uniform(0.0, 1.0 - self.night_duration)
        night_of_point = self.rng.choice(nights, size=L)
        times = night_of_point + window_start + self.night_duration * self.rng.uniform(size=L)
        return np.sort(np.clip(times, 0.0, T)), SCHEDULE_NIGHTLY

    def sample_noise_pattern(self) -> tuple[float, NDArray[np.float64]]:
        """Global scale s and per-point modifiers u_i, as in periodic_v1."""
        s = float(np.exp(self.rng.uniform(np.log(self.scale_min), np.log(self.scale_max))))
        u = self.rng.uniform(-1.0, 1.0, size=self.n_observations)
        return s, u

    def uncertainties(self, scale: float, modifiers: NDArray) -> NDArray:
        return scale * np.exp(self.heterogeneity * modifiers)

    # ------------------------------------------------------------------ simulation

    def simulate_with_info(self, theta: NDArray) -> tuple[NDArray, dict]:
        times, kind = self.sample_times()
        scale, modifiers = self.sample_noise_pattern()
        sigmas = self.uncertainties(scale, modifiers)
        y = self.signal(theta, times) + sigmas * self.rng.standard_normal(self.n_observations)
        curve = np.column_stack((times, y, sigmas))
        return curve, {"schedule_kind": kind, "noise_scale": scale}

    def simulate(self, theta: NDArray) -> NDArray[np.float64]:
        return self.simulate_with_info(theta)[0]

    def simulate_noise_pair(
        self, theta: NDArray, noise_scales=(0.05, 0.5),
    ) -> tuple[NDArray, dict]:
        """Paired check 1: one latent curve and schedule, several noise levels.

        Times, schedule kind, heterogeneity modifiers u_i and standard-normal
        draws eps_i are shared (common random numbers); only the global scale s
        differs. Each curve is a valid draw from the simulator conditional on s.
        Returns curves of shape (len(noise_scales), L, 3).
        """
        times, kind = self.sample_times()
        _, modifiers = self.sample_noise_pattern()
        eps = self.rng.standard_normal(self.n_observations)
        latent = self.signal(theta, times)
        curves = []
        for s in noise_scales:
            sig = self.uncertainties(s, modifiers)
            curves.append(np.column_stack((times, latent + sig * eps, sig)))
        return np.stack(curves), {"schedule_kind": kind, "noise_scales": np.asarray(noise_scales)}

    # ------------------------------------------------------------------ likelihood

    def log_likelihood(self, theta: NDArray, light_curve: NDArray) -> NDArray:
        t, y, sigma = self.validate_curve(light_curve).T
        r = (y - self.signal(theta, t)) / sigma
        return -0.5 * np.sum(r * r + np.log(TWO_PI * sigma**2), axis=-1)

    def reference_log_density(
        self, theta: NDArray, light_curve: NDArray, log_evidence: float,
    ) -> NDArray:
        """Exact normalised log p(theta | X), given the evidence from the grid."""
        return self.log_prior(theta) + self.log_likelihood(theta, light_curve) - log_evidence

    # ------------------------------------------------------------------ reference posterior

    def log_period_integrand(self, obs: _Observations, freqs: NDArray) -> NDArray:
        """log of p(y | f) pi_u(u(f)) / f, whose f-integral is the evidence."""
        log_pi_u = -np.log(self.log_period_max - self.log_period_min)
        return obs.conditional(freqs) + log_pi_u - np.log(freqs)

    def reference_posterior(
        self, light_curve: NDArray, grid: GridSettings | None = None,
    ) -> HarmonicReferencePosterior:
        """Reference posterior on an adaptive frequency grid.

        1. Coarse uniform grid in f with spacing 1 / (oversampling * baseline).
           The fundamental's and 2nd harmonic's likelihood lobes are
           ~1/baseline and ~1/(2 baseline) wide, so each lobe is hit by >= 10 nodes
           at the default oversampling of 20.
        2. Coarse local maxima are refined by repeated zooming. Peaks narrower
           than the coarse spacing are under-estimated on the coarse grid by at
           most (Delta/2)^2 / (2 h^2) nats; we refine every coarse maximum within
           ``peak_threshold`` + twice that bound (h from the best peak).
        3. Each refined peak within ``peak_threshold`` nats of the best gets a
           dense local grid of +-``local_halfwidth`` curvature widths.
        4. Error control: every interval whose trapezoid error estimate
           (midpoint value vs linear interpolant) exceeds ``bisection_tol`` of
           the total mass is bisected, repeatedly. This resolves structure on
           the flanks of broad modes that is finer than the coarse grid but
           is not itself a coarse local maximum.
        5. The union of grids is integrated with the trapezoid rule.
        """
        grid = self.grid if grid is None else grid
        curve = self.validate_curve(light_curve)
        obs = _Observations.from_curve(curve, self.prior_variance)
        f_lo, f_hi = 1.0 / self.period_max, 1.0 / self.period_min
        baseline = max(curve[-1, 0] - curve[0, 0], 1e-3)
        delta = 1.0 / (grid.oversampling * baseline)

        n_coarse = int(np.ceil((f_hi - f_lo) / delta)) + 1
        coarse = np.linspace(f_lo, f_hi, n_coarse)
        delta = coarse[1] - coarse[0]
        g = self.log_period_integrand(obs, coarse)

        is_max = np.ones(n_coarse, dtype=bool)
        is_max[1:] &= g[1:] >= g[:-1]
        is_max[:-1] &= g[:-1] >= g[1:]
        cand = np.flatnonzero(is_max)

        integrand = lambda fr: self.log_period_integrand(obs, fr)

        # Best coarse peak first, to bound the coarse under-estimate.
        best = cand[np.argmax(g[cand])]
        f_best, g_best = _zoom_maximise(integrand, coarse[[best]], delta, f_lo, f_hi)
        h_best = _curvature_width(integrand, f_best, g_best, delta, f_lo, f_hi)[0]
        slack = 2.0 * (0.5 * delta) ** 2 / (2.0 * h_best**2)
        keep = g[cand] >= g_best[0] - grid.peak_threshold - slack
        peaks_f, peaks_g = _zoom_maximise(integrand, coarse[cand[keep]], delta, f_lo, f_hi)

        g_max = max(peaks_g.max(), g.max())
        sel = peaks_g >= g_max - grid.peak_threshold
        peaks_f, peaks_g = peaks_f[sel], peaks_g[sel]
        widths = _curvature_width(integrand, peaks_f, peaks_g, delta, f_lo, f_hi)

        locals_ = [
            np.linspace(max(f0 - grid.local_halfwidth * h, f_lo),
                        min(f0 + grid.local_halfwidth * h, f_hi),
                        grid.local_points)
            for f0, h in zip(peaks_f, widths)
        ]
        fine = np.unique(np.concatenate([*locals_, peaks_f]))
        fine = fine[~np.isin(fine, coarse)]
        freqs = np.concatenate((coarse, fine))
        logg = np.concatenate((g, integrand(fine)))
        order = np.argsort(freqs)
        freqs, logg = freqs[order], logg[order]
        freqs, logg = _bisect_until_converged(
            integrand, freqs, logg, grid.bisection_tol, grid.weight_floor, grid.max_bisections)

        # Trapezoid integration of exp(logg) over f.
        top = logg.max()
        dens = np.exp(logg - top)
        dx = np.diff(freqs)
        node_w = np.zeros_like(freqs)
        node_w[:-1] += 0.5 * dx
        node_w[1:] += 0.5 * dx
        Z_scaled = float(np.sum(dens * node_w))
        log_evidence = top + np.log(Z_scaled)
        log_density_freq = logg - log_evidence
        weights = dens * node_w / Z_scaled

        # Conditional moments only where the weight is non-negligible.
        active = logg >= top - grid.weight_floor
        cond_means = np.zeros((len(freqs), N_COEFFICIENTS))
        cond_covs = np.zeros((len(freqs), N_COEFFICIENTS, N_COEFFICIENTS))
        cond_covs[:] = np.diag(self.prior_variance)
        _, m_a, C_a = obs.conditional(freqs[active], moments=True)
        cond_means[active], cond_covs[active] = m_a, C_a

        # Moments by the law of total expectation / covariance.
        u = -np.log(freqs)
        w = weights[active]
        ua = u[active]
        mean_u = np.sum(w * ua)
        mean_b = w @ m_a
        du = ua - mean_u
        db = m_a - mean_b
        cov = np.empty((5, 5))
        cov[0, 0] = np.sum(w * du * du)
        cov[0, 1:] = cov[1:, 0] = (w * du) @ db
        cov[1:, 1:] = np.einsum("k,kij->ij", w, C_a) + (db.T * w) @ db
        mean = np.concatenate(([mean_u], mean_b))

        # Entropy: H(u) + E_u[H(beta | u)], with p(u) = p(f) f.
        log_p_u = log_density_freq[active] + np.log(freqs[active])
        _, logdet_C = np.linalg.slogdet(C_a)
        h_beta = 0.5 * (N_COEFFICIENTS * np.log(TWO_PI * np.e) + logdet_C)
        entropy = float(np.sum(w * (-log_p_u + h_beta)))

        mode_u, mode_mass = _mode_masses(freqs, logg, weights, peaks_f)

        return HarmonicReferencePosterior(
            freqs=freqs, weights=weights, log_density_freq=log_density_freq,
            cond_means=cond_means, cond_covs=cond_covs,
            log_evidence=float(log_evidence), mean=mean, cov=cov, entropy=entropy,
            mode_log_periods=mode_u, mode_masses=mode_mass, _obs=obs,
        )

    # ------------------------------------------------------------------ datasets

    def generate_dataset(
        self, n_samples: int, n_reference_samples: int = 0, max_modes: int = 8,
    ) -> dict[str, NDArray]:
        """Simulate n curves with reference posteriors (format in README)."""
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")
        L, p = self.n_observations, self.parameter_dim
        theta = self.sample_prior(n_samples)
        out = {
            "curves": np.empty((n_samples, L, 3)),
            "theta": theta,
            "posterior_means": np.empty((n_samples, p)),
            "posterior_covs": np.empty((n_samples, p, p)),
            "reference_log_evidence": np.empty(n_samples),
            "reference_entropy": np.empty(n_samples),
            "gaussian_kl_floor": np.empty(n_samples),
            "period_mode_log_periods": np.full((n_samples, max_modes), np.nan),
            "period_mode_masses": np.zeros((n_samples, max_modes)),
            "period_n_modes": np.empty(n_samples, dtype=np.int16),
            "schedule_kind": np.empty(n_samples, dtype=np.int8),
            "noise_scale": np.empty(n_samples),
        }
        if n_reference_samples > 0:
            out["reference_samples"] = np.empty((n_samples, n_reference_samples, p), np.float32)
            out["reference_sample_log_density"] = np.empty((n_samples, n_reference_samples))

        for j in range(n_samples):
            curve, info = self.simulate_with_info(theta[j])
            post = self.reference_posterior(curve)
            out["curves"][j] = curve
            out["posterior_means"][j] = post.mean
            out["posterior_covs"][j] = post.cov
            out["reference_log_evidence"][j] = post.log_evidence
            out["reference_entropy"][j] = post.entropy
            out["gaussian_kl_floor"][j] = post.gaussian_kl_floor
            k = min(max_modes, len(post.mode_masses))
            out["period_mode_log_periods"][j, :k] = post.mode_log_periods[:k]
            out["period_mode_masses"][j, :k] = post.mode_masses[:k]
            out["period_n_modes"][j] = post.n_modes()
            out["schedule_kind"][j] = info["schedule_kind"]
            out["noise_scale"][j] = info["noise_scale"]
            if n_reference_samples > 0:
                # Samples are stored as float32; evaluate log p at the stored
                # (rounded) values, so samples and log-densities match exactly.
                # For very narrow posteriors the rounding alone moves log p by
                # up to ~0.1 nats.
                s = post.sample(n_reference_samples, self.reference_rng).astype(np.float32)
                out["reference_samples"][j] = s
                out["reference_sample_log_density"][j] = self.reference_log_density(
                    s.astype(np.float64), curve, post.log_evidence)

        out["simulator_id"] = np.asarray(self.simulator_id)
        out["parameter_names"] = np.asarray(self.parameter_names)
        out["config_json"] = np.asarray(json.dumps(self.config(), sort_keys=True))
        return out

    # ------------------------------------------------------------------ validation

    def _validate_config(self) -> None:
        if not isinstance(self.n_observations, (int, np.integer)) or self.n_observations <= 0:
            raise ValueError("n_observations must be a positive integer.")
        positive = {
            "time_span": self.time_span, "period_min": self.period_min,
            "period_max": self.period_max, "amplitude_scale_1": self.amplitude_scale_1,
            "amplitude_scale_2": self.amplitude_scale_2, "scale_min": self.scale_min,
            "scale_max": self.scale_max, "night_duration": self.night_duration,
        }
        for name, value in positive.items():
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and positive.")
        if self.period_min >= self.period_max:
            raise ValueError("Require period_min < period_max.")
        if self.scale_min > self.scale_max:
            raise ValueError("Require scale_min <= scale_max.")
        if not (np.isfinite(self.heterogeneity) and self.heterogeneity >= 0):
            raise ValueError("heterogeneity must be finite and nonnegative.")
        if not 0.0 <= self.nightly_fraction <= 1.0:
            raise ValueError("nightly_fraction must lie in [0, 1].")
        if not 1 <= self.nights_min <= self.nights_max:
            raise ValueError("Require 1 <= nights_min <= nights_max.")
        if self.night_duration >= 1.0:
            raise ValueError("night_duration must be shorter than one day.")


# --------------------------------------------------------------------------- #
# Grid helpers.
# --------------------------------------------------------------------------- #

def _zoom_maximise(fn, centres, width, lo, hi, n_points=17, n_zooms=5):
    """Vectorised bracketing search: each zoom shrinks the bracket 8-fold.

    Final resolution is width / 8**n_zooms (~ 1e-8 c/d at the defaults), far
    below the narrowest likelihood peaks the default priors produce.
    """
    c = np.asarray(centres, dtype=np.float64)
    if c.size == 0:
        return c, c.copy()
    w = np.full_like(c, width)
    offsets = np.linspace(-1.0, 1.0, n_points)
    for _ in range(n_zooms):
        pts = np.clip(c[:, None] + w[:, None] * offsets, lo, hi)
        vals = fn(pts.ravel()).reshape(pts.shape)
        i = np.argmax(vals, axis=1)
        c = pts[np.arange(len(c)), i]
        w = w * 2.0 / (n_points - 1)
    vals = fn(c)
    return c, vals


def _curvature_width(fn, f0, g0, delta, lo, hi):
    """Std dev of the Gaussian matching each peak's curvature (capped at delta).

    The finite-difference step is shrunk to h/4 so the estimate is local, but
    never so small that round-off dominates (the curve changes by >= 1/32 nat).
    """
    f0 = np.asarray(f0, dtype=np.float64)
    if f0.size == 0:
        return f0.copy()
    step = np.full_like(f0, 0.25 * delta)
    h = np.full_like(f0, delta)
    for _ in range(4):
        left = np.clip(f0 - step, lo, hi)
        right = np.clip(f0 + step, lo, hi)
        gl, gr = fn(left), fn(right)
        # Non-uniform second difference handles clipping at the prior edges.
        hl, hr = f0 - left, right - f0
        ok = (hl > 0) & (hr > 0)
        curv = np.where(
            ok,
            2.0 * (hl * gr + hr * gl - (hl + hr) * g0) / np.where(ok, hl * hr * (hl + hr), 1.0),
            0.0,
        )
        h = np.where(curv < 0, 1.0 / np.sqrt(np.maximum(-curv, 1e-300)), delta)
        h = np.minimum(h, delta)
        step = np.minimum(step, 0.25 * h)
    return h


def _bisect_until_converged(fn, freqs, logg, tol, floor, max_iter):
    """Adaptive bisection of a sorted grid for the trapezoid rule on exp(logg).

    Interval error estimate: |d(mid) - (d_left + d_right)/2| * width, which is
    1.5x the trapezoid error for locally quadratic densities. Every evaluated
    midpoint is inserted; only the two halves of flagged intervals are
    examined again. Intervals entirely below ``floor`` nats are ignored.
    """
    active = np.ones(len(freqs) - 1, dtype=bool)
    for _ in range(max_iter):
        top = logg.max()
        dens = np.exp(logg - top)
        total = np.sum(0.5 * (dens[1:] + dens[:-1]) * np.diff(freqs))
        active &= np.maximum(logg[1:], logg[:-1]) >= top - floor
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        mids = 0.5 * (freqs[idx] + freqs[idx + 1])
        g_mid = fn(mids)
        err = np.abs(np.exp(g_mid - top) - 0.5 * (dens[idx] + dens[idx + 1])) \
            * (freqs[idx + 1] - freqs[idx])
        flagged = err > tol * total

        # Insert all midpoints; children of flagged intervals stay active.
        n_old = len(freqs)
        freqs = np.concatenate((freqs, mids))
        logg = np.concatenate((logg, g_mid))
        order = np.argsort(freqs, kind="stable")
        freqs, logg = freqs[order], logg[order]
        new_active = np.zeros(len(freqs) - 1, dtype=bool)
        pos = np.empty(len(order), dtype=np.int64)
        pos[order] = np.arange(len(order))
        mid_pos = pos[n_old:][flagged]          # position of each flagged midpoint
        new_active[mid_pos - 1] = True          # left child
        new_active[mid_pos] = True              # right child
        active = new_active
        if not flagged.any():
            break
    return freqs, logg


def _mode_masses(freqs, logg, weights, peaks_f):
    """Split the period marginal into basins around refined peaks.

    Basin boundaries are the lowest grid node between consecutive peaks.
    Returns (log periods of the peaks, basin masses), by decreasing mass.
    """
    if len(peaks_f) == 0:
        i = int(np.argmax(logg))
        return np.array([-np.log(freqs[i])]), np.array([1.0])
    peaks_f = np.sort(peaks_f)
    idx = np.searchsorted(freqs, peaks_f)
    idx = np.clip(idx, 0, len(freqs) - 1)
    bounds = [0]
    for a, b in zip(idx[:-1], idx[1:]):
        bounds.append(a + int(np.argmin(logg[a:b + 1])) if b > a else b)
    bounds.append(len(freqs))
    masses = np.array([weights[s:e].sum() for s, e in zip(bounds[:-1], bounds[1:])])
    order = np.argsort(-masses)
    return -np.log(peaks_f[order]), masses[order]
