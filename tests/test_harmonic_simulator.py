"""Fast checks for harmonic_v1 and for compatibility with the periodic_v1 baseline.

Run from the repository root:  python -m pytest tests -q
"""

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import multivariate_normal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lightcurve_npe.simulators.datasets import generate_dataset, load_dataset  # noqa: E402
from lightcurve_npe.simulators.generate import generate_split  # noqa: E402
from lightcurve_npe.simulators.harmonic import (  # noqa: E402
    SCHEDULE_NIGHTLY, HarmonicPeriodSimulator, _Observations, harmonic_design,
)
from lightcurve_npe.simulators.harmonic_checks import (  # noqa: E402
    compare_posteriors, posterior_summary, rescale_errors,
)
from lightcurve_npe.simulators.periodic import PeriodicSimulator  # noqa: E402

THETA_EASY = np.array([np.log(3.7), 0.8, -0.4, 0.3, 0.25])


def _assert_same(a: dict, b: dict):
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"), k


# --------------------------------------------------------------------------- reproducibility

def test_fixed_seed_reproducibility():
    a = HarmonicPeriodSimulator(seed=5).generate_dataset(6, n_reference_samples=32)
    b = HarmonicPeriodSimulator(seed=5).generate_dataset(6, n_reference_samples=32)
    _assert_same(a, b)
    c = HarmonicPeriodSimulator(seed=6).generate_dataset(6)
    assert not np.array_equal(a["curves"], c["curves"])


def test_reference_sampling_does_not_perturb_simulation():
    a = HarmonicPeriodSimulator(seed=5).generate_dataset(4, n_reference_samples=0)
    b = HarmonicPeriodSimulator(seed=5).generate_dataset(4, n_reference_samples=64)
    for k in a:
        assert np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"), k


def test_split_independent_of_block_size():
    seed = np.random.SeedSequence(99)
    a = generate_split("harmonic_v1", 4, seed, n_reference_samples=8, block_size=2)
    b = generate_split("harmonic_v1", 4, seed, n_reference_samples=8, block_size=2, workers=2)
    _assert_same(a, b)


# --------------------------------------------------------------------------- simulator

def test_shapes_and_curve_validity():
    sim = HarmonicPeriodSimulator(seed=0)
    theta = sim.sample_prior(50)
    assert theta.shape == (50, 5)
    assert np.all((theta[:, 0] >= np.log(sim.period_min)) & (theta[:, 0] <= np.log(sim.period_max)))
    kinds = []
    for t in theta:
        curve, info = sim.simulate_with_info(t)
        sim.validate_curve(curve)                       # sorted, finite, sigma > 0
        assert curve.shape == (200, 3)
        assert curve[0, 0] >= 0 and curve[-1, 0] <= sim.time_span
        if info["schedule_kind"] == SCHEDULE_NIGHTLY:
            tod = curve[:, 0] % 1.0                      # one shared observing window per night
            assert tod.max() - tod.min() <= sim.night_duration + 1e-12
        kinds.append(info["schedule_kind"])
    assert 0 < np.mean(kinds) < 1


def test_noise_is_standard_normal_at_truth():
    sim = HarmonicPeriodSimulator(seed=1)
    r = []
    for t in sim.sample_prior(300):
        c = sim.simulate(t)
        r.append((c[:, 1] - sim.signal(t, c[:, 0])) / c[:, 2])
    r = np.concatenate(r)
    assert abs(r.mean()) < 0.01 and abs(r.var() - 1) < 0.02


def test_marginal_likelihood_matches_dense_gaussian():
    sim = HarmonicPeriodSimulator(seed=7)
    t = sim.sample_prior(1)[0]
    c = sim.simulate(t)
    obs = _Observations.from_curve(c, sim.prior_variance)
    freqs = np.array([0.05, 0.31, np.exp(-t[0]), 1.7])
    wood = obs.conditional(freqs)
    for f, w in zip(freqs, wood):
        F = harmonic_design(c[:, 0], f)
        cov = np.diag(c[:, 2] ** 2) + F @ np.diag(sim.prior_variance) @ F.T
        assert abs(multivariate_normal(np.zeros(len(c)), cov).logpdf(c[:, 1]) - w) < 1e-6


# --------------------------------------------------------------------------- reference posterior

def test_low_noise_recovery():
    sim = HarmonicPeriodSimulator(seed=3, scale_min=0.02, scale_max=0.02, nightly_fraction=0.0)
    curve = sim.simulate(THETA_EASY)
    post = sim.reference_posterior(curve)
    sd = np.sqrt(np.diag(post.cov))
    assert post.n_modes() == 1 and post.mode_masses[0] > 0.999
    assert abs(np.exp(post.mode_log_periods[0]) / 3.7 - 1) < 1e-3
    assert np.all(np.abs(post.mean - THETA_EASY) < 5 * sd)
    assert sd[0] < 1e-3 and np.all(sd[1:] < 0.01)
    assert post.gaussian_kl_floor < 0.01               # Gaussian is adequate here


def test_grid_convergence_unimodal_and_multimodal():
    sim = HarmonicPeriodSimulator(seed=3, nightly_fraction=1.0)
    hard = np.array([np.log(3.7), 0.25, -0.1, 0.8, 0.5])   # weak fundamental: P vs P/2
    pair, _ = sim.simulate_noise_pair(hard, noise_scales=(0.03, 0.6))
    multimodal = 0
    for curve in pair:
        p = sim.reference_posterior(curve)
        q = sim.reference_posterior(curve, grid=sim.grid.refined())
        d = compare_posteriors(p, q)
        multimodal += p.n_modes() >= 2
        assert d["ks_period"] < 5e-3 and d["d_log_evidence"] < 5e-3
        assert d["d_mode_mass"] < 1e-2 and d["d_mean_over_sd"] < 1e-2
    assert multimodal >= 1


def test_entropy_matches_monte_carlo_and_samples_are_valid():
    sim = HarmonicPeriodSimulator(seed=11)
    rng = np.random.default_rng(0)
    for t in sim.sample_prior(4):
        curve = sim.simulate(t)
        post = sim.reference_posterior(curve)
        s = post.sample(2000, rng)
        assert np.all(np.isfinite(s))
        assert np.all((s[:, 0] >= np.log(sim.period_min)) & (s[:, 0] <= np.log(sim.period_max)))
        logp = sim.reference_log_density(s, curve, post.log_evidence)
        se = logp.std() / np.sqrt(len(logp))
        assert abs(post.entropy + logp.mean()) < 5 * se + 1e-3
        assert post.gaussian_kl_floor > -1e-6
        mc_se = np.sqrt(np.diag(post.cov) / len(s))
        assert np.all(np.abs(s.mean(0) - post.mean) < 5 * mc_se + 1e-9)


# --------------------------------------------------------------------------- paired checks

def test_paired_noise_shares_latent_curve_and_schedule():
    sim = HarmonicPeriodSimulator(seed=4)
    pair, _ = sim.simulate_noise_pair(THETA_EASY, noise_scales=(0.05, 0.5))
    low, high = pair
    assert np.array_equal(low[:, 0], high[:, 0])
    np.testing.assert_allclose(high[:, 2] / low[:, 2], 10.0)
    latent = sim.signal(THETA_EASY, low[:, 0])
    # Same standard-normal draws: residuals scale exactly with sigma.
    np.testing.assert_allclose((high[:, 1] - latent) / high[:, 2], (low[:, 1] - latent) / low[:, 2])
    h_low = sim.reference_posterior(low).entropy
    h_high = sim.reference_posterior(high).entropy
    assert h_high > h_low + 5


def test_error_rescaling_changes_only_error_channel_and_posterior_responds():
    sim = HarmonicPeriodSimulator(seed=3, scale_min=0.03, scale_max=0.03, nightly_fraction=0.0)
    curve = sim.simulate(THETA_EASY)
    factors = [1.0, 2.0, 4.0, 30.0]
    curves = rescale_errors(curve, factors)
    assert np.array_equal(curves[:, :, :2], np.broadcast_to(curve[:, :2], curves[:, :, :2].shape))
    s = [posterior_summary(sim.reference_posterior(c), THETA_EASY) for c in curves]
    ent = np.array([x["entropy"] for x in s])
    assert np.all(np.diff(ent) > 0)
    # Well-identified regime: every posterior sd scales with r, so H shifts by p log r.
    assert abs((ent[1] - ent[0]) - 5 * np.log(2.0)) < 0.05
    assert s[-1]["sd_log_period"] > 10 * s[0]["sd_log_period"]


# --------------------------------------------------------------------------- baseline compatibility

def test_periodic_baseline_unchanged():
    d = generate_dataset(PeriodicSimulator(seed=42), n_samples=100)
    assert set(d) == {"curves", "theta", "posterior_means", "posterior_covs"}
    assert d["curves"].shape == (100, 200, 3) and d["theta"].shape == (100, 2)
    assert d["posterior_means"].shape == (100, 2) and d["posterior_covs"].shape == (100, 2, 2)
    with pytest.raises(TypeError):
        generate_dataset(PeriodicSimulator(seed=42), n_samples=2, n_reference_samples=4)

    stored = ROOT / "my-notebooks" / "data" / "synthetic" / "debug.npz"
    if not stored.exists():
        pytest.skip("Baseline debug.npz not generated on this machine.")
    old = load_dataset(stored)
    assert np.array_equal(d["curves"], old["curves"]) and np.array_equal(d["theta"], old["theta"])
    for k in ("posterior_means", "posterior_covs"):     # BLAS-level round-off only
        np.testing.assert_allclose(d[k], old[k], rtol=1e-12, atol=1e-15)
