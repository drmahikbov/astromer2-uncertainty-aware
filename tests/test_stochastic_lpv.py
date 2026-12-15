import numpy as np
from scipy.special import softmax
from scipy.stats import multivariate_normal

from lightcurve_npe.simulators.stochastic_lpv import StochasticLPVConfig, StochasticLPVSimulator


def test_stochastic_lpv_reproducibility_and_grid_order():
    first = StochasticLPVSimulator(seed=37)
    second = StochasticLPVSimulator(seed=37)
    theta = first.sample_prior(6)
    np.testing.assert_array_equal(theta, second.sample_prior(6))
    np.testing.assert_allclose(first.log_prior(theta), -np.log(96))
    assert np.isneginf(first.log_prior([1.0, 1.0]))
    assert first.theta_grid.shape == (96, 2)
    periods, coherence = first.theta_grid.reshape(12, 8, 2).transpose(2, 0, 1)
    np.testing.assert_allclose(periods, np.broadcast_to(periods[:, :1], (12, 8)))
    np.testing.assert_allclose(coherence / periods, np.broadcast_to(coherence[0] / periods[0], (12, 8)))

    curves = first.simulate_batch(theta)
    assert curves.shape == (6, 200, 3)
    np.testing.assert_array_equal(curves, second.simulate_batch(theta))
    for curve in curves:
        first.validate_curve(curve)


def test_stochastic_lpv_reference_matches_gaussian_density():
    config = StochasticLPVConfig(n_observations=15, n_period=4, n_coherence=3)
    simulator = StochasticLPVSimulator(config, seed=9)
    curve = simulator.simulate(simulator.theta_grid[5])
    times, magnitudes, uncertainties = curve.T
    covariance = simulator._covariance(simulator.theta_grid, times, uncertainties)
    likelihood = np.array([
        multivariate_normal.logpdf(
            magnitudes, mean=np.full(len(times), config.magnitude_mean), cov=matrix
        )
        for matrix in covariance
    ])
    actual = [simulator.log_likelihood(theta, curve) for theta in simulator.theta_grid]
    np.testing.assert_allclose(actual, likelihood, atol=1e-9)
    np.testing.assert_allclose(simulator.reference_posterior(curve), softmax(likelihood), atol=1e-10)


def test_stochastic_lpv_sampling_covariance():
    config = StochasticLPVConfig(n_observations=4)
    simulator = StochasticLPVSimulator(config, seed=128)
    times = np.array([0.0, 4.0, 14.0, 85.0])
    sigma = np.array([0.02, 0.04, 0.055, 0.03])
    theta = simulator.theta_grid[19]
    simulator._sample_design = lambda n: (
        np.broadcast_to(times, (n, len(times))),
        np.broadcast_to(sigma, (n, len(sigma))),
    )
    draws = simulator.simulate_batch(np.broadcast_to(theta, (12000, 2)))[:, :, 1]
    covariance = simulator._covariance(theta, times, sigma)
    np.testing.assert_allclose(draws.mean(axis=0), config.magnitude_mean, atol=0.005)
    np.testing.assert_allclose(np.cov(draws, rowvar=False), covariance, atol=0.0012)
    expected_variance = config.primary_rms**2 + config.secondary_rms**2 + config.background_rms**2
    np.testing.assert_allclose(np.diag(covariance), expected_variance + sigma**2)
