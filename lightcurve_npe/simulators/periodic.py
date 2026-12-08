# Library imports
import numpy as np
from numpy.typing import NDArray
from scipy.stats import multivariate_normal

# Our class
from .base import BaseSimulator

class PeriodicSimulator(BaseSimulator):
    parameter_names = ("a", "c")

    # Initialize the constructor
    def __init__(
        self,
        n_observations: int = 200,
        time_span: float = 100.0,
        period: float = 10.0,
        scale_min: float = 0.05,
        scale_max: float = 1.0,
        heterogeneity: float = 1.0,
        prior_mean: NDArray | None = None,
        prior_cov: NDArray | None = None,
        seed: int | np.random.SeedSequence | None = None,
    ):
        self.n_observations = n_observations
        self.time_span = time_span

        self.period = period

        self.scale_min = scale_min
        self.scale_max = scale_max
        self.heterogeneity = heterogeneity

        self.prior_mean = (
            np.zeros(2)
            if prior_mean is None
            else np.asarray(prior_mean, dtype=np.float64)
        )

        self.prior_cov = (
            np.eye(2)
            if prior_cov is None
            else np.asarray(prior_cov, dtype=np.float64)
        )

        self.rng = np.random.default_rng(seed)
        self._validate_config()
        self.omega = 2 * np.pi / self.period

    # Sample from the normal prior
    def sample_prior(self, n: int) -> NDArray[np.float64]:
        return self.rng.multivariate_normal(
            mean=self.prior_mean,
            cov=self.prior_cov,
            size=n,
        )

    # This is the deterministic part of our simulator, which now supports batched parameters
    def signal(
        self,
        theta: NDArray[np.float64],
        times: NDArray[np.float64],
    ) -> NDArray[np.float64]:

        theta = np.asarray(theta)

        a = theta[..., 0, None]
        c = theta[..., 1, None]

        return (
            a * np.sin(self.omega * times)
            + c * np.cos(self.omega * times)
        )

    # Sample irregular observation times chronologically sorted
    def sample_times(self) -> NDArray[np.float64]:
        return np.sort(
            self.rng.uniform(
                low=0.0,
                high=self.time_span,
                size=self.n_observations,
            )
        )

    def sample_uncertainties(self) -> NDArray[np.float64]:

        log_scale = self.rng.uniform(
            np.log(self.scale_min),
            np.log(self.scale_max),
        )

        scale = np.exp(log_scale)

        u = self.rng.uniform(
            low=-1.0,
            high=1.0,
            size=self.n_observations,
        )

        return scale * np.exp(self.heterogeneity * u)


    # Sample t_i, sigma_i and call the simulator
    def simulate(
        self,
        theta: NDArray[np.float64],
    ) -> NDArray[np.float64]:

        times = self.sample_times()
        sigmas = self.sample_uncertainties()

        latent_signal = self.signal(theta, times)

        noise = self.rng.normal(
            loc=0.0,
            scale=sigmas,
        )

        magnitudes = latent_signal + noise

        # This follows ASTROMER's existing input convention
        return np.column_stack(
            (times, magnitudes, sigmas)
        )
        
    def log_prior(
        self,
        theta: NDArray[np.float64],
    ):
        return multivariate_normal.logpdf(
            theta,
            mean=self.prior_mean,
            cov=self.prior_cov,
        )
        
    # We have a closed form for this simple simulator
    def log_likelihood(
        self,
        theta: NDArray[np.float64],
        light_curve: NDArray[np.float64],
    ):

        # Check that input data is well defined
        light_curve = self._validate_curve(light_curve)
        times, magnitudes, sigmas = light_curve.T

        predicted = self.signal(theta, times)

        residuals = magnitudes - predicted

        log_probs = -0.5 * (
            (residuals / sigmas) ** 2
            + np.log(2 * np.pi)
            + 2 * np.log(sigmas)
        )

        return np.sum(log_probs, axis=-1)
    
    
    # The closed for posterior written in matrix equations, no need for MCMC or simulation
    def reference_posterior(
        self,
        light_curve: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        
        # Check that input data is well defined
        light_curve = self._validate_curve(light_curve)
        times, magnitudes, sigmas = light_curve.T

        # Design matrix: (L, 2)
        F = np.column_stack([
            np.sin(self.omega * times),
            np.cos(self.omega * times),
        ])

        # Measurement precisions: (L,)
        weights = 1.0 / sigmas**2

        # Prior precision: (2, 2)
        prior_precision = np.linalg.solve(
            self.prior_cov,
            np.eye(2),
        )

        # Posterior precision: (2, 2)
        posterior_precision = (
            prior_precision
            + F.T @ (weights[:, None] * F)
        )

        # Posterior covariance: (2, 2)
        posterior_cov = np.linalg.solve(
            posterior_precision,
            np.eye(2),
        )

        # Natural parameter: (2,)
        v = (
            prior_precision @ self.prior_mean
            + F.T @ (weights * magnitudes)
        )

        # Posterior mean: (2,)
        posterior_mean = np.linalg.solve(
            posterior_precision,
            v,
        )

        return posterior_mean, posterior_cov
    
    
    # Just checks for forbidden values to avoid infinities and NaNs
    def _validate_config(self) -> None:

        if (
            not isinstance(
                self.n_observations, (int, np.integer)
            )
            or self.n_observations <= 0
        ):
            raise ValueError(
                "n_observations must be a positive integer."
            )

        if (
            not np.isfinite(self.time_span)
            or self.time_span <= 0
        ):
            raise ValueError(
                "time_span must be finite and positive."
            )

        if (
            not np.isfinite(self.period)
            or self.period <= 0
        ):
            raise ValueError(
                "period must be finite and positive."
            )

        if not (
            np.isfinite(self.scale_min)
            and np.isfinite(self.scale_max)
            and 0 < self.scale_min <= self.scale_max
        ):
            raise ValueError(
                "Require 0 < scale_min <= scale_max."
            )

        if (
            not np.isfinite(self.heterogeneity)
            or self.heterogeneity < 0
        ):
            raise ValueError(
                "heterogeneity must be finite and nonnegative."
            )

        if self.prior_mean.shape != (2,):
            raise ValueError(
                "prior_mean must have shape (2,)."
            )

        if self.prior_cov.shape != (2, 2):
            raise ValueError(
                "prior_cov must have shape (2, 2)."
            )

        if not (
            np.all(np.isfinite(self.prior_mean))
            and np.all(np.isfinite(self.prior_cov))
        ):
            raise ValueError(
                "Prior parameters must be finite."
            )

        if not np.allclose(
            self.prior_cov,
            self.prior_cov.T,
        ):
            raise ValueError(
                "prior_cov must be symmetric."
            )

        try:
            np.linalg.cholesky(self.prior_cov)

        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "prior_cov must be positive definite."
            ) from exc
            
            
    @staticmethod
    def _validate_curve(
        light_curve: NDArray[np.float64],
    ) -> NDArray[np.float64]:

        curve = np.asarray(
            light_curve,
            dtype=np.float64,
        )

        if curve.ndim != 2 or curve.shape[1] != 3:
            raise ValueError(
                "Light curve must have shape (L, 3)."
            )

        if len(curve) == 0:
            raise ValueError(
                "Light curve cannot be empty."
            )

        if not np.all(np.isfinite(curve)):
            raise ValueError(
                "Light curve contains non-finite values."
            )

        if np.any(curve[:, 2] <= 0):
            raise ValueError(
                "Measurement uncertainties must be positive."
            )

        return curve