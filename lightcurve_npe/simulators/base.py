"""Common interface for simulation-based inference."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class BaseSimulator(ABC):

    parameter_names: tuple[str, ...]

    @property
    def parameter_dim(self) -> int:
        return len(self.parameter_names)

    # Mandatory methods

    @abstractmethod
    def sample_prior(self, n: int) -> NDArray:
        """Sample n parameter vectors from the prior."""
        ...

    @abstractmethod
    def simulate(self, theta: NDArray) -> NDArray:
        """Generate one light curve of shape (L, 3)."""
        ...

    # Optional methods

    def log_prior(self, theta: NDArray):
        """Evaluate the log prior density, if available."""
        raise NotImplementedError(
            "Prior density is not available for this simulator."
        )

    def log_likelihood(
        self,
        theta: NDArray,
        light_curve: NDArray,
    ):
        """Evaluate the log likelihood, if tractable."""
        raise NotImplementedError(
            "Likelihood is not available for this simulator."
        )

    def reference_posterior(self, light_curve: NDArray):
        """Compute a reference posterior, if available."""
        raise NotImplementedError(
            "Reference posterior is not available for this simulator."
        )

    @staticmethod
    def validate_curve(light_curve: NDArray) -> NDArray:

        curve = np.asarray(
            light_curve,
            dtype=np.float64,
        )

        if curve.ndim != 2 or curve.shape[1] != 3:
            raise ValueError(
                "Expected light curve of shape (L, 3)."
            )

        if len(curve) == 0:
            raise ValueError("Empty light curve.")

        if not np.isfinite(curve).all():
            raise ValueError("Non-finite observations.")

        if np.any(curve[:, 2] <= 0):
            raise ValueError(
                "Uncertainties must be strictly positive."
            )

        if np.any(np.diff(curve[:, 0]) < 0):
            raise ValueError(
                "Timestamps must be sorted."
            )

        return curve