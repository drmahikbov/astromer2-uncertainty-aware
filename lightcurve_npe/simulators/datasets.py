import numpy as np

from .base import BaseSimulator


def generate_dataset(
    simulator: BaseSimulator,
    n_samples: int,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Simulate a split.

    Simulators with a non-Gaussian reference posterior (e.g. ``harmonic_v1``)
    define their own ``generate_dataset`` with extra reference arrays; keyword
    arguments such as ``n_reference_samples`` are forwarded to it. Otherwise
    the original ``periodic_v1`` path below is used unchanged, so baseline
    splits are reproduced exactly.
    """

    if hasattr(simulator, "generate_dataset"):
        return simulator.generate_dataset(n_samples, **kwargs)

    if kwargs:
        raise TypeError(
            f"Unexpected arguments for {type(simulator).__name__}: {sorted(kwargs)}"
        )

    if n_samples <= 0:
        raise ValueError(
            "n_samples must be positive."
        )

    L = simulator.n_observations
    p = simulator.parameter_dim

    theta = simulator.sample_prior(n_samples)

    curves = np.empty(
        (n_samples, L, 3),
        dtype=np.float64,
    )

    posterior_means = np.empty(
        (n_samples, p),
        dtype=np.float64,
    )

    posterior_covs = np.empty(
        (n_samples, p, p),
        dtype=np.float64,
    )

    for j in range(n_samples):

        curve = simulator.simulate(theta[j])

        mu, cov = simulator.reference_posterior(
            curve
        )

        curves[j] = curve
        posterior_means[j] = mu
        posterior_covs[j] = cov

    return {
        "curves": curves,
        "theta": theta,
        "posterior_means": posterior_means,
        "posterior_covs": posterior_covs,
    }
    
    
from pathlib import Path


def save_dataset(
    dataset: dict[str, np.ndarray],
    path: str | Path,
) -> None:

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        path,
        **dataset,
    )


def load_dataset(
    path: str | Path,
) -> dict[str, np.ndarray]:

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        return {
            key: data[key]
            for key in data.files
        }