"""Numerical reference for independent log-uniform period and coherence cycles.

Midpoint quadrature gives equal prior mass to each cell. The continuous log
density in (log P, log(tau/P)) follows from the cell log mass minus log area.
Only the reference calculation needs a C99 compiler and this fast likelihood.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import logsumexp

from lightcurve_npe.simulators.stochastic_lpv import StochasticLPVSimulator
from .generate import save_split


def _compile_likelihood(directory):
    library = Path(directory) / "lpv_likelihood.so"
    source = Path(__file__).with_name("lpv_likelihood.c")
    subprocess.run(
        ["cc", "-O3", "-std=c99", "-fPIC", "-shared", str(source), "-lm", "-o", str(library)],
        check=True,
    )
    function = ctypes.CDLL(str(library)).lpv_log_likelihood
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    size = ctypes.c_size_t
    function.argtypes = [array, size, array, size, array, size, array, array]
    function.restype = ctypes.c_int
    return function


def _midpoints(bounds, count):
    left, right = np.log(bounds)
    return np.exp(left + (np.arange(count) + 0.5) * (right - left) / count)


class Reference:
    def __init__(self, simulator, library_directory):
        self.simulator = simulator
        cfg = simulator.config
        self.constants = np.array([
            cfg.magnitude_mean, cfg.primary_rms, cfg.secondary_rms,
            cfg.secondary_period_ratio, cfg.secondary_coherence_ratio,
            cfg.background_rms, cfg.background_coherence,
        ], dtype=np.float64)
        self.function = _compile_likelihood(library_directory)

    def likelihood(self, curve, periods, cycles):
        curve = np.ascontiguousarray(self.simulator.validate_curve(curve), dtype=np.float64)
        periods = np.ascontiguousarray(periods, dtype=np.float64)
        cycles = np.ascontiguousarray(cycles, dtype=np.float64)
        if periods.ndim != 1 or cycles.ndim != 1 or not len(periods) or not len(cycles):
            raise ValueError("Expected nonempty one-dimensional quadrature axes")
        values = np.empty((len(periods), len(cycles)), dtype=np.float64)
        status = self.function(
            curve, len(curve), periods, len(periods), cycles, len(cycles), self.constants, values,
        )
        if status == 1:
            raise MemoryError("Could not allocate the oscillator basis")
        if status or not np.isfinite(values).all():
            raise FloatingPointError("Invalid Gaussian innovations likelihood")
        return values

    def verify_dense(self, curves):
        periods = np.array([20., 31.46, 78.3, 180.])
        cycles = np.array([0.7, 2.3, 8.0])
        grid = np.array([(p, p * c) for p in periods for c in cycles])
        errors = []
        for curve in curves:
            fast = self.likelihood(curve, periods, cycles).ravel()
            dense = np.array([self.simulator.log_likelihood(theta, curve) for theta in grid])
            np.testing.assert_allclose(fast, dense, rtol=1e-10, atol=1e-9)
            errors.append(np.max(np.abs(fast - dense)))
        return max(errors)

    def quadrature(self, curves, n_periods, n_cycles, threads):
        periods = _midpoints(self.simulator.config.period_bounds, n_periods)
        cycles = _midpoints(self.simulator.config.coherence_cycles_bounds, n_cycles)
        log_probs = np.empty((len(curves), n_periods, n_cycles))
        log_evidence = np.empty(len(curves))

        def integrate(row):
            values = self.likelihood(curves[row], periods, cycles)
            normalizer = logsumexp(values)
            log_probs[row] = values - normalizer
            log_evidence[row] = normalizer - np.log(values.size)

        with ThreadPoolExecutor(max_workers=threads) as pool:
            for done, _ in enumerate(pool.map(integrate, range(len(curves))), start=1):
                if done % 250 == 0 or done == len(curves):
                    print(f"{n_periods} × {n_cycles} quadrature: {done}/{len(curves)}", flush=True)
        return dict(periods=periods, cycles=cycles, log_probs=log_probs, log_evidence=log_evidence)


def compute(source, destination, count, n_periods, n_cycles, threads, check_count):
    with np.load(source, allow_pickle=False) as data:
        curves, theta = data["curves"][:count], data["theta"][:count]
    if len(curves) != count or theta.shape != (count, 2):
        raise ValueError("Requested sample exceeds the number of test curves")
    simulator = StochasticLPVSimulator()
    with TemporaryDirectory() as directory:
        reference = Reference(simulator, directory)
        max_error = reference.verify_dense(curves[:8])
        print(f"Maximum absolute likelihood error against dense Cholesky: {max_error:.3g}", flush=True)
        sampled = np.array([
            reference.likelihood(curve, [p], [tau / p])[0, 0]
            for curve, (p, tau) in zip(curves, theta, strict=True)
        ])
        result = reference.quadrature(curves, n_periods, n_cycles, threads)
        check_count = min(check_count, count)
        refined = reference.quadrature(curves[:check_count], 2 * n_periods, 2 * n_cycles, threads)
    coarse_probs = np.exp(result["log_probs"][:check_count])
    refined_probs = np.exp(refined["log_probs"]).reshape(check_count, n_periods, 2, n_cycles, 2)
    cell_tv = np.abs(coarse_probs - refined_probs.sum(axis=(2, 4))).sum(axis=(1, 2)) / 2
    evidence_error = np.abs(result["log_evidence"][:check_count] - refined["log_evidence"])
    print(f"Refinement total variation: mean {cell_tv.mean():.5g}, max {cell_tv.max():.5g}")
    print(f"Absolute log evidence change: mean {evidence_error.mean():.5g}, max {evidence_error.max():.5g}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_split(
        destination, **result, curve_index=np.arange(count), theta=theta,
        log_likelihood_true=sampled, max_dense_error=max_error,
        refinement_tv=cell_tv, refinement_log_evidence_error=evidence_error,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=Path("my-notebooks/data/synthetic/stochastic_lpv_continuous_v1/test.npz"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/stochastic_lpv_continuous_v1/reference.npz"))
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--periods", type=int, default=256)
    parser.add_argument("--cycles", type=int, default=48)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check-count", type=int, default=128)
    args = parser.parse_args()
    if min(args.count, args.periods, args.cycles, args.threads, args.check_count) < 1:
        parser.error("All counts must be positive")
    compute(args.source, args.output, args.count, args.periods, args.cycles, args.threads, args.check_count)
