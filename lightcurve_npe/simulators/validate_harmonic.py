"""Validation report for the ``harmonic_v1`` reference posterior.

    python -m lightcurve_npe.simulators.validate_harmonic --n-curves 400

1. Grid convergence: default grid vs ``GridSettings.refined()`` on every curve.
2. Simulation-based calibration (SBC): if the reference posterior is exact,
   the rank of theta* among reference samples is uniform for every parameter
   (chi-square test on 16 rank bins), and so is the rank of the joint
   log-density (a test sensitive to multimodal mass allocation).
3. Entropy consistency: grid entropy vs Monte Carlo -E[log p(theta | X)]
   using the exact closed-form likelihood and the grid evidence.
4. Difficulty mix of the prior (multimodality, mass near the truth).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import chi2

from .harmonic import HarmonicPeriodSimulator
from .harmonic_checks import compare_posteriors


def run(n_curves: int = 400, n_samples: int = 255, seed: int = 12345, bins: int = 16) -> dict:
    sim = HarmonicPeriodSimulator(seed=seed)
    theta = sim.sample_prior(n_curves)
    p_dim = sim.parameter_dim
    ranks = np.empty((n_curves, p_dim + 1), dtype=int)
    conv, ent, mix = [], [], []
    t0 = time.time()
    for j in range(n_curves):
        curve, info = sim.simulate_with_info(theta[j])
        post = sim.reference_posterior(curve)
        conv.append(compare_posteriors(post, sim.reference_posterior(curve, grid=sim.grid.refined())))

        samples = post.sample(n_samples, sim.reference_rng)
        ranks[j, :p_dim] = (samples < theta[j]).sum(axis=0)
        logp_s = sim.reference_log_density(samples, curve, post.log_evidence)
        logp_t = sim.reference_log_density(theta[j], curve, post.log_evidence)
        ranks[j, p_dim] = (logp_s < logp_t).sum()
        ent.append((post.entropy, -logp_s.mean(), logp_s.std() / np.sqrt(n_samples)))

        near = np.abs(-np.log(post.freqs) - theta[j, 0]) < 0.01
        mix.append((info["schedule_kind"], post.n_modes(), post.weights[near].sum(),
                    post.gaussian_kl_floor))

    # SBC: ranks in {0..n_samples}; n_samples + 1 must be divisible by bins.
    edges = np.linspace(0, n_samples + 1, bins + 1)
    names = list(sim.parameter_names) + ["joint_log_density"]
    sbc = {}
    for i, name in enumerate(names):
        counts, _ = np.histogram(ranks[:, i], bins=edges)
        expected = n_curves / bins
        stat = float(np.sum((counts - expected) ** 2 / expected))
        sbc[name] = {"chi2": stat, "p_value": float(chi2.sf(stat, bins - 1)),
                     "counts": counts.tolist()}

    ent = np.array(ent)
    z = (ent[:, 0] - ent[:, 1]) / ent[:, 2]
    mix = np.array(mix)
    keys = conv[0].keys()
    return {
        "n_curves": n_curves, "n_samples": n_samples, "seconds": time.time() - t0,
        "convergence_max": {k: float(max(c[k] for c in conv)) for k in keys},
        "convergence_p99": {k: float(np.percentile([c[k] for c in conv], 99)) for k in keys},
        "sbc": sbc,
        "entropy_mc_z": {"mean": float(z.mean()), "max_abs": float(np.abs(z).max()),
                         "frac_abs_gt_3": float(np.mean(np.abs(z) > 3))},
        "difficulty": {
            "frac_nightly": float(mix[:, 0].mean()),
            "frac_multimodal": float(np.mean(mix[:, 1] >= 2)),
            "frac_mass_near_truth_gt_0.99": float(np.mean(mix[:, 2] > 0.99)),
            "frac_mass_near_truth_lt_0.5": float(np.mean(mix[:, 2] < 0.5)),
            "frac_gaussian_kl_floor_gt_1": float(np.mean(mix[:, 3] > 1)),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n-curves", type=int, default=400)
    parser.add_argument("--n-samples", type=int, default=255)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args(argv)
    r = run(args.n_curves, args.n_samples, args.seed)

    print(f"{r['n_curves']} curves, {r['n_samples']} reference samples each, {r['seconds']:.0f}s")
    print("Grid convergence (default vs refined), max | 99th percentile over curves:")
    for k in r["convergence_max"]:
        print(f"  {k:16s} {r['convergence_max'][k]:.2e} | {r['convergence_p99'][k]:.2e}")
    print("SBC rank uniformity (chi2, 15 dof):")
    for k, v in r["sbc"].items():
        print(f"  {k:18s} chi2 {v['chi2']:6.1f}  p {v['p_value']:.3f}")
    e = r["entropy_mc_z"]
    print(f"Entropy grid vs MC: mean z {e['mean']:+.2f}, max |z| {e['max_abs']:.2f}, "
          f"frac |z|>3 {e['frac_abs_gt_3']:.3f}")
    print("Difficulty mix:", {k: round(v, 3) for k, v in r["difficulty"].items()})


if __name__ == "__main__":
    main()
