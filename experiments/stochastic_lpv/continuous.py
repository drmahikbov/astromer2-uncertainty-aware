"""Continuous prior for the same two-mode stochastic LPV observation model."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from lightcurve_npe.simulators import stochastic_lpv
from lightcurve_npe.simulators.stochastic_lpv import StochasticLPVSimulator

from .generate import SPLIT_SIZES, save_split


NAME = "stochastic_lpv_continuous_v1"
DATA = Path("my-notebooks/data/synthetic") / NAME
SEED = 20261215
SPLITS = ("test", "npe_val", "npe_train")


def generate():
    """The continuous prior is independent uniform in log(P) and log(tau/P)."""
    config = StochasticLPVSimulator().config
    bounds = np.log([config.period_bounds, config.coherence_cycles_bounds])
    counts = {name: SPLIT_SIZES[name] for name in SPLITS}
    metadata = dict(
        simulator_sha256=sha256(Path(stochastic_lpv.__file__).read_bytes()).hexdigest(),
        config=asdict(config), prior="independent uniform log(P), log(tau/P)",
        parameter_names=["period_days", "coherence_days"], seed=SEED,
        split_order=SPLITS, counts=counts,
    )
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = DATA / "manifest.json"
    serialized = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    if manifest.exists():
        if manifest.read_text() != serialized:
            raise ValueError(f"Incompatible configuration in {manifest}")
    elif any(DATA.iterdir()):
        raise ValueError(f"Existing dataset without a manifest under {DATA}")
    else:
        manifest.write_text(serialized)
    for split, seed in zip(SPLITS, np.random.SeedSequence(SEED).spawn(len(SPLITS)), strict=True):
        path = DATA / f"{split}.npz"
        if path.exists():
            continue
        simulator = StochasticLPVSimulator(config, seed=seed)
        draws = simulator.rng.uniform(bounds[:, 0], bounds[:, 1], (counts[split], 2))
        period, cycles = np.exp(draws).T
        theta = np.column_stack((period, period * cycles))
        curves = simulator.simulate_batch(theta)
        save_split(path, curves=curves, theta=theta)
        print(f"Saved {len(theta):,} curves in {path}", flush=True)


if __name__ == "__main__":
    generate()
