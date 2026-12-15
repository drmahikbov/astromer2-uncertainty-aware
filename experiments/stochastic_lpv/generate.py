"""Generate reproducible LPV splits with the repository simulator."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from lightcurve_npe.simulators import stochastic_lpv
from lightcurve_npe.simulators.stochastic_lpv import StochasticLPVSimulator


SPLIT_SIZES = {
    "encoder_train": 20_000,
    "encoder_val": 2_000,
    "npe_train": 50_000,
    "npe_val": 5_000,
    "test": 5_000,
}
REFERENCE_SPLITS = {"npe_val", "test"}
MASTER_SEED = 20261214


def save_split(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def generate(output, splits, limit=None):
    output.mkdir(parents=True, exist_ok=True)
    children = np.random.SeedSequence(MASTER_SEED).spawn(len(SPLIT_SIZES))
    counts = {name: min(n, limit) if limit else n for name, n in SPLIT_SIZES.items()}
    manifest = output / "manifest.json"
    metadata = {
        "simulator": "lightcurve_npe.simulators.stochastic_lpv.StochasticLPVSimulator",
        "simulator_sha256": sha256(Path(stochastic_lpv.__file__).read_bytes()).hexdigest(),
        "seed": MASTER_SEED,
        "splits": counts,
        "config": asdict(StochasticLPVSimulator().config),
    }
    # The manifest ties every independently materialized split to the same run.
    serialized = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    if manifest.exists():
        if manifest.read_text() != serialized:
            raise ValueError(f"Conflicting simulator configuration in {manifest}")
    elif any(output.iterdir()):
        raise ValueError(f"Expected an empty output directory or a matching manifest: {output}")
    else:
        manifest.write_text(serialized)

    for (name, count), seed in zip(counts.items(), children, strict=True):
        if name not in splits:
            continue
        simulator = StochasticLPVSimulator(seed=seed)
        path = output / f"{name}.npz"
        if path.exists():
            print(f"Found {path}", flush=True)
            continue
        grid = simulator.theta_grid
        indices = simulator.rng.integers(len(grid), size=count)
        theta = grid[indices]
        curves = simulator.simulate_batch(theta)
        columns = dict(curves=curves, theta=theta, theta_index=indices, theta_grid=grid)
        if name in REFERENCE_SPLITS:
            columns["reference_log_probs"] = simulator.reference_log_probs(curves)
            exact_nll = -columns["reference_log_probs"][np.arange(count), indices].mean()
            print(f"{name} exact NLL {exact_nll:.6f} nats", flush=True)
        save_split(path, **columns)
        print(f"Saved {count:,} curves to {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("my-notebooks/data/synthetic/stochastic_lpv_v1"),
    )
    parser.add_argument("--splits", nargs="+", choices=SPLIT_SIZES, default=list(SPLIT_SIZES))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    generate(args.output, args.splits, args.limit)
