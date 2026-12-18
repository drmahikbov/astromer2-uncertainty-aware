"""Versioned dataset generation for the simulator registry.

Usage (from the repository root)::

    # tiny end-to-end check, written to my-notebooks/data/synthetic/harmonic_v1_smoke/
    python -m lightcurve_npe.simulators.generate harmonic_v1 --smoke

    # full splits, written to my-notebooks/data/synthetic/harmonic_v1/
    python -m lightcurve_npe.simulators.generate harmonic_v1 --workers 4

``periodic_v1`` is not generated here: notebook 02 remains the canonical way to
(re)produce the baseline splits in ``my-notebooks/data/synthetic/``.

Seeding: the master ``SeedSequence(seed)`` is spawned once per split (in the
order of ``SPLIT_SIZES``) and each split is spawned again per block of
``block_size`` curves. The output therefore does not depend on ``--workers``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from .datasets import save_dataset
from .harmonic import HarmonicPeriodSimulator
from .periodic import PeriodicSimulator

SIMULATORS = {
    "periodic_v1": PeriodicSimulator,
    "harmonic_v1": HarmonicPeriodSimulator,
}

ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_DIR = ROOT / "my-notebooks" / "data" / "synthetic"

# Same split names and sizes as notebook 02, plus debug.
SPLIT_SIZES = {
    "debug": 100,
    "finetune_train": 20_000,
    "finetune_val": 2_000,
    "npe_train": 50_000,
    "npe_val": 5_000,
    "test": 5_000,
}
SMOKE_SIZES = {name: 8 for name in SPLIT_SIZES}
# Enough to run the NPE notebooks (13-15) end to end in well under an hour
# on a laptop CPU; written to <simulator_id>_pilot/. No finetune splits.
PILOT_SIZES = {"debug": 100, "npe_train": 5_000, "npe_val": 1_000, "test": 1_000}

# Reference samples are only needed where the NPE is evaluated.
REFERENCE_SAMPLES = {
    "debug": 512,
    "finetune_train": 0,
    "finetune_val": 0,
    "npe_train": 0,
    "npe_val": 512,
    "test": 512,
}

DEFAULT_SEED = 20261214


def dataset_dir(simulator_id: str) -> Path:
    """Baseline splits live directly in synthetic/, new simulators in a subdirectory."""
    return SYNTHETIC_DIR if simulator_id == "periodic_v1" else SYNTHETIC_DIR / simulator_id


def make_simulator(simulator_id: str, seed=None, **config):
    try:
        return SIMULATORS[simulator_id](seed=seed, **config)
    except KeyError:
        raise ValueError(f"Unknown simulator {simulator_id!r}; known: {sorted(SIMULATORS)}") from None


def _block(args):
    simulator_id, config, seed, size, n_ref = args
    sim = make_simulator(simulator_id, seed=seed, **config)
    return sim.generate_dataset(size, n_reference_samples=n_ref)


METADATA_KEYS = ("simulator_id", "parameter_names", "config_json")


def _concatenate(blocks: list[dict]) -> dict:
    """Stack per-curve arrays; metadata (identical up to seed entropy) is kept once."""
    return {
        key: value if key in METADATA_KEYS else np.concatenate([b[key] for b in blocks])
        for key, value in blocks[0].items()
    }


def generate_split(simulator_id: str, size: int, seed: np.random.SeedSequence,
                   n_reference_samples: int = 0, block_size: int = 1000,
                   workers: int = 1, config: dict | None = None) -> dict:
    config = config or {}
    sizes = [min(block_size, size - s) for s in range(0, size, block_size)]
    # Equivalent to a fresh seed.spawn(len(sizes)), but without mutating `seed`
    # (SeedSequence.spawn advances the parent, so repeated calls would differ).
    children = [
        np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, i),
                               pool_size=seed.pool_size)
        for i in range(len(sizes))
    ]
    jobs = [(simulator_id, config, child, n, n_reference_samples)
            for child, n in zip(children, sizes)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            blocks = list(pool.map(_block, jobs))
    else:
        blocks = [_block(job) for job in jobs]
    data = _concatenate(blocks)
    # Record the split-level seed rather than the first block's.
    cfg = json.loads(str(data["config_json"]))
    cfg["seed_entropy"] = str(seed.entropy)
    cfg["seed_spawn_key"] = list(seed.spawn_key)
    cfg["block_size"] = block_size
    data["config_json"] = np.asarray(json.dumps(cfg, sort_keys=True))
    return data


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def generate_splits(simulator_id: str, out_dir: Path | None = None, sizes: dict | None = None,
                    seed: int = DEFAULT_SEED, workers: int = 1, block_size: int = 1000,
                    reference_samples: dict | None = None, overwrite: bool = False,
                    config: dict | None = None, only: list | None = None) -> Path:
    """Generate the splits in ``sizes``; with ``only``, just those splits.

    Seeds are spawned for every split in ``sizes`` in order, so a split gets the same
    curves whether it is generated alone (``only``) or together with the others.
    """
    if simulator_id == "periodic_v1":
        raise ValueError("Generate periodic_v1 with notebook 02 to keep the baseline intact.")
    out_dir = Path(out_dir) if out_dir is not None else dataset_dir(simulator_id)
    sizes = SPLIT_SIZES if sizes is None else sizes
    reference_samples = REFERENCE_SAMPLES if reference_samples is None else reference_samples

    if only is not None:
        unknown = set(only) - set(sizes)
        if unknown:
            raise ValueError(f"unknown splits {sorted(unknown)}; choose from {list(sizes)}")
    selected = [name for name in sizes if only is None or name in only]
    existing = [out_dir / f"{name}.npz" for name in selected if (out_dir / f"{name}.npz").exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {[str(p) for p in existing]}")
    out_dir.mkdir(parents=True, exist_ok=True)

    master = np.random.SeedSequence(seed)
    manifest = {
        "simulator_id": simulator_id,
        "master_seed": seed,
        "block_size": block_size,
        "git_commit": _git_commit(),
        "config_overrides": config or {},
        "simulator_config": make_simulator(simulator_id, seed=0, **(config or {})).config(),
        "splits": {},
    }
    for (name, size), child in zip(sizes.items(), master.spawn(len(sizes))):
        if name not in selected:
            continue
        t0 = time.time()
        data = generate_split(simulator_id, size, child, reference_samples.get(name, 0),
                              block_size, workers, config)
        save_dataset(data, out_dir / f"{name}.npz")
        manifest["splits"][name] = {
            "size": size,
            "spawn_key": list(child.spawn_key),
            "n_reference_samples": reference_samples.get(name, 0),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"{simulator_id}/{name}: {size} curves in {time.time() - t0:.1f}s", flush=True)
    manifest["simulator_config"].pop("seed_entropy", None)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return out_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("simulator_id", choices=sorted(set(SIMULATORS) - {"periodic_v1"}))
    size_group = parser.add_mutually_exclusive_group()
    size_group.add_argument("--smoke", action="store_true", help="8 curves per split, *_smoke dir")
    size_group.add_argument("--pilot", action="store_true",
                            help="5k/1k/1k NPE splits, no finetune splits, *_pilot dir")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--splits", nargs="+", default=None,
                        help="generate only these splits, e.g. npe_train npe_val test (same seeds as a full run)")
    args = parser.parse_args(argv)

    out, sizes, block_size = args.out, None, args.block_size
    if args.smoke:
        sizes, block_size = SMOKE_SIZES, 4
        out = out or SYNTHETIC_DIR / f"{args.simulator_id}_smoke"
    elif args.pilot:
        sizes, block_size = PILOT_SIZES, min(args.block_size, 250)
        out = out or SYNTHETIC_DIR / f"{args.simulator_id}_pilot"
    generate_splits(
        args.simulator_id, out_dir=out, sizes=sizes, seed=args.seed, workers=args.workers,
        block_size=block_size, overwrite=args.overwrite, only=args.splits,
    )


if __name__ == "__main__":
    main()
