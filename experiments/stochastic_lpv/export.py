"""Export aligned pooled ASTROMER representations for stochastic LPV inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import toml

from lightcurve_npe.encoder.astromer_loader import get_synthetic_loader
from lightcurve_npe.encoder.extractor import Astromer2Extractor
from lightcurve_npe.encoder.token_model import build_token_model
from lightcurve_npe.simulators.datasets import load_dataset

from .finetune import VARIANTS
from .generate import save_split


SPLITS = ("npe_train", "npe_val", "test")


def restore_extractor(checkpoint, data_directory):
    experiment = toml.load(checkpoint / "experiment.toml")
    if not experiment["uncertainty_in_embedding"]:
        return Astromer2Extractor(checkpoint)

    window_size = toml.load(checkpoint / "config.toml")["window_size"]
    # Only the input shapes are needed to construct the uncertainty projection.
    example = data_directory / "encoder_val.npz"
    if not example.exists():
        example = data_directory / "npe_val.npz"
    with np.load(example, allow_pickle=False) as data:
        example_curves = data["curves"][:1]
    sample = get_synthetic_loader(
        example_curves, batch_size=1, window_size=window_size,
        probed_frac=0.0, include_uncertainties=True,
    )
    example_inputs, _ = next(iter(sample))
    model = build_token_model(
        experiment["source_checkpoint"], variant="M1", example_inputs=example_inputs,
    )
    model.load_weights(str(checkpoint / "weights")).assert_existing_objects_matched().expect_partial()
    return Astromer2Extractor(checkpoint, restored=model)


def export_split(extractor, source, destination, batch_size, limit, *, continuous=False):
    data = load_dataset(source)
    curves = data["curves"][:limit]
    theta = data["theta"][:limit]
    if continuous:
        if "theta_index" in data or "theta_grid" in data:
            raise ValueError("Expected continuous simulation pairs")
    else:
        theta_index = data["theta_index"][:limit]
        grid = data["theta_grid"]
        np.testing.assert_array_equal(grid[theta_index], theta)

    result = extractor.extract(curves, output="pooled", batch_size=batch_size)
    np.testing.assert_array_equal(result.curve_index, np.arange(len(curves)))
    np.testing.assert_allclose(result.uncertainties, curves[..., 2], rtol=1e-6, atol=1e-7)
    if result.pooled.shape != (len(curves), 7, 256) or not np.isfinite(result.pooled).all():
        raise ValueError(f"Invalid pooled representations for {source}")

    arrays = {
        "pooled": result.pooled,
        "means": result.means,
        "uncertainties": result.uncertainties,
        "curve_index": result.curve_index,
        "layer_names": np.asarray(result.layer_names),
        "provenance": np.asarray(json.dumps(result.provenance, sort_keys=True)),
        "source_dataset": np.asarray(str(source.resolve())),
        "theta": theta,
    }
    if not continuous:
        arrays.update(theta_index=theta_index, theta_grid=grid)
    if "reference_log_probs" in data:
        arrays["reference_log_probs"] = data["reference_log_probs"][:limit]
    save_split(destination, **arrays)
    print(f"Saved {len(curves):,} representations to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--data", type=Path, default=Path("my-notebooks/data/synthetic/stochastic_lpv_v1"))
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("my-notebooks/weights/finetuned/stochastic_lpv_v1"),
    )
    parser.add_argument("--output", type=Path, default=Path("representations/stochastic_lpv_v1"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--continuous", action="store_true",
                        help="Export continuous prior draws with the frozen stochastic encoders.")
    args = parser.parse_args()
    if args.continuous:
        from .continuous import DATA, NAME
        if args.data == parser.get_default("data"):
            args.data = DATA
        if args.output == parser.get_default("output"):
            args.output = Path("representations") / NAME
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    checkpoint = args.checkpoints / args.variant
    extractor = restore_extractor(checkpoint, args.data)

    output = args.output / args.variant
    output.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        source = args.data / f"{split}.npz"
        destination = output / source.name
        if destination.is_file():
            raise FileExistsError(f"Choose an output directory without {destination}")
        print(f"Extracting {args.variant} {split}", flush=True)
        export_split(extractor, source, destination, args.batch_size, args.limit,
                     continuous=args.continuous)


if __name__ == "__main__":
    main()
