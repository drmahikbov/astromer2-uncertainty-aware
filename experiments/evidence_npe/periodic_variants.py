"""Export frozen M1/M2 tokens and fit periodic pilots or full radius-bounded models."""

import argparse
import json
from pathlib import Path

import numpy as np

from .export import RAW, ROOT, export_run


def export_variant(variant, output, threads, *, full=False):
    import tensorflow as tf

    from lightcurve_npe.encoder.astromer_loader import get_synthetic_loader
    from lightcurve_npe.encoder.token_model import build_token_model

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(42)

    checkpoint = ROOT / "my-notebooks/weights/finetuned/periodic_v1" / variant / "seed_42"
    example = None
    if variant == "M1":
        with np.load(RAW / "npe_val.npz", allow_pickle=False) as data:
            curves = data["curves"][:1]
        dataset = get_synthetic_loader(curves, batch_size=1, probed_frac=0.0,
                                       include_uncertainties=True)
        example, _ = next(iter(dataset))
    model = build_token_model(ROOT / "weights/astromer_v2/macho",
                              variant=variant, example_inputs=example)
    model.load_weights(str(checkpoint / "weights")).assert_existing_objects_matched().expect_partial()
    export_run(checkpoint, output, smoke=not full, restored=model)
    splits = ("npe_val", "npe_train") if full else ("npe_val",)
    for split in splits:
        verify_pooled_parity(output / split, output.parents[1] / f"{split}.npz")


def verify_pooled_parity(final_layer, pooled_archive):
    tokens = np.load(final_layer / "embeddings.npy", mmap_mode="r")
    provenance = json.loads((final_layer / "provenance.json").read_text())
    with np.load(pooled_archive, allow_pickle=False) as cached:
        assert provenance["checkpoint_sha256"] == json.loads(str(cached["provenance"]))["checkpoint_sha256"]
        assert provenance["layer"] == cached["layer_names"][-1]
        rows = np.argsort(cached["curve_index"])[:len(tokens)]
        np.testing.assert_array_equal(cached["curve_index"][rows], np.arange(len(tokens)))
        expected = cached["pooled"][rows, -1]
    with np.load(final_layer / "observations.npz", allow_pickle=False) as observations:
        assert observations["mask"].all()
    pooled = tokens.mean(axis=1, dtype=np.float32)
    np.testing.assert_allclose(pooled, expected, atol=6e-4, rtol=6e-4)
    print(f"Verified {provenance['layer']} pooled parity against {pooled_archive}", flush=True)


def train_variant(output, checkpoint, threads, *, results=None):
    import torch

    from lightcurve_npe.posterior.evidence import RadiusBoundedEvidenceGaussianNPE
    from .run import EvidenceSplit, run, train_model

    torch.set_num_threads(threads)
    if results is not None:
        return run(output, checkpoint, results, radius_bounded=True)

    train = EvidenceSplit(output / "npe_train")
    val = EvidenceSplit(output / "npe_val")
    if (len(train.theta), len(val.theta)) != (512, 320):
        raise ValueError("Expected the matched 512-curve training and 320-curve validation pilots.")
    train_model(train, val, checkpoint, epochs=2, model_class=RadiusBoundedEvidenceGaussianNPE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "train"))
    parser.add_argument("variant", choices=("M1", "M2"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--full", action="store_true", help="Use the full 50,000-curve training split.")
    args = parser.parse_args()
    size = "full" if args.full else "smoke"
    output = Path("representations/periodic_v1") / args.variant / "evidence" / size
    checkpoint = Path("weights/npe/periodic_v1") / args.variant / "evidence_radius_bounded" / size / "model.pt"
    if args.stage == "export":
        export_variant(args.variant, output, args.threads, full=args.full)
    else:
        results = ROOT / "results/periodic_v1" / args.variant / "evidence_radius_bounded/full"
        train_variant(output, checkpoint, args.threads, results=results if args.full else None)
