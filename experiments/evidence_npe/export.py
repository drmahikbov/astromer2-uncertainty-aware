"""Export one final transformer layer to a float16 memory-mapped array."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "my-notebooks/data/synthetic"


def export_split(extractor, source, destination, *, limit=None, batch_size=32):
    source = Path(source)
    destination = Path(destination)
    with source.open("rb") as file:
        source_hash = hashlib.file_digest(file, "sha256").hexdigest()
    provenance = dict(extractor._provenance, pooling=None, dtype="float16",
                      layer=extractor._layers[-1], source_sha256=source_hash,
                      limit=limit)
    # Cache identity depends on file contents, including the frozen checkpoint.
    manifest = json.loads(json.dumps(provenance))
    if destination.exists():
        if json.loads((destination / "provenance.json").read_text()) != manifest:
            raise ValueError(f"Existing export has different provenance: {destination}")
        return destination

    with np.load(source, allow_pickle=False) as raw:
        curves = raw["curves"][:limit]
        theta = raw["theta"][:limit].astype(np.float32)
    seen = np.zeros(len(curves), dtype=bool)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staging = Path(directory) / "split"
        staging.mkdir()
        start = monotonic()
        completed = 0
        for index, mask, embeddings, times, sigmas in extractor.iter_final_layer(
            curves, batch_size=batch_size
        ):
            if not seen.any():
                shape = (len(curves), *embeddings.shape[1:])
                stored = np.lib.format.open_memmap(
                    staging / "embeddings.npy", mode="w+", dtype=np.float16, shape=shape
                )
                observation = np.empty((*shape[:2], 2), dtype=np.float32)
                valid = np.empty(shape[:2], dtype=bool)
            if seen[index].any() or len(np.unique(index)) != len(index):
                raise ValueError("Duplicate curve in the encoder stream.")
            half = embeddings.astype(np.float16)
            if not np.isfinite(half).all():
                raise FloatingPointError("Nonfinite final-layer representation.")
            stored[index] = half
            observation[index] = np.stack((times, sigmas), axis=-1)
            valid[index] = mask
            seen[index] = True
            completed += len(index)
            if completed == batch_size * 10 or completed % (batch_size * 100) == 0 or completed == len(curves):
                print(f"{source.stem} {completed}/{len(curves)} in {monotonic()-start:.1f}s", flush=True)
        if not seen.all():
            raise ValueError("Missing curve from the encoder stream.")
        stored.flush()
        del stored
        np.savez(staging / "observations.npz", observations=observation, mask=valid, theta=theta)
        (staging / "provenance.json").write_text(json.dumps(manifest, indent=2))
        staging.rename(destination)
    return destination


def export_run(checkpoint, output, *, smoke=False, batch_size=32, restored=None):
    from lightcurve_npe.encoder.extractor import Astromer2Extractor

    extractor = Astromer2Extractor(checkpoint, restored=restored)
    for split in ("npe_train", "npe_val"):
        limit = (512 if split == "npe_train" else 320) if smoke else None
        path = export_split(extractor, RAW / f"{split}.npz", Path(output) / split,
                            limit=limit, batch_size=batch_size)
        print(f"Export ready at {path}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "my-notebooks/weights/finetuned/M0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    export_run(args.checkpoint, args.output, smoke=args.smoke, batch_size=args.batch_size)
