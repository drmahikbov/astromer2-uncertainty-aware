"""Time ASTROMER fine-tuning on a fixed batch in a fresh process."""
import argparse
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lightcurve_npe.encoder.astromer_loader import get_synthetic_loader
from lightcurve_npe.simulators.datasets import load_dataset
from lightcurve_npe.encoder.model_utils import create_optimizer, load_pretrained_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "metal"))
    args = parser.parse_args()

    if args.device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    elif not tf.config.get_visible_devices("GPU"):
        raise SystemExit("TensorFlow did not register a Metal GPU.")

    print(f"TensorFlow {tf.__version__}, devices: {tf.config.get_visible_devices()}", flush=True)
    tf.keras.utils.set_random_seed(42)
    model, config = load_pretrained_model(ROOT / "weights/astromer_v2/macho")
    curves = load_dataset(ROOT / "my-notebooks/data/synthetic/finetune_train.npz")["curves"]
    batch_size = 32
    loader = get_synthetic_loader(
        curves=curves[:batch_size],
        batch_size=batch_size,
        window_size=config["window_size"],
        probed_frac=config["probed"],
        random_frac=config["rs"],
        same_frac=config["same"],
        shuffle=False,
        seed=42,
    )
    batch = next(iter(loader))
    model.compile(optimizer=create_optimizer(learning_rate=1e-5))
    train_step = tf.function(model.train_step)

    warmup_start = perf_counter()
    for _ in range(5):
        train_step(batch)["loss"].numpy()
    print(f"Five warm-up steps: {perf_counter() - warmup_start:.2f} s", flush=True)

    times = []
    for _ in range(20):
        start = perf_counter()
        loss = train_step(batch)["loss"].numpy()
        times.append(perf_counter() - start)
        tf.debugging.assert_all_finite(loss, "Training loss is nonfinite.")
    print(f"{args.device}: median {median(times)*1000:.1f} ms/step, "
          f"{batch_size / median(times):.1f} curves/s, final loss {loss:.6f}")


if __name__ == "__main__":
    main()
