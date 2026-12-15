"""Run from the repository root with python -m experiments.periodic_sigma."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import toml

from lightcurve_npe.encoder.astromer_loader import get_synthetic_loader
from lightcurve_npe.encoder.model_utils import create_optimizer
from lightcurve_npe.encoder.token_model import build_token_model

P0 = Path("weights/astromer_v2/macho")
DATA = Path("my-notebooks/data/synthetic")
OUT = Path("my-notebooks/weights/finetuned/periodic_v1/M1-SIGMA/seed_42")
BATCH = 32
SEED = 42


def inverse_variance(x, y):
    # custom_rmse divides by probe count, so give probed weights mean one.
    mask = tf.cast(y["mask_out"], tf.float32)
    precision = tf.math.reciprocal(tf.square(x["uncertainties"]))
    count = tf.reduce_sum(mask, 1, keepdims=True)
    total = tf.reduce_sum(mask * precision, 1, keepdims=True)
    weights = precision * tf.math.divide_no_nan(count, total)
    return x, dict(y, w_error=weights)


class Scores(tf.keras.callbacks.Callback):
    def __init__(self, validation, ntrain, nval):
        super().__init__()
        self.validation = validation
        self.ntrain = ntrain
        self.nval = nval

    @tf.function(reduce_retracing=True)
    def errors(self, x, y):
        residual = tf.square(self.model(x, training=False) - y["target"])
        mask = y["mask_out"]
        selected = residual * mask
        count = tf.reduce_sum(mask, 1)
        return tf.stack([
            tf.math.divide_no_nan(tf.reduce_sum(values, 1), count)
            for values in (selected * y["w_error"], selected)
        ])

    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.monotonic()
        self.sse = 0.

    def on_train_batch_end(self, batch, logs=None):
        loss = float(logs["loss"])
        if not np.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        self.sse += BATCH * loss**2
        if batch + 1 in (5, 25, 100, 300, 625):
            print(f"Batch {batch+1} elapsed {time.monotonic()-self.start:.2f}s loss {loss:.6f}")

    def on_epoch_end(self, epoch, logs=None):
        scores = np.concatenate([self.errors(x, y).numpy() for x, y in self.validation], axis=1)
        assert scores.shape == (2, self.nval, 1) and np.isfinite(scores).all()
        weighted, ordinary = np.sqrt(scores.mean(dtype=np.float64, axis=(1, 2)))
        logs.update(loss=np.sqrt(self.sse/self.ntrain), val_loss=weighted,
                    val_split_rmse=ordinary, seconds=time.monotonic()-self.start)
        # The base model's remaining metrics describe only the final batch.
        logs.pop("rmse", None)
        logs.pop("r_square", None)


def main():
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    config = toml.load(P0 / "config.toml")
    assert config["loss_format"] == "rmse" and config["window_size"] == 200
    info = dict(variant="M1-SIGMA", simulator_id="periodic_v1", seed=SEED,
                parent_checkpoint="P0", pretrained_checkpoint=str(P0.resolve()),
                learned_mask_token=True, uncertainty_embedding=True, sigma_reference=1.,
                loss="per_curve_normalized_inverse_variance_rmse",
                selection_monitor="val_loss", batch_size=BATCH, learning_rate=1e-5,
                max_epochs=30, patience=5, training_samples=20000, validation_samples=2000)

    def split(name, size, shuffle):
        path = DATA / f"finetune_{name}.npz"
        info[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as data:
            curves = data["curves"].astype(np.float32)
            assert data["theta"].shape == (size, 2)
        assert curves.shape == (size, 200, 3)
        assert np.isfinite(curves).all() and (curves[:, :, 2] > 0).all()
        ds = get_synthetic_loader(curves, batch_size=BATCH, window_size=200,
            probed_frac=config["probed"], random_frac=config["rs"], same_frac=config["same"],
            include_uncertainties=True, shuffle=shuffle, seed=SEED)
        ds = ds.map(inverse_variance).apply(tf.data.experimental.assert_cardinality(
            (size + BATCH - 1) // BATCH))
        return ds.prefetch(2) if shuffle else ds.cache()

    train = split("train", info["training_samples"], True)
    val = split("val", info["validation_samples"], False)
    for i, (x, y) in enumerate(val):
        if i == 0:
            example = x
        m = y["mask_out"].numpy()
        p = x["uncertainties"].numpy().astype(float)**-2
        np.testing.assert_allclose(y["w_error"].numpy()/m.sum(1, keepdims=True),
                                   p/(p*m).sum(1, keepdims=True), rtol=1e-5)
    model = build_token_model(P0, variant="M1", example_inputs=example)
    assert model.count_params() == 3953666
    model.correct_loss = True
    model.compile(optimizer=create_optimizer(info["learning_rate"]))
    OUT.mkdir(exist_ok=False, parents=True)
    (OUT/"config.toml").write_text(toml.dumps(dict(config, correct_loss=True)))
    (OUT/"experiment.toml").write_text(toml.dumps(info))
    print(info)
    history = model.fit(train, epochs=info["max_epochs"], verbose=2, callbacks=[
        Scores(val, info["training_samples"], info["validation_samples"]),
        tf.keras.callbacks.ModelCheckpoint(str(OUT/"weights"), monitor="val_loss",
            save_weights_only=True, save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=info["patience"]),
        tf.keras.callbacks.CSVLogger(str(OUT/"training_history.csv")),
    ]).history
    best = int(np.argmin(history["val_loss"]))
    model.load_weights(str(OUT/"weights")).assert_existing_objects_matched()
    info["completed_epochs"] = len(history["val_loss"])
    (OUT/"experiment.toml").write_text(toml.dumps(info))
    summary = dict(completed_epochs=info["completed_epochs"], best_epoch=best+1,
                   weighted_rmse=history["val_loss"][best], rmse=history["val_split_rmse"][best])
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
