"""Extract window-level features using the original ASTROMER 2 source."""

from dataclasses import dataclass, fields
import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from typing import Literal, Protocol, Sequence

import numpy as np
import tensorflow as tf

from src.data import loaders
from src.data import preprocessing
from src.data import masking

from .model_utils import load_pretrained_model

Output = Literal["full", "pooled", "both"]


@dataclass(frozen=True)
class RepresentationBatch:
    """NumPy arrays indexed by window, with layers in initial-to-final order."""

    curve_ids: np.ndarray
    curve_index: np.ndarray
    valid_mask: np.ndarray
    uncertainties: np.ndarray
    means: np.ndarray
    layer_names: tuple[str, ...]
    provenance: dict
    full: np.ndarray | None
    pooled: np.ndarray | None

    def save(self, path: str | Path) -> Path:
        """Write a compressed NPZ readable with np.load(..., allow_pickle=False)."""
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError("The export path must end in .npz.")
        arrays = {field.name: getattr(self, field.name) for field in fields(self)}
        arrays["provenance"] = np.asarray(json.dumps(self.provenance, sort_keys=True))
        arrays = {name: value for name, value in arrays.items() if value is not None}
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
            temporary = Path(file.name)
        try:
            np.savez_compressed(temporary, **arrays)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path


class RepresentationExtractor(Protocol):
    """Downstream contract shared by the baseline and future encoders."""

    def extract(
        self, curves: Sequence[np.ndarray], *, curve_ids: Sequence[str] | None = None,
        output: Output = "pooled", batch_size: int = 16,
    ) -> RepresentationBatch: ...


class Astromer2Extractor:
    """Frozen baseline backed by a local checkout and a TensorFlow checkpoint."""

    def __init__(self, checkpoint: str | Path, *, restored=None,):

        checkpoint = (
            Path(checkpoint)
            .expanduser()
            .resolve()
        )

        artifacts = [
            checkpoint / "config.toml",
            checkpoint / "weights.index",
        ]

        shards = sorted(
            checkpoint.glob("weights.data-*")
        )

        if not shards or any(
            not file.is_file()
            for file in artifacts
        ):
            raise FileNotFoundError(
                f"Expected config.toml and TensorFlow "
                f"weights under {checkpoint}"
            )

        self._tf = tf
        self._loaders = loaders
        self._preprocessing = preprocessing
        self._masking = masking

        if restored is None:

            # Original P0 and M0 behavior.
            model, config = load_pretrained_model(checkpoint)

        else:

            # M1 and M2 require their specific architectures.
            import toml

            model = restored
            config = toml.load(checkpoint / "config.toml")

            if model.name not in ("M1", "M2"):
                raise ValueError(model.name)

        if config.get("arch") != "base":
            raise ValueError(
                "Expected the ASTROMER 2 base architecture."
            )

        model.trainable = False

        self._encoder = model.get_layer("encoder")

        self._window_size = config["window_size"]

        self._layers = (
            "initial",
            *(
                f"block_{i + 1}"
                for i in range(config["num_layers"])
            ),
        )

        hashes = {}

        for file in [*artifacts, *shards]:

            digest = hashlib.sha256()

            with file.open("rb") as stream:
                for chunk in iter(
                    lambda: stream.read(1024 * 1024),
                    b"",
                ):
                    digest.update(chunk)

            hashes[file.name] = digest.hexdigest()

        self._provenance = {
            "format_version": 1,
            "encoder": "astromer2",
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashes,
            "window_size": self._window_size,
            "windowing": "upstream sequential windows",
            "normalisation": "per-window centering",
            "pooling": "mean over valid observations",
            "artificial_masking": False,
            "uncertainty_conditioned": restored is not None,
        }

        if restored is not None:
            self._provenance["variant"] = model.name
        
    def _batches(self, curves, batch_size):
        def retain_uncertainties(window):
            window = window.copy()
            window["uncertainties"] = window["input"][:, 2]
            return window

        data = self._loaders.load_numpy(curves)
        # ! We pass True to avoid duplicating windows of size when extracting the embeddings
        # ! however this would randomly truncate light curves longer than 200 observations
        data = self._preprocessing.to_windows(data, window_size=self._window_size, sampling=True)
        data = data.map(retain_uncertainties).map(self._preprocessing.standardize)
        data, shapes = self._masking.mask_dataset(
            data, msk_frac=0.0, rnd_frac=0.0, same_frac=0.0, window_size=self._window_size
        )
        shapes["uncertainties"] = [self._window_size]
        return data.padded_batch(batch_size, padded_shapes=shapes).prefetch(self._tf.data.AUTOTUNE)

    def extract(
        self, curves: Sequence[np.ndarray], *, curve_ids: Sequence[str] | None = None,
        output: Output = "pooled", batch_size: int = 16,
    ) -> RepresentationBatch:
        """Encode (observations, 3) arrays ordered as time, magnitude, uncertainty.

        Returns one row per upstream window. curve_index maps rows to curve_ids.
        Full output is (windows, layers, positions, features). Pooled output is
        (windows, layers, features). Both include the initial embedding.
        """
        if output not in ("full", "pooled", "both"):
            raise ValueError("output must be 'full', 'pooled', or 'both'.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        data = []
        for i, curve in enumerate(curves):
            array = np.asarray(curve, dtype=np.float32)
            if array.ndim != 2 or array.shape[1] != 3 or len(array) < 5:
                raise ValueError(f"Curve {i} must have shape (N, 3) with N >= 5.")
            if not np.isfinite(array).all() or np.any(array[:, 2] < 0):
                raise ValueError(f"Curve {i} needs finite values and nonnegative uncertainties.")
            data.append(array[np.argsort(array[:, 0], kind="stable")])
        if not data:
            raise ValueError("Provide at least one light curve.")
        ids = np.asarray(list(range(len(data))) if curve_ids is None else curve_ids, dtype=str)
        if ids.shape != (len(data),):
            raise ValueError("Provide one curve ID per curve.")

        tf = self._tf
        indices, masks, uncertainties, means, full, pooled = [], [], [], [], [], []
        for batch in self._batches(data, batch_size):
            inputs, _ = self._loaders.format_inp_astromer(batch, aversion="base")
            if self._provenance["uncertainty_conditioned"]:

                # Recover raw, uncentred measurement uncertainties.
                inputs["uncertainties"] = (
                    batch["uncertainties"][..., None]
                )
                
            initial, _ = self._encoder.input_format(inputs)
            layers = [initial, *self._encoder(inputs, training=False, z_by_layer=True)]
            valid = inputs["mask_in"][..., 0] == 0
            indices.append(batch["lcid"].numpy().astype(np.int64))
            masks.append(valid.numpy())
            uncertainties.append(batch["uncertainties"].numpy())
            means.append(batch["mean_values"].numpy())
            if output != "pooled":
                full.append(tf.stack(layers, axis=1).numpy())
            if output != "full":
                mask = valid[..., None]
                counts = tf.reduce_sum(tf.cast(mask, layers[0].dtype), axis=1)
                averages = [tf.reduce_sum(tf.where(mask, layer, 0.0), axis=1) / counts
                            for layer in layers]
                pooled.append(tf.stack(averages, axis=1).numpy())

        return RepresentationBatch(
            curve_ids=ids, curve_index=np.concatenate(indices),
            valid_mask=np.concatenate(masks), uncertainties=np.concatenate(uncertainties),
            means=np.concatenate(means), layer_names=self._layers,
            provenance=dict(self._provenance),
            full=np.concatenate(full) if full else None,
            pooled=np.concatenate(pooled) if pooled else None,
        )

    def iter_final_layer(self, curves: np.ndarray, *, batch_size: int = 32):
        """Yield aligned final-layer batches for single-window curves.

        Positions are in stable timestamp order. Raw timestamps and
        uncertainties are checked against the encoder's input pipeline.
        """
        curves = np.asarray(curves, dtype=np.float32)
        if (curves.ndim != 3 or curves.shape[-1] != 3
                or not 5 <= curves.shape[1] <= self._window_size
                or not len(curves) or batch_size < 1):
            raise ValueError("Expected nonempty single-window curves and a positive batch size.")
        if not np.isfinite(curves).all() or np.any(curves[..., 2] <= 0):
            raise ValueError("Expected finite curves with positive uncertainties.")
        order = np.argsort(curves[..., 0], axis=1, kind="stable")
        sorted_curves = np.take_along_axis(curves, order[..., None], axis=1)

        @self._tf.function(reduce_retracing=True)
        def encode(inputs):
            return self._encoder(inputs, training=False)

        for batch in self._batches(sorted_curves, batch_size):
            inputs, _ = self._loaders.format_inp_astromer(batch, aversion="base")
            if self._provenance["uncertainty_conditioned"]:
                inputs["uncertainties"] = batch["uncertainties"][..., None]
            index = batch["lcid"].numpy().astype(np.int64)
            valid = inputs["mask_in"][..., 0].numpy() == 0
            times = inputs["times"][..., 0].numpy()
            sigmas = batch["uncertainties"].numpy()
            expected = sorted_curves[index]
            n = expected.shape[1]
            np.testing.assert_array_equal(valid, np.broadcast_to(
                np.arange(valid.shape[1]) < n, valid.shape
            ))
            means = batch["mean_values"].numpy()
            np.testing.assert_allclose(
                times[:, :n], expected[..., 0] - means[:, 0, None], atol=5e-5
            )
            np.testing.assert_array_equal(sigmas[:, :n], expected[..., 2])
            np.testing.assert_allclose(
                inputs["input"].numpy()[:, :n, 0],
                expected[..., 1] - means[:, 1, None], atol=5e-6,
            )
            # Preserve the source timestamps after verifying the encoder's alignment.
            absolute_time = np.zeros_like(times)
            absolute_time[:, :n] = expected[..., 0]
            yield index, valid, encode(inputs).numpy(), absolute_time, sigmas
