import numpy as np
import tensorflow as tf

from src.data import preprocessing as pp

from src.data.loaders import (
    load_numpy,
    filter_fn,
    format_inp_astromer,
)

from src.data.masking import mask_dataset


def get_synthetic_loader(
    curves: np.ndarray,
    batch_size: int = 32,
    window_size: int = 200,
    probed_frac: float = 0.5,
    random_frac: float = 0.2,
    same_frac: float = 0.2,
    shuffle: bool = False,
    seed: int | None = None,
    include_uncertainties: bool = False,
) -> tf.data.Dataset:

    dataset = load_numpy(curves)

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=min(len(curves), 10_000),
            seed=seed,
        )

    dataset = dataset.filter(filter_fn)

    dataset = pp.to_windows(
        dataset,
        window_size=window_size,
        sampling=True,
    )

    # Preserve raw uncertainties after selecting the window.
    if include_uncertainties:

        def retain_uncertainties(window):
            window = window.copy()

            sigmas = window["input"][:, 2:3]

            tf.debugging.assert_all_finite(
                sigmas,
                "Measurement uncertainties must be finite.",
            )

            tf.debugging.assert_positive(
                sigmas,
                message="Measurement uncertainties must be positive.",
            )

            window["uncertainties"] = sigmas

            return window

        dataset = dataset.map(retain_uncertainties)

    dataset = dataset.map(pp.standardize)

    dataset, shapes = mask_dataset(
        dataset,
        msk_frac=probed_frac,
        rnd_frac=random_frac,
        same_frac=same_frac,
        window_size=window_size,
    )

    if include_uncertainties:
        shapes["uncertainties"] = [window_size, 1]

    dataset = dataset.padded_batch(
        batch_size,
        padded_shapes=shapes,
    )

    def format_batch(batch):
        inputs, targets = format_inp_astromer(
            batch,
            aversion="base",
        )

        if include_uncertainties:
            inputs["uncertainties"] = batch["uncertainties"]

        return inputs, targets

    dataset = dataset.map(
        format_batch,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    return dataset.prefetch(tf.data.AUTOTUNE)