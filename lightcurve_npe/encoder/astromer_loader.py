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
) -> tf.data.Dataset:

    # 1. Load raw NumPy light curves
    dataset = load_numpy(curves)

    # 2. Shuffle light curves
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=min(len(curves), 10_000),
            seed=seed,
        )

    # 3. Filter invalid short sequences
    dataset = dataset.filter(filter_fn)

    # 4. Create observation windows
    dataset = pp.to_windows(
        dataset,
        window_size=window_size,
        sampling=True,
    )

    # 5. Apply original mean centring
    dataset = dataset.map(pp.standardize)

    # 6. Apply original masking procedure
    dataset, shapes = mask_dataset(
        dataset,
        msk_frac=probed_frac,
        rnd_frac=random_frac,
        same_frac=same_frac,
        window_size=window_size,
    )

    # 7. Batch the observations
    dataset = dataset.padded_batch(
        batch_size,
        padded_shapes=shapes,
    )

    # 8. Construct model inputs and targets
    dataset = dataset.map(
        lambda batch: format_inp_astromer(
            batch,
            aversion="base",
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # 9. Prefetch subsequent batches
    return dataset.prefetch(tf.data.AUTOTUNE)