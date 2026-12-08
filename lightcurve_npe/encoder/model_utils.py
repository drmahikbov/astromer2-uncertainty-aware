from pathlib import Path

import tensorflow as tf
import toml

from presentation.pipelines.steps.model_design import (
    build_model,
)


def load_pretrained_model(checkpoint_dir: str | Path):

    checkpoint_dir = Path(checkpoint_dir)

    config = toml.load(
        checkpoint_dir / "config.toml"
    )

    model = build_model(config)

    restore = model.load_weights(
        str(checkpoint_dir / "weights")
    )

    restore.assert_existing_objects_matched()
    restore.expect_partial()

    return model, config


def create_optimizer(
    learning_rate: float = 1e-5,
) -> tf.keras.optimizers.Adam:

    return tf.keras.optimizers.Adam(
        learning_rate=learning_rate,
        beta_1=0.9,
        beta_2=0.98,
        epsilon=1e-9,
        name="astromer_optimizer",
    )