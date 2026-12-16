import tensorflow as tf

from src.layers.input import AddMSKToken
from src.models.astromer_1 import CustomModel, build_input

from .model_utils import load_pretrained_model
from .variants.bayesian_gating import BayesianGatedEncoder
from .variants.uncertainty_embedding import build_m1_encoder


def build_token_model(
    checkpoint_dir,
    *,
    variant: str,
    example_inputs=None,
):
    """Construct M0-T, M1 or M2 from the original pretrained checkpoint."""

    if variant not in ("M0-T", "M1", "M2"):
        raise ValueError("Expected M0-T, M1 or M2.")

    if variant == "M1" and example_inputs is None:
        raise ValueError(
            "M1 requires an example batch with uncertainties."
        )

    # Load an independent copy of P0.
    donor, config = load_pretrained_model(checkpoint_dir)

    if config["arch"] != "base" or config["no_msk_token"]:
        raise ValueError(
            "Expected the ASTROMER 2 base configuration "
            "with mask-token masking enabled."
        )

    window_size = config["window_size"]

    # Original ASTROMER inputs.
    raw_inputs = build_input(window_size)

    # Original learned mask-token implementation.
    token_layer = AddMSKToken(
        trainable=True,
        window_size=window_size,
        on=["input"],
        name="msk_token",
    )

    masked_inputs = token_layer(dict(raw_inputs))

    # Original pretrained encoder.
    encoder = donor.get_layer("encoder")

    if variant in ("M1", "M2"):

        uncertainties = tf.keras.Input(
            shape=(window_size, 1),
            name="uncertainties",
        )

        raw_inputs["uncertainties"] = uncertainties

        masked_inputs = {
            **masked_inputs,
            "uncertainties": uncertainties,
        }

        if variant == "M1":
            encoder = build_m1_encoder(source=encoder, example_inputs=example_inputs)
        else:
            encoder = BayesianGatedEncoder(source=encoder)

    # Original pretrained reconstruction decoder.
    decoder = donor.get_layer("regression")

    representations = encoder(masked_inputs)
    predictions = decoder(representations)

    # Original ASTROMER training and loss implementation.
    return CustomModel(
        inputs=raw_inputs,
        outputs=predictions,
        correct_loss=config["correct_loss"],
        loss_format=config["loss_format"],
        name=variant,
    )
