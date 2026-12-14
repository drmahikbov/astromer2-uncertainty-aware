"""M1 — ASTROMER 2 with uncertainty-aware input embeddings."""

import tensorflow as tf

from src.layers.encoders import Encoder


class UncertaintyEmbeddingEncoder(Encoder):
    """Extend ASTROMER embeddings with logarithmic uncertainties."""

    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        # The w_sigma
        self.sigma_projection = tf.keras.layers.Dense(
            units=self.pe_dim,
            use_bias=False,
            kernel_initializer="zeros",
            name="sigma_projection",
        )

    def input_format(self, inputs):

        # Original ASTROMER embedding
        h0, window_size = super().input_format(inputs)

        # Raw measurement standard deviations
        sigma = tf.cast(
            inputs["uncertainties"],
            h0.dtype,
        )

        # Zero is reserved for padding by our data loader.
        # The reference uncertainty is one magnitude.
        safe_sigma = tf.where(
            sigma == 0,
            tf.ones_like(sigma),
            sigma,
        )

        log_sigma = tf.math.log(safe_sigma)

        # Learned uncertainty embedding
        uncertainty_embedding = self.sigma_projection(
            log_sigma
        )

        # Extended initial representation
        h0 = h0 + uncertainty_embedding

        return h0, window_size
    
    
def build_m1_encoder(
    source: Encoder,
    example_inputs: dict[str, tf.Tensor],
) -> UncertaintyEmbeddingEncoder:
    """Create an independent M1 encoder initialized from P0."""

    encoder = UncertaintyEmbeddingEncoder(
        window_size=source.window_size,
        num_layers=source.num_layers,
        num_heads=source.num_heads,
        head_dim=source.head_dim,
        mixer_size=source.mixer_size,
        dropout=source.dropout,
        pe_base=source.pe_base,
        pe_dim=source.pe_dim,
        pe_c=source.pe_c,
        m_alpha=source.m_alpha,
        mask_format=source.mask_format,
        use_leak=source.use_leak,
        temperature=source.temp,
        name="encoder",
    )

    # Instantiate all TensorFlow variables.
    encoder(
        example_inputs,
        training=False,
    )

    # Transfer the original magnitude projection.
    encoder.inp_transform.set_weights(
        source.inp_transform.get_weights()
    )

    # Transfer the six pretrained transformer blocks.
    for old_block, new_block in zip(
        source.enc_layers,
        encoder.enc_layers,
        strict=True,
    ):

        new_block.set_weights(
            old_block.get_weights()
        )

    return encoder