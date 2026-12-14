import tensorflow as tf
import math

from src.layers.attention import (
    scaled_dot_product_attention,
)

def value_gates(
    sigma: tf.Tensor,
    log_tau: tf.Tensor,
) -> tf.Tensor:

    sigma = sigma[:, None, :, :]

    inv_tau = tf.exp(-log_tau)[None, :, None, None]

    return tf.math.reciprocal(
        1.0 + tf.square(sigma * inv_tau)
    )
    
    
def _gated_attention(
    att,
    x,
    mask,
    gates,
):
    batch_size = tf.shape(x)[0]

    # Original pretrained linear projections
    q = att.wq(x)
    k = att.wk(x)
    v = att.wv(x)

    # Original head splitting
    q = att.split_heads(q, batch_size, name="Q")
    k = att.split_heads(k, batch_size, name="K")
    v = att.split_heads(v, batch_size, name="V")

    # M2 — Bayesian value gating
    v = v * tf.cast(gates, v.dtype)

    # Original ASTROMER attention mechanism
    z, attention_weights, qk_values = (
        scaled_dot_product_attention(
            q,
            k,
            v,
            mask=mask,
            m_alpha=att.m_alpha,
            mask_format=att.mask_format,
            temperature=att.temp,
        )
    )

    # Merge attention heads
    z = tf.transpose(
        z,
        perm=[0, 2, 1, 3],
    )

    z = tf.reshape(
        z,
        (batch_size, -1, att.d_model),
    )

    # Original pretrained output projection
    output = att.dense(z)

    return output, attention_weights, qk_values


def _gated_block(
    block,
    x,
    mask,
    gates,
    training=False,
):

    # 1. Bayesian multi-head attention
    z, attention_weights, qk_values = _gated_attention(
        att=block.mha,
        x=x,
        mask=mask,
        gates=gates,
    )

    # 2. First dropout and residual connection
    z = block.dropout1(
        z,
        training=training,
    )

    if block.use_leak:
        z = block.reshape_leak_1(x) + z

    z = block.layernorm1(
        z,
        training=training,
    )

    # 3. Feed-forward network
    h = block.ffn(
        z,
        training=training,
    )

    # 4. Second dropout and residual connection
    h = block.dropout2(
        h,
        training=training,
    )

    if block.use_leak:
        h = block.reshape_leak_2(z) + h

    h = block.layernorm2(
        h,
        training=training,
    )

    return h, attention_weights, qk_values

class BayesianGatedEncoder(tf.keras.Model):
    """
    ASTROMER 2 encoder with Bayesian value gating.

    Each transformer block and attention head learns
    an independent positive uncertainty scale.
    """

    def __init__(
        self,
        source,
        initial_tau: float = 1.0,
    ):
        super().__init__(name="encoder")

        if initial_tau <= 0 or not math.isfinite(initial_tau):
            raise ValueError(
                "initial_tau must be finite and positive."
            )

        # Retain the original pretrained ASTROMER encoder.
        self.base = source

        # Register one trainable log-scale per block and head.
        #
        # Shape: (6, 4)
        # Total additional parameters: 24
        self.log_tau = self.add_weight(
            name="log_tau",
            shape=(
                source.num_layers,
                source.num_heads,
            ),
            initializer=tf.keras.initializers.Constant(
                math.log(initial_tau)
            ),
            dtype=tf.float32,
            trainable=True,
        )

    def input_format(self, inputs):
        """
        Preserve the original magnitude embedding
        and positional encoding.
        """

        return self.base.input_format(inputs)

    def call(
        self,
        inputs,
        training=False,
        return_weights=False,
        z_by_layer=False,
    ):

        # Original attention mask.
        mask = inputs["mask_in"]

        # Raw measurement standard deviations.
        sigma = tf.cast(
            inputs["uncertainties"],
            tf.float32,
        )

        # Hidden and padded observations are already
        # excluded by the original attention mask.
        sigma = tf.where(
            mask == 0,
            sigma,
            tf.zeros_like(sigma),
        )

        tf.debugging.assert_all_finite(
            sigma,
            "Non-finite measurement uncertainty.",
        )

        tf.debugging.assert_non_negative(
            sigma,
            message="Expected raw standard deviations.",
        )

        # Original ASTROMER input embedding.
        x, _ = self.input_format(inputs)

        x = self.base.dropout_layer(
            x,
            training=training,
        )

        output_by_layer = []

        # Iterate over the six pretrained transformer blocks.
        for ell, block in enumerate(self.base.enc_layers):

            # Compute head-specific reliability gates
            # for the current transformer block.
            gates = value_gates(
                sigma=sigma,
                log_tau=self.log_tau[ell],
            )

            # Apply Bayesian gated self-attention.
            x, attention_weights, qk_values = _gated_block(
                block=block,
                x=x,
                mask=mask,
                gates=gates,
                training=training,
            )

            # Preserve the original output transformation.
            x = self.base.output_transform(x)

            output_by_layer.append(x)

        # Preserve the original ASTROMER encoder API.
        if return_weights:
            return x, attention_weights, qk_values

        if z_by_layer:
            return output_by_layer

        return x