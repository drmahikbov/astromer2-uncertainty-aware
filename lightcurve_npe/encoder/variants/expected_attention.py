"""Expected attention for M3.

Inputs must already contain the learned mask token at hidden positions.
"""

import tensorflow as tf


def expected_first_attention(
    source,
    inputs,
    *,
    n_samples=8,
    seed=(42, 3),
    embedding_multiplier=None,
):
    """Average the authors' first attention layer over Gaussian draws.

    Parameters
    ----------
    source
        The original ASTROMER encoder, with its loaded weights.
    inputs
        Dictionary containing input, times, mask_in and uncertainties.
        Each tensor has shape [batch, length, 1].
        Hidden input values must already be replaced by the mask token.
    n_samples
        Even number of samples, paired as epsilon and -epsilon.
    seed
        Two-integer seed for reproducible Gaussian samples.

    Returns
    -------
    output
        Mean attention output: [batch, length, features].
    weights
        Mean attention weights: [batch, heads, length, length].

    This function implements the attention operation only.
    Residual connections, normalization, dropout and the FFN are handled
    separately when integrating it into the encoder.
    """
    if (
        not isinstance(n_samples, int)
        or n_samples < 2
        or n_samples % 2
    ):
        raise ValueError("n_samples must be an even integer of at least 2.")

    x = tf.cast(inputs["input"], tf.float32)
    times = tf.cast(inputs["times"], tf.float32)
    mask = tf.cast(inputs["mask_in"], tf.float32)
    sigma = tf.cast(inputs["uncertainties"], tf.float32)

    tf.debugging.assert_shapes([
        (x, ("B", "L", 1)),
        (times, ("B", "L", 1)),
        (mask, ("B", "L", 1)),
        (sigma, ("B", "L", 1)),
    ])
    tf.debugging.assert_all_finite(x, "Non-finite input magnitudes.")

    visible = tf.equal(mask, 0.0)
    tf.debugging.assert_positive(
        tf.reduce_sum(tf.cast(visible, tf.int32), axis=1),
        message="Each window needs at least one visible key.",
    )

    # Preserve the existing mask token: hidden positions are not perturbed.
    sigma = tf.where(visible, sigma, tf.zeros_like(sigma))
    tf.debugging.assert_all_finite(
        sigma, "Non-finite visible uncertainties."
    )
    tf.debugging.assert_non_negative(sigma)

    batch = tf.shape(x)[0]
    length = tf.shape(x)[1]

    # Share the same integration samples across curves.
    # Their generation does not depend on batch size or batch position.
    epsilon = tf.random.stateless_normal(
        shape=tf.stack([n_samples // 2, length, 1]),
        seed=tf.convert_to_tensor(seed, dtype=tf.int32),
        dtype=x.dtype,
    )

    # Antithetic pairs have zero mean, up to floating-point rounding.
    epsilon = tf.concat([epsilon, -epsilon], axis=0)

    # Shape: [samples, batch, length, 1].
    # Times and the previously computed centring means remain fixed.
    draws = x[None, ...] + sigma[None, ...] * epsilon[:, None, ...]

    # Combine the sample and batch axes for one vectorized forward pass.
    sampled_inputs = {
        "input": tf.reshape(
            draws, [n_samples * batch, length, 1]
        ),
        "times": tf.tile(times, [n_samples, 1, 1]),
        "mask_in": tf.tile(mask, [n_samples, 1, 1]),
    }

    # Reuse the original magnitude projection and positional encoding.
    embedded, _ = source.input_format(sampled_inputs)

    # Apply the same embedding-dropout mask to every uncertainty draw
    # of a given curve. This preserves the original dropout strength.
    if embedding_multiplier is not None:
        embedded = embedded * tf.tile(
            tf.cast(embedding_multiplier, embedded.dtype),
            [n_samples, 1, 1],
        )

    # Each sample supplies its own Q, K and V through the authors' MHA.
    attention = source.enc_layers[0].mha
    output, weights, _, _ = attention(
        embedded,
        training=False,
        mask=sampled_inputs["mask_in"],
    )

    # Restore the sample axis and average AFTER the attention operation.
    output = tf.reshape(
        output,
        [n_samples, batch, length, tf.shape(output)[-1]],
    )
    weights = tf.reshape(
        weights,
        [n_samples, batch, source.num_heads, length, length],
    )

    return (
        tf.reduce_mean(output, axis=0),
        tf.reduce_mean(weights, axis=0),
    )
    
class ExpectedAttentionEncoder(tf.keras.Model):
    """M3: expected first attention, followed by the original block operations.

    z_by_layer=True returns the six block outputs.
    Extraction separately prepends the initial embedding.
    """

    def __init__(self, source, n_samples=8, seed=(42, 3)):
        super().__init__(name="encoder")

        if source.num_layers != 6:
            raise ValueError(
                "This M3 implementation expects the six-block backbone."
            )
        if source.mask_format != "K" or source.m_alpha > -1e6:
            raise ValueError("Expected the original MACHO key mask.")
        if (
            not isinstance(n_samples, int)
            or n_samples < 2
            or n_samples % 2
        ):
            raise ValueError(
                "n_samples must be an even integer of at least 2."
            )
        if len(seed) != 2:
            raise ValueError("seed must contain two integers.")

        self.base = source
        self.n_samples = n_samples
        self.seed = tuple(int(value) for value in seed)

    def input_format(self, inputs):
        return self.base.input_format(inputs)

    def call(
        self,
        inputs,
        training=False,
        return_weights=False,
        z_by_layer=False,
    ):
        initial, _ = self.input_format(inputs)

        # One embedding-dropout mask per curve, shared across its MC draws.
        multiplier = self.base.dropout_layer(
            tf.ones_like(initial),
            training=training,
        )
        residual_input = initial * multiplier

        # Average the FIRST multi-head attention operation.
        z, _ = expected_first_attention(
            self.base,
            inputs,
            n_samples=self.n_samples,
            seed=self.seed,
            embedding_multiplier=multiplier,
        )

        # Finish the authors' first transformer block.
        # Their projected residual connections are conditional on use_leak.
        block = self.base.enc_layers[0]

        z = block.dropout1(z, training=training)
        if block.use_leak:
            z = block.reshape_leak_1(residual_input) + z
        z = block.layernorm1(z, training=training)

        x = block.ffn(z, training=training)
        x = block.dropout2(x, training=training)
        if block.use_leak:
            x = block.reshape_leak_2(z) + x
        x = block.layernorm2(x, training=training)
        x = self.base.output_transform(x)

        states = [x]

        # Keep the remaining five blocks' operations unchanged.
        for block in self.base.enc_layers[1:]:
            if return_weights:
                x, weights, scores, _ = block(
                    x,
                    training=training,
                    mask=inputs["mask_in"],
                    return_weights=True,
                )
            else:
                x = block(
                    x,
                    training=training,
                    mask=inputs["mask_in"],
                )

            x = self.base.output_transform(x)
            states.append(x)

        if return_weights:
            # Match the authors' API: diagnostics from the final block.
            return x, weights, scores

        return states if z_by_layer else x