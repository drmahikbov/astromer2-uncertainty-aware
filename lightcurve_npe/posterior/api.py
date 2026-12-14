import torch


def npe_loss(
    model,
    R,
    metadata,
    theta,
    **model_inputs,
):
    """
    Negative conditional log-likelihood.

    Compatible with any posterior estimator exposing
    a differentiable log_prob method.
    """

    posterior = model(R, metadata, **model_inputs)

    log_probability = posterior.log_prob(theta)

    # One joint log-density per light curve.
    if log_probability.shape != theta.shape[:-1]:
        raise ValueError(
            "Expected one joint log-density per curve."
        )

    return -log_probability.mean()


@torch.no_grad()
def forward_kl(
    reference,
    predicted,
    n_draws=2048,
):
    """
    Monte Carlo estimation of KL(reference || predicted).

    Returns one KL estimate per light curve.
    """

    # Draw parameters from the reference posterior.
    draws = reference.sample((n_draws,))

    log_p = reference.log_prob(draws)

    log_q = predicted.log_prob(
        draws.float()
    )

    if (
        log_p.shape != log_q.shape
        or log_q.shape != draws.shape[:-1]
    ):
        raise ValueError(
            "Expected one log-density per draw and curve."
        )

    return (
        log_p - log_q.double()
    ).mean(dim=0)