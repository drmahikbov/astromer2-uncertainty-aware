"""Regression checks for the continuous LPV support and component geometry."""

import math
import unittest

import torch
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal

from lightcurve_npe.posterior.api import npe_loss
from lightcurve_npe.posterior.evidence import bounded_scale_tril
from lightcurve_npe.posterior.mixture import LPVMixturePosterior, RadiusBoundedMixtureNPE


class StochasticMixtureTest(unittest.TestCase):
    def test_nontrivial_mixture_change_of_variables(self):
        bounds = torch.tensor([[20., 180.], [0.7, 8.]], dtype=torch.float64).log()
        components = MultivariateNormal(
            torch.tensor([[0.4, -0.2], [-1.2, 0.5]], dtype=torch.float64),
            scale_tril=torch.tensor([[[0.1, 0.], [0.2, 0.6]],
                                     [[0.7, 0.], [-0.1, 0.8]]], dtype=torch.float64),
        )
        weights = torch.tensor([0.8, 0.2], dtype=torch.float64)
        posterior = LPVMixturePosterior(
            MixtureSameFamily(Categorical(probs=weights), components), bounds
        )
        z = torch.tensor([[-1.3, 0.7], [0.4, -0.2]], dtype=torch.float64)
        widths = bounds[:, 1] - bounds[:, 0]
        period, cycles = (bounds[:, 0] + widths * torch.special.ndtr(z)).exp().unbind(-1)
        theta = torch.stack((period, period * cycles), dim=-1)
        normal = torch.distributions.Normal(0., 1.)
        joint = (weights * components.log_prob(z[:, None, :]).exp()).sum(-1)
        jacobian = widths.prod() * normal.log_prob(z).sum(-1).exp()
        torch.testing.assert_close(posterior.log_density(theta), (joint / jacobian).log())
        torch.testing.assert_close(posterior.log_prob(theta),
                                   (joint / (jacobian * theta.prod(-1))).log())

    def test_standard_normal_components_recover_log_uniform_prior(self):
        bounds = torch.tensor([[20., 180.], [0.7, 8.]], dtype=torch.float64).log()
        prior = LPVMixturePosterior(
            MixtureSameFamily(
                Categorical(logits=torch.zeros(3, dtype=torch.float64)),
                MultivariateNormal(torch.zeros(3, 2, dtype=torch.float64),
                                   covariance_matrix=torch.eye(2, dtype=torch.float64)),
            ),
            bounds,
        )
        draws = prior.sample((1000,))
        log_area = math.log(math.log(9) * math.log(8 / 0.7))
        expected = -log_area - draws.log().sum(-1)
        torch.testing.assert_close(prior.log_prob(draws), expected)
        outside = torch.tensor([[19., 150.], [100., 60.], [50., 500.]])
        self.assertTrue(torch.isneginf(prior.log_prob(outside)).all())

    def test_radius_bound_per_component(self):
        shape = torch.randn(10, 4, 3, dtype=torch.float64) * 100
        strength = torch.logspace(-5, 4, 40, dtype=torch.float64).reshape(10, 4)
        factor = bounded_scale_tril(shape, strength)
        precision_eigenvalues = torch.linalg.eigvalsh(factor @ factor.mT).reciprocal()
        self.assertTrue((precision_eigenvalues >= 1 + 0.05 * strength[..., None]).all())
        self.assertTrue((precision_eigenvalues <= 1 + 0.95 * strength[..., None]).all())

    def test_joint_loss_and_gradients(self):
        model = RadiusBoundedMixtureNPE((20, 180), (0.7, 8), embedding_dim=16)
        depths = torch.randn(5, 7, 16)
        curves = torch.rand(5, 200, 3) + 0.01
        metadata = torch.randn(5, 2)
        theta = torch.tensor([[34., 115.], [71., 98.], [30., 200.], [111., 95.], [102., 251.]])
        posterior = model(depths, metadata, curves=curves)
        self.assertEqual(posterior.sample((11,)).shape, (11, 5, 2))
        loss = npe_loss(model, depths, metadata, theta, curves=curves)
        loss.backward()
        for parameter in (model.aggregator.gamma, model.mean_head[-1].weight,
                          model.precision_head[-1].weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.norm().item(), 0)
