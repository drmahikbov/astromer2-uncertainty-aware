import unittest

import torch

from lightcurve_npe.posterior.api import npe_loss
from lightcurve_npe.posterior.precision_factorized import PrecisionFactorizedNPE


class PrecisionFactorizedNPETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = PrecisionFactorizedNPE(embedding_dim=8).double()
        # Exercise a non-diagonal, anisotropic precision.
        with torch.no_grad():
            self.model.precision_head[-1].bias.copy_(torch.tensor([-0.3, 0.7, 0.4]))
        self.tokens = torch.randn(3, 8, 8, dtype=torch.float64)
        self.observations = torch.stack((torch.rand(3, 8) * 100, torch.rand(3, 8) + 0.1), -1).double()
        self.mask = torch.ones(3, 8, dtype=torch.bool)
        self.mask[0, -2:] = False
        self.mask[2] = False

    def test_geometry_scaling_and_posterior(self):
        model, observations, mask = self.model, self.observations, self.mask
        total, relative, factor = model.measurement_geometry(observations, mask)
        geometry = factor @ factor.mT
        self.assertTrue((torch.linalg.eigvalsh(geometry) > 0).all())
        torch.testing.assert_close(geometry.diagonal(dim1=-1, dim2=-2).sum(-1), torch.ones_like(total))
        expected_precision = observations[..., 1].reciprocal().square().masked_fill(~mask, 0)
        torch.testing.assert_close(total, expected_precision.sum(-1))
        torch.testing.assert_close(relative.sum(-1), torch.tensor([1., 1., 0.], dtype=total.dtype))

        scaled = observations.clone()
        scaled[..., 1] *= 17
        scaled_total, scaled_relative, scaled_factor = model.measurement_geometry(scaled, mask)
        torch.testing.assert_close(scaled_total, total / 17**2)
        torch.testing.assert_close(scaled_relative, relative)
        torch.testing.assert_close(scaled_factor @ scaled_factor.mT, geometry)

        estimates = []
        with model.signal_head.register_forward_hook(lambda module, args, output: estimates.append(output)):
            posterior = model(self.tokens, observations=observations, mask=mask)
        altered = model(self.tokens.flip(-1), observations=observations, mask=mask)
        torch.testing.assert_close(altered.covariance_matrix, posterior.covariance_matrix, atol=0, rtol=0)
        identity = torch.eye(2, dtype=total.dtype).expand_as(geometry)
        likelihood_precision = total[:, None, None] * geometry
        precision = identity + likelihood_precision
        torch.testing.assert_close(posterior.covariance_matrix, torch.linalg.solve(precision, identity))
        expected_mean = torch.linalg.solve(precision, likelihood_precision @ estimates[0][..., None])
        torch.testing.assert_close(posterior.mean, expected_mean.squeeze(-1))

    def test_precise_measurements_and_padding(self):
        self.model.float()
        observations = self.observations.float()
        observations[..., 1] *= 1e-12
        observations[~self.mask] = float("nan")
        tokens = self.tokens.half().masked_fill(~self.mask[..., None], float("nan"))
        theta = torch.randn(3, 2, dtype=torch.float32)
        loss = npe_loss(self.model, tokens, None, theta, observations=observations, mask=self.mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in self.model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        for layer in (self.model.signal_head[-1], self.model.precision_head[-1]):
            self.assertGreater(layer.weight.grad.abs().max().item(), 0)


if __name__ == "__main__":
    unittest.main()
