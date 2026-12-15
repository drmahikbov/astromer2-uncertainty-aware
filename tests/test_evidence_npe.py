import unittest

import torch

from lightcurve_npe.posterior.api import npe_loss
from lightcurve_npe.posterior.evidence import EvidenceGaussianNPE, RadiusBoundedEvidenceGaussianNPE
from lightcurve_npe.posterior.structured import StructuredGaussianNPE


class EvidenceNPETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = EvidenceGaussianNPE()
        self.tokens = torch.randn(4, 12, 256).half()
        self.time = torch.rand(4, 12) * 100
        self.sigma = torch.logspace(-8, 1, 4)[:, None].expand_as(self.time)
        self.observations = torch.stack((self.time, self.sigma), dim=-1)
        self.mask = torch.rand(4, 12) > 0.25

    def predict(self, tokens=None, observations=None, mask=None):
        return self.model(
            self.tokens if tokens is None else tokens,
            observations=self.observations if observations is None else observations,
            mask=self.mask if mask is None else mask,
        )

    def test_unnormalized_natural_parameter(self):
        features = torch.cat((
            self.tokens.float(), (self.time / 100)[..., None], self.sigma.log()[..., None]
        ), dim=-1)
        evidence = self.model.evidence_encoder(features)
        natural_mean = (evidence * (self.mask / self.sigma.square())[..., None]).sum(dim=1)
        posterior = self.predict()
        expected_mean = (posterior.covariance_matrix @ natural_mean[..., None]).squeeze(-1)
        torch.testing.assert_close(posterior.mean, expected_mean)
        order = torch.randperm(self.time.shape[1])
        permuted = self.predict(self.tokens[:, order], self.observations[:, order], self.mask[:, order])
        torch.testing.assert_close(permuted.mean, posterior.mean)
        torch.testing.assert_close(permuted.scale_tril, posterior.scale_tril)

    def test_structured_covariance_and_magnitude_independence(self):
        reference = StructuredGaussianNPE(scale_precision_by_noise=True)
        reference.noise_encoder.load_state_dict(self.model.noise_encoder.state_dict())
        reference.precision_head.load_state_dict(self.model.precision_head.state_dict())
        curves = torch.stack((self.time, torch.randn_like(self.time), self.sigma), dim=-1)
        expected = reference(torch.randn(4, 7, 256), torch.randn(4, 2), curves=curves, mask=self.mask)
        actual = self.predict()
        torch.testing.assert_close(actual.scale_tril, expected.scale_tril)
        changed = self.predict(-self.tokens)
        torch.testing.assert_close(actual.scale_tril, changed.scale_tril, rtol=0, atol=0)
        self.assertFalse(torch.allclose(actual.mean, changed.mean))
        eig = torch.linalg.eigvalsh(actual.covariance_matrix)
        self.assertTrue(((eig > 0) & (eig <= 1)).all())

    def test_masked_values_and_empty_curve(self):
        original = self.predict()
        tokens = self.tokens.masked_fill(~self.mask[..., None], float("nan"))
        observations = self.observations.masked_fill(~self.mask[..., None], float("nan"))
        masked = self.predict(tokens, observations)
        torch.testing.assert_close(masked.mean, original.mean, rtol=0, atol=0)
        torch.testing.assert_close(masked.scale_tril, original.scale_tril, rtol=0, atol=0)
        empty = self.predict(mask=torch.zeros_like(self.mask))
        torch.testing.assert_close(empty.mean, torch.zeros_like(empty.mean))
        torch.testing.assert_close(empty.scale_tril, torch.eye(2).expand_as(empty.scale_tril))

    def test_float16_inputs_and_joint_gradients(self):
        theta = torch.randn(4, 2)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = npe_loss(self.model, self.tokens, None, theta,
                            observations=self.observations, mask=self.mask)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)


class RadiusBoundedEvidenceNPETest(unittest.TestCase):
    def test_covariance_and_radius_under_noise_rescaling(self):
        model = RadiusBoundedEvidenceGaussianNPE(embedding_dim=4).double()
        tokens = torch.zeros(4, 5, 4, dtype=torch.float64)
        time = torch.arange(5, dtype=torch.float64).expand(4, -1)
        sigma = torch.logspace(-8, 3, 4, dtype=torch.float64)[:, None] * (1 + time / 5)
        mask = torch.ones_like(time, dtype=torch.bool)
        mask[0, -1] = False
        mask[-1] = False
        weight = (mask / sigma.square()).sum(-1)
        observations = torch.stack((time, sigma), dim=-1)

        initial = model(tokens, observations=observations, mask=mask)
        expected_radius = (1 + 0.5 * weight).rsqrt()
        scale = initial.scale_tril.diagonal(dim1=-2, dim2=-1)
        torch.testing.assert_close(scale, expected_radius[:, None].expand_as(scale))

        with torch.no_grad():
            model.precision_head[-1].bias.copy_(torch.tensor([150.0, -50.0, -20.0]))
        learned = model(tokens, observations=observations, mask=mask)
        radius = learned.scale_tril.diagonal(dim1=-2, dim2=-1).prod(-1).sqrt()
        self.assertTrue((radius >= (1 + 0.95 * weight).rsqrt()).all())
        self.assertTrue((radius <= (1 + 0.05 * weight).rsqrt()).all())
        torch.testing.assert_close(learned.mean[-1], torch.zeros(2, dtype=torch.float64))

    def test_initial_joint_loss_has_finite_gradients(self):
        model = RadiusBoundedEvidenceGaussianNPE(embedding_dim=4)
        tokens = torch.randn(2, 16, 4)
        observations = torch.rand(2, 16, 2) + 0.02
        loss = npe_loss(model, tokens, None, torch.ones(2, 2), observations=observations)
        loss.backward()
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(model.precision_head[-1].weight.grad.norm().item(), 0)
        self.assertGreater(model.evidence_encoder[-1].weight.grad.norm().item(), 0)
