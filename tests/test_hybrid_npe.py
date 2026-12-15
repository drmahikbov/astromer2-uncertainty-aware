import unittest

import torch

from lightcurve_npe.posterior.evidence import RadiusBoundedEvidenceGaussianNPE
from lightcurve_npe.posterior.hybrid import HybridGaussianNPE
from lightcurve_npe.posterior.structured import StructuredGaussianNPE


class HybridNPETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.structured = StructuredGaussianNPE(scale_precision_by_noise=True)
        self.bounded = RadiusBoundedEvidenceGaussianNPE()
        self.r, self.meta = torch.randn(8, 7, 256), torch.randn(8, 2)
        self.curves = torch.rand(8, 24, 3)
        self.curves[..., 0] *= 100
        self.curves[..., 2] += 0.05
        self.mask = torch.rand(8, 24) > 0.15
        self.curves[~self.mask] = torch.nan
        self.theta = torch.randn(8, 2)

    def prediction(self, model):
        return model(self.r, self.meta, curves=self.curves, mask=self.mask)

    def test_initial_posterior(self):
        direct = self.prediction(self.structured)
        bounded = self.bounded(torch.randn(8, 24, 256), observations=self.curves[..., ::2],
                               mask=self.mask)
        for joint in (False, True):
            hybrid = HybridGaussianNPE(self.structured, self.bounded, joint=joint)
            pred = self.prediction(hybrid)
            torch.testing.assert_close(pred.mean, direct.mean, rtol=0, atol=0)
            torch.testing.assert_close(pred.scale_tril, bounded.scale_tril, rtol=0, atol=0)

    def check_update(self, joint):
        hybrid = HybridGaussianNPE(self.structured, self.bounded, joint=joint)
        before = self.prediction(hybrid)
        optimizer = torch.optim.Adam([p for p in hybrid.parameters() if p.requires_grad], lr=1e-4)
        (-before.log_prob(self.theta).mean()).backward()
        for name, p in hybrid.named_parameters():
            expected = (name.startswith("structured.") and not name.startswith("structured.precision_head.")
                        or joint and name.startswith(("bounded.noise_encoder.", "bounded.precision_head.")))
            self.assertEqual(p.grad is not None, expected, name)
            if expected:
                self.assertTrue(torch.isfinite(p.grad).all(), name)
        optimizer.step()
        after = self.prediction(hybrid)
        self.assertFalse(torch.equal(before.mean, after.mean))
        self.assertEqual(torch.equal(before.scale_tril, after.scale_tril), not joint)

    def test_fixed(self):
        self.check_update(False)

    def test_joint(self):
        self.check_update(True)
