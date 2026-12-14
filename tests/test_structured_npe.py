import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from lightcurve_npe.posterior.api import npe_loss
from lightcurve_npe.posterior.datasets import load_structured_split
from lightcurve_npe.posterior.gaussian import GaussianNPE
from lightcurve_npe.posterior.structured import StructuredGaussianNPE


class StructuredNPETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = StructuredGaussianNPE()
        self.representations = torch.randn(4, 7, 256)
        self.metadata = torch.randn(4, 2)
        self.curves = torch.randn(4, 16, 3)
        self.curves[..., 0] = torch.rand(4, 16) * 100
        self.curves[..., 2] = torch.logspace(-8, 1, 4)[:, None]
        self.mask = torch.rand(4, 16) > 0.2
        self.theta = torch.randn(4, 2)

    def predict(self, curves, mask, model=None):
        net = self.model if model is None else model
        return net(self.representations, self.metadata, curves=curves, mask=mask)

    def test_covariance_bound_and_input_independence(self):
        original = self.predict(self.curves, self.mask)
        eig = torch.linalg.eigvalsh(original.covariance_matrix)
        self.assertTrue(((eig > 0) & (eig <= 1 + 1e-6)).all())
        modified = self.curves.clone()
        modified[..., 1] += 10
        changed = self.model(
            self.representations + 1, self.metadata + 1, curves=modified, mask=self.mask
        )
        torch.testing.assert_close(changed.covariance_matrix, original.covariance_matrix, rtol=0, atol=0)

        magnitude_only = self.predict(modified, self.mask)
        self.assertFalse(torch.allclose(magnitude_only.mean, original.mean))
        modified = self.curves.clone()
        modified[..., 2] *= 2
        self.assertFalse(torch.allclose(self.predict(modified, self.mask).mean, original.mean))

    def test_permutation_and_mask(self):
        original = self.predict(self.curves, self.mask)
        order = torch.randperm(self.curves.shape[1])
        modified = self.curves.clone()
        modified[~self.mask] = torch.nan
        permuted = self.predict(modified[:, order], self.mask[:, order])
        torch.testing.assert_close(permuted.mean, original.mean)
        torch.testing.assert_close(permuted.scale_tril, original.scale_tril)

    def test_nll_gradients_and_checkpoint(self):
        loss = npe_loss(
            self.model, self.representations, self.metadata, self.theta,
            curves=self.curves, mask=self.mask,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)

        torch.optim.Adam(self.model.parameters(), lr=1e-3).step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(self.model.state_dict(), path)
            restored = StructuredGaussianNPE()
            restored.load_state_dict(torch.load(path, weights_only=True))
        expected = self.predict(self.curves, self.mask)
        actual = self.predict(self.curves, self.mask, restored)
        torch.testing.assert_close(actual.mean, expected.mean)
        torch.testing.assert_close(actual.covariance_matrix, expected.covariance_matrix)

    def test_rms_precision_scaling_excludes_padding(self):
        model = StructuredGaussianNPE(scale_precision_by_noise=True).double()
        with torch.no_grad():
            model.precision_head[-1].weight.zero_()
        curves = self.curves.double()
        curves[..., 2] = 0.4
        curves[~self.mask] = float("nan")
        args = self.representations.double(), self.metadata.double()
        original = model(*args, curves=curves, mask=self.mask)
        curves[..., 2] /= 2
        halved = model(*args, curves=curves, mask=self.mask)
        prior_precision = torch.eye(2, dtype=torch.float64)
        torch.testing.assert_close(
            halved.precision_matrix - prior_precision,
            4 * (original.precision_matrix - prior_precision),
        )
        torch.testing.assert_close(
            original.precision_matrix,
            original.precision_matrix[:1].expand_as(original.precision_matrix),
        )

    def test_baseline_nll_api(self):
        model = GaussianNPE()
        expected = model.loss(self.representations, self.metadata, self.theta)
        actual = npe_loss(model, self.representations, self.metadata, self.theta)
        torch.testing.assert_close(actual, expected)


class StructuredSplitTest(unittest.TestCase):
    def test_aligned_join_and_mismatch_rejection(self):
        curves = np.arange(1, 19, dtype=np.float32).reshape(2, 3, 3)
        theta = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        index = np.array([1, 0])
        provenance = dict(uncertainty_conditioned=False, artificial_masking=False, checkpoint_sha256={})
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.npz"
            export = Path(directory) / "repr.npz"
            np.savez(source, curves=curves, theta=theta)
            payload = dict(
                pooled=np.zeros((2, 7, 256), dtype=np.float32),
                theta=theta[index],
                means=curves[index].mean(axis=1),
                uncertainties=curves[index, :, 2],
                curve_index=index,
                provenance=json.dumps(provenance),
                source_dataset=str(source),
            )
            np.savez(export, **payload)
            loaded = load_structured_split(export)
            torch.testing.assert_close(loaded.curves, torch.from_numpy(curves[index]))
            torch.testing.assert_close(loaded.theta, torch.from_numpy(theta[index]))

            payload["theta"] = theta
            np.savez(export, **payload)
            with self.assertRaises(AssertionError):
                load_structured_split(export)
