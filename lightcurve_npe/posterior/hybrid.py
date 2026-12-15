"""Combine a pretrained direct Structured mean and a separate bounded covariance."""

from torch import nn
from torch.distributions import MultivariateNormal

from .evidence import RadiusBoundedEvidenceGaussianNPE
from .structured import StructuredGaussianNPE


class HybridGaussianNPE(nn.Module):
    def __init__(self, structured: StructuredGaussianNPE,
                 bounded: RadiusBoundedEvidenceGaussianNPE, *, joint: bool):
        super().__init__()
        self.structured = structured
        self.bounded = bounded
        self.joint = joint
        # The Structured noise encoder feeds its mean. It is independent of the
        # second noise encoder inside the bounded covariance branch.
        self.structured.requires_grad_(True)
        self.structured.precision_head.requires_grad_(False)
        self.bounded.requires_grad_(joint)
        self.bounded.evidence_encoder.requires_grad_(False)

    def forward(self, representations, metadata, *, curves, mask=None):
        mean, _ = self.structured.mean_and_noise(
            representations, metadata, curves=curves, mask=mask
        )
        _, _, factor = self.bounded.measurement_geometry(curves[..., ::2], mask)
        return MultivariateNormal(mean, scale_tril=factor)
