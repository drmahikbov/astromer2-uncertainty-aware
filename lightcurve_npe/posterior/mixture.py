"""Radius-bounded Gaussian mixtures for continuous LPV posterior estimation."""

import math

import torch
from torch import nn
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal

from .evidence import bounded_scale_tril
from .structured import StructuredGaussianNPE


class LPVMixturePosterior:
    """Push a normal-score mixture onto the bounded physical (P, tau) support."""

    def __init__(self, mixture, log_bounds):
        self.mixture = mixture
        self.lower = log_bounds[:, 0]
        self.width = log_bounds[:, 1] - self.lower

    def log_density(self, theta):
        """Density with respect to d log(P) d log(tau/P), given physical pairs."""
        period, tau = theta.double().unbind(dim=-1)
        coordinates = torch.stack((period.log(), tau.log() - period.log()), dim=-1)
        unit = (coordinates - self.lower) / self.width
        inside = ((unit > 0) & (unit < 1)).all(dim=-1)
        # Evaluate a harmless finite value before masking out-of-support queries.
        z = torch.special.ndtri(torch.where(inside[..., None], unit, 0.5))
        log_jacobian = 0.5 * z.square().sum(-1) + math.log(2 * math.pi) - self.width.log().sum()
        density = self.mixture.log_prob(z.to(self.mixture.component_distribution.loc)) + log_jacobian
        return density.masked_fill(~inside, -torch.inf)

    def log_prob(self, theta):
        """Log density with respect to physical period and coherence in days."""
        log_area = theta.double().clamp_min(torch.finfo(torch.float64).tiny).log().sum(-1)
        return self.log_density(theta) - log_area

    def sample(self, sample_shape=torch.Size()):
        z = self.mixture.sample(sample_shape).double()
        unit = torch.special.ndtr(z)
        period, cycles = (self.lower + self.width * unit).exp().unbind(dim=-1)
        return torch.stack((period, period * cycles), dim=-1)


class RadiusBoundedMixtureNPE(StructuredGaussianNPE):
    """Direct structured means and a distinct bounded precision per component.

    The log-uniform prior becomes a standard normal after the normal-score
    transform. Each component can learn a different contraction of this prior.
    """

    def __init__(self, period_bounds, coherence_cycles_bounds, n_components=4, **kwargs):
        super().__init__(**kwargs)
        if n_components < 1:
            raise ValueError("At least one Gaussian component is required")
        self.n_components = n_components
        bounds = torch.tensor((period_bounds, coherence_cycles_bounds), dtype=torch.float64)
        if not (bounds.isfinite().all() and (bounds > 0).all() and (bounds[:, 0] < bounds[:, 1]).all()):
            raise ValueError("Expected positive, increasing LPV parameter bounds")
        self.register_buffer("log_bounds", bounds.log())
        # The structured mean branch predicts (location, logit, log strength)
        # for each component. The design branch predicts its symmetric shape.
        self.mean_head[-1] = nn.Linear(self.mean_head[-1].in_features, 4 * n_components)
        self.precision_head[-1] = nn.Linear(self.precision_head[-1].in_features, 3 * n_components)
        nn.init.zeros_(self.precision_head[-1].weight)
        nn.init.zeros_(self.precision_head[-1].bias)

    def forward(self, representations, metadata, *, curves, mask=None):
        outputs, design = self.mean_and_noise(representations, metadata, curves=curves, mask=mask)
        outputs = outputs.unflatten(-1, (self.n_components, 4))
        means, logits, log_strength = outputs.split((2, 1, 1), dim=-1)
        shape = self.precision_head(design).unflatten(-1, (self.n_components, 3))
        # Finite upper precision keeps a component from collapsing onto a label.
        strength = log_strength.squeeze(-1).clamp(-12.0, 10.0).exp()
        factors = bounded_scale_tril(shape, strength)
        mixture = MixtureSameFamily(
            Categorical(logits=logits.squeeze(-1)),
            MultivariateNormal(means, scale_tril=factors),
        )
        return LPVMixturePosterior(mixture, self.log_bounds)
