"""Joint categorical neural posterior estimation from pooled representations."""

import torch
from torch import nn
from torch.distributions import Categorical

from .aggregator import GammaAggregator


class CategoricalNPE(nn.Module):
    """Predict one probability mass per ordered parameter grid row."""

    def __init__(self, n_classes, n_layers=7, embedding_dim=256, hidden_dim=128, metadata_dim=2):
        super().__init__()
        self.aggregator = GammaAggregator(n_layers=n_layers)
        self.network = nn.Sequential(
            nn.Linear(embedding_dim + metadata_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def logits(self, representations, metadata):
        features = torch.cat((self.aggregator(representations), metadata), dim=-1)
        return self.network(features)

    def forward(self, representations, metadata):
        return Categorical(logits=self.logits(representations, metadata))
