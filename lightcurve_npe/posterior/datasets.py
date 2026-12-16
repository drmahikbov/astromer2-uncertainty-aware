"""Join frozen NPE representations to their recorded simulator data."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from ..simulators.datasets import load_dataset


@dataclass(frozen=True)
class StructuredNPESplit:
    representations: torch.Tensor
    metadata: torch.Tensor
    curves: torch.Tensor
    theta: torch.Tensor
    encoder_signature: dict
    source: Path


def load_structured_split(
    representation_path: str | Path,
    source_path: str | Path | None = None,
    *,
    variant: str = "M0",
) -> StructuredNPESplit:
    """Load a periodic export and verify its row mapping against the raw split.

    Pass source_path explicitly when moving an export between workspaces.
    """
    with np.load(representation_path, allow_pickle=False) as export:
        source = Path(source_path if source_path is not None else str(export["source_dataset"]))
        provenance = json.loads(str(export["provenance"]))
        if (provenance.get("variant", "M0") != variant
                or provenance["uncertainty_conditioned"] != (variant != "M0")
                or provenance["artificial_masking"]):
            raise ValueError(f"Expected an unmasked {variant} representation export.")

        raw = load_dataset(source)
        raw_curves = raw["curves"]
        n = len(raw_curves)
        index = export["curve_index"]
        if not np.issubdtype(index.dtype, np.integer):
            raise ValueError("Curve indexes must be integers.")
        np.testing.assert_array_equal(np.sort(index), np.arange(n))
        pooled = export["pooled"]
        metadata = export["means"][:, :2]
        if pooled.shape != (n, 7, 256) or metadata.shape != (n, 2):
            raise ValueError(f"Unexpected {variant} representation or metadata shape.")
        if raw_curves.ndim != 3 or raw_curves.shape[-1] != 3:
            raise ValueError("Expected raw curves in time, magnitude, sigma order.")
        curves = raw_curves[index]
        theta = export["theta"]
        if theta.shape != (n, 2):
            raise ValueError("Expected two generating coefficients per curve.")
        np.testing.assert_array_equal(theta, raw["theta"][index])
        np.testing.assert_allclose(
            export["uncertainties"], curves[..., 2], rtol=1e-6, atol=1e-7
        )
        # Check the observation channels against the preprocessing metadata too.
        np.testing.assert_allclose(
            metadata, curves[..., :2].mean(axis=1), rtol=1e-5, atol=5e-5
        )
        if not np.isfinite(curves).all() or np.any(curves[..., 2] <= 0):
            raise ValueError("Raw curves must be finite with positive uncertainties.")

    return StructuredNPESplit(
        representations=torch.as_tensor(pooled, dtype=torch.float32),
        metadata=torch.as_tensor(metadata, dtype=torch.float32),
        curves=torch.as_tensor(curves, dtype=torch.float32),
        theta=torch.as_tensor(theta, dtype=torch.float32),
        encoder_signature=provenance["checkpoint_sha256"],
        source=source,
    )
