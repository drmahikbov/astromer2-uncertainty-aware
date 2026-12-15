"""Plot a checkpoint-swap hybrid from saved, aligned posterior predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import MultivariateNormal

from .evaluate import per_curve_metrics, plot_ranked_ellipses, summarize
from .export import RAW


def compare_hybrid(source, output):
    """Pair Structured means with radius-bounded covariances without fitting."""
    with np.load(source, allow_pickle=False) as saved:
        rows = torch.from_numpy(saved["curve_index"])
        truth = torch.from_numpy(saved["theta"])

        def posterior(prefix):
            return MultivariateNormal(
                torch.from_numpy(saved[f"{prefix}_mean"]),
                covariance_matrix=torch.from_numpy(saved[f"{prefix}_covariance"]),
            )

        reference = posterior("exact")
        predictions = {name: posterior(name) for name in (
            "Radius-bounded Evidence", "M0 Gaussian", "Structured", "Original Evidence",
        ) if f"{name}_mean" in saved}
        predictions["Hybrid"] = MultivariateNormal(
            predictions["Structured"].mean,
            scale_tril=predictions["Radius-bounded Evidence"].scale_tril,
        )

    with np.load(RAW / "npe_val.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(truth.numpy(), raw["theta"][rows.numpy()])
        raw_curves = raw["curves"]

    metrics = {name: per_curve_metrics(reference, pred, truth)
               for name, pred in predictions.items()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plot_ranked_ellipses(reference, predictions, truth, rows, raw_curves,
                         {name: m["forward_kl"] for name, m in metrics.items()}, output)
    summary = {name: summarize(m, slice(None)) for name, m in metrics.items()}
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    summary = compare_hybrid(args.source, args.output)
    print(json.dumps(summary["Hybrid"], indent=2))
