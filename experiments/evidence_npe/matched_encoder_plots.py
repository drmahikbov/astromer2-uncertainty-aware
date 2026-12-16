"""Compare M1 and M2 on the exact pilot curves displayed for M0."""

import argparse
import json

import numpy as np
import torch
from torch.distributions import MultivariateNormal

from .evaluate import BASELINE_REP, BASELINE_WEIGHTS, baseline_predictions
from .evaluate import per_curve_metrics, predict_evidence, summarize
from .export import RAW, ROOT
from .run import BATCH_SIZE, SEED, SELECTION_SIZE, EvidenceSplit, restore


PLOT_DIR = ROOT / "presentation/project-talk-TIM/part4-plots/encoder-variants"
RESULT_DIR = ROOT / "results/periodic_v1"
PILOT = "evidence_radius_bounded/smoke"
BOUNDED = "Radius-bounded Evidence"


def m0_pilot():
    """Use the existing M0 ranking and retain the three left columns per row."""
    with np.load(RESULT_DIR / "M0" / PILOT / "posteriors.npz", allow_pickle=False) as data:
        rows = data["curve_index"]
        np.testing.assert_array_equal(rows, np.arange(256, 320))
        ranking = data["Structured_forward_kl"].argsort(kind="stable")
        indices = {
            "best": ranking[:10].reshape(2, 5)[:, :3].ravel(),
            "worst": ranking[-10:][::-1].reshape(2, 5)[:, :3].ravel(),
        }
        exact = MultivariateNormal(
            torch.from_numpy(data["exact_mean"]),
            covariance_matrix=torch.from_numpy(data["exact_covariance"]),
        )
        return rows, indices, exact, torch.from_numpy(data["theta"])


@torch.no_grad()
def variant_predictions(encoder, rows, truth):
    representations = BASELINE_REP.parent / encoder
    weights = BASELINE_WEIGHTS.parent / encoder
    validation = EvidenceSplit(representations / "evidence/smoke/npe_val")
    model, selected = restore(weights / PILOT / "model.pt", "cpu")
    with np.load(representations / "npe_val.npz", allow_pickle=False) as data:
        pooled = json.loads(str(data["provenance"]))
    if (selected["architecture"] != "RadiusBoundedEvidenceGaussianNPE"
            or selected["sources"][1] != validation.provenance
            or validation.provenance["checkpoint_sha256"] != pooled["checkpoint_sha256"]
            or selected["protocol"]["training_samples"] != 512
            or selected["protocol"]["epochs"] != 2
            or selected["protocol"]["validation_samples"] != SELECTION_SIZE):
        raise ValueError(f"{encoder} bounded pilot uses a different encoder or training protocol.")
    torch.testing.assert_close(validation.theta[rows], truth.float(), atol=0, rtol=0)
    restored_nll = validation.loss(model, slice(SELECTION_SIZE), "cpu").item()
    torch.testing.assert_close(restored_nll, selected["best_val_loss"], rtol=1e-5, atol=1e-6)
    posteriors = dict(baseline_predictions(
        torch.from_numpy(rows), "cpu", selection_size=SELECTION_SIZE,
        batch_size=BATCH_SIZE, seed=SEED, encoder=encoder,
    ))
    posteriors[BOUNDED] = predict_evidence(model, validation, torch.from_numpy(rows), BATCH_SIZE, "cpu")
    posteriors["Hybrid"] = MultivariateNormal(
        posteriors["Structured"].mean, scale_tril=posteriors[BOUNDED].scale_tril,
    )
    return posteriors, selected["best_epoch"]


def draw_grid(encoder, comparison, group, indices, rows, truth, sigma, posteriors, scores,
              *, output=PLOT_DIR):
    import matplotlib.pyplot as plt

    # Match the established slide-specific legends and colour conventions.
    if comparison == "credible":
        styles = (
            ("Analytical", "#14242e", "-"),
            (f"{encoder} Gaussian", "#176baa", "--"),
            ("Structured", "#007776", "-"),
            (BOUNDED, "#c65520", "-"),
        )
        truth_color = "#be2f22"
        size = (12.5, 5.94)
    else:
        styles = (
            ("Analytical", "#1f77b4", "-"),
            ("Structured", "#d62728", "-"),
            (BOUNDED, "#22805a", ":"),
            ("Hybrid", "#008a99", "--"),
        )
        truth_color = "black"
        size = (10.8, 8)
    angles = torch.linspace(0, 2 * torch.pi, 257, dtype=torch.float64)
    circle = torch.stack((angles.cos(), angles.sin())) * np.sqrt(-2 * np.log(0.10))
    fig, axes = plt.subplots(2, 3, figsize=size, layout="constrained")
    for ax, i in zip(axes.flat, indices):
        for name, color, linestyle in styles:
            posterior = posteriors[name]
            edge = posterior.mean[i, :, None] + posterior.scale_tril[i] @ circle
            ax.plot(*edge.numpy(), color=color, linestyle=linestyle, linewidth=1.9, label=name)
        ax.scatter(*truth[i].numpy(), c=truth_color, marker="x", s=30, zorder=5,
                   label="Generating coefficients")
        subtitle = f"Structured KL {scores['Structured'][i]:.2f}"
        if comparison == "credible":
            subtitle += f" · Bounded KL {scores[BOUNDED][i]:.2f}"
        ax.set(title=f"Curve {rows[i]} · mean σ {sigma[i]:.3f}\n{subtitle}",
               xlabel="a", ylabel="c", aspect="equal")
        ax.set_adjustable("datalim")
        ax.grid(alpha=0.13)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), fontsize=10)
    fig.savefig(output / f"{encoder}_{comparison}_{group}.png", dpi=150)
    plt.close(fig)


def compare(encoder):
    rows, groups, exact, truth = m0_pilot()
    posteriors, bounded_epoch = variant_predictions(encoder, rows, truth)
    posteriors = {"Analytical": exact, **posteriors}
    with np.load(RAW / "npe_val.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(truth.numpy(), raw["theta"][rows])
        sigma = raw["curves"][rows, :, 2].mean(axis=-1)
    metrics = {
        name: per_curve_metrics(exact, posterior, truth)
        for name, posterior in posteriors.items() if name != "Analytical"
    }
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    scores = {name: values["forward_kl"] for name, values in metrics.items()}
    for group, indices in groups.items():
        for comparison in ("credible", "hybrid"):
            draw_grid(encoder, comparison, group, indices, rows, truth, sigma, posteriors, scores)
    output = RESULT_DIR / encoder / "matched_encoder_pilot"
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "encoder": encoder, "evaluation_curves": len(rows), "bounded_epoch": bounded_epoch,
        "plot_curve_ids": {label: rows[indices].tolist() for label, indices in groups.items()},
        "models": {name: summarize(values, slice(None)) for name, values in metrics.items()},
    }
    arrays = {"curve_index": rows, "theta": truth.numpy()}
    for name, posterior in posteriors.items():
        arrays[f"{name}_mean"] = posterior.mean.numpy()
        arrays[f"{name}_covariance"] = posterior.covariance_matrix.numpy()
    np.savez_compressed(output / "posteriors.npz", **arrays)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(encoder, {name: round(m["mean_forward_kl"], 3) for name, m in summary["models"].items()},
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoders", nargs="+", choices=("M1", "M2"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    for encoder in args.encoders:
        compare(encoder)
