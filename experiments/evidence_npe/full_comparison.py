"""Compare the periodic 50k fits using the Structured notebook's examples and rankings.

From the repository root, run periodic_variants export and train with --full
for M1 and M2 first, then python -m experiments.evidence_npe.full_comparison.
This reads saved predictions and leaves the presentation and pilot files alone.
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch
from torch.distributions import MultivariateNormal

from .evaluate import BASELINE_WEIGHTS, per_curve_metrics, summarize
from .export import RAW
from .matched_encoder_plots import BOUNDED, RESULT_DIR, draw_grid, m0_pilot
from .run import SELECTION_SIZE

FULL = Path("evidence_radius_bounded/full")
OUT = RESULT_DIR / "radius_bounded_50k"
INK, BLUE, TEAL, ORANGE, RED = "#14242e", "#176baa", "#007776", "#c65520", "#be2f22"
COLORS = {"Analytical": INK, "Gaussian": BLUE, "Structured": TEAL, "Radius-bounded": ORANGE}
ANGLE = np.linspace(0, 2*np.pi, 361)
CIRCLE = np.sqrt(-2*np.log(0.1)) * np.stack([np.cos(ANGLE), np.sin(ANGLE)])


def load(encoder, rows, truth, exact):
    """Verify that the fitted distributions and metrics belong to the same stars."""
    folder = RESULT_DIR / encoder / FULL
    info = json.loads((folder / "metrics.json").read_text())
    state = torch.load(BASELINE_WEIGHTS.parent / encoder / FULL / "model.pt",
                       map_location="cpu", weights_only=True)
    if (state["architecture"] != "RadiusBoundedEvidenceGaussianNPE"
            or state["protocol"]["training_samples"] != 50000
            or state["protocol"]["validation_samples"] != SELECTION_SIZE
            or state["best_epoch"] != info["best_epoch"]
            or any(src.get("variant", "M0") != encoder for src in state["sources"])
            or info["evaluation_samples"] != len(rows)):
        raise ValueError(f"Expected the full {encoder} fit")
    pred, scores, records = {"Analytical": exact}, {}, []
    with np.load(folder / "posteriors.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["curve_index"], rows)
        np.testing.assert_array_equal(data["theta"], truth.numpy())
        np.testing.assert_allclose(data["exact_mean"], exact.mean.numpy(), atol=1e-12)
        np.testing.assert_allclose(data["exact_covariance"], exact.covariance_matrix.numpy(), atol=1e-12)
        for label, key in (("Gaussian", f"{encoder} Gaussian"), ("Structured", "Structured"),
                           ("Radius-bounded", BOUNDED)):
            pred[label] = MultivariateNormal(torch.from_numpy(data[key + "_mean"]),
                covariance_matrix=torch.from_numpy(data[key + "_covariance"]))
            metrics = per_curve_metrics(exact, pred[label], truth)
            scores[label] = metrics["forward_kl"].numpy()
            np.testing.assert_allclose(scores[label], data[key + "_forward_kl"], atol=1e-9)
            stats = summarize(metrics, slice(None))
            saved = info["models"][key]["overall"]
            for metric in ("mean_forward_kl", "posterior_mean_rmse", "median_radius_ratio"):
                np.testing.assert_allclose(stats[metric], saved[metric], rtol=1e-9)
            records.append(dict(encoder=encoder, model=label, mean_kl=stats["mean_forward_kl"],
                                median_kl=stats["median_forward_kl"], rmse=stats["posterior_mean_rmse"],
                                radius_ratio=stats["median_radius_ratio"], coverage90=stats["coverage"]["0.9"]))
    return pred, scores, records


def groups(scores):
    """Rank both directions, so the most favorable cases for each method are explicit."""
    order = np.argsort(scores, kind="stable")
    return {"best": order[:10], "worst": order[-10:][::-1]}


def style(fig, title, subtitle):
    fig.text(.038, .935, title, fontsize=19, fontweight="bold", color=INK, va="center")
    fig.text(.038, .875, subtitle, fontsize=11, color="#445e70", va="center")
    fig.add_artist(Line2D([.038, .962], [.835, .835], transform=fig.transFigure, color="#c8d6de", lw=.9))


def score_text(value):
    return f"{value:,.2f}" if value < 100 else f"{value:,.0f}"


def contours(encoder, pred, scores, rows, truth, noise, ids, title, subtitle):
    small = len(ids) == 10
    fig, axes = plt.subplots(2 if small else 1, 5 if small else 3, figsize=(15, 8 if small else 6))
    style(fig, f"{encoder}    /    {title}", subtitle)
    fig.subplots_adjust(left=.055, right=.967, top=.755 if small else .72,
                        bottom=.15 if small else .21, wspace=.24 if small else .33, hspace=.52)
    for n, (ax, i) in enumerate(zip(axes.flat, ids, strict=True)):
        for label in ("Gaussian", "Structured", "Radius-bounded", "Analytical"):
            color = COLORS[label]
            mean = pred[label].mean[i].numpy()
            edge = mean[:, None] + pred[label].scale_tril[i].numpy() @ CIRCLE
            ax.plot(*edge, color=color, ls="--" if label == "Gaussian" else "-", lw=1.65, label=label)
            if label == "Radius-bounded":
                ax.fill(*edge, color=color, alpha=.08, linewidth=0)
                ax.scatter(*mean, s=10, color=color, zorder=4)
        ax.scatter(*truth[i].numpy(), marker="x", color=RED, s=34, linewidths=1.7, zorder=5,
                   label="True pair")
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(.085)
        for spine in ax.spines.values():
            spine.set_color("#a3b6c3")
        if small:
            ax.set(xticks=[], yticks=[])
            ax.set_title(f"Star {rows[i]}", weight="bold", fontsize=11, color=INK)
            for x, name, align in ((.46, "Structured", "right"), (.54, "Radius-bounded", "left")):
                ax.text(x, -.11, score_text(scores[name][i]), transform=ax.transAxes,
                        ha=align, color=COLORS[name], fontsize=11, weight="bold")
            ax.text(.5, -.11, "/", transform=ax.transAxes, ha="center", color="#68808d")
        else:
            level = ("Low", "Median", "High")[n]
            ax.set_title(f"{level} noise   ·   Star {rows[i]}   ·   σ̄ = {noise[i]:.3f} mag",
                         color=INK, fontsize=12, pad=10)
            ax.set_xlabel("$a$", fontsize=14)
            ax.set_ylabel("$c$", fontsize=14, rotation=0, labelpad=10)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.set_axisbelow(True)
            ax.grid(color="#dae4e9", linewidth=.7)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=12,
               bbox_to_anchor=(.5, .017))
    return fig


def summary(records):
    fig = plt.figure(figsize=(15, 8))
    style(fig, "Periodic light curves    /    Posterior recovery",
          "50,000 training curves per fit     ·     256 for checkpoint selection     ·     4,744 held out for evaluation")
    x = [.047, .15, .45, .565, .685, .81, .947]
    headers = ["Encoder", "Posterior", "Mean KL", "Median KL", "RMSE", "Radius ratio", "90% coverage"]
    for j, label in enumerate(headers):
        fig.text(x[j], .775, label, ha="left" if j < 2 else "right", size=12, color=INK, weight="bold")
    for n, row in enumerate(records):
        y = .71 - n*.057 - n//3*.024
        if n % 3 == 0:
            fig.add_artist(Line2D([.038, .962], [y+.041]*2, transform=fig.transFigure, color="#d8e3e9"))
        values = [row["encoder"] if n % 3 == 0 else "", row["model"],
                  f"{row['mean_kl']:,.3f}", f"{row['median_kl']:,.3f}", f"{row['rmse']:.4f}",
                  f"{row['radius_ratio']:.2f}×", f"{row['coverage90']:.1%}"]
        for j, value in enumerate(values):
            fig.text(x[j], y, value, ha="left" if j < 2 else "right", size=13,
                     color=COLORS[row["model"]] if j == 1 else INK, weight="bold" if j < 2 else "normal")
    fig.text(.047, .103, "Forward KL compares the analytical posterior to the estimate in nats. RMSE measures error in the two posterior means.",
             fontsize=11, color="#445e70")
    fig.text(.047, .061, "Radius ratio gives the median of the per-star ratios to the analytical radius. Coverage counts true pairs inside the 90% ellipse.",
             fontsize=11, color="#445e70")
    return fig


def matched_slides(encoder, pred, scores, rows, truth, noise, shared, folder):
    """Reuse the deck's six-panel layout and compare identical stars across encoders."""
    folder.mkdir(parents=True, exist_ok=True)
    named = {"Analytical": pred["Analytical"], f"{encoder} Gaussian": pred["Gaussian"],
             "Structured": pred["Structured"], BOUNDED: pred["Radius-bounded"]}
    named["Hybrid"] = MultivariateNormal(pred["Structured"].mean,
                                         scale_tril=pred["Radius-bounded"].scale_tril)
    losses = {"Structured": scores["Structured"], BOUNDED: scores["Radius-bounded"]}
    for group, indices in shared.items():
        for view in ("credible", "hybrid"):
            draw_grid(encoder, view, group, indices, rows, truth, noise, named, losses, output=folder)


def main():
    torch.set_num_threads(2)
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "path", "axes.unicode_minus": True})
    rows = np.arange(SELECTION_SIZE, 5000)
    with np.load(RAW / "npe_val.npz", allow_pickle=False) as raw:
        truth = torch.from_numpy(raw["theta"][rows])
        exact = MultivariateNormal(torch.from_numpy(raw["posterior_means"][rows]),
                                   covariance_matrix=torch.from_numpy(raw["posterior_covs"][rows]))
        noise = raw["curves"][rows, :, 2].mean(axis=1)
    ids = noise.argsort()[(np.array([.1, .5, .9]) * len(rows)).astype(int)]
    np.testing.assert_array_equal(rows[ids], [511, 1338, 579])
    runs = {encoder: load(encoder, rows, truth, exact) for encoder in ("M0", "M1", "M2")}
    records = [row for _, _, model_rows in runs.values() for row in model_rows]
    shared = {k: v.reshape(2, 5)[:, :3].ravel()
              for k, v in groups(runs["M0"][1]["Structured"]).items()}
    OUT.mkdir(parents=True, exist_ok=True)
    slide_sets = {"slide_grids": shared}
    if (RESULT_DIR / "M0/evidence_radius_bounded/smoke/posteriors.npz").exists():
        # Only the star IDs come from the pilot. Every prediction uses a full fit.
        pilot_rows, groups_in_deck, _, _ = m0_pilot()
        np.testing.assert_array_equal(rows[:len(pilot_rows)], pilot_rows)
        slide_sets["original_slide_cases"] = groups_in_deck
    (OUT / "slide_stars.json").write_text(json.dumps({
        name: {k: rows[v].tolist() for k, v in selection.items()}
        for name, selection in slide_sets.items()
    }, indent=2) + "\n")
    with (OUT / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    with PdfPages(OUT / "posterior-comparison.pdf") as pdf:
        def save(fig, stem):
            pdf.savefig(fig)
            fig.savefig(OUT / f"{stem}.svg")
            fig.savefig(OUT / f"{stem}.png", dpi=150)
            plt.close(fig)

        save(summary(records), "summary")
        for encoder, (pred, scores, _) in runs.items():
            for name, selection in slide_sets.items():
                matched_slides(encoder, pred, scores, rows, truth, noise, selection, OUT / name)
            save(contours(encoder, pred, scores, rows, truth, noise, ids,
                          "90% credible ellipses by measurement noise",
                          "Mean measurement uncertainty at the 10th, 50th and 90th percentiles of the held-out split."),
                 f"{encoder}-noise")
        for by in ("Structured", "Radius-bounded"):
            for encoder, (pred, scores, _) in runs.items():
                for label, group in groups(scores[by]).items():
                    title = f"{label.title()} 10 stars by {by} forward KL"
                    caption = "90% credible ellipses in (a, c) at individual scales. Values below each star give Structured / Radius-bounded forward KL in nats."
                    save(contours(encoder, pred, scores, rows, truth, noise, group, title, caption),
                         f"{encoder}-{by.lower()}-{label}")
    print(OUT)


if __name__ == "__main__":
    main()
