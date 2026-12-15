"""Evaluate the stochastic LPV estimators on the shared test grid."""

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.special import entr, logsumexp


RUNS = (
    ("M0-STOCHASTIC", "categorical", "M0 categorical", "#1976a5", "-"),
    ("M0-STOCHASTIC", "lag_aware", "M0 lag-aware", "#1976a5", "--"),
    ("M1-STOCHASTIC-SIGMA", "categorical", "M1-Σ categorical", "#bf5b28", "-"),
    ("M1-STOCHASTIC-SIGMA", "lag_aware", "M1-Σ lag-aware", "#bf5b28", "--"),
)
LEVELS = np.array([0.25, 0.50, 0.68, 0.80, 0.90, 0.95])


@dataclass(frozen=True)
class Estimate:
    label: str
    log_probs: np.ndarray
    color: str
    line_style: str
    gamma: np.ndarray | None = None
    history: np.ndarray | None = None


@dataclass(frozen=True)
class Comparison:
    grid: np.ndarray
    periods: np.ndarray
    cycles: np.ndarray
    truth: np.ndarray
    median_sigma: np.ndarray
    estimates: tuple[Estimate, ...]


def load_comparison(representations, results):
    paths = Path(representations)
    results = Path(results)
    with np.load(paths / RUNS[0][0] / "test.npz", allow_pickle=False) as first:
        grid = first["theta_grid"]
        truth = first["theta_index"]
        order = first["curve_index"]
        reference = first["reference_log_probs"]
        uncertainties = first["uncertainties"]

    periods, counts = np.unique(grid[:, 0], return_counts=True)
    if not np.all(counts == counts[0]):
        raise ValueError("Expected the same number of coherence ratios per period")
    cycles = grid[:counts[0], 1] / periods[0]
    np.testing.assert_allclose(grid[:, 0], np.repeat(periods, len(cycles)))
    np.testing.assert_allclose(grid[:, 1], np.outer(periods, cycles).ravel())
    np.testing.assert_allclose(logsumexp(reference, axis=1), 0, atol=2e-6)

    estimates = [
        Estimate("Exact", reference, "#20252a", "-"),
        Estimate("Uniform", np.full_like(reference, -np.log(len(grid))), "#7e858b", ":"),
    ]
    for variant in dict.fromkeys(run[0] for run in RUNS):
        with np.load(paths / variant / "test.npz", allow_pickle=False) as export:
            for key, expected in (
                ("theta_grid", grid), ("theta_index", truth), ("curve_index", order),
                ("reference_log_probs", reference), ("uncertainties", uncertainties),
            ):
                np.testing.assert_array_equal(export[key], expected)

    for variant, method, label, color, style in RUNS:
        folder = results / variant / method
        with np.load(folder / "test_predictions.npz", allow_pickle=False) as predictions:
            np.testing.assert_array_equal(predictions["theta_grid"], grid)
            np.testing.assert_array_equal(predictions["theta_index"], truth)
            np.testing.assert_array_equal(predictions["curve_index"], order)
            log_probs = predictions["log_probs"].astype(np.float64)
            gamma = predictions["gamma_weights"]
        if log_probs.shape != reference.shape or not np.isfinite(log_probs).all():
            raise ValueError(f"Invalid posterior probabilities for {label}")
        np.testing.assert_allclose(logsumexp(log_probs, axis=1), 0, atol=2e-6)
        if gamma.shape != (7,) or np.any(gamma < 0):
            raise ValueError(f"Invalid gamma weights for {label}")
        np.testing.assert_allclose(gamma.sum(), 1, atol=1e-6)
        history = np.atleast_1d(np.genfromtxt(folder / "history.csv", names=True, delimiter=","))
        estimates.append(Estimate(label, log_probs, color, style, gamma, history))

    return Comparison(grid, periods, cycles, truth, np.median(uncertainties, axis=1), tuple(estimates))


def marginal_wasserstein(probability, reference, coordinates):
    """Per-curve area between posterior CDFs in physical units."""
    order = np.argsort(coordinates)
    cdf_gap = np.cumsum((probability - reference)[:, order], axis=1)
    return np.abs(cdf_gap[:, :-1]) @ np.diff(coordinates[order])


def _credible_statistics(probability, reference, truth):
    order = np.argsort(-probability, axis=1, kind="stable")
    mass = np.take_along_axis(probability, order, axis=1).cumsum(axis=1)
    reference_mass = np.take_along_axis(reference, order, axis=1).cumsum(axis=1)
    rank = (order == truth[:, None]).argmax(axis=1)
    rows = np.arange(len(truth))
    for level in LEVELS:
        last = (mass >= level).argmax(axis=1)
        yield dict(
            nominal=level, attained=mass[rows, last].mean(),
            reference_mass=reference_mass[rows, last].mean(),
            coverage=(rank <= last).mean(), mean_size=(last + 1).mean(),
        )


def _forward_kl(reference_log_probs, log_probs):
    reference = np.exp(reference_log_probs)
    log_ratio = np.zeros_like(reference)
    np.subtract(reference_log_probs, log_probs, out=log_ratio, where=reference > 0)
    return (reference * log_ratio).sum(axis=1)


def evaluate(comparison):
    reference = np.exp(comparison.estimates[0].log_probs)
    mean = reference @ comparison.grid
    rows = np.arange(len(comparison.truth))
    edges = np.quantile(comparison.median_sigma, [0.25, 0.50, 0.75])
    strata = np.searchsorted(edges, comparison.median_sigma)
    metrics, coverage, uncertainty = [], [], []
    for est in comparison.estimates:
        probability = np.exp(est.log_probs)
        nll = -est.log_probs[rows, comparison.truth]
        kl = _forward_kl(comparison.estimates[0].log_probs, est.log_probs)
        mean_error = np.abs(probability @ comparison.grid - mean).mean(axis=0)
        period_emd, coherence_emd = (
            marginal_wasserstein(probability, reference, axis).mean()
            for axis in comparison.grid.T
        )
        metrics.append(dict(
            model=est.label, nll=nll.mean(), forward_kl_mean=kl.mean(),
            forward_kl_median=np.median(kl), period_wasserstein_days=period_emd,
            coherence_wasserstein_days=coherence_emd,
            period_mean_mae_days=mean_error[0], coherence_mean_mae_days=mean_error[1],
        ))
        coverage.extend(dict(model=est.label, **entry) for entry in
                        _credible_statistics(probability, reference, comparison.truth))
        for quartile in range(4):
            selected = strata == quartile
            sigma = comparison.median_sigma[selected]
            if len(sigma):
                uncertainty.append(dict(
                    model=est.label, quartile=quartile + 1, n=len(sigma),
                    min_sigma=sigma.min(), max_sigma=sigma.max(),
                    nll=nll[selected].mean(), forward_kl=kl[selected].mean(),
                ))
    return metrics, coverage, uncertainty


def select_examples(comparison):
    """Select examples by the exact posterior alone, before reading learned predictions."""
    reference = np.exp(comparison.estimates[0].log_probs)
    heatmaps = reference.reshape(-1, len(comparison.periods), len(comparison.cycles))
    entropy = entr(reference).sum(axis=1)
    local_maxima = heatmaps == maximum_filter(heatmaps, size=(1, 3, 3), mode="constant")
    strong_modes = local_maxima & (heatmaps >= 0.30 * heatmaps.max(axis=(1, 2), keepdims=True))
    multimodal = np.zeros(len(heatmaps), dtype=bool)
    for row, modes in enumerate(strong_modes):
        coordinates = np.argwhere(modes)
        if len(coordinates) >= 2:
            separation = np.abs(coordinates[:, None] - coordinates[None, :]).max(axis=-1)
            multimodal[row] = np.any(separation >= 3)

    def representative(mask):
        rows = np.flatnonzero(mask)
        if not len(rows):
            raise ValueError("No exact posterior matches the requested example criterion")
        return rows[np.argmin(np.abs(entropy[rows] - np.median(entropy[rows])))]

    return {
        "Concentrated": representative((entropy <= np.quantile(entropy, 0.25)) & ~multimodal),
        "Diffuse": representative((entropy >= np.quantile(entropy, 0.75)) & ~multimodal),
        "Multimodal": representative(multimodal),
    }


def _posterior_examples(comparison, examples, *, scores=None, norm=None):
    models = (comparison.estimates[0], *comparison.estimates[2:])
    shape = (len(comparison.periods), len(comparison.cycles))
    if norm is None:
        maximum = max(np.exp(est.log_probs[list(examples.values())]).max() for est in models)
        norm = PowerNorm(gamma=0.5, vmin=0, vmax=maximum)
    ranked = scores is not None
    fig, axes = plt.subplots(
        len(examples), len(models), figsize=(13.5, 15.5 if ranked else 7.0), sharex=True, sharey=True,
        constrained_layout=True,
    )
    period_ticks = np.array([0, 3, 7, len(comparison.periods) - 1])
    coherence_ticks = np.array([0, 2, 5, len(comparison.cycles) - 1])
    for i, (kind, row) in enumerate(examples.items()):
        for j, est in enumerate(models):
            ax = axes[i, j]
            heat = ax.imshow(np.exp(est.log_probs[row]).reshape(shape).T,
                             origin="lower", aspect="auto", norm=norm, cmap="viridis")
            period, coherence = divmod(comparison.truth[row], shape[1])
            ax.plot(period, coherence, marker="+", color="white", markeredgewidth=1.1)
            if ranked and j > 0:
                score = f"KL {scores[row, j - 1]:.2f}"
                if i == 0:
                    ax.set_title(f"{est.label}\n{score}")
                else:
                    ax.set_title(score, loc="right", fontsize=9, pad=2)
            elif i == 0:
                ax.set_title(est.label)
            if j == 0:
                if ranked:
                    ax.set_ylabel(kind, rotation=0, ha="right", va="center", labelpad=7)
                else:
                    ax.set_ylabel(f"{kind} · row {row}\nCoherence [cycles]")
            if i == len(examples) - 1:
                ax.set_xlabel("Period [days]")
            ax.set_xticks(period_ticks, [f"{p:.0f}" for p in comparison.periods[period_ticks]])
            ax.set_yticks(coherence_ticks, [f"{c:.1f}" for c in comparison.cycles[coherence_ticks]])
    if ranked:
        fig.supylabel("Coherence [cycles]")
    fig.colorbar(heat, ax=axes, label="Posterior probability per grid point", shrink=0.84)
    return fig


def _credible_boundary(log_probs, shape, level):
    """Trace grid edges between selected cells and their complement."""
    order = np.argsort(-log_probs, kind="stable")
    count = np.searchsorted(np.cumsum(np.exp(log_probs[order])), level) + 1
    selected = np.zeros(log_probs.size, dtype=bool)
    selected[order[:count]] = True
    grid = selected.reshape(shape)

    vertical = np.pad(grid, ((1, 1), (0, 0)))
    horizontal = np.pad(grid, ((0, 0), (1, 1)))
    return [
        [(x - 0.5, y - 0.5), (x - 0.5, y + 0.5)]
        for x, y in np.argwhere(vertical[:-1] != vertical[1:])
    ] + [
        [(x - 0.5, y - 0.5), (x + 0.5, y - 0.5)]
        for x, y in np.argwhere(horizontal[:, :-1] != horizontal[:, 1:])
    ]


def _ranked_credible_sets(comparison, name, rows, scores):
    models = (comparison.estimates[0], *comparison.estimates[2:])
    styles = (
        ("#20252a", "-", 2.9),
        ("#0072b2", "-", 1.7),
        ("#008e72", "--", 1.8),
        ("#c45112", "-", 1.7),
        ("#963c91", "--", 1.8),
    )
    shape = (len(comparison.periods), len(comparison.cycles))
    period_ticks = np.array([0, 3, 7, shape[0] - 1])
    coherence_ticks = np.array([0, 2, 5, shape[1] - 1])
    fig, axes = plt.subplots(2, 5, figsize=(16.5, 7), sharex=True, sharey=True,
                             layout="constrained")
    fig.suptitle(f"{name.title()} 10 test curves by mean forward KL · 90% credible sets")
    for rank, (ax, row) in enumerate(zip(axes.flat, rows), start=1):
        for est, (color, style, width) in zip(models, styles):
            boundary = _credible_boundary(est.log_probs[row], shape, level=0.90)
            ax.add_collection(LineCollection(boundary, colors=color, linestyles=style,
                                             linewidths=width, capstyle="round", clip_on=False))
        period, coherence = divmod(comparison.truth[row], shape[1])
        ax.plot(period, coherence, marker="+", color="#20252a", ms=9, mew=1.6, zorder=5)
        ax.set_title(
            f"#{rank} · row {row} · median σ {comparison.median_sigma[row]:.3f}\n"
            f"Mean KL {scores[row].mean():.2f} nats", fontsize=10,
        )
        ax.set(xlim=(-0.65, shape[0] - 0.35), ylim=(-0.65, shape[1] - 0.35))
        ax.set_xticks(period_ticks, [f"{p:.0f}" for p in comparison.periods[period_ticks]])
        ax.set_yticks(coherence_ticks, [f"{c:.1f}" for c in comparison.cycles[coherence_ticks]])
        ax.set_axisbelow(True)
        ax.grid(color="#e4e7e9", linewidth=0.65)
    for ax in axes[-1]:
        ax.set_xlabel("Period [days]")
    for ax in axes[:, 0]:
        ax.set_ylabel("Coherence [cycles]")
    handles = [Line2D([], [], color=color, linestyle=style, linewidth=width, label=est.label)
               for est, (color, style, width) in zip(models, styles)]
    handles.append(Line2D([], [], color="#20252a", marker="+", linestyle="none", label="Generating class"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    return fig


def _ranked_posteriors(comparison, directory):
    reference = comparison.estimates[0].log_probs
    methods = comparison.estimates[2:]
    scores = np.column_stack([_forward_kl(reference, est.log_probs) for est in methods])
    averages = scores.mean(axis=1)
    ranks = np.argsort(averages, kind="stable")
    groups = {"best": ranks[:10], "worst": ranks[-10:][::-1]}
    extremes = np.concatenate(tuple(groups.values()))
    maximum = max(np.exp(est.log_probs[extremes]).max()
                  for est in (comparison.estimates[0], *methods))
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=maximum)
    figure_paths, table = {}, []
    for name, rows in groups.items():
        labels = {
            f"#{rank} · row {row}\nMedian σ {comparison.median_sigma[row]:.3f}\nMean KL {averages[row]:.2f}": row
            for rank, row in enumerate(rows, start=1)
        }
        fig = _posterior_examples(comparison, labels, scores=scores, norm=norm)
        fig.suptitle(f"{name.title()} 10 test curves by mean forward KL across the four NPEs")
        key = f"{name}_forward_kl"
        figure_paths[key] = directory / f"{key}.png"
        fig.savefig(figure_paths[key], dpi=140)
        plt.close(fig)
        fig = _ranked_credible_sets(comparison, name, rows, scores)
        key = f"{name}_credible_sets"
        figure_paths[key] = directory / f"{key}.png"
        fig.savefig(figure_paths[key], dpi=160)
        plt.close(fig)
        for rank, row in enumerate(rows, start=1):
            table.append(dict(
                group=name, rank=rank, test_row=row, generating_class=comparison.truth[row],
                median_sigma=comparison.median_sigma[row], mean_forward_kl=averages[row],
                **{est.label: scores[row, j] for j, est in enumerate(methods)},
            ))
    _write_csv(directory / "ranked_posteriors.csv", table)
    return figure_paths


def _marginal_examples(comparison, examples):
    models = (comparison.estimates[0], *comparison.estimates[2:])
    fig, axes = plt.subplots(len(examples), 2, figsize=(10.2, 7.3), constrained_layout=True)
    for i, (kind, row) in enumerate(examples.items()):
        for j, axis in enumerate(comparison.grid.T):
            ax = axes[i, j]
            support, mapping = np.unique(axis, return_inverse=True)
            for est in models:
                p = np.exp(est.log_probs[row])
                cdf = np.bincount(mapping, weights=p, minlength=len(support)).cumsum()
                ax.step(support, cdf, where="post", label=est.label,
                        color=est.color, linestyle=est.line_style)
            ax.axvline(axis[comparison.truth[row]], color="#8a9299", lw=1, ls=":")
            ax.set_xscale("log")
            ax.set_ylim(-0.02, 1.02)
            if j == 0:
                ax.set_ylabel(f"{kind}\nPosterior CDF")
            if i == len(examples) - 1:
                ax.set_xlabel(("Period [days]", "Coherence time [days]")[j])
    axes[0, 1].legend(loc="lower right", fontsize=8)
    return fig


def _coverage_plot(comparison, entries):
    fig, ax = plt.subplots(figsize=(6.2, 5.1), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color="#a1a9b1", lw=1, label="Calibrated")
    for est in comparison.estimates:
        rows = [row for row in entries if row["model"] == est.label]
        ax.plot([r["attained"] for r in rows], [r["coverage"] for r in rows],
                label=est.label, color=est.color, linestyle=est.line_style, marker="o", ms=3)
    ax.set(xlabel="Mean probability assigned to the credible set",
           ylabel="Fraction of generating labels covered", xlim=(0.2, 1.02), ylim=(0.2, 1.02))
    ax.legend(fontsize=8, loc="lower right")
    return fig


def _uncertainty_plot(comparison, entries):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), constrained_layout=True, sharex=True)
    for ax, key, label in zip(axes, ("nll", "forward_kl"), ("Label NLL [nats]", "Mean forward KL [nats]")):
        for est in comparison.estimates:
            rows = [r for r in entries if r["model"] == est.label]
            ax.plot([r["quartile"] for r in rows], [r[key] for r in rows], marker="o", ms=3,
                    label=est.label, color=est.color, linestyle=est.line_style)
        ax.set(xlabel="Median measurement uncertainty quartile", ylabel=label)
        ax.xaxis.set_major_locator(FixedLocator(range(1, 5)))
    axes[1].legend(fontsize=8)
    return fig


def _depth_weights(comparison):
    fig, ax = plt.subplots(figsize=(9.2, 3.9), constrained_layout=True)
    depth = np.arange(7)
    for i, est in enumerate(comparison.estimates[2:]):
        ax.bar(depth + (i - 1.5) * 0.18, est.gamma, width=0.17, color=est.color,
               hatch="//" if est.line_style == "--" else None, label=est.label)
    ax.set_xticks(depth, ["Input", *[f"Block {n}" for n in range(1, 7)]])
    ax.set(ylabel="Learned pooling weight")
    ax.legend(ncols=2, fontsize=8)
    return fig


def _training_history(comparison):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    for ax, field, title in zip(axes, ("train_nll", "val_nll"), ("Training", "Validation")):
        for est in comparison.estimates[2:]:
            ax.plot(est.history["epoch"], est.history[field], color=est.color,
                    linestyle=est.line_style, label=est.label)
            if field == "val_nll":
                best = np.argmin(est.history[field])
                ax.scatter(est.history["epoch"][best], est.history[field][best], color=est.color, s=14)
        ax.set(xlabel="Epoch", ylabel="Label NLL [nats]", title=title)
    axes[0].legend(fontsize=8)
    return fig


def _write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(comparison, directory):
    """Create the report tables and standalone figures, returning metrics and figure paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metrics, coverage, uncertainty = evaluate(comparison)
    examples = select_examples(comparison)
    _write_csv(directory / "test_metrics.csv", metrics)
    _write_csv(directory / "credible_sets.csv", coverage)
    _write_csv(directory / "uncertainty_quartiles.csv", uncertainty)
    _write_csv(directory / "examples.csv", [
        dict(shape=kind, test_row=row, generating_class=comparison.truth[row])
        for kind, row in examples.items()
    ])
    figures = {}
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}):
        for key, plot, extra in (
            ("posterior_examples", _posterior_examples, (examples,)),
            ("marginal_examples", _marginal_examples, (examples,)),
            ("credible_coverage", _coverage_plot, (coverage,)),
            ("uncertainty_strata", _uncertainty_plot, (uncertainty,)),
            ("gamma_weights", _depth_weights, ()),
            ("training_history", _training_history, ()),
        ):
            fig = plot(comparison, *extra)
            path = directory / f"{key}.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            figures[key] = path
        figures.update(_ranked_posteriors(comparison, directory))
    return metrics, figures
