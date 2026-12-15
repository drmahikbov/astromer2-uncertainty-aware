"""Compare stochastic LPV mixture densities with a continuous-prior reference."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.special import logsumexp, ndtri

from lightcurve_npe.simulators.stochastic_lpv import StochasticLPVConfig


VARIANTS = ("M0-STOCHASTIC", "M1-STOCHASTIC-SIGMA")
STYLES = (("#0072b2", "-"), ("#c45112", "--"))
CONFIG = StochasticLPVConfig()
BOUNDS = np.log([CONFIG.period_bounds, CONFIG.coherence_cycles_bounds])
WIDTHS = BOUNDS[:, 1] - BOUNDS[:, 0]
LOG_AREA = np.log(WIDTHS).sum()


def _mixture_density(prediction, rows, z):
    """Log density with respect to d log(P) d log(tau/P), batched over curves."""
    weights = prediction["weights"][rows]
    means = prediction["means"][rows]
    scale = prediction["scale_tril"][rows]
    log_density = np.full((len(rows), len(z)), -np.inf)
    # The two Gaussian constants cancel in the change of coordinates.
    for k in range(weights.shape[1]):
        first = (z[:, 0] - means[:, k, 0, None]) / scale[:, k, 0, 0, None]
        second = (z[:, 1] - means[:, k, 1, None] - scale[:, k, 1, 0, None] * first)
        second /= scale[:, k, 1, 1, None]
        determinant = scale[:, k, 0, 0] * scale[:, k, 1, 1]
        with np.errstate(divide="ignore"):
            component = np.log(weights[:, k] / determinant)[:, None] - 0.5 * (first**2 + second**2)
        np.logaddexp(log_density, component, out=log_density)
    return log_density + 0.5 * (z**2).sum(axis=1) - LOG_AREA


def _midpoint_grid(periods, cycles):
    axes = []
    for values, bounds in zip((periods, cycles), BOUNDS):
        midpoints = (np.arange(len(values)) + 0.5) / len(values)
        np.testing.assert_allclose(np.log(values), bounds[0] + np.ptp(bounds) * midpoints)
        axes.append(ndtri(midpoints))
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)


def _evaluate(prediction, reference, z):
    rows = reference["curve_index"]
    scores = np.empty(len(rows))
    mass = np.empty(len(rows))
    covered = np.empty(len(rows), dtype=bool) if prediction is not None else None
    log_cell_area = LOG_AREA - np.log(len(z))
    for first in range(0, len(rows), 32):
        batch = slice(first, first + 32)
        log_reference = reference["log_probs"][batch].reshape(len(rows[batch]), -1)
        np.testing.assert_allclose(logsumexp(log_reference, axis=1), 0, atol=1e-6)
        if prediction is None:
            log_q = -LOG_AREA
            mass[batch] = 1
        else:
            log_q = _mixture_density(prediction, rows[batch], z)
            mass[batch] = np.exp(logsumexp(log_q, axis=1) + log_cell_area)
            covered[batch] = _in_credible_region(log_q, prediction["log_density"][rows[batch]])
        ratio = log_reference - log_cell_area - log_q
        scores[batch] = np.sum(np.exp(log_reference) * ratio, axis=1)
    return scores, mass, covered.mean() if covered is not None else None


def _in_credible_region(log_grid, log_truth):
    """Check whether less than 90% of posterior mass is denser than the truth."""
    mass = np.exp(log_grid - log_grid.max(axis=1, keepdims=True))
    denser = np.sum(mass, axis=1, where=log_grid > log_truth[:, None])
    return denser <= 0.9 * mass.sum(axis=1)


def _reference_diagnostics(reference, z, log_truth):
    """Reference coverage and marginal spreads on the head's normal-score axes."""
    n = len(log_truth)
    stds = np.empty((n, 2))
    covered = np.empty(n, dtype=bool)
    log_cell_area = LOG_AREA - np.log(len(z))
    for first in range(0, n, 32):
        batch = slice(first, first + 32)
        log_mass = reference["log_probs"][batch].reshape(-1, len(z))
        covered[batch] = _in_credible_region(log_mass - log_cell_area, log_truth[batch])
        mass = np.exp(log_mass)
        variance = mass @ (z**2) - (mass @ z)**2
        stds[batch] = np.sqrt(np.maximum(variance, 0))
    return covered.mean(), np.median(stds, axis=0)


def _period_kl(prediction, rows, log_period_mass, period_z):
    """Marginalize coherence analytically in the predicted Gaussian mixture."""
    loc = prediction["means"][rows, :, 0, None]
    scale = prediction["scale_tril"][rows, :, 0, 0, None]
    weights = prediction["weights"][rows, :, None]
    # The normal quantile Jacobian cancels the Gaussian constant. Multiplying
    # by the log-period cell width leaves 1/n_periods times the density ratio.
    with np.errstate(divide="ignore"):
        components = np.log(weights / scale) - 0.5 * ((period_z - loc) / scale)**2
    log_model = logsumexp(components, axis=1) + 0.5 * period_z**2 - np.log(len(period_z))
    return np.sum(np.exp(log_period_mass) * (log_period_mass - log_model), axis=1)


def _load_prediction(directory, theta):
    with np.load(directory / "test_predictions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["curve_index"], np.arange(len(theta)))
        np.testing.assert_allclose(saved["theta"], theta, rtol=1e-6)
        np.testing.assert_allclose(saved["log_bounds"], BOUNDS)
        prediction = {key: saved[key].astype(np.float64) for key in
                      ("weights", "means", "scale_tril", "log_density", "gamma_weights")}
    if not all(np.isfinite(array).all() for array in prediction.values()):
        raise ValueError(f"Nonfinite predictions in {directory}")
    weights = prediction["weights"]
    factor = prediction["scale_tril"]
    if weights.ndim != 2 or len(weights) != len(theta) or (weights < 0).any():
        raise ValueError(f"Invalid mixture weights in {directory}")
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(prediction["gamma_weights"].sum(), 1, atol=1e-6)
    if factor.shape != (*weights.shape, 2, 2) or np.any(factor.diagonal(axis1=-2, axis2=-1) <= 0):
        raise ValueError(f"Invalid component factors in {directory}")
    np.testing.assert_array_equal(factor[..., 0, 1], 0)
    return prediction


def _outline(ax, log_values, axes, color, style, width):
    """Trace the 90% highest-density region in equal-area log coordinates."""
    ordered = np.sort(log_values.ravel())[::-1]
    mass = np.cumsum(np.exp(ordered - ordered[0]))
    level = ordered[np.searchsorted(mass, 0.9 * mass[-1])]
    # Mirror any above-threshold edge value about the contour level to close
    # the region on the finite support boundary, halfway to the outer node.
    extended = np.pad(log_values, 1, mode="edge")
    for edge in (extended[0], extended[-1], extended[:, 0], extended[:, -1]):
        edge[:] = level - np.abs(edge - level)
    coordinates = []
    for values in axes:
        step = values[1] - values[0]
        coordinates.append(np.r_[values[0] - step, values, values[-1] + step])
    ax.contour(*coordinates, extended.T, levels=[level], colors=[color],
               linestyles=[style], linewidths=[width])


def _ranked_figure(group, rows, reference, predictions, scores, theta, sigma, z):
    shape = (len(reference["periods"]), len(reference["cycles"]))
    axes = (np.log(reference["periods"]), np.log(reference["cycles"]))
    indices = reference["curve_index"][rows]
    densities = [_mixture_density(p, indices, z).reshape(len(rows), *shape) for p in predictions]
    fig, panels = plt.subplots(2, 5, figsize=(16.5, 7.1), layout="constrained",
                               sharex=True, sharey=True)
    fig.suptitle(f"{group.title()} 10 curves by mean forward KL · 90% credible regions")
    for rank, (ax, row, index) in enumerate(zip(panels.flat, rows, indices)):
        _outline(ax, reference["log_probs"][row], axes, "#1f272f", "-", 2.3)
        for values, (color, style) in zip(densities, STYLES):
            _outline(ax, values[rank], axes, color, style, 1.9)
        period, coherence = theta[index]
        ax.scatter(np.log(period), np.log(coherence / period), color="#1f272f", marker="+",
                   s=74, linewidths=1.7, zorder=5)
        ax.set_title(f"#{rank + 1} · row {index} · median σ {sigma[index]:.3f}\n"
                     f"M0 KL {scores[row, 0]:.2f} · M1 KL {scores[row, 1]:.2f}", fontsize=10)
        ax.set_xticks(np.log([20, 40, 80, 180]), ["20", "40", "80", "180"])
        ax.set_yticks(np.log([0.7, 1.5, 3, 8]), ["0.7", "1.5", "3", "8"])
        ax.set(xlim=BOUNDS[0] + [-0.02, 0.02], ylim=BOUNDS[1] + [-0.02, 0.02])
        ax.set_axisbelow(True)
        ax.grid(color="#e4e7e9", linewidth=0.65)
    for ax in panels[-1]:
        ax.set_xlabel("Period [days]")
    for ax in panels[:, 0]:
        ax.set_ylabel("Coherence [cycles]")
    handles = [Line2D([], [], color="#1f272f", lw=2.3, label="Numerical reference")]
    handles.extend(Line2D([], [], color=color, ls=style, lw=1.9, label=variant)
                   for variant, (color, style) in zip(VARIANTS, STYLES))
    handles.append(Line2D([], [], color="#1f272f", marker="+", ls="none", label="Generating parameters"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    return fig


def _training_figure(results, predictions):
    fig, panels = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for k, (variant, prediction, (color, style)) in enumerate(zip(VARIANTS, predictions, STYLES)):
        history = np.atleast_1d(np.genfromtxt(results / variant / "history.csv", names=True, delimiter=","))
        for ax, field, title in zip(panels[:2], ("train_nll", "val_nll"), ("Training", "Validation")):
            ax.plot(history["epoch"], history[field], color=color, ls=style, label=variant)
            ax.set(title=title, xlabel="Epoch", ylabel="Density NLL [nats]")
            if field == "val_nll":
                best = history[np.argmin(history[field])]
                ax.scatter(best["epoch"], best[field], color=color, s=20)
        panels[2].bar(np.arange(7) + (k - 0.5) * 0.38, prediction["gamma_weights"],
                      color=color, width=0.36)
    panels[2].set_xticks(np.arange(7), ["Input", "1", "2", "3", "4", "5", "6"])
    panels[2].set(title="ASTROMER depth", xlabel="Embedding or block", ylabel="Pooling weight")
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    return fig


def write_mixture_report(results, test_path):
    """Regenerate the held-out scores and plots from saved continuous predictions."""
    results = Path(results)
    output = results / "figures"
    output.mkdir(exist_ok=True)
    with np.load(test_path, allow_pickle=False) as raw:
        theta = raw["theta"]
        uncertainties = raw["curves"][..., 2]
        sigma = np.median(uncertainties, axis=1)
        total_precision = (uncertainties ** -2).sum(axis=1)
    with np.load(results / "reference.npz", allow_pickle=False) as saved:
        ref = {key: saved[key] for key in saved.files}
    rows = ref["curve_index"]
    if len(np.unique(rows)) != len(rows) or len(rows) < 20 or np.any(rows < 0):
        raise ValueError("Expected at least 20 unique reference curves")
    np.testing.assert_allclose(ref["theta"], theta[rows], rtol=1e-6)
    z = _midpoint_grid(ref["periods"], ref["cycles"])
    predictions = [_load_prediction(results / variant, theta) for variant in VARIANTS]
    period_z = z.reshape(len(ref["periods"]), -1, 2)[:, 0, 0]
    period_mass = logsumexp(ref["log_probs"], axis=2)
    metrics = []
    kl_columns = []
    for name, prediction in zip(("Prior", *VARIANTS), (None, *predictions)):
        kl, mass, coverage = _evaluate(prediction, ref, z)
        if prediction is None:
            period_kl = (np.exp(period_mass) * (period_mass + np.log(len(period_z)))).sum(axis=1)
        else:
            period_kl = _period_kl(prediction, rows, period_mass, period_z)
        nll = np.full(len(theta), LOG_AREA) if prediction is None else -prediction["log_density"]
        metrics.append(dict(model=name, test_nll=nll.mean(), matched_nll=nll[rows].mean(),
                            mean_kl=kl.mean(), median_kl=np.median(kl),
                            period_kl=period_kl.mean(), conditional_kl=(kl - period_kl).mean(),
                            coverage_90=coverage,
                            mean_abs_mass_error=np.abs(mass - 1).mean()))
        if prediction is not None:
            kl_columns.append(kl)
    log_truth = ref["log_likelihood_true"] - ref["log_evidence"] - LOG_AREA
    reference_nll = -log_truth.mean()
    reference_coverage, reference_std = _reference_diagnostics(ref, z, log_truth)
    metrics.append(dict(model="Reference", test_nll=reference_nll if len(rows) == len(theta) else None,
                        matched_nll=reference_nll, mean_kl=0, median_kl=0, period_kl=0, conditional_kl=0,
                        coverage_90=reference_coverage, mean_abs_mass_error=None))
    with (output / "test_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    scores = np.column_stack(kl_columns)
    ranking = np.argsort(scores.mean(axis=1), kind="stable")
    np.savetxt(output / "ranked_forward_kl.csv", np.column_stack((rows, scores))[ranking],
               fmt=("%d", "%.10g", "%.10g"), delimiter=",", header="test_row," + ",".join(VARIANTS),
               comments="")
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig = _training_figure(results, predictions)
        fig.savefig(output / "training.png", dpi=140)
        plt.close(fig)
        for group, selected in (("best", ranking[:10]), ("worst", ranking[-10:][::-1])):
            fig = _ranked_figure(group, selected, ref, predictions, scores, theta, sigma, z)
            fig.savefig(output / f"{group}_credible_sets.png", dpi=140)
            plt.close(fig)
    diagnostics = dict(n_test=len(theta), n_reference=len(rows), grid=ref["log_probs"].shape[1:],
                       fraction_m1_lower_kl=(scores[:, 1] < scores[:, 0]).mean(),
                       median_reference_std=reference_std,
                       median_sd_limit=np.median((1 + 0.05 * total_precision[rows]) ** -0.5),
                       n_refined=len(ref["refinement_tv"]), mean_tv=ref["refinement_tv"].mean(),
                       max_evidence_error=ref["refinement_log_evidence_error"].max(),
                       max_dense_error=float(ref["max_dense_error"]))
    return metrics, diagnostics
