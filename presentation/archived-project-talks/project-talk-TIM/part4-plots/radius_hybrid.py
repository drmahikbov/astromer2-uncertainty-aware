"""Export the Part IV comparisons from saved full runs, without model training.

Run with the same Python and LaTeX setup as structured-comparison.ipynb.
The figure dimensions, typography, axis locator, margins and contour construction
are taken from that notebook. Retain the STRUCTURED data limits for both models.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results/periodic_v1/M0"
RADIUS = RESULTS / "evidence_radius_bounded/full"
HYBRID = RESULTS / "hybrid_finetune/bounded_epoch2"
NAMES = {"M0": "M0 Gaussian", "STRUCTURED": "Structured",
         "RADIUS RATIO": "Radius-bounded Evidence", "HYBRID": "joint"}
TEAL, INK, BLUE, RED = "#007776", "#14242e", "#176baa", "#be2f22"
THRESHOLD = -2 * np.log1p(-0.90)
angle = np.linspace(0, 2*np.pi, 361)
circle = np.sqrt(THRESHOLD) * np.stack((np.cos(angle), np.sin(angle)))

mpl.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": (r"\DeclareFontShape{OT1}{cmr}{m}{n}{<->cmr10}{}"
                            r"\DeclareFontShape{OML}{cmm}{m}{it}{<->cmmi10}{}"),
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "svg.fonttype": "path", "font.size": 15, "svg.hashsalt": "periodic-v1",
    "axes.edgecolor": "#65747e", "axes.linewidth": 0.85, "axes.labelcolor": INK,
    "xtick.color": "#192733", "ytick.color": "#192733", "text.color": INK,
    "axes.axisbelow": True, "grid.color": "#dce6eb", "grid.linewidth": 0.8,
    "path.simplify": False,
})


def scores(reference, estimate, truth):
    mu, cov = reference
    mean, fitted = estimate
    prec = np.linalg.inv(fitted)
    def square(delta):
        return np.einsum("ni,nij,nj->n", delta, prec, delta)
    log_ratio = np.linalg.slogdet(fitted)[1] - np.linalg.slogdet(cov)[1]
    mean_kl = 0.5 * square(mean - mu)
    cov_kl = 0.5 * ((prec @ cov).trace(axis1=1, axis2=2) - 2 + log_ratio)
    kl = mean_kl + cov_kl
    return kl, {
        "posterior_mean_rmse": np.sqrt(np.mean((mean - mu)**2)),
        "median_radius_ratio": np.median(np.exp(log_ratio / 4)),
        "mean_forward_kl": kl.mean(),
        "coverage": np.mean(square(truth - mean) <= THRESHOLD),
        "mean_mean_error_kl": mean_kl.mean(),
        "mean_covariance_error_kl": cov_kl.mean(),
    }


def load_runs():
    a = np.load(RADIUS / "posteriors.npz")
    b = np.load(HYBRID / "posteriors.npz")
    meta_a, meta_b = [json.loads((d / "metrics.json").read_text()) for d in (RADIUS, HYBRID)]
    for key in ("curve_index", "theta", "mean_sigma", "exact_mean", "exact_covariance"):
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_array_equal(a["curve_index"], np.arange(256, 5000))
    assert meta_a["best_epoch"] == 67 and meta_b["runs"]["joint"]["best_epoch"] == 30
    assert meta_a["evaluation_samples"] == meta_b["evaluation_samples"] == 4744
    with np.load(ROOT / "my-notebooks/data/synthetic/npe_val.npz") as raw:
        np.testing.assert_array_equal(a["theta"], raw["theta"][256:])
        np.testing.assert_allclose(a["exact_mean"], raw["posterior_means"][256:], atol=1e-12)
        np.testing.assert_allclose(a["exact_covariance"], raw["posterior_covs"][256:], atol=1e-12)
        strength = (raw["curves"][1338, :, 2]**-2).sum()
    truth = a["theta"]
    pred = {"Analytical": (a["exact_mean"], a["exact_covariance"])}
    losses = {}
    for name, key in {**NAMES, "Start": "hybrid", "Frozen": "frozen"}.items():
        data, meta = (a, meta_a) if key in meta_a["models"] else (b, meta_b)
        pred[name] = data[key + "_mean"], data[key + "_covariance"]
        losses[name], measured = scores(pred["Analytical"], pred[name], truth)
        saved = meta["models"][key]["overall"]
        for metric, value in measured.items():
            expected = saved[metric]["0.9"] if metric == "coverage" else saved[metric]
            np.testing.assert_allclose(value, expected, rtol=1e-10)
        print(name, *(f"{v:.6f}" for v in measured.values()))
    assert losses["HYBRID"].mean() < min(losses[name].mean() for name in ("Frozen", "Start"))
    np.testing.assert_allclose(losses["STRUCTURED"], b["structured_kl"], atol=1e-10)
    order = a["Structured_forward_kl"].argsort()
    noise = a["mean_sigma"]
    ids = noise.argsort()[(np.array([0.1, 0.5, 0.9])*len(noise)).astype(int)]
    np.testing.assert_array_equal(ids + 256, [511, 1338, 579])
    samples = {"noise": ids, "best": order[:10], "worst": order[-10:][::-1]}
    return pred, losses, truth, noise, samples, strength


def figure(height, model):
    fig = plt.figure(figsize=(900/72, height/72), dpi=100)
    fig.text(0.045, 1-12/height, r"90\% credible regions", fontsize=18, color="#192733", va="center")
    handles = [Line2D([], [], color=color, lw=2.5, ls="--" if label == "M0" else "-", label=label)
               for label, color in [(model, TEAL), ("Analytical", INK), ("M0", BLUE)]]
    handles.append(Line2D([], [], marker="x", ls="", color=RED, markersize=8, mew=2, label="True pair"))
    fig.legend(handles=handles, ncol=4, frameon=False, labelcolor=INK,
               prop={"size": 17}, handlelength=1.9, handletextpad=0.45,
               loc="center", mode="expand", bbox_to_anchor=(0.294, 1-12/height, 0.661, 0),
               borderaxespad=0, borderpad=0)
    return fig


def plot_star(ax, i, model, pred, truth, *, small, wide):
    means = {name: val[0][i] for name, val in pred.items()}
    paths = {name: means[name][:, None] + np.linalg.cholesky(val[1][i]) @ circle
             for name, val in pred.items()}
    # Recreate the original viewport before drawing a different model.
    for name in ["STRUCTURED", "Analytical", "M0"] + ([model] if wide else []):
        ax.update_datalim(paths[name].T)
    ax.update_datalim(truth[i:i+1])
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.075)
    ax.apply_aspect()
    ax.set_aspect("equal", adjustable="box")
    ax.set_autoscale_on(False)
    for name, color in [(model, TEAL), ("Analytical", INK), ("M0", BLUE)]:
        ax.plot(*paths[name], color=color, lw=1.7 if small else 2.3,
                ls="--" if name == "M0" else "-", zorder=4 if name == "Analytical" else 2)
        if name == model:
            ax.fill(*paths[name], color=color, alpha=0.08, edgecolor="none")
        if name != "Analytical":
            ax.scatter(*means[name], s=16 if small else 29, facecolor="white" if name == "M0" else color,
                       edgecolor=color, linewidth=1.5, zorder=3)
    ax.scatter(*truth[i], marker="x", s=33 if small else 67, color=RED,
               linewidth=1.6 if small else 2.2, zorder=5)
    # Point from the exact centre towards the fitted centre, stopping at the frame.
    limits = np.array([ax.get_xlim(), ax.get_ylim()])
    origin = means["Analytical"]
    delta = means[model] - origin
    target = np.where(delta > 0, limits[:, 1], limits[:, 0])
    fraction = np.min((target - origin) / delta)
    if fraction < 1:
        assert model == "RADIUS RATIO" and not wide
        edge = origin + fraction * delta
        unit = delta / np.linalg.norm(delta) * np.ptp(limits[0]) / ax.bbox.width * ax.figure.dpi / 72
        ax.annotate("", xy=edge - 2*unit, xytext=edge - (23 if small else 35)*unit,
                    arrowprops=dict(arrowstyle="-|>", lw=2.3, color=TEAL, mutation_scale=15,
                                    shrinkA=0, shrinkB=0), zorder=6)
    if wide or model == "HYBRID":
        assert np.all(paths[model] > limits[:, :1]) and np.all(paths[model] < limits[:, 1:])
    if small:
        ax.set(xticks=[], yticks=[])
    else:
        ax.grid(True)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(direction="in", top=True, right=True, length=4, pad=4, width=0.9)
        ax.set_xlabel("$a$", fontsize=19, labelpad=0)
        ax.set_ylabel("$c$", fontsize=19, rotation=0, labelpad=11, va="center")


def export(fig, name, title):
    fig.savefig(HERE / f"{name}.svg", metadata={"Date": None, "Title": title})
    plt.close(fig)


def compare(pred, losses, truth, noise, samples):
    for model, stem, wide in [("RADIUS RATIO", "radius", False),
                              ("RADIUS RATIO", "radius-wide", True), ("HYBRID", "hybrid", False)]:
        for view, rows in samples.items():
            small = view != "noise"
            fig = figure(398 if small else 268, model)
            for n, i in enumerate(rows):
                if small:
                    x, y = 106 + 172*(n % 5), 293 - 166*(n // 5)
                    ax = fig.add_axes([(x-69)/900, (y-55)/398, 138/900, 110/398])
                    ax.set_title(f"Star {i+256}", size=16, pad=6)
                    for method, offset, align, color in [(model, -9, "right", TEAL), ("M0", 9, "left", BLUE)]:
                        loss = losses[method][i]
                        value = f"{loss:.3f}" if loss < 100 else f"{loss:,.1f}"
                        fig.text((x+offset)/900, (y-74)/398, value, color=color, size=16, ha=align)
                    fig.text(x/900, (y-74)/398, "/", color="#425f73", ha="center")
                else:
                    ax = fig.add_axes([(76 + 298*n)/900, 43/268, 214/900, 160/268])
                    regime = ("Low", "Medium", "High")[n]
                    ax.set_title(rf"{regime} noise $\cdot$ $\bar{{\sigma}} = {noise[i]:.3f}$ mag",
                                 fontsize=17, pad=10)
                plot_star(ax, i, model, pred, truth, small=small, wide=wide)
            if small:
                caption = (rf"Forward KL (nats) $\quad$ {model} / M0 $\qquad\cdot\qquad$ "
                           "Ranked by STRUCTURED forward KL")
                fig.text(.5, .034, caption, ha="center", fontsize=17, color="#192733")
            export(fig, f"{stem}-{view}", f"{model} vs. M0 and analytical, 90 percent regions, {view}")


def geometry(pred, strength):
    """Compare widths only. Centre the measured 90% ellipses on a common origin."""
    row = 1338 - 256
    contours = {name: np.linalg.cholesky(pred[name][1][row]) @ circle
                for name in ("STRUCTURED", "Analytical", "RADIUS RATIO")}
    rmin, rmax = np.sqrt(THRESHOLD / (1 + strength * np.array([0.95, 0.05])))
    radii = np.linalg.norm(contours["RADIUS RATIO"], axis=0)
    assert rmin <= radii.min() <= radii.max() <= rmax
    for bounded in (False, True):
        fig = plt.figure(figsize=(380/72, 244/72))
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 380), ylim=(0, 244))
        ax.set_axis_off()
        origin = np.array([[119], [122]])
        def draw(points, color, label, y, direction, dashed=False):
            xy = origin + 663 * points
            ax.plot(*xy, color=color, ls="--" if dashed else "-", lw=1.6 if dashed else 2.1)
            if color == TEAL:
                ax.fill(*xy, color=color, alpha=0.09)
            # The leader starts on the measured contour.
            anchor = np.argmax(points[0] + direction * points[1])
            x0, y0 = xy[:, anchor]
            ax.plot([x0, x0 + abs(y0 - y), 234], [y0, y, y], color=color, lw=1.1)
            ax.text(240, y, label, fontsize=17, va="center", color=color)
        if not bounded:
            draw(contours["STRUCTURED"], TEAL, "STRUCTURED", 186, 0.6)
            draw(contours["Analytical"], INK, "Analytical", 92, -0.65)
        else:
            ax.plot(*(origin + 663 * contours["STRUCTURED"]), color="#ccdbe2", lw=1.3)
            unit = circle / np.sqrt(THRESHOLD)
            draw(unit * rmax, "#b74817", rf"$r_{{\max}}={rmax:.3f}$", 198, 1, True)
            draw(contours["RADIUS RATIO"], TEAL, "RADIUS RATIO", 122, 0)
            draw(unit * rmin, INK, rf"$r_{{\min}}={rmin:.3f}$", 46, -1, True)
        ax.scatter(*origin, color=INK, s=18)
        export(fig, "geometry-" + ("bounds" if bounded else "initial"),
               "Star 1338, 90 percent regions translated to a common centre")


if __name__ == "__main__":
    predictions, kl, pairs, uncertainty, views, W = load_runs()
    geometry(predictions, W)
    compare(predictions, kl, pairs, uncertainty, views)

