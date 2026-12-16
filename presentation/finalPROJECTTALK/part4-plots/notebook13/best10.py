"""Recreate Notebook 13's best-ten grid and both three-column selections.

Run this file with NumPy, Matplotlib and LaTeX installed. The saved 64-curve
run is the one embedded in 13_evidence_npe.ipynb. The two axes files record
the limits from plot_ranked_ellipses at the notebook's original size and DPI.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUN = ROOT / "results/periodic_v1/M0/evidence_radius_bounded/smoke"
DATA = ROOT / "my-notebooks/data/synthetic/npe_val.npz"
MODELS = (
    # Saved key, legend, Notebook 13 colour, TIM's deck colour.
    ("exact", "Analytical", "#1f77b4", "#14242e"),
    ("Radius-bounded Evidence", "RADIUS (bounded evidence)", "#ff7f0e", "#c65520"),
    ("M0 Gaussian", "M0 Gaussian", "#2ca02c", "#176baa"),
    ("Structured", "STRUCTURED", "#d62728", "#007776"),
)
INK = "#14242e"
TITLE = r"Best 10 by STRUCTURED forward KL $\cdot$ 90\% credible ellipses"
STYLE = {
    "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": (r"\DeclareFontShape{OT1}{cmr}{m}{n}{<->cmr10}{}"
                            r"\DeclareFontShape{OML}{cmm}{m}{it}{<->cmmi10}{}"),
    "font.size": 11.5, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#65747e",
    "axes.linewidth": 0.85, "svg.fonttype": "path", "svg.hashsalt": "notebook13",
    "path.simplify": False,
}


def draw(saved, raw, *, talk=False, selection=None):
    worst = selection == "worst"
    frames = json.loads((HERE / ("axes-worst.json" if worst else "axes.json")).read_text())
    ids = saved["curve_index"]
    np.testing.assert_array_equal(saved["theta"], raw["theta"][ids])
    np.testing.assert_allclose(saved["exact_mean"], raw["posterior_means"][ids])
    np.testing.assert_allclose(saved["exact_covariance"], raw["posterior_covs"][ids])
    order = saved["Structured_forward_kl"].argsort(kind="stable")
    ranking = order[-10:][::-1] if worst else order[:10]
    assert len(ids) == 64 and list(ids[ranking]) == list(map(int, frames))
    cols = 3 if selection else 5
    # Drop columns 4 and 5 of each notebook row, preserving ranks 1–3 and 6–8.
    ranking = ranking.reshape(2, 5)[:, :cols].ravel()

    # The same 129 Cholesky-transformed points as Notebook 13.
    phi = np.linspace(0, 2 * np.pi, 129)
    q90 = -2 * np.log1p(-0.90)
    circle = np.sqrt(q90) * np.stack((np.cos(phi), np.sin(phi)))

    slide = talk and selection is not None
    width, height = (900, 428) if slide else (25 + 265*cols, 600)
    fig = plt.figure(figsize=(width/72, height/72))
    if not slide:
        title = TITLE.replace("Best 10", f"Six of the {selection} 10") if selection else TITLE
        fig.text(.5, 1-15/height, title, ha="center", va="center", fontsize=16)
    for n, i in enumerate(ranking):
        row, col = divmod(n, cols)
        key = int(ids[i])
        xmin, xmax, ymin, ymax = frames[str(key)]
        w = 147 if slide else 210
        h = w * (ymax-ymin) / (xmax-xmin)
        if slide:
            left, top = 80 + 298*col, 36 + 201*row
        else:
            left, top = 50 + 265*col, 69 + 266*row
        ax = fig.add_axes([left/width, 1-(top+h)/height, w/width, h/height])
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal")
        for model, label, color, talk_color in MODELS:
            mu = saved[model + "_mean"][i]
            cov = saved[model + "_covariance"][i]
            delta = np.linalg.cholesky(cov) @ circle
            np.testing.assert_allclose(np.sum(delta * np.linalg.solve(cov, delta), axis=0), q90)
            line = mu[:, None] + delta
            assert np.all((xmin < line[0]) & (line[0] < xmax))
            assert np.all((ymin < line[1]) & (line[1] < ymax))
            ax.plot(*line, color=talk_color if talk else color, lw=1.9 if talk else 1.6,
                    ls="--" if talk and model == "M0 Gaussian" else "-", label=label)
        ax.scatter(*saved["theta"][i], color="#be2f22" if talk else "black",
                   marker="x" if talk else "o", s=34 if talk else 15, zorder=5,
                   label="Generating coefficients")
        ax.tick_params(direction="in", top=True, right=True, width=.8, length=3.5, pad=3.5)
        ax.set_xlabel(r"$a$", fontsize=15, labelpad=0)
        ax.set_ylabel(r"$c$", fontsize=15, labelpad=9, rotation=0, va="center")

        sigma = raw["curves"][key, :, 2]
        structured = saved["Structured_forward_kl"][i]
        bounded = saved["Radius-bounded Evidence_forward_kl"][i]
        title = (rf"Curve {key} $\cdot\ \bar{{\sigma}}={sigma.mean():.3f}$ "
                 rf"$[{sigma.min():.3f},\, {sigma.max():.3f}]$")
        scores = rf"STRUCTURED KL {structured:.2f} $\cdot$ RADIUS KL {bounded:.2f}"
        x = (left+w/2)/width
        fig.text(x, 1-(top-(27 if slide else 26))/height, title, ha="center", va="center",
                 fontsize=14 if slide else 12.8)
        fig.text(x, 1-(top-10)/height, scores, ha="center", va="center",
                 fontsize=12.4 if slide else (11.2 if worst else 11.7))

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(.5, (12 if slide else 18)/height), ncol=5,
               fontsize=15 if slide else 13.5, frameon=False, handletextpad=.6,
               handlelength=1.7 if selection else 2, columnspacing=1.3 if selection else 2)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--six-only", action="store_true", help="Keep the original ten-panel exports untouched.")
    args = parser.parse_args()
    with mpl.rc_context(STYLE), np.load(RUN / "posteriors.npz") as saved, np.load(DATA) as raw:
        for selection in ("best", "worst") if args.six_only else (None, "best", "worst"):
            stem = selection + "6" if selection else "best10"
            fig = draw(saved, raw, selection=selection)
            for ext in ("svg", "pdf", "png"):
                fig.savefig(HERE / f"{stem}.{ext}", dpi=240, facecolor="white")
            plt.close(fig)
            talk = draw(saved, raw, talk=True, selection=selection)
            talk.savefig(HERE / f"{stem}-talk.svg", facecolor="white")
            plt.close(talk)

