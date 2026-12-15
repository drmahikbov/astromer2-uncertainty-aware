"""Held-out comparisons for the periodic Hybrid fine-tuning experiment."""

from pathlib import Path

import numpy as np


# Draw the initial Hybrid last so its dashes remain visible over a matching line.
STYLES = {
    "exact": ("Exact", "#1f77b4", "-"),
    "frozen": ("Fine-tuned mean · frozen C", "#e56a00", "-"),
    "joint": ("Jointly fine-tuned mean and C", "#862fa8", "-"),
    "hybrid": ("Initial Hybrid", "#008a99", "--"),
}
CHI2_90 = -2 * np.log(0.1)  # Two coefficients.


def _ellipses(data, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    angles = np.linspace(0, 2 * np.pi, 257)
    circle = np.sqrt(CHI2_90) * np.stack((np.cos(angles), np.sin(angles)))
    ranking = np.argsort(data["structured_kl"], kind="stable")
    for name, indices in (("best", ranking[:10]), ("worst", ranking[-10:][::-1])):
        fig, axes = plt.subplots(2, 5, figsize=(18, 8), layout="constrained")
        fig.suptitle(f"{name.title()} 10 curves by Structured forward KL  ·  90% credible ellipses",
                     fontsize=17)
        for ax, i in zip(axes.flat, indices):
            for key, (label, color, style) in STYLES.items():
                factor = np.linalg.cholesky(data[f"{key}_covariance"][i])
                edge = data[f"{key}_mean"][i, :, None] + factor @ circle
                ax.plot(*edge, color=color, ls=style, lw=2, label=label)
            ax.scatter(*data["theta"][i], color="#14212e", s=34, marker="x",
                       zorder=5, label="Generating coefficients")
            ax.set_title(f"Curve {data['curve_index'][i]}  ·  mean σ {data['mean_sigma'][i]:.3f}"
                         f"\nStructured KL {data['structured_kl'][i]:.3f}", fontsize=12)
            ax.set_aspect("equal", adjustable="datalim")
            ax.margins(0.09)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
        for ax in axes[-1, :]:
            ax.set_xlabel("a")
        for ax in axes[:, 0]:
            ax.set_ylabel("c")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
        fig.savefig(output / f"{name}_forward_kl.png", dpi=160)
        plt.close(fig)


def _precision(data, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    sigma = data["mean_sigma"]
    groups = np.array_split(np.argsort(sigma, kind="stable"), 4)
    x = np.arange(4)
    fig, (error, radius, coverage) = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    fig.suptitle(f"Posterior accuracy by measurement noise  ·  {len(sigma):,} held-out curves",
                 fontsize=16)
    exact_cov = data["exact_covariance"]
    width = np.diagonal(exact_cov, axis1=1, axis2=2)
    error.plot(x, [np.sqrt(width[g].mean()) for g in groups], color=STYLES["exact"][1],
               lw=2, marker="o", label="Exact posterior SD (RMS)")
    radius.axhline(1, color="#405468", lw=1.2, ls=":")
    coverage.axhline(0.90, color="#405468", lw=1.2, ls=":")
    for key in ("frozen", "joint", "hybrid"):
        label, color, style = STYLES[key]
        mu, cov = data[f"{key}_mean"], data[f"{key}_covariance"]
        delta = mu - data["exact_mean"]
        ratio = (np.linalg.det(cov) / np.linalg.det(exact_cov)) ** 0.25
        whitened = np.linalg.solve(np.linalg.cholesky(cov), (mu - data["theta"])[..., None])
        covered = (whitened ** 2).sum(axis=(1, 2)) <= CHI2_90
        lines = dict(label=label, color=color, ls=style, lw=2, marker="o",
                     markerfacecolor="white" if key == "hybrid" else color)
        error.plot(x, [np.sqrt((delta[g] ** 2).mean()) for g in groups], **lines)
        radius.plot(x, [np.median(ratio[g]) for g in groups], **lines)
        coverage.plot(x, [covered[g].mean() for g in groups], **lines)
    error.set_title("Posterior mean RMSE per coefficient")
    radius.set_title("Median radius relative to exact")
    coverage.set_title("Coverage of 90% credible ellipses")
    coverage.set_ylim(-0.03, 1.03)
    coverage.yaxis.set_major_formatter(PercentFormatter(1))
    labels = [f"Q{i + 1}\n{np.median(sigma[g]):.3f}" for i, g in enumerate(groups)]
    for ax in (error, radius, coverage):
        ax.set_xticks(x, labels)
        ax.set_xlabel("Noise quartile and median curve mean σ")
    handles, labels = error.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
    fig.savefig(output / "precision.png", dpi=160)
    plt.close(fig)


def plot_comparison(posteriors, output):
    """Draw the same held-out rows for each model from a mapping or NPZ archive."""
    import matplotlib.pyplot as plt

    output = Path(output)
    data = dict(posteriors)
    with plt.rc_context({"axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.2,
                         "figure.constrained_layout.w_pad": 0.09,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#95a5b4", "legend.frameon": False,
                         "legend.fontsize": 11, "legend.handlelength": 3}):
        _ellipses(data, output)
        _precision(data, output)
