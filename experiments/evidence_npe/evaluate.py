"""Compare held-out Gaussian posteriors with the analytical solution."""

import json

import numpy as np
import torch
from torch.distributions import MultivariateNormal, kl_divergence

from lightcurve_npe.posterior.datasets import load_structured_split
from lightcurve_npe.posterior.gaussian import GaussianNPE
from lightcurve_npe.posterior.structured import StructuredGaussianNPE
from lightcurve_npe.simulators.periodic import PeriodicSimulator

from .export import RAW, ROOT


BASELINE_WEIGHTS = ROOT / "weights/npe/periodic_v1/M0"
BASELINE_REP = ROOT / "representations/periodic_v1/M0"


def baseline_predictions(rows, device, *, selection_size, batch_size, seed, encoder="M0",
                         encoder_signature=None):
    representation = BASELINE_REP.parent / encoder / "npe_val.npz"
    weights = BASELINE_WEIGHTS.parent / encoder
    split = load_structured_split(representation, RAW / "npe_val.npz", variant=encoder)
    if encoder_signature is not None and split.encoder_signature != encoder_signature:
        raise ValueError(f"{encoder} pooled summaries and final tokens use different checkpoints.")
    with np.load(representation, allow_pickle=False) as data:
        index = data["curve_index"]
        np.testing.assert_array_equal(np.sort(index[:selection_size]), np.arange(selection_size))
    inverse_index = np.argsort(index)
    for name, klass, path in (
        (f"{encoder} Gaussian", GaussianNPE, f"gaussian/seed_{seed}/model.pt"),
        ("Structured", StructuredGaussianNPE,
         f"structured_mean_fusion_rms_precision/seed_{seed}_epochs_100/model.pt"),
    ):
        checkpoint = torch.load(weights / path, map_location="cpu", weights_only=True)
        if (checkpoint["encoder_sha256"] != split.encoder_signature
                or checkpoint["validation_samples"] != selection_size):
            raise ValueError(f"Incompatible baseline checkpoint at {path}.")
        model = klass(**checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        means, factors = [], []
        for batch in rows.split(batch_size):
            positions = inverse_index[batch.numpy()]
            metadata = (split.metadata[positions] - checkpoint["metadata_mean"]) / checkpoint["metadata_std"]
            extra = {} if klass is GaussianNPE else {"curves": split.curves[positions].to(device)}
            pred = model(split.representations[positions].to(device), metadata.to(device), **extra)
            means.append(pred.mean.cpu().double())
            factors.append(pred.scale_tril.cpu().double())
        yield name, MultivariateNormal(torch.cat(means), scale_tril=torch.cat(factors))


def per_curve_metrics(reference, prediction, truth):
    delta = prediction.mean - reference.mean
    whitened = torch.linalg.solve_triangular(prediction.scale_tril, delta[..., None], upper=False)
    mean_kl = whitened.square().sum(dim=(-2, -1)) / 2
    covariance_kl = kl_divergence(
        reference, MultivariateNormal(reference.mean, scale_tril=prediction.scale_tril)
    )
    return {
        "forward_kl": mean_kl + covariance_kl,
        "mean_error_kl": mean_kl,
        "covariance_error_kl": covariance_kl,
        "squared_mean_error": delta.square(),
        "area_ratio": (prediction.entropy() - reference.entropy()).exp(),
        "radius_ratio": (0.5 * (prediction.entropy() - reference.entropy())).exp(),
        "distance_squared": 2 * (prediction.log_prob(prediction.mean) - prediction.log_prob(truth)),
    }


def summarize(metrics, rows):
    result = {}
    for name in ("forward_kl", "mean_error_kl", "covariance_error_kl", "area_ratio", "radius_ratio"):
        values = metrics[name][rows].numpy()
        result[f"mean_{name}"] = float(values.mean())
        result[f"median_{name}"] = float(np.median(values))
    squared_error = metrics["squared_mean_error"][rows]
    result["posterior_mean_rmse"] = squared_error.mean().sqrt().item()
    result["posterior_mean_rmse_by_coefficient"] = squared_error.mean(dim=0).sqrt().tolist()
    result["coverage"] = {
        str(level): (metrics["distance_squared"][rows] <= -2 * np.log1p(-level)).double().mean().item()
        for level in (0.50, 0.68, 0.90, 0.95)
    }
    return result


def plot_ellipses(reference, predictions, truth, rows, noise, quartiles, output):
    import matplotlib.pyplot as plt

    angles = torch.linspace(0, 2 * torch.pi, 129, dtype=torch.float64)
    circle = torch.stack((angles.cos(), angles.sin())) * np.sqrt(-2 * np.log1p(-0.90))
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    fig.suptitle("90% posterior credible ellipses across measurement-noise quartiles")
    for q, quartile in enumerate(quartiles):
        for ax, i in zip(axes[:, q], quartile[[len(quartile) // 4, 3 * len(quartile) // 4]].tolist()):
            for name, posterior in {"Exact": reference, **predictions}.items():
                boundary = posterior.mean[i, :, None] + posterior.scale_tril[i] @ circle
                ax.plot(*boundary.numpy(), label=name)
            ax.scatter(*truth[i].numpy(), color="black", s=15, label="Generating coefficients")
            ax.set(title=f"Q{q + 1} · curve {rows[i]} · mean σ {noise[i]:.3f}",
                   xlabel="a", ylabel="c", aspect="equal")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def predict_evidence(model, split, rows, batch_size, device):
    means, factors = [], []
    for batch in rows.split(batch_size):
        tokens, extra = split.inputs(batch.numpy(), device)
        posterior = model(tokens, **extra)
        means.append(posterior.mean.cpu().double())
        factors.append(posterior.scale_tril.cpu().double())
    return MultivariateNormal(torch.cat(means), scale_tril=torch.cat(factors))


def plot_ranked_ellipses(reference, predictions, truth, rows, raw_curves, curve_kl, output):
    import matplotlib.pyplot as plt

    ranking = curve_kl["Structured"].argsort(stable=True)
    angles = torch.linspace(0, 2 * torch.pi, 129, dtype=torch.float64)
    circle = torch.stack((angles.cos(), angles.sin())) * np.sqrt(-2 * np.log1p(-0.90))
    for name, ranked in (("best", ranking[:10]), ("worst", ranking[-10:].flip(0))):
        fig, axes = plt.subplots(2, 5, figsize=(18, 8), layout="constrained")
        fig.suptitle(f"{name.title()} 10 by Structured forward KL · 90% credible ellipses")
        for ax, i in zip(axes.flat, ranked.tolist()):
            for label, posterior in {"Exact": reference, **predictions}.items():
                boundary = posterior.mean[i, :, None] + posterior.scale_tril[i] @ circle
                style = {"color": "#008a99", "linestyle": "--", "linewidth": 2.2} if label == "Hybrid" else {}
                ax.plot(*boundary.numpy(), label=label, **style)
            ax.scatter(*truth[i].numpy(), color="black", s=14, label="Generating coefficients")
            sigma = raw_curves[rows[i], :, 2]
            scores = f"Structured KL {curve_kl['Structured'][i]:.2f}"
            if "Radius-bounded Evidence" in curve_kl:
                scores += f" · Bounded KL {curve_kl['Radius-bounded Evidence'][i]:.2f}"
            if "Hybrid" in curve_kl:
                scores += f"\nHybrid KL {curve_kl['Hybrid'][i]:.2f}"
            ax.set(title=f"Curve {rows[i]} · σ {sigma.mean():.3f} [{sigma.min():.3f}, {sigma.max():.3f}]\n{scores}",
                   xlabel="a", ylabel="c")
            ax.set_aspect("equal", adjustable="datalim")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
        fig.savefig(output / f"{name}_forward_kl.png", dpi=160)
        plt.close(fig)


@torch.no_grad()
def evaluate(model, selected, split, output, *, device, selection_size, batch_size, seed, original=None):
    rows = torch.arange(selection_size, len(split.theta))
    reference_path = RAW / "npe_val.npz"
    with np.load(reference_path, allow_pickle=False) as data:
        raw_curves = data["curves"][:len(split.theta)].astype(np.float32)
        order = np.argsort(raw_curves[..., 0], axis=1, kind="stable")
        raw_curves = np.take_along_axis(raw_curves, order[..., None], axis=1)
        np.testing.assert_array_equal(split.theta.numpy(), data["theta"][:len(split.theta)].astype(np.float32))
        np.testing.assert_array_equal(split.observations.numpy(), raw_curves[..., [0, 2]])
        np.testing.assert_array_equal(split.mask.numpy(), np.ones(raw_curves.shape[:2], dtype=bool))
        truth = torch.from_numpy(data["theta"][rows.numpy()]).double()
        reference = MultivariateNormal(
            torch.from_numpy(data["posterior_means"][rows.numpy()]).double(),
            covariance_matrix=torch.from_numpy(data["posterior_covs"][rows.numpy()]).double(),
        )
    mask = split.mask[rows]
    noise = (split.observations[rows, :, 1] * mask).sum(dim=-1) / mask.sum(dim=-1)
    quartiles = noise.argsort(stable=True).tensor_split(4)
    time, sigma = split.observations[rows].double().unbind(dim=-1)
    weight = torch.where(mask, sigma.clamp_min(1e-8).reciprocal().square(), 0.0)
    phase = 2 * PeriodicSimulator().omega * time
    phase_concentration = torch.hypot((weight * phase.cos()).sum(-1),
                                       (weight * phase.sin()).sum(-1)) / weight.sum(-1)
    phase_quartiles = phase_concentration.argsort(stable=True).tensor_split(4)
    label = ("Radius-bounded Evidence" if selected["architecture"] == "RadiusBoundedEvidenceGaussianNPE"
             else "Evidence")
    encoder = split.provenance.get("variant", "M0")
    predictions = {
        label: predict_evidence(model, split, rows, batch_size, device),
        **dict(baseline_predictions(
            rows, device, selection_size=selection_size, batch_size=batch_size, seed=seed,
            encoder=encoder, encoder_signature=split.provenance["checkpoint_sha256"],
        )),
    }
    if original is not None:
        predictions["Original Evidence"] = predict_evidence(original, split, rows, batch_size, device)
    curve_kl = {}
    result = dict(encoder=encoder, protocol=selected["protocol"],
                  best_epoch=selected["best_epoch"], best_val_nll=selected["best_val_loss"],
                  evaluation_samples=len(rows), models={})
    arrays = {"curve_index": rows.numpy(), "mean_sigma": noise.numpy(), "theta": truth.numpy(),
              "phase_concentration": phase_concentration.numpy(),
              "exact_mean": reference.mean.numpy(), "exact_covariance": reference.covariance_matrix.numpy()}
    for name, posterior in predictions.items():
        metrics = per_curve_metrics(reference, posterior, truth)
        torch.testing.assert_close(metrics["forward_kl"], kl_divergence(reference, posterior))
        curve_kl[name] = metrics["forward_kl"]
        result["models"][name] = dict(
            overall=summarize(metrics, slice(None)),
            noise_quartiles=[
                dict(quartile=i, samples=len(q), mean_sigma_min=noise[q].min().item(),
                     mean_sigma_max=noise[q].max().item(), **summarize(metrics, q))
                for i, q in enumerate(quartiles, start=1)
            ],
            phase_concentration_quartiles=[
                dict(quartile=i, samples=len(q), r_min=phase_concentration[q].min().item(),
                     r_max=phase_concentration[q].max().item(), **summarize(metrics, q))
                for i, q in enumerate(phase_quartiles, start=1)
            ],
        )
        arrays.update({f"{name}_{key}": value.numpy() for key, value in metrics.items()})
        arrays[f"{name}_mean"] = posterior.mean.numpy()
        arrays[f"{name}_covariance"] = posterior.covariance_matrix.numpy()

    output.mkdir(parents=True, exist_ok=True)
    plot_ellipses(reference, predictions, truth, rows, noise, quartiles, output / "ellipses.png")
    plot_ranked_ellipses(reference, predictions, truth, rows, raw_curves, curve_kl, output)
    np.savez_compressed(output / "posteriors.npz", **arrays)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print({name: metrics["overall"]["mean_forward_kl"] for name, metrics in result["models"].items()}, flush=True)
    return result
