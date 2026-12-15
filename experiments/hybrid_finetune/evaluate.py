"""Compare the three periodic posteriors after NLL checkpoint selection."""

import json

import numpy as np
import torch
from torch.distributions import MultivariateNormal, kl_divergence

from experiments.evidence_npe.evaluate import RAW, per_curve_metrics, summarize
from .plots import plot_comparison


@torch.no_grad()
def evaluate(models, val, output, runs, protocol):
    rows = torch.arange(protocol["validation_samples"], len(val.theta))
    with np.load(RAW / "npe_val.npz") as raw:
        truth = torch.from_numpy(raw["theta"][rows.numpy()]).double()
        torch.testing.assert_close(truth.float(), val.theta[rows], rtol=0, atol=0)
        exact = MultivariateNormal(
            torch.from_numpy(raw["posterior_means"][rows.numpy()]).double(),
            covariance_matrix=torch.from_numpy(raw["posterior_covs"][rows.numpy()]).double(),
        )
    noise = val.curves[rows, :, 2].mean(1)
    groups = noise.argsort(stable=True).tensor_split(4)

    def predict(net):
        parts = [net(val.representations[r], val.metadata[r], curves=val.curves[r])
                 for r in rows.split(protocol["batch_size"])]
        return MultivariateNormal(torch.cat([p.mean for p in parts]).double(),
                                  scale_tril=torch.cat([p.scale_tril for p in parts]).double())

    preds = {name: predict(model) for name, model in models.items()}
    structured = predict(models["hybrid"].structured)
    torch.testing.assert_close(preds["hybrid"].mean, structured.mean, rtol=0, atol=0)
    torch.testing.assert_close(preds["frozen"].scale_tril, preds["hybrid"].scale_tril, rtol=0, atol=0)
    arrays = dict(curve_index=rows.numpy(), mean_sigma=noise.numpy(), theta=truth.numpy(),
                  exact_mean=exact.mean.numpy(), exact_covariance=exact.covariance_matrix.numpy(),
                  structured_kl=kl_divergence(exact, structured).numpy())
    results = dict(protocol=protocol, runs=runs, evaluation_samples=len(rows), models={})
    for name, pred in preds.items():
        metrics = per_curve_metrics(exact, pred, truth)
        torch.testing.assert_close(metrics["forward_kl"], kl_divergence(exact, pred))
        nll = -pred.log_prob(truth)
        delta = (pred.mean - exact.mean).unsqueeze(-1)
        distance = torch.linalg.solve_triangular(exact.scale_tril, delta, upper=False).norm(dim=(-2, -1))

        def summary(indices):
            return dict(**summarize(metrics, indices), nll=nll[indices].mean().item(),
                        median_mean_distance=distance[indices].quantile(0.5).item(),
                        samples=len(nll[indices]))

        results["models"][name] = dict(overall=summary(slice(None)),
                                      noise_quartiles=[summary(g) for g in groups])
        arrays[f"{name}_mean"] = pred.mean.numpy()
        arrays[f"{name}_covariance"] = pred.covariance_matrix.numpy()
        print(f"{name:8} held-out NLL {nll.mean():.5f}   forward KL {metrics['forward_kl'].mean():.5f}")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "posteriors.npz", **arrays)
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    plot_comparison(arrays, output)
