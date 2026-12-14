"""Compare matched Gaussian NPE fits using frozen M0 and/or raw light curves."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.distributions import MultivariateNormal, kl_divergence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lightcurve_npe.posterior.gaussian import GaussianNPE

REP = ROOT / "representations/periodic_v1/M0"
RAW = ROOT / "my-notebooks/data/synthetic"
OUT = ROOT / "results/npe-inputs"
SELECTION = 256
SEED = 42


class Posterior(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode != "embedding":
            self.readout = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 24))
        if mode == "curve":
            self.head = GaussianNPE(n_layers=1, embedding_dim=24, metadata_dim=0)
        else:
            self.head = GaussianNPE(metadata_dim=2 if mode == "embedding" else 26)

    def forward(self, x, z, metadata):
        if self.mode == "embedding":
            return self.head(z, metadata)
        # All curves have 200 observations, so a mean differs from a sum by a fixed factor.
        summary = self.readout(x).mean(dim=1)
        if self.mode == "curve":
            return self.head(summary[:, None, :], summary[:, :0])
        return self.head(z, torch.cat((metadata, summary), dim=-1))


def load(split):
    with np.load(RAW / f"{split}.npz") as raw, np.load(REP / f"{split}.npz") as rep:
        x = raw["curves"].astype(np.float32)
        np.testing.assert_array_equal(rep["curve_index"], np.arange(len(x)))
        for key in ("theta", "posterior_means", "posterior_covs"):
            np.testing.assert_array_equal(raw[key], rep[key])
        np.testing.assert_allclose(rep["uncertainties"], x[:, :, 2], rtol=1e-6)
        x[:, :, 2] = np.log(x[:, :, 2])
        return tuple(map(torch.from_numpy, (
            x, rep["pooled"].astype(np.float32), rep["means"][:, :2].astype(np.float32),
            raw["theta"].astype(np.float32), raw["posterior_means"], raw["posterior_covs"],
        )))


def run(mode, train, val, normalizers):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = Posterior(mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best = float("inf")
    history = []
    for epoch in range(1, 31):
        model.train()
        for i in torch.randperm(len(train[3]), generator=rng).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = -model(*(t[i] for t in train[:3])).log_prob(train[3][i]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = float(-model(*(t[:SELECTION] for t in val[:3])).log_prob(val[3][:SELECTION]).mean())
        if not np.isfinite(score):
            raise FloatingPointError(mode)
        history.append(score)
        if score < best:
            best, chosen = score, epoch
            state = {key: value.clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f"{mode} epoch {epoch}: selection NLL {score:.4f}", flush=True)
        if epoch - chosen >= 10:
            break
    torch.save({"state": state, "mode": mode, "seed": SEED, "normalizers": normalizers,
                "best_epoch": chosen, "selection_nll": history}, OUT / f"{mode}.pt")
    model.load_state_dict(state)
    with torch.no_grad():
        inputs = [t[SELECTION:] for t in val[:3]]
        predictions = [model(*batch) for batch in zip(*(t.split(256) for t in inputs), strict=True)]
        mean = torch.cat([p.mean for p in predictions]).double()
        chol = torch.cat([p.scale_tril for p in predictions]).double()
        predicted = MultivariateNormal(mean, scale_tril=chol)
        reference = MultivariateNormal(val[4][SELECTION:], covariance_matrix=val[5][SELECTION:])
        distances = torch.linalg.solve_triangular(
            chol, (val[3][SELECTION:] - mean).unsqueeze(-1), upper=False
        ).square().sum(dim=(-2, -1))
        metrics = {"mean_kl": float(kl_divergence(reference, predicted).mean()),
                   "median_area_ratio": float((chol.diagonal(dim1=-2, dim2=-1).prod(-1) /
                       reference.scale_tril.diagonal(dim1=-2, dim2=-1).prod(-1)).median()),
                   "coverage_90": float((distances <= -2 * np.log(0.1)).double().mean()),
                   "best_epoch": chosen}
    print(mode, metrics, flush=True)
    return metrics, (mean.numpy(), chol.numpy())


def plot(val, fits):
    mean = val[4][SELECTION:].numpy()
    chol = np.linalg.cholesky(val[5][SELECTION:].numpy())
    noise = val[0][SELECTION:, :, 2].numpy()
    noise = np.exp(noise).mean(axis=1)
    indices = np.argsort(noise)[(np.array([.1, .5, .9]) * len(noise)).astype(int)]
    angle = np.linspace(0, 2 * np.pi, 361)
    circle = np.sqrt(-2 * np.log(.1)) * np.array([np.cos(angle), np.sin(angle)])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for ax, i in zip(axes, indices, strict=True):
        for (label, (loc, scale)), color in zip(
            {"Analytical": (mean, chol), **fits}.items(),
            ("black", "tab:blue", "tab:orange", "tab:green"), strict=True,
        ):
            ax.plot(*(loc[i, :, None] + scale[i] @ circle), color=color, label=label)
            ax.scatter(*loc[i], c=color, s=15)
        ax.scatter(*val[3][SELECTION + i], color="red", marker="x", label="Truth")
        ax.set(title=f"Curve {SELECTION + i} · mean σ = {noise[i]:.3f}", xlabel="a", ylabel="c", aspect="equal")
    axes[0].legend()
    fig.savefig(OUT / "posteriors.png", dpi=160)


if __name__ == "__main__":
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    train, val = load("npe_train"), load("npe_val")
    plot_data = val
    normalizers = {}
    for idx, dims in ((0, (0, 1)), (2, (0,))):
        center = train[idx].mean(dim=dims)
        scale = train[idx].std(dim=dims, unbiased=False).clamp_min(1e-6)
        normalizers[idx] = (center, scale)
        train = tuple((t - center) / scale if i == idx else t for i, t in enumerate(train))
        val = tuple((t - center) / scale if i == idx else t for i, t in enumerate(val))
    metrics, fits = {}, {}
    for mode in ("embedding", "curve", "both"):
        metrics[mode], fits[mode] = run(mode, train, val, normalizers)
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot(plot_data, fits)
