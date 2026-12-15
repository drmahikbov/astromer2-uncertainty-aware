"""Fit a continuous mixture NPE using a frozen, stochastic-only ASTROMER export."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from lightcurve_npe.posterior.mixture import RadiusBoundedMixtureNPE

from .continuous import DATA, NAME
from .generate import save_split
from .npe import BATCH_SIZE, LR, PATIENCE, SEED, VARIANTS, save_checkpoint, sha256


REPRESENTATIONS = Path("representations") / NAME
RUNS = Path("results") / NAME
CHECKPOINTS = Path("weights/npe") / NAME


class MixtureSplit:
    """Join pooled depths with matched raw curves and continuous generating labels."""

    def __init__(self, variant, split):
        path = REPRESENTATIONS / variant / f"{split}.npz"
        source = DATA / path.name
        with np.load(path, allow_pickle=False) as export, np.load(source, allow_pickle=False) as raw:
            self.provenance = json.loads(str(export["provenance"]))
            if (Path(self.provenance["checkpoint"]).name != variant
                    or self.provenance["artificial_masking"]
                    or self.provenance["uncertainty_conditioned"] != (variant == VARIANTS[1])):
                raise ValueError(f"Unexpected stochastic encoder in {path}")
            raw_curves, theta = raw["curves"], raw["theta"]
            n = len(raw_curves)
            np.testing.assert_array_equal(export["curve_index"], np.arange(n))
            np.testing.assert_array_equal(export["theta"], theta)
            np.testing.assert_allclose(export["uncertainties"], raw_curves[..., 2], rtol=1e-6)
            metadata = export["means"][:, :2]
            np.testing.assert_allclose(metadata, raw_curves[..., :2].mean(axis=1), rtol=1e-5, atol=5e-5)
            self.representations = torch.from_numpy(export["pooled"]).float()
            self.metadata = torch.from_numpy(metadata).float()
            self.theta = torch.from_numpy(theta).double()
            self.curves = torch.from_numpy(raw_curves).float()
        if self.representations.shape != (n, 7, 256) or self.theta.shape != (n, 2):
            raise ValueError(f"Incorrect split dimensions for {path}")
        self.hashes = dict(source=sha256(source), export=sha256(path))

    def posterior(self, model, rows):
        return model(self.representations[rows], self.metadata[rows], curves=self.curves[rows])

    def loss(self, model, rows):
        # Using log coordinates subtracts a label-only Jacobian from physical NLL.
        return -self.posterior(model, rows).log_density(self.theta[rows]).mean()

    def batches(self):
        return torch.arange(len(self.theta)).split(BATCH_SIZE)


@torch.no_grad()
def validation_nll(model, val):
    model.eval()
    total = sum(len(rows) * val.loss(model, rows).item() for rows in val.batches())
    return total / len(val.theta)


def fit(model, train, val, folder, signature):
    """Keep the best validation checkpoint and recover interrupted epoch runs."""
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=3, factor=0.5, threshold=0.0,
    )
    progress = folder / "progress.pt"
    history = []
    best = dict(epoch=0, val_nll=float("inf"))
    if progress.exists():
        saved = torch.load(progress, weights_only=True)
        if saved["signature"] != signature:
            raise ValueError(f"Mismatched run at {progress}")
        history, best = saved["history"], saved["best"]
        model.load_state_dict(saved["current"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        rng.set_state(saved["rng"])

    for epoch in range(len(history) + 1, signature["epochs"] + 1):
        if len(history) - best["epoch"] >= PATIENCE:
            break
        model.train()
        total = 0.0
        for rows in torch.randperm(len(train.theta), generator=rng).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = train.loss(model, rows)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += len(rows) * loss.item()
        train_nll = total / len(train.theta)
        score = validation_nll(model, val)
        if not np.isfinite(train_nll + score):
            raise FloatingPointError("Nonfinite mixture log density")
        history.append([epoch, train_nll, score])
        scheduler.step(score)
        if score < best["val_nll"]:
            best = dict(epoch=epoch, val_nll=score, model_state_dict={
                k: v.detach().clone() for k, v in model.state_dict().items()
            })
        save_checkpoint(dict(best=best, signature=signature, history=history,
                             current=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), rng=rng.get_state()), progress)
        print(f"Epoch {epoch:03d}   Train NLL {train_nll:.5f}   Val NLL {score:.5f}", flush=True)
    save_checkpoint(dict(signature=signature, history=history, **best), folder / "best.pt")
    progress.unlink(missing_ok=True)


@torch.no_grad()
def evaluate(model, test, output, selected):
    model.eval()
    results = []
    for rows in test.batches():
        posterior = test.posterior(model, rows)
        mixture = posterior.mixture
        components = mixture.component_distribution
        results.append((posterior.log_density(test.theta[rows]), mixture.mixture_distribution.probs,
                        components.loc, components.scale_tril))
    log_density, weights, means, factors = (torch.cat(parts).numpy() for parts in zip(*results))
    if not np.isfinite(log_density).all():
        raise FloatingPointError("Nonfinite held-out mixture density")
    save_split(output / "test_predictions.npz", theta=test.theta.numpy(),
               curve_index=np.arange(len(test.theta)), log_density=log_density,
               weights=weights, means=means, scale_tril=factors,
               gamma_weights=model.aggregator.weights.numpy(), log_bounds=model.log_bounds.numpy())
    with (output / "history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_nll", "val_nll"))
        writer.writerows(selected["history"])
    summary = dict(best_epoch=selected["epoch"], val_nll=selected["val_nll"],
                   test_nll=float(-log_density.mean()), coordinates="log period, log coherence cycles")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


def run(variant, epochs):
    torch.manual_seed(SEED)
    manifest = json.loads((DATA / "manifest.json").read_text())
    config = manifest["config"]
    splits = {name: MixtureSplit(variant, name) for name in manifest["split_order"]}
    train, val, test = (splits[key] for key in ("npe_train", "npe_val", "test"))
    metadata_mean = train.metadata.mean(dim=0)
    metadata_std = train.metadata.std(dim=0, unbiased=False).clamp_min(1e-5)
    encoder_hash = train.provenance["checkpoint_sha256"]
    for name, split in splits.items():
        if (split.provenance["checkpoint_sha256"] != encoder_hash
                or len(split.theta) != manifest["counts"][name]):
            raise ValueError(f"Mismatched {variant} export for {name}")
        split.metadata = (split.metadata - metadata_mean) / metadata_std

    model_config = dict(period_bounds=config["period_bounds"],
                        coherence_cycles_bounds=config["coherence_cycles_bounds"], n_components=4)
    signature = dict(variant=variant, model_config=model_config, encoder=encoder_hash,
                     metadata_mean=metadata_mean.tolist(), metadata_std=metadata_std.tolist(),
                     sources={key: split.hashes for key, split in splits.items()},
                     epochs=epochs, seed=SEED, lr=LR, batch_size=BATCH_SIZE, patience=PATIENCE)
    model = RadiusBoundedMixtureNPE(**model_config)
    folder = CHECKPOINTS / variant
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "best.pt"
    if not path.exists():
        fit(model, train, val, folder, signature)
    selected = torch.load(path, weights_only=True)
    if selected["signature"] != signature:
        raise ValueError(f"Existing weights belong to another run: {path}")
    model.load_state_dict(selected["model_state_dict"])
    np.testing.assert_allclose(validation_nll(model, val), selected["val_nll"], atol=1e-6)
    output = RUNS / variant
    output.mkdir(parents=True, exist_ok=True)
    evaluate(model, test, output, selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(args.threads)
    run(args.variant, args.epochs)
