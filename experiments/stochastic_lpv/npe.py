"""Fit and evaluate categorical NPEs on frozen stochastic LPV representations."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lightcurve_npe.posterior.categorical import CategoricalNPE

from .generate import save_split


VARIANTS = ("M0-STOCHASTIC", "M1-STOCHASTIC-SIGMA")
METHODS = ("categorical", "lag_aware")
SPLITS = ("npe_train", "npe_val", "test")
SEED = 42
LR = 1e-3
PATIENCE = 10
BATCH_SIZE = 256


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class Split:
    def __init__(self, path, limit, lag_directory=None):
        with np.load(path, allow_pickle=False) as data:
            labels = data["theta_index"]
            self.grid = data["theta_grid"]
            self.index = data["curve_index"][:limit]
            self.source = Path(str(data["source_dataset"]))
            self.provenance = json.loads(str(data["provenance"]))
            self.representations = torch.from_numpy(data["pooled"][:limit].copy()).float()
            self.metadata = torch.from_numpy(data["means"][:limit, :2].copy()).float()
            self.labels = torch.from_numpy(labels[:limit].copy()).long()
            np.testing.assert_array_equal(
                self.grid[labels], data["theta"], err_msg=f"Grid/label mismatch in {path}"
            )
        n = len(self.labels)
        np.testing.assert_array_equal(self.index, np.arange(n))
        if self.representations.shape != (n, 7, 256) or self.metadata.shape != (n, 2):
            raise ValueError(f"Unexpected representation or metadata shape in {path}")
        self.lags = None
        if lag_directory is not None:
            with np.load(lag_directory / path.name, allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw["theta_grid"], self.grid)
                np.testing.assert_array_equal(raw["curve_index"][:limit], self.index)
                if str(raw["source_sha256"]) != sha256(self.source):
                    raise ValueError(f"Lag features come from a different dataset: {path}")
                self.lags = torch.from_numpy(raw["features"][:limit].copy())
            if self.lags.shape[:2] != (n, len(self.grid)):
                raise ValueError(f"Unexpected candidate feature shape in {path}")

    def logits(self, model, rows):
        inputs = self.representations[rows], self.metadata[rows]
        if self.lags is None:
            return model.logits(*inputs)
        return model.logits(*inputs, self.lags[rows])


def prepare_lags(source_directory, lag_directory):
    from lightcurve_npe.posterior.stochastic_lag import lag_features

    lag_directory.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        source = source_directory / f"{split}.npz"
        digest = sha256(source)
        destination = lag_directory / source.name
        if destination.exists():
            with np.load(destination, allow_pickle=False) as previous:
                if str(previous["source_sha256"]) != digest:
                    raise ValueError(f"Lag cache would mix datasets: {destination}")
            continue
        with np.load(source, allow_pickle=False) as data:
            curves, grid = data["curves"], data["theta_grid"]
        features = lag_features(curves, grid)
        if features.shape[:2] != (len(curves), len(grid)) or not np.isfinite(features).all():
            raise ValueError(f"Invalid lag features for {source}")
        save_split(destination, features=features, theta_grid=grid,
                   curve_index=np.arange(len(curves)), source_sha256=np.asarray(digest))
        print(f"{split}: cached {features.shape}", flush=True)


def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def build_model(method, config):
    if method == "lag_aware":
        from lightcurve_npe.posterior.stochastic_lag import LagAwareCategoricalNPE

        return LagAwareCategoricalNPE(**config)
    return CategoricalNPE(**config)


@torch.no_grad()
def predict(model, split):
    model.eval()
    return torch.cat([
        F.log_softmax(split.logits(model, rows).double(), dim=-1)
        for rows in torch.arange(len(split.labels)).split(BATCH_SIZE)
    ])


def fit(model, train, val, checkpoint, signature, epochs):
    best_path = checkpoint / "best.pt"
    progress_path = checkpoint / "progress.pt"
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = []
    best = {"epoch": 0, "val_nll": float("inf")}
    if progress_path.exists():
        progress = torch.load(progress_path, weights_only=True)
        if progress["signature"] != signature:
            raise ValueError(f"Existing progress belongs to another experiment: {checkpoint}")
        model.load_state_dict(progress["model"])
        optimizer.load_state_dict(progress["optimizer"])
        rng.set_state(progress["rng"])
        history, best = progress["history"], progress["best"]

    for epoch in range(len(history) + 1, epochs + 1):
        if epoch - 1 - best["epoch"] >= PATIENCE:
            break
        model.train()
        total = 0.0
        for rows in torch.randperm(len(train.labels), generator=rng).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(train.logits(model, rows), train.labels[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(rows)
        val_nll = F.nll_loss(predict(model, val), val.labels).item()
        train_nll = total / len(train.labels)
        history.append([epoch, train_nll, val_nll])
        if not np.isfinite(val_nll + train_nll):
            raise FloatingPointError("Nonfinite NPE loss")
        if val_nll < best["val_nll"]:
            best = {"epoch": epoch, "val_nll": val_nll,
                    "model_state_dict": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        save_checkpoint(dict(signature=signature, best=best, history=history,
                             model=model.state_dict(), optimizer=optimizer.state_dict(),
                             rng=rng.get_state()), progress_path)
        print(f"Epoch {epoch:03d}   Train NLL {train_nll:.5f}   Val NLL {val_nll:.5f}", flush=True)
    save_checkpoint(dict(signature=signature, history=history, **best), best_path)
    progress_path.unlink(missing_ok=True)


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    folder = args.representations / args.variant
    lag_directory = args.lag_directory if args.method == "lag_aware" else None
    splits = {
        split: Split(folder / f"{split}.npz", args.limit, lag_directory)
        for split in SPLITS
    }
    train, val, test = (splits[split] for split in SPLITS)
    for split in (val, test):
        np.testing.assert_array_equal(split.grid, train.grid)
        if split.provenance["checkpoint_sha256"] != train.provenance["checkpoint_sha256"]:
            raise ValueError("Representation splits come from different encoder checkpoints")

    mean = train.metadata.mean(dim=0)
    scale = train.metadata.std(dim=0, unbiased=False).clamp_min(1e-5)
    for split in splits.values():
        split.metadata = (split.metadata - mean) / scale

    config = ({"feature_dim": train.lags.shape[-1]} if train.lags is not None
              else {"n_classes": len(train.grid)})
    model = build_model(args.method, config)
    signature = dict(variant=args.variant, method=args.method, model_config=config,
                     encoder=train.provenance["checkpoint_sha256"], grid=train.grid.tolist(),
                     metadata_mean=mean.tolist(), metadata_scale=scale.tolist(),
                     sources=[str(s.source) for s in splits.values()],
                     representation_sha256=[sha256(folder / f"{key}.npz") for key in SPLITS],
                     lag_sha256=[sha256(lag_directory / f"{key}.npz") for key in SPLITS]
                     if lag_directory is not None else None,
                     counts=[len(s.labels) for s in splits.values()], epochs=args.epochs,
                     seed=SEED, patience=PATIENCE, batch_size=BATCH_SIZE, learning_rate=LR)
    checkpoint = args.checkpoints / args.variant / args.method
    output = args.results / args.variant / args.method
    checkpoint.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint / "best.pt"
    if not best_path.exists():
        fit(model, train, val, checkpoint, signature, args.epochs)
    best = torch.load(best_path, weights_only=True)
    if signature != best["signature"]:
        raise ValueError(f"Checkpoint does not match this experiment: {best_path}")
    model.load_state_dict(best["model_state_dict"])
    validation_nll = F.nll_loss(predict(model, val), val.labels).item()
    np.testing.assert_allclose(validation_nll, best["val_nll"], atol=1e-6)
    test_log_probs = predict(model, test)
    save_split(output / "test_predictions.npz", log_probs=test_log_probs.numpy(),
               theta_index=test.labels.numpy(), theta_grid=test.grid, curve_index=test.index,
               gamma_weights=model.aggregator.weights.detach().numpy())
    with (output / "history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_nll", "val_nll"))
        writer.writerows(best["history"])
    metrics = dict(best_epoch=best["epoch"], val_nll=validation_nll,
                   test_nll=F.nll_loss(test_log_probs, test.labels).item())
    (output / "summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--method", choices=METHODS, default="categorical")
    parser.add_argument("--prepare-lags", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("my-notebooks/data/synthetic/stochastic_lpv_v1"))
    parser.add_argument("--representations", type=Path, default=Path("representations/stochastic_lpv_v1"))
    parser.add_argument("--lag-directory", type=Path, default=Path("representations/stochastic_lpv_v1/lag_features"))
    parser.add_argument("--checkpoints", type=Path, default=Path("weights/npe/stochastic_lpv_v1"))
    parser.add_argument("--results", type=Path, default=Path("results/stochastic_lpv_v1/npe"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.epochs <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--epochs and --limit must be positive")
    if args.prepare_lags:
        prepare_lags(args.data, args.lag_directory)
    elif args.variant is not None:
        run(args)
    else:
        parser.error("Choose --variant or --prepare-lags")
