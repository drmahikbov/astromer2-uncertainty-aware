"""Train the precision-factorized NPE and compare frozen periodic baselines."""

import argparse
import hashlib
import json

import numpy as np
import torch
from torch.distributions import MultivariateNormal, kl_divergence

from experiments.evidence_npe.evaluate import (
    BASELINE_REP, BASELINE_WEIGHTS, baseline_predictions, per_curve_metrics,
    plot_ellipses, predict_evidence, summarize,
)
from experiments.evidence_npe.export import RAW, ROOT
from experiments.evidence_npe.run import (
    BATCH_SIZE, CLIP_NORM, LR, PATIENCE, SEED, SELECTION_SIZE, EvidenceSplit,
    restore, save_checkpoint,
)
from lightcurve_npe.posterior.precision_factorized import PrecisionFactorizedNPE


@torch.no_grad()
def evaluate(model, selected, split, mode, device):
    rows = torch.arange(SELECTION_SIZE, len(split.theta))
    with np.load(RAW / "npe_val.npz", allow_pickle=False) as data:
        curves = data["curves"][:len(split.theta)].astype(np.float32)
        order = np.argsort(curves[..., 0], axis=1, kind="stable")
        np.testing.assert_array_equal(
            split.observations.numpy(),
            np.take_along_axis(curves[..., [0, 2]], order[..., None], axis=1),
        )
        np.testing.assert_array_equal(split.theta.numpy(), data["theta"][:len(split.theta)].astype(np.float32))
        truth = torch.from_numpy(data["theta"][rows.numpy()]).double()
        reference = MultivariateNormal(
            torch.from_numpy(data["posterior_means"][rows.numpy()]).double(),
            covariance_matrix=torch.from_numpy(data["posterior_covs"][rows.numpy()]).double(),
        )
    mask = split.mask[rows]
    noise = split.observations[rows, :, 1].masked_fill(~mask, 0).sum(dim=-1) / mask.sum(dim=-1)
    quartiles = noise.argsort(stable=True).tensor_split(4)
    with np.load(BASELINE_REP / "npe_val.npz", allow_pickle=False) as cached:
        if json.loads(cached["provenance"].item())["checkpoint_sha256"] != split.provenance["checkpoint_sha256"]:
            raise ValueError("Gaussian/structured and token baselines use different ASTROMER weights.")
    predictions = {
        "Precision-factorized": predict_evidence(model, split, rows, BATCH_SIZE, device),
        **dict(baseline_predictions(rows, device, selection_size=SELECTION_SIZE,
                                    batch_size=BATCH_SIZE, seed=SEED)),
    }
    for label, folder in (("Evidence", "evidence"), ("Radius-bounded Evidence", "evidence_radius_bounded")):
        baseline, info = restore(BASELINE_WEIGHTS / folder / mode / "model.pt", device)
        if info["sources"] != selected["sources"] or info["protocol"]["validation_samples"] != SELECTION_SIZE:
            raise ValueError(f"{label} checkpoint uses different splits or encoder weights.")
        predictions[label] = predict_evidence(baseline, split, rows, BATCH_SIZE, device)

    result = dict(best_epoch=selected["best_epoch"], best_val_nll=selected["best_val_loss"],
                  evaluation_samples=len(rows), models={})
    for name, posterior in predictions.items():
        metrics = per_curve_metrics(reference, posterior, truth)
        torch.testing.assert_close(metrics["forward_kl"], kl_divergence(reference, posterior))
        result["models"][name] = dict(
            overall=summarize(metrics, slice(None)),
            noise_quartiles=[
                dict(quartile=i, samples=len(q), mean_sigma_min=noise[q].min().item(),
                     mean_sigma_max=noise[q].max().item(), **summarize(metrics, q))
                for i, q in enumerate(quartiles, start=1)
            ],
        )

    output = ROOT / "results/periodic_v1/M0/precision_factorized" / mode
    output.mkdir(parents=True, exist_ok=True)
    plot_ellipses(reference, predictions, truth, rows, noise, quartiles, output / "ellipses.png")
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def run(*, smoke=False, epochs=None, device="cpu"):
    mode = "smoke" if smoke else "full"
    epochs = (2 if smoke else 100) if epochs is None else epochs
    if epochs < 1:
        raise ValueError("Epochs must be positive.")
    cache = BASELINE_REP / "evidence" / mode
    train, val = (EvidenceSplit(cache / f"npe_{name}") for name in ("train", "val"))
    if (len(train.theta), len(val.theta)) != ((512, 320) if smoke else (50_000, 5_000)):
        raise ValueError("Unexpected periodic split sizes.")
    sources = [train.provenance, val.provenance]
    for split_name, source in zip(("train", "val"), sources):
        with (RAW / f"npe_{split_name}.npz").open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != source["source_sha256"]:
                raise ValueError(f"Token cache was exported from a different {split_name} split.")
        if source["uncertainty_conditioned"]:
            raise ValueError("Use frozen tokens from the uncertainty-independent M0 encoder.")
    if sources[0]["checkpoint_sha256"] != sources[1]["checkpoint_sha256"]:
        raise ValueError("Encoder checkpoints differ across splits.")

    path = BASELINE_WEIGHTS / "precision_factorized" / mode / "model.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    config = dict(embedding_dim=train.embeddings.shape[-1])
    protocol = dict(seed=SEED, epochs=epochs, batch_size=BATCH_SIZE, lr=LR,
                    patience=PATIENCE, clip_norm=CLIP_NORM, validation_samples=SELECTION_SIZE)
    selection = slice(SELECTION_SIZE)
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = PrecisionFactorizedNPE(**config).to(device)

    if path.exists():
        selected = torch.load(path, map_location="cpu", weights_only=True)
        if (selected["sources"], selected["protocol"], selected["model_config"]) != (sources, protocol, config):
            raise ValueError(f"Existing checkpoint belongs to a different run: {path}")
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        selected = dict(best_val_loss=float("inf"), best_epoch=0, sources=sources,
                        protocol=protocol, model_config=config, history=[])
        progress = path.with_name("progress.pt")
        if progress.exists():
            state = torch.load(progress, map_location="cpu", weights_only=True)
            saved = state["selected"]
            if (saved["sources"], saved["protocol"], saved["model_config"]) != (sources, protocol, config):
                raise ValueError(f"Training progress belongs to a different run: {progress}")
            selected = saved
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            rng.set_state(state["rng"])
        for epoch in range(len(selected["history"]) + 1, epochs + 1):
            if epoch - 1 - selected["best_epoch"] >= PATIENCE:
                break
            model.train()
            train_nll = 0.0
            for indices in torch.randperm(len(train.theta), generator=rng).split(BATCH_SIZE):
                optimizer.zero_grad(set_to_none=True)
                loss = train.loss(model, indices.numpy(), device)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training NLL.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
                optimizer.step()
                train_nll += loss.item() * len(indices)
            model.eval()
            with torch.no_grad():
                score = val.loss(model, selection, device).item()
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite validation NLL.")
            train_nll /= len(train.theta)
            selected["history"].append((train_nll, score))
            if score < selected["best_val_loss"]:
                selected.update(best_val_loss=score, best_epoch=epoch, model_state_dict={
                    name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                })
            save_checkpoint(dict(selected=selected, model=model.state_dict(),
                                 optimizer=optimizer.state_dict(), rng=rng.get_state()), progress)
            print(f"Epoch {epoch:03d}   Train NLL {train_nll:.5f}   Val NLL {score:.5f}", flush=True)
        save_checkpoint(selected, path)
        progress.unlink(missing_ok=True)

    model.load_state_dict(selected["model_state_dict"])
    model.eval()
    with torch.no_grad():
        restored = val.loss(model, selection, device).item()
    torch.testing.assert_close(restored, selected["best_val_loss"], rtol=1e-5, atol=1e-6)
    print(f"Restored epoch {selected['best_epoch']} with selection NLL {restored:.5f}", flush=True)
    return evaluate(model, selected, val, mode, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(smoke=args.smoke, epochs=args.epochs)
