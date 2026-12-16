"""Fit the notebook 12 Structured Gaussian head on a frozen encoder export."""

import argparse
import math

import torch

from lightcurve_npe.posterior.api import npe_loss
from lightcurve_npe.posterior.datasets import load_structured_split
from lightcurve_npe.posterior.structured import StructuredGaussianNPE

from .export import RAW, ROOT
from .run import BATCH_SIZE, CLIP_NORM, LR, PATIENCE, SEED, SELECTION_SIZE, save_checkpoint

MODEL_CONFIG = dict(time_scale=100.0, pooling_scale=200.0, scale_precision_by_noise=True)


def train(variant, *, epochs=100):
    """Train and restore the best model under the original selection protocol."""
    folder = ROOT / "representations" / "periodic_v1" / variant
    training = load_structured_split(folder / "npe_train.npz", RAW / "npe_train.npz", variant=variant)
    validation = load_structured_split(folder / "npe_val.npz", RAW / "npe_val.npz", variant=variant)
    if (len(training.theta), len(validation.theta)) != (50_000, 5_000):
        raise ValueError("Structured training requires the full periodic split")
    if training.encoder_signature != validation.encoder_signature:
        raise ValueError("Pooled train and validation exports use different encoder checkpoints")

    checkpoint_path = (ROOT / "weights/npe/periodic_v1" / variant
                       / "structured_mean_fusion_rms_precision" / f"seed_{SEED}_epochs_{epochs}" / "model.pt")
    metadata_mean = training.metadata.mean(0)
    metadata_std = training.metadata.std(0, unbiased=False).clamp_min(1e-6)
    training_metadata = (training.metadata - metadata_mean) / metadata_std
    selection = slice(SELECTION_SIZE)
    validation_metadata = (validation.metadata[selection] - metadata_mean) / metadata_std

    def selection_loss():
        with torch.no_grad():
            return npe_loss(model, validation.representations[selection], validation_metadata,
                            validation.theta[selection], curves=validation.curves[selection]).item()

    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = StructuredGaussianNPE(**MODEL_CONFIG)
    if not checkpoint_path.exists():
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        best_score = float("inf")
        best_epoch = 0
        history = []
        for epoch in range(1, epochs + 1):
            model.train()
            total = 0.0
            for rows in torch.randperm(len(training.theta), generator=rng).split(BATCH_SIZE):
                optimizer.zero_grad(set_to_none=True)
                loss = npe_loss(model, training.representations[rows], training_metadata[rows],
                                training.theta[rows], curves=training.curves[rows])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training NLL")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(rows)

            model.eval()
            score = selection_loss()
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation NLL")
            train_nll = total / len(training.theta)
            history.append((train_nll, score))
            print(f"{variant} epoch {epoch:03d}   Train NLL {train_nll:.5f}   Val NLL {score:.5f}", flush=True)
            if score < best_score:
                best_score, best_epoch = score, epoch
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            if epoch - best_epoch >= PATIENCE:
                break

        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(dict(
            model_state_dict=best_state, model_config=MODEL_CONFIG, seed=SEED,
            architecture="mean_fusion_rms_precision", history=history, best_epoch=best_epoch,
            best_val_loss=best_score, metadata_mean=metadata_mean, metadata_std=metadata_std,
            training_samples=len(training.theta), validation_samples=SELECTION_SIZE,
            encoder_sha256=training.encoder_signature, sources=[str(training.source), str(validation.source)],
            optimizer_config=dict(name="Adam", lr=LR, batch_size=BATCH_SIZE,
                                  max_epochs=epochs, patience=PATIENCE, clip_norm=CLIP_NORM),
        ), checkpoint_path)

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if state["encoder_sha256"] != validation.encoder_signature:
        raise ValueError(f"Checkpoint provenance disagrees with the {variant} exports")
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    torch.testing.assert_close(selection_loss(), state["best_val_loss"], rtol=1e-5, atol=1e-6)
    print(f"{variant} restored epoch {state['best_epoch']}: {checkpoint_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", choices=("M0", "M1", "M2"), nargs="+")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(args.threads)
    for variant in args.variants:
        train(variant, epochs=args.epochs)
