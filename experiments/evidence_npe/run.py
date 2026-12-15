"""Train and evaluate EvidenceGaussianNPE on the existing periodic splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lightcurve_npe.posterior.api import npe_loss
from lightcurve_npe.posterior.evidence import EvidenceGaussianNPE, RadiusBoundedEvidenceGaussianNPE

ARCHITECTURES = {model.__name__: model for model in (EvidenceGaussianNPE, RadiusBoundedEvidenceGaussianNPE)}

SEED = 42
BATCH_SIZE = 256
SELECTION_SIZE = 256
PATIENCE = 10
LR = 1e-3
CLIP_NORM = 5.0


class EvidenceSplit:
    """Read tokens from disk by minibatch and keep the small arrays in RAM."""

    def __init__(self, directory):
        directory = Path(directory)
        self.provenance = json.loads((directory / "provenance.json").read_text())
        self.embeddings = np.load(directory / "embeddings.npy", mmap_mode="r")
        with np.load(directory / "observations.npz", allow_pickle=False) as data:
            self.observations = torch.from_numpy(data["observations"])
            self.mask = torch.from_numpy(data["mask"])
            self.theta = torch.from_numpy(data["theta"])
        if (self.embeddings.dtype != np.float16
                or self.embeddings.shape[:2] != self.mask.shape
                or self.observations.shape != (*self.mask.shape, 2)
                or self.theta.shape != (len(self.embeddings), 2)):
            raise ValueError(f"Inconsistent evidence export at {directory}")
        self.has_padding = not self.mask.all().item()

    def inputs(self, rows, device):
        batch = self.embeddings[rows]
        if not batch.flags.writeable:
            batch = batch.copy()
        tokens = torch.from_numpy(batch).to(device)
        mask = self.mask[rows].to(device) if self.has_padding else None
        return tokens, dict(observations=self.observations[rows].to(device), mask=mask)

    def loss(self, model, rows, device):
        tokens, extra = self.inputs(rows, device)
        return npe_loss(model, tokens, None, self.theta[rows].to(device), **extra)


def save_checkpoint(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def restore(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ARCHITECTURES[checkpoint["architecture"]](**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint


def train_model(train, val, path, *, epochs=100, device="cpu", model_class=EvidenceGaussianNPE):
    selection = slice(SELECTION_SIZE)
    sources = [train.provenance, val.provenance]
    config = dict(embedding_dim=train.embeddings.shape[-1])
    protocol = dict(seed=SEED, epochs=epochs, batch_size=BATCH_SIZE, lr=LR,
                    patience=PATIENCE, clip_norm=CLIP_NORM, validation_samples=SELECTION_SIZE,
                    training_samples=len(train.theta))
    if train.provenance["checkpoint_sha256"] != val.provenance["checkpoint_sha256"]:
        raise ValueError("Training and validation encoder checkpoints differ.")
    if len(val.theta) <= SELECTION_SIZE or epochs < 1:
        raise ValueError("Need a positive epoch limit and held-out evaluation rows.")

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        progress = path.with_name("progress.pt")
        torch.manual_seed(SEED)
        rng = torch.Generator().manual_seed(SEED)
        model = model_class(**config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        history = []
        best = dict(best_val_loss=float("inf"), best_epoch=0, model_config=config,
                    sources=sources, protocol=protocol, architecture=model_class.__name__)
        if progress.exists():
            state = torch.load(progress, map_location="cpu", weights_only=True)
            if (state["best"]["sources"] != sources or state["best"]["protocol"] != protocol
                    or state["best"]["architecture"] != model_class.__name__):
                raise ValueError("Training progress belongs to a different run.")
            model.load_state_dict(state["current"])
            optimizer.load_state_dict(state["optimizer"])
            rng.set_state(state["rng"])
            best, history = state["best"], state["history"]

        for epoch in range(len(history) + 1, epochs + 1):
            if len(history) - best["best_epoch"] >= PATIENCE:
                break
            model.train()
            total = 0.0
            for rows in torch.randperm(len(train.theta), generator=rng).split(BATCH_SIZE):
                rows = rows.numpy()
                optimizer.zero_grad(set_to_none=True)
                loss = train.loss(model, rows, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training NLL.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(rows)
            model.eval()
            with torch.no_grad():
                score = val.loss(model, selection, device).item()
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite validation NLL.")
            train_nll = total / len(train.theta)
            history.append((train_nll, score))
            if score < best["best_val_loss"]:
                best.update(best_epoch=epoch, best_val_loss=score, model_state_dict={
                    name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                })
            save_checkpoint(dict(best=best, history=history, current=model.state_dict(),
                                 optimizer=optimizer.state_dict(), rng=rng.get_state()), progress)
            print(f"Epoch {epoch:03d}   Train NLL {train_nll:.5f}   Val NLL {score:.5f}", flush=True)
        save_checkpoint(dict(best, history=history), path)
        progress.unlink(missing_ok=True)

    model, checkpoint = restore(path, device)
    if (checkpoint["sources"] != sources or checkpoint["protocol"] != protocol
            or checkpoint["architecture"] != model_class.__name__):
        raise ValueError("Checkpoint belongs to a different run.")
    with torch.no_grad():
        restored = val.loss(model, selection, device).item()
    torch.testing.assert_close(restored, checkpoint["best_val_loss"], rtol=1e-5, atol=1e-6)
    print(f"Restored epoch {checkpoint['best_epoch']} with selection NLL {restored:.5f}", flush=True)
    return model, checkpoint


def run(representations, checkpoint, results, *, epochs=100, smoke=False, device="cpu",
        radius_bounded=False, original_checkpoint=None):
    from .evaluate import evaluate

    train = EvidenceSplit(Path(representations) / "npe_train")
    val = EvidenceSplit(Path(representations) / "npe_val")
    expected = (512, 320) if smoke else (50_000, 5_000)
    if (len(train.theta), len(val.theta)) != expected:
        raise ValueError(f"Expected split sizes {expected}.")
    model_class = RadiusBoundedEvidenceGaussianNPE if radius_bounded else EvidenceGaussianNPE
    model, selected = train_model(train, val, Path(checkpoint), epochs=epochs, device=device,
                                  model_class=model_class)
    original = None
    if original_checkpoint is not None:
        original, original_info = restore(original_checkpoint, device)
        if (type(original) is not EvidenceGaussianNPE or original_info["sources"] != selected["sources"]
                or original_info["protocol"]["validation_samples"] != SELECTION_SIZE):
            raise ValueError("Original evidence checkpoint does not match this comparison.")
    return evaluate(model, selected, val, Path(results), device=device,
                    selection_size=SELECTION_SIZE, batch_size=BATCH_SIZE, seed=SEED, original=original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representations", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--radius-bounded", action="store_true")
    parser.add_argument("--original-checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.representations, args.checkpoint, args.results, epochs=args.epochs,
        smoke=args.smoke, device=args.device, radius_bounded=args.radius_bounded,
        original_checkpoint=args.original_checkpoint)
