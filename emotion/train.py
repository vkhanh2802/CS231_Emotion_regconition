"""Training loop and inference shared by the deep models."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from emotion.data import class_weights
from emotion.metrics import classification_report, confusion_matrix


@dataclass
class TrainConfig:
    """Hyperparameters of one training run."""

    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    use_class_weights: bool = True
    device: str = "auto"
    seed: int = 0
    patience: int | None = None  # stop after this many epochs without a better val macro-F1


def resolve_device(device: str) -> str:
    """'auto' means cuda when available, otherwise cpu."""
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    """Seed weight init, dropout and augmentation."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def _logits_and_labels(model: nn.Module, loader: DataLoader, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the model in eval mode over the loader, keeping its order."""
    model.to(device).eval()
    logits, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            logits.append(model(x.to(device)).cpu())
            labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def predict_loader(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """(y_true (N,), probs (N, C)) for every image of a non-shuffled loader."""
    logits, labels = _logits_and_labels(model, loader, resolve_device(device))
    return labels.numpy(), logits.softmax(dim=1).numpy()


def fit(model: nn.Module, loaders: dict[str, DataLoader], cfg: TrainConfig, out_dir: Path) -> pd.DataFrame:
    """Train, keep the epoch with the best val macro-F1 in best.pt and load it back; return history."""
    if cfg.patience is not None and cfg.patience < 1:
        raise ValueError(f"patience must be at least 1, got {cfg.patience}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    use_amp = device.startswith("cuda")
    set_seed(cfg.seed)
    model.to(device)

    weight = None
    if cfg.use_class_weights:
        weight = class_weights(np.asarray(loaders["train"].dataset.labels)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rows, best_f1, best_epoch = [], -1.0, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        scheduler.step()

        val_logits, val_labels = _logits_and_labels(model, loaders["val"], device)
        val_pred = val_logits.argmax(1)
        report = classification_report(confusion_matrix(val_labels.numpy(), val_pred.numpy()))
        rows.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / seen,
                "train_acc": correct / seen,
                "val_loss": loss_fn(val_logits.to(device), val_labels.to(device)).item(),
                "val_acc": (val_pred == val_labels).float().mean().item(),
                "val_macro_f1": report["macro_f1"],
            }
        )
        # written every epoch so an interrupted run keeps its history
        pd.DataFrame(rows).to_csv(out_dir / "history.csv", index=False)
        if report["macro_f1"] > best_f1:
            best_f1, best_epoch = report["macro_f1"], epoch
            torch.save(model.state_dict(), out_dir / "best.pt")
        print(" ".join(f"{k}={v:.4f}" if k != "epoch" else f"epoch {v}/{cfg.epochs}" for k, v in rows[-1].items()))
        if cfg.patience is not None and epoch - best_epoch >= cfg.patience:
            print(f"early stop at epoch {epoch}: best was epoch {best_epoch} (val_macro_f1={best_f1:.4f})")
            break

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True))
    return pd.DataFrame(rows)
