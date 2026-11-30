"""Vòng lặp train/eval cho nhánh deep."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from emotion.data import class_weights
from emotion.labels import NUM_CLASSES
from emotion.training import EarlyStopping


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    use_class_weights: bool = True
    device: str = "auto"
    seed: int = 0


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_class_weights(loader: DataLoader, device: torch.device) -> torch.Tensor:
   labels = np.asarray(loader.dataset.labels, dtype=np.int64)
   return class_weights(labels, NUM_CLASSES).to(device)


@torch.no_grad()
def predict_loader(
    model: nn.Module, loader: DataLoader, device
) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (y_true (N,), probs (N,C)); model ở eval() + no_grad."""
    device = torch.device(device)
    model.to(device).eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        ps.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def _macro_f1(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(
        f1_score(
            y_true,
            probs.argmax(1),
            average="macro",
            labels=list(range(probs.shape[1])),
            zero_division=0,
        )
    )


def fit(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    cfg: TrainConfig,
    out_dir,
    early_stopping: EarlyStopping | None = None,
) -> pd.DataFrame:
    """AdamW + CosineAnnealingLR; lưu best.pt theo val_macro_f1, ghi history.csv,
    nạp lại best.pt khi xong.

    Nếu truyền `early_stopping`, nó theo dõi val_macro_f1 sau mỗi epoch và
    dừng sớm khi F1 không cải thiện sau `patience` epoch.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    use_amp = device.type == "cuda"
    model.to(device)

    train_loader, val_loader = loaders["train"], loaders["val"]
    weight = get_class_weights(train_loader, device) if cfg.use_class_weights else None
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rows, best_f1 = [], -1.0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tot_loss = tot_correct = n = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = crit(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item() * len(y)
            tot_correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        sched.step()

        # validation (loss tính cùng criterion để so sánh được với train_loss)
        y_true, probs = predict_loader(model, val_loader, device)
        # log(probs) đóng vai logits (softmax(log p) = p) để dùng chung criterion
        log_p = torch.as_tensor(np.log(probs.clip(1e-12)), device=device)
        val_loss = crit(log_p, torch.as_tensor(y_true, device=device)).item()
        val_acc = float((probs.argmax(1) == y_true).mean())
        val_f1 = _macro_f1(y_true, probs)
        rows.append(
            {
                "epoch": epoch,
                "train_loss": tot_loss / n,
                "train_acc": tot_correct / n,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
            }
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), out / "best.pt")
        if early_stopping is not None and early_stopping.step(val_f1):
            break

    history = pd.DataFrame(rows)
    history.to_csv(out / "history.csv", index=False)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    return history
