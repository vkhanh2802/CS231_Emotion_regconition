"""Chạy nhánh deep: huấn luyện, đánh giá test, ghi kết quả.

python -m emotion.run_nn --manifest data/manifests/rafdb.csv \
    --model resnet18_pretrained --out-dir results/smoke --epochs 1
"""

from __future__ import annotations

import argparse
from dataclasses import replace

from torch import nn
from torchvision import models

from emotion.data import make_loaders
from emotion.labels import NUM_CLASSES
from emotion.manifest import load_manifest
from emotion.models import EmotionCNN
from emotion.results_io import write_run
from emotion.train import TrainConfig, fit, predict_loader, resolve_device
from emotion.training import EarlyStopping

# mặc định theo mô hình: (lr, epochs)
DEFAULTS = {
    "cnn": (1e-3, 30),
    "resnet18": (1e-3, 30),
    "resnet18_pretrained": (3e-4, 15),
}


def build_model(name: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    if name == "cnn":
        return EmotionCNN(num_classes=num_classes)
    if name in ("resnet18", "resnet18_pretrained"):
        weights = (
            models.ResNet18_Weights.IMAGENET1K_V1
            if name.endswith("pretrained")
            else None
        )
        net = models.resnet18(weights=weights)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net
    raise ValueError(
        f"Mô hình không hợp lệ: {name!r}. Chọn một trong {sorted(DEFAULTS)}"
    )


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--test-manifest", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--size", type=int, default=112)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="early stopping cho CNN: số epoch không cải thiện val_macro_f1",
    )
    args = parser.parse_args(argv)

    if args.model not in DEFAULTS:  # báo lỗi sớm, trước khi đọc dữ liệu
        build_model(args.model)
    lr0, ep0 = DEFAULTS[args.model]
    cfg = replace(
        TrainConfig(),
        lr=args.lr or lr0,
        epochs=args.epochs or ep0,
        device=args.device,
        seed=args.seed,
    )
    df = load_manifest(args.manifest)
    
    loaders = make_loaders(
        df,
        size=args.size,
        num_workers=2,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    model = build_model(args.model)
    # chỉ CNN dùng early stopping; các mô hình deep khác train đủ số epoch
    early_stopping = (
        EarlyStopping(patience=args.patience) if isinstance(model, EmotionCNN) else None
    )
    history = fit(model, loaders, cfg, args.out_dir, early_stopping=early_stopping)
    print(history.to_string(index=False))

    metrics = {}
    if "test" in loaders:
        y_true, probs = predict_loader(
            model, loaders["test"], resolve_device(cfg.device)
        )
        metrics = write_run(
            args.out_dir,
            args.model,
            y_true,
            probs,
            history,
            extra={"epochs": cfg.epochs, "lr": cfg.lr, "seed": cfg.seed},
        )
        print(metrics)
    return metrics


if __name__ == "__main__":
    main()
