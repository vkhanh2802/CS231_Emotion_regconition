"""Train one deep model and write its run folder. Run from FinalProject/:

python -m emotion.run_nn --manifest data/manifests/rafdb.csv --model resnet18 --out-dir results/resnet18_rafdb
"""

import argparse
from dataclasses import asdict
from pathlib import Path

from torch import nn
from torch.utils.data import DataLoader

from emotion.data import EmotionDataset, make_loaders, make_transform
from emotion.manifest import load_manifest
from emotion.models.resnet import ResNet18, load_imagenet_weights
from emotion.results_io import write_run
from emotion.train import TrainConfig, fit, predict_loader, resolve_device, set_seed

# model name -> default (learning rate, epochs)
MODEL_DEFAULTS = {"cnn": (1e-3, 30), "resnet18": (1e-3, 30), "resnet18_pretrained": (3e-4, 15)}


def build_model(name: str) -> nn.Module:
    """Create a model by name: cnn, resnet18 or resnet18_pretrained."""
    if name == "cnn":
        from emotion.models.cnn import EmotionCNN  # the CNN owner's file

        return EmotionCNN()
    if name == "resnet18":
        return ResNet18()
    if name == "resnet18_pretrained":
        return load_imagenet_weights(ResNet18())
    raise ValueError(f"unknown model {name!r}; choose from {list(MODEL_DEFAULTS)}")


def main(argv: list[str] | None = None) -> None:
    """Train on a manifest, evaluate the best epoch on a test split, save everything to --out-dir."""
    parser = argparse.ArgumentParser(description="Train and test a deep model.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", choices=list(MODEL_DEFAULTS), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, help="test on another dataset's test split")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--patience", type=int, help="early stopping; off by default")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--size", type=int, default=112)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    default_lr, default_epochs = MODEL_DEFAULTS[args.model]
    cfg = TrainConfig(
        epochs=default_epochs if args.epochs is None else args.epochs,
        lr=default_lr if args.lr is None else args.lr,
        device=resolve_device(args.device),
        seed=args.seed,
        patience=args.patience,
    )

    df = load_manifest(args.manifest)
    test_manifest = args.test_manifest or args.manifest
    test_df = load_manifest(test_manifest)
    test_df = test_df[test_df.split == "test"]
    if test_df.empty:  # fail now, not after hours of training
        raise ValueError(f"no test images in {test_manifest}")
    loaders = make_loaders(df, size=args.size, batch_size=args.batch_size, seed=args.seed)
    test_loader = DataLoader(
        EmotionDataset(test_df, make_transform(False, args.size)), batch_size=args.batch_size, num_workers=2
    )

    set_seed(args.seed)  # before the model so its initial weights are repeatable
    model = build_model(args.model)
    history = fit(model, loaders, cfg, args.out_dir)

    y_true, probs = predict_loader(model, test_loader, cfg.device)
    config = {
        **asdict(cfg),
        "epochs_run": len(history),  # lower than epochs when stopped early
        "model": args.model,
        "manifest": args.manifest.as_posix(),
        "test_manifest": test_manifest.as_posix(),
        "batch_size": args.batch_size,
        "size": args.size,
    }
    metrics = write_run(args.out_dir, config, y_true, probs.argmax(1), probs, test_df.path, history)
    print(f"test: accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} -> {args.out_dir}")


if __name__ == "__main__":  # required for DataLoader workers on Windows
    main()
