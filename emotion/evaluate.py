"""Test an already trained deep run on another manifest, without training. Run from FinalProject/:

python -m emotion.evaluate --run-dir results/resnet18_rafdb_to_rafdb \
    --test-manifest data/manifests/expw.csv --out-dir results/resnet18_rafdb_to_expw
"""

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from emotion.data import EmotionDataset, make_transform
from emotion.manifest import load_manifest
from emotion.predict import load_run
from emotion.results_io import write_run
from emotion.train import predict_loader


def evaluate_run(
    run_dir: Path, test_manifest: Path, out_dir: Path, device: str = "auto", batch_size: int = 64
) -> dict:
    """Score run_dir/best.pt on the test split of test_manifest; write a new run folder."""
    run_dir, test_manifest, out_dir = Path(run_dir), Path(test_manifest), Path(out_dir)
    if out_dir.resolve() == run_dir.resolve():
        raise ValueError(f"--out-dir would overwrite the training run {run_dir}")
    df = load_manifest(test_manifest)
    df = df[df.split == "test"]
    if df.empty:
        raise ValueError(f"no test images in {test_manifest}")
    model, config, device = load_run(run_dir, device)
    loader = DataLoader(
        EmotionDataset(df, make_transform(False, config["size"])), batch_size=batch_size, num_workers=2
    )
    y_true, probs = predict_loader(model, loader, device)
    # the training settings stay; only what was tested changes
    config = {**config, "test_manifest": test_manifest.as_posix(), "weights_from": run_dir.as_posix()}
    return write_run(out_dir, config, y_true, probs.argmax(1), probs, df.path)


def main(argv: list[str] | None = None) -> None:
    """Command line wrapper around evaluate_run."""
    parser = argparse.ArgumentParser(description="Test a trained run on another dataset.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    metrics = evaluate_run(args.run_dir, args.test_manifest, args.out_dir, args.device, args.batch_size)
    print(f"test: accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} -> {args.out_dir}")


if __name__ == "__main__":  # required for DataLoader workers on Windows
    main()
