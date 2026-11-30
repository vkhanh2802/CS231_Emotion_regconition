"""Emotion of one face image from a trained deep run. Run from FinalProject/:

python -m emotion.predict --image face.jpg --run-dir results/resnet18_pretrained_rafdb_to_rafdb
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from emotion.data import load_image, make_transform
from emotion.labels import EMOTIONS
from emotion.run_nn import build_model
from emotion.train import resolve_device


def load_run(run_dir: Path, device: str = "cpu") -> tuple[nn.Module, dict, str]:
    """Trained model of a run (eval mode), its config and the resolved device."""
    run_dir = Path(run_dir)
    weights = run_dir / "best.pt"
    if not weights.is_file():
        raise ValueError(f"no best.pt in {run_dir}; only deep model runs can predict")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    # best.pt replaces every weight, so ImageNet weights are not needed
    name = "resnet18" if config["model"] == "resnet18_pretrained" else config["model"]
    device = resolve_device(device)
    model = build_model(name)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(device).eval()
    return model, config, device


def predict_image(image_path: Path, run_dir: Path, device: str = "cpu") -> dict[str, float]:
    """Probability of each emotion for a cropped face, using run_dir/config.json and best.pt."""
    model, config, device = load_run(run_dir, device)
    size = config["size"]
    # load_image raises a clear error; the transform's resize then has nothing left to do
    x = make_transform(False, size)(load_image(image_path, size)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = model(x).softmax(dim=1)[0]
    return dict(zip(EMOTIONS, probs.tolist()))


def main(argv: list[str] | None = None) -> None:
    """Print the seven probabilities, highest first."""
    parser = argparse.ArgumentParser(description="Predict the emotion of one face image.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    probs = predict_image(args.image, args.run_dir, args.device)
    for name, value in sorted(probs.items(), key=lambda item: -item[1]):
        print(f"{name:<9} {value:.4f}")


if __name__ == "__main__":
    main()
