"""EDA figures from a manifest."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from emotion.labels import EMOTIONS


def _save(fig, out_path: Path) -> None:
    """Save the figure, then close it."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_class_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart of image counts per class and split."""
    counts = pd.crosstab(df.label, df.split).reindex(range(len(EMOTIONS)), fill_value=0)
    counts.index = list(EMOTIONS)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    counts[[s for s in ("train", "val", "test") if s in counts]].plot.bar(ax=ax, rot=0)
    for bars in ax.containers:
        ax.bar_label(bars, fontsize=7)
    ax.set_xlabel("")
    ax.set_ylabel("số ảnh")
    _save(fig, out_path)


def plot_sample_grid(df: pd.DataFrame, out_path: Path, per_class: int = 5, seed: int = 0) -> None:
    """Random samples, one row per class, to check labels by eye."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(
        len(EMOTIONS), per_class, figsize=(1.6 * per_class, 1.8 * len(EMOTIONS)), squeeze=False
    )
    for label, (name, row) in enumerate(zip(EMOTIONS, axes)):
        paths = df.path[df.label == label].to_numpy()
        chosen = rng.choice(paths, min(per_class, len(paths)), replace=False)
        for ax in row:
            ax.axis("off")
        for ax, path in zip(row, chosen):
            with Image.open(path) as image:
                ax.imshow(image.convert("RGB"))
        row[0].set_title(name, loc="left")
    _save(fig, out_path)
