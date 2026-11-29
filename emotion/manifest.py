"""Shared manifest for all datasets: path, label (index in EMOTIONS), split."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from emotion.labels import EXPW_LABELS, RAFDB_LABELS, normalize_label

COLUMNS = ["path", "label", "split"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def assign_val_split(df: pd.DataFrame, val_frac: float = 0.1, seed: int = 0) -> pd.DataFrame:
    """Move part of train to val, stratified by class. df index must be unique."""
    df = df.copy()
    rng = np.random.default_rng(seed)
    for _, group in df[df.split == "train"].groupby("label"):
        if len(group) < 2:
            continue
        n = min(len(group) - 1, max(1, round(len(group) * val_frac)))
        df.loc[rng.choice(group.index, n, replace=False), "split"] = "val"
    return df


def build_rafdb_manifest(root: Path, val_frac: float = 0.1, seed: int = 0) -> pd.DataFrame:
    """root/{train,test}/{1..7}/*.jpg; the folder name is the RAF-DB label code."""
    root = Path(root).resolve()
    rows = []
    for split in ("train", "test"):
        files = sorted((root / split).glob("[1-7]/*.jpg"))
        if not files:
            raise ValueError(f"no *.jpg under {root / split}/1..7")
        for p in files:
            label = normalize_label(RAFDB_LABELS[int(p.parent.name)])
            rows.append((str(p), label, split))
    return assign_val_split(pd.DataFrame(rows, columns=COLUMNS), val_frac, seed)


def _read_expw_labels(label_file: Path) -> dict[str, tuple[str, int]]:
    """'<source>_<face_id>' -> (source, label). Keys with conflicting labels are dropped."""
    labels, conflicts = {}, set()
    for line in Path(label_file).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 8:
            raise ValueError(f"bad line in {label_file}: {line!r}")
        source, face_id, code = Path(fields[0]).stem, fields[1], int(fields[7])
        key = f"{source}_{face_id}"
        value = (source, normalize_label(EXPW_LABELS[code]))
        if labels.setdefault(key, value) != value:
            conflicts.add(key)
    for key in conflicts:
        del labels[key]
    return labels


def build_expw_manifest(
    label_file: Path,
    image_dir: Path,
    max_per_class: int | None = 5000,
    test_frac: float = 0.1,
    val_frac: float = 0.1,
    seed: int = 0,
    min_match: float = 0.99,
) -> pd.DataFrame:
    """Label cropped faces image_dir/<source>_<face_id>.png using label.lst.

    Test is split by source image; max_per_class caps only the rest.
    """
    labels = _read_expw_labels(label_file)
    files = sorted(Path(image_dir).resolve().glob("*.png"))
    if not files:
        raise ValueError(f"no *.png in {image_dir}")
    missing = [p.name for p in files if p.stem not in labels]
    match = 1 - len(missing) / len(files)
    if match < min_match:
        raise ValueError(
            f"only {match:.1%} of {len(files)} images have a label in {label_file}; "
            f"unmatched e.g. {missing[:5]}"
        )
    df = pd.DataFrame(
        [(str(p), labels[p.stem][1], labels[p.stem][0]) for p in files if p.stem in labels],
        columns=["path", "label", "source"],
    )

    rng = np.random.default_rng(seed)
    sources = list(df.source.unique())
    test_sources = rng.choice(sources, round(test_frac * len(sources)), replace=False)
    df["split"] = "train"
    df.loc[df.source.isin(test_sources), "split"] = "test"

    if max_per_class is not None:
        for _, group in df[df.split == "train"].groupby("label"):
            excess = len(group) - max_per_class
            if excess > 0:
                df = df.drop(index=rng.choice(group.index, excess, replace=False))

    return assign_val_split(df[COLUMNS].reset_index(drop=True), val_frac, seed)


def relative_paths(paths: Iterable[str], root: Path | None = None) -> list[str]:
    """Paths under root become relative (shareable across machines); others stay as is."""
    root = Path(root or PROJECT_ROOT).resolve()
    paths = [Path(p) for p in paths]
    return [p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p) for p in paths]


def save_manifest(df: pd.DataFrame, path: Path, root: Path | None = None) -> None:
    """Save the manifest with image paths relative to root."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.assign(path=relative_paths(df.path, root)).to_csv(path, index=False)


def load_manifest(path: Path, root: Path | None = None) -> pd.DataFrame:
    """Return full paths for the current machine."""
    root = Path(root or PROJECT_ROOT).resolve()
    df = pd.read_csv(path)
    df["path"] = [str(root / p) for p in df.path]
    return df
