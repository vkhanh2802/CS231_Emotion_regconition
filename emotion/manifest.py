"""Manifest chung cho mọi dataset: cột path, label (index trong EMOTIONS), split."""

from pathlib import Path

import numpy as np
import pandas as pd

from emotion.labels import EXPW_LABELS, RAFDB_LABELS, normalize_label

COLUMNS = ["path", "label", "split"]


def assign_val_split(df: pd.DataFrame, val_frac: float = 0.1, seed: int = 0) -> pd.DataFrame:
    """Chuyển một phần train thành val, phân tầng theo lớp. Index của df phải không trùng."""
    df = df.copy()
    rng = np.random.default_rng(seed)
    for _, group in df[df.split == "train"].groupby("label"):
        if len(group) < 2:
            continue
        n = min(len(group) - 1, max(1, round(len(group) * val_frac)))
        df.loc[rng.choice(group.index, n, replace=False), "split"] = "val"
    return df


def build_rafdb_manifest(root: Path, val_frac: float = 0.1, seed: int = 0) -> pd.DataFrame:
    """root/{train,test}/{1..7}/*.jpg, tên thư mục là mã nhãn gốc của RAF-DB."""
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
    """'<tên ảnh gốc>_<face_id>' -> (tên ảnh gốc, label). Khóa có hai nhãn khác nhau bị bỏ."""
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
    """Ảnh mặt đã cắt image_dir/<ảnh gốc>_<face_id>.png ghép nhãn từ label.lst.

    Test được tách theo ảnh gốc; max_per_class chỉ áp cho phần còn lại.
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


def save_manifest(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_manifest(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)
