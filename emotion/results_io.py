"""Shared output files of one experiment run, the same for every model."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from emotion.labels import NUM_CLASSES
from emotion.manifest import relative_paths
from emotion.metrics import classification_report, confusion_matrix


def write_run(
    out_dir: Path,
    config: dict,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    paths: Sequence[str],
    history: pd.DataFrame | None = None,
) -> dict:
    """Write config.json, metrics.json, predictions.csv (and history.csv); return the metrics.

    probs is (N, 7); conf in predictions.csv is the probability of the predicted class.
    """
    y_true, y_pred, probs = np.asarray(y_true), np.asarray(y_pred), np.asarray(probs)
    cm = confusion_matrix(y_true, y_pred)
    if probs.shape != (len(y_true), NUM_CLASSES) or len(paths) != len(y_true):
        raise ValueError(
            f"expected probs {(len(y_true), NUM_CLASSES)} and {len(y_true)} paths, "
            f"got {probs.shape} and {len(paths)}"
        )
    metrics = {**classification_report(cm), "confusion": cm.tolist()}
    config_text = json.dumps(config, indent=2, ensure_ascii=False, default=str)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(config_text, encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(
        {
            "path": relative_paths(paths),
            "true": y_true,
            "pred": y_pred,
            "conf": probs[np.arange(len(y_pred)), y_pred],
        }
    ).to_csv(out_dir / "predictions.csv", index=False)
    if history is not None:
        history.to_csv(out_dir / "history.csv", index=False)
    return metrics
