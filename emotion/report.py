"""Summary table and figures from the run folders. Run from FinalProject/:

python -m emotion.report --results-dir results
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure  # no pyplot, so notebooks keep their own backend

from emotion.data import load_image
from emotion.labels import EMOTIONS
from emotion.manifest import PROJECT_ROOT

SUMMARY_COLUMNS = ["run", "model", "train_dataset", "test_dataset", "accuracy", "macro_f1"]


def _save(fig: Figure, out_path: Path) -> None:
    """Write a figure, creating the folder."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def plot_confusion_matrix(cm: np.ndarray, out_path: Path, normalize: bool = True) -> None:
    """Heatmap with true labels as rows; normalize shows the fraction of each true class."""
    cm = np.asarray(cm)
    rows = cm.sum(axis=1, keepdims=True)
    rate = np.divide(cm, rows, out=np.zeros(cm.shape), where=rows > 0)
    values = rate if normalize else cm
    fig = Figure(figsize=(6.5, 5.5))
    ax = fig.subplots()
    image = ax.imshow(values, cmap="Blues", vmin=0)
    fig.colorbar(image, ax=ax, fraction=0.046)
    ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=45, ha="right")
    ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for (i, j), value in np.ndenumerate(values):
        text = f"{value:.2f}" if normalize else str(value)
        color = "white" if value > values.max() / 2 else "black"
        ax.text(j, i, text, ha="center", va="center", fontsize=8, color=color)
    _save(fig, out_path)


def plot_history(history_csv: Path, out_path: Path) -> None:
    """Loss and accuracy / val macro-F1 per epoch."""
    history = pd.read_csv(history_csv)
    fig = Figure(figsize=(11, 4))
    axes = fig.subplots(1, 2)
    panels = [["train_loss", "val_loss"], ["train_acc", "val_acc", "val_macro_f1"]]
    for ax, columns in zip(axes, panels):
        for column in columns:
            ax.plot(history.epoch, history[column], marker=".", label=column)
        ax.set_xlabel("epoch")
        ax.legend()
    _save(fig, out_path)


def summarize_runs(results_dir: Path) -> pd.DataFrame:
    """One row per folder that has metrics.json, grouped by test dataset, best macro-F1 first."""
    rows = []
    for metrics_file in sorted(Path(results_dir).glob("*/metrics.json")):
        run = metrics_file.parent
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        train = config.get("manifest")
        test = config.get("test_manifest") or train
        model = config.get("model", "unknown")
        if "features" in config:  # the two KNN variants
            model = f"{model}_{config['features']}"
        rows.append(
            {
                "run": run.name,
                "model": model,
                "train_dataset": Path(train).stem if train else "unknown",
                "test_dataset": Path(test).stem if test else "unknown",
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )
    df = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    return df.sort_values(["test_dataset", "macro_f1"], ascending=[True, False], ignore_index=True)


def plot_summary(summary: pd.DataFrame, out_path: Path) -> None:
    """One macro-F1 bar per run."""
    fig = Figure(figsize=(9, 1.5 + 0.45 * len(summary)))
    ax = fig.subplots()
    labels = [f"{r.model} ({r.train_dataset} → {r.test_dataset})\n{r.run}" for r in summary.itertuples()]
    bars = ax.barh(range(len(summary)), summary.macro_f1)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_yticks(range(len(summary)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("test macro-F1")
    _save(fig, out_path)


def top_errors(predictions: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    """The n wrong predictions the model was most confident about."""
    wrong = predictions[predictions.true != predictions.pred]
    return wrong.sort_values("conf", ascending=False, kind="stable").head(n)


def plot_errors(predictions_csv: Path, out_path: Path, n: int = 12) -> None:
    """Image grid of the top errors, titled true → predicted (confidence). Contains dataset faces."""
    errors = top_errors(pd.read_csv(predictions_csv), n)
    columns = 4
    lines = max(1, int(np.ceil(len(errors) / columns)))
    fig = Figure(figsize=(2.6 * columns, 2.9 * lines))
    axes = np.atleast_1d(fig.subplots(lines, columns)).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, row in zip(axes, errors.itertuples()):
        ax.imshow(load_image(PROJECT_ROOT / row.path, 112))
        ax.set_title(f"{EMOTIONS[row.true]} → {EMOTIONS[row.pred]} ({row.conf:.2f})", fontsize=9)
    if errors.empty:
        axes[0].set_title("no wrong predictions")
    _save(fig, out_path)


def _markdown_table(summary: pd.DataFrame) -> str:
    """Markdown table with 4-decimal scores."""
    lines = ["| " + " | ".join(SUMMARY_COLUMNS) + " |", "|" + "---|" * len(SUMMARY_COLUMNS)]
    for row in summary.itertuples(index=False):
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Write summary.md and summary.png, plus figures inside every finished run folder."""
    parser = argparse.ArgumentParser(description="Summarize experiment results.")
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    summary = summarize_runs(args.results_dir)
    if summary.empty:
        raise ValueError(f"no */metrics.json under {args.results_dir}")
    table = _markdown_table(summary)
    (args.results_dir / "summary.md").write_text(table, encoding="utf-8")
    plot_summary(summary, args.results_dir / "summary.png")
    for name in summary.run:
        run = args.results_dir / name
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        plot_confusion_matrix(np.array(metrics["confusion"]), run / "confusion_matrix.png")
        if (run / "history.csv").exists():
            plot_history(run / "history.csv", run / "curves.png")
        plot_errors(run / "predictions.csv", run / "errors.png")
    print(table)


if __name__ == "__main__":
    main()
