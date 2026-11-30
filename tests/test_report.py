import json

import numpy as np
import pandas as pd
import pytest

from emotion import predict, report, run_nn
from emotion.labels import EMOTIONS
from emotion.results_io import write_run


def _fake_run(run_dir, paths, model="cnn", dataset="rafdb", history=False, **config):
    """A run folder written by write_run: 4 images, 3 of them wrong."""
    y_true, y_pred = [0, 1, 2, 3], [0, 2, 3, 4]
    probs = np.full((4, 7), 0.01)
    probs[np.arange(4), y_pred] = [0.99, 0.5, 0.9, 0.7]
    config = {"model": model, "manifest": f"data/manifests/{dataset}.csv", **config}
    frame = None
    if history:
        columns = ["train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1"]
        frame = pd.DataFrame({"epoch": [1, 2], **{c: [0.5, 0.4] for c in columns}})
    return write_run(run_dir, config, y_true, y_pred, probs, paths, frame)


@pytest.fixture
def images(fake_rafdb):
    return [str(p) for p in sorted(fake_rafdb.glob("test/*/*.jpg"))[:4]]


def test_summarize_runs_reads_datasets_and_skips_incomplete_dirs(tmp_path, images):
    metrics = _fake_run(tmp_path / "a", images)
    _fake_run(tmp_path / "b", images, test_manifest="data/manifests/expw.csv")
    (tmp_path / "junk").mkdir()
    df = report.summarize_runs(tmp_path).set_index("run")
    assert list(df.columns) == ["model", "train_dataset", "test_dataset", "accuracy", "macro_f1"]
    assert sorted(df.index) == ["a", "b"]
    assert df.loc["a", ["model", "train_dataset", "test_dataset"]].tolist() == ["cnn", "rafdb", "rafdb"]
    assert df.loc["b", "test_dataset"] == "expw"
    assert df.loc["a", "macro_f1"] == pytest.approx(metrics["macro_f1"])


def test_summarize_runs_accepts_a_config_without_manifest(tmp_path, images):
    write_run(tmp_path / "knn", {"model": "knn"}, [0], [0], np.eye(7)[:1], images[:1])
    assert report.summarize_runs(tmp_path).train_dataset.tolist() == ["unknown"]


def test_confusion_matrix_plot_handles_a_class_without_images(tmp_path):
    cm = np.eye(7, dtype=int) * 3
    cm[6, 6] = 0
    report.plot_confusion_matrix(cm, tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 0


def test_top_errors_returns_wrong_predictions_most_confident_first():
    predictions = pd.DataFrame(
        {"path": list("abcd"), "true": [0, 1, 2, 3], "pred": [0, 2, 3, 4], "conf": [0.99, 0.5, 0.9, 0.7]}
    )
    assert report.top_errors(predictions, 2).path.tolist() == ["c", "d"]


def test_report_main_writes_summary_and_figures(tmp_path, images):
    _fake_run(tmp_path / "a", images, history=True)
    _fake_run(tmp_path / "b", images, model="knn")
    report.main(["--results-dir", str(tmp_path)])
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| a | cnn |" in summary and "| b | knn |" in summary
    for name in ["summary.png", "a/confusion_matrix.png", "a/curves.png", "a/errors.png", "b/errors.png"]:
        assert (tmp_path / name).stat().st_size > 0, name
    assert not (tmp_path / "b" / "curves.png").exists()


def test_report_main_without_runs_fails(tmp_path):
    with pytest.raises(ValueError, match="metrics.json"):
        report.main(["--results-dir", str(tmp_path)])


def test_predict_image_matches_the_run_predictions(trained_run):
    saved = pd.read_csv(trained_run / "predictions.csv").iloc[0]
    probs = predict.predict_image(saved.path, trained_run)
    assert list(probs) == list(EMOTIONS) and sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
    assert probs[EMOTIONS[saved.pred]] == pytest.approx(saved.conf, abs=1e-5)


def test_predict_pretrained_run_does_not_download_weights(trained_run, monkeypatch, capsys):
    config = json.loads((trained_run / "config.json").read_text(encoding="utf-8"))
    config["model"] = "resnet18_pretrained"
    (trained_run / "config.json").write_text(json.dumps(config), encoding="utf-8")

    def no_download(model):
        raise AssertionError("weights come from best.pt")

    monkeypatch.setattr(run_nn, "load_imagenet_weights", no_download)
    image = pd.read_csv(trained_run / "predictions.csv").path[0]
    predict.main(["--image", image, "--run-dir", str(trained_run)])
    lines = capsys.readouterr().out.strip().splitlines()
    scores = [float(line.split()[1]) for line in lines]
    assert len(lines) == 7 and scores == sorted(scores, reverse=True)


def test_predict_rejects_a_run_without_weights(tmp_path, images):
    _fake_run(tmp_path / "knn", images, model="knn")
    with pytest.raises(ValueError, match="best.pt"):
        predict.predict_image(images[0], tmp_path / "knn")
