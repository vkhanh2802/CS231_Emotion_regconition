import json
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch

from emotion import run_nn, train
from emotion.data import make_loaders
from emotion.manifest import build_rafdb_manifest, save_manifest
from emotion.models.resnet import ResNet18
from emotion.train import TrainConfig, fit, predict_loader


@pytest.fixture
def loaders(fake_rafdb):
    df = build_rafdb_manifest(fake_rafdb)
    return make_loaders(df, size=32, batch_size=4, num_workers=0)


@pytest.fixture
def manifest(tmp_path, fake_rafdb):
    path = tmp_path / "m.csv"
    save_manifest(build_rafdb_manifest(fake_rafdb), path)
    return path


def _args(manifest, out_dir, *extra, model="resnet18"):
    return [
        "--manifest", str(manifest), "--model", model, "--out-dir", str(out_dir),
        "--batch-size", "3", "--size", "32", "--device", "cpu", *extra,
    ]


def test_fit_records_history_and_files(tmp_path, loaders):
    history = fit(ResNet18(), loaders, TrainConfig(epochs=2, device="cpu"), tmp_path / "run")
    columns = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1"]
    assert list(history.columns) == columns and history.epoch.tolist() == [1, 2]
    assert np.isfinite(history.to_numpy()).all()
    assert (tmp_path / "run" / "best.pt").exists()
    assert pd.read_csv(tmp_path / "run" / "history.csv").epoch.tolist() == [1, 2]


def test_fit_ends_with_the_best_epoch_weights(tmp_path, loaders, monkeypatch):
    model, snapshots, scores = ResNet18(), [], iter([0.5, 0.1])

    def scripted_report(cm):
        snapshots.append(model.fc.weight.detach().clone())
        return {"accuracy": 0.0, "macro_f1": next(scores)}

    monkeypatch.setattr(train, "classification_report", scripted_report)
    fit(model, loaders, TrainConfig(epochs=2, device="cpu"), tmp_path)
    assert not torch.equal(snapshots[0], snapshots[1])
    assert torch.equal(model.fc.weight, snapshots[0])


@pytest.mark.parametrize("patience, epochs_run", [(2, 4), (None, 5)])
def test_fit_stops_after_patience_epochs_without_improvement(tmp_path, loaders, monkeypatch, patience, epochs_run):
    model, snapshots = ResNet18(), []
    scores = iter([0.5, 0.6, 0.6, 0.4, 0.55])  # best at epoch 2; a tie is not an improvement

    def scripted_report(cm):
        snapshots.append(model.fc.weight.detach().clone())
        return {"accuracy": 0.0, "macro_f1": next(scores)}

    monkeypatch.setattr(train, "classification_report", scripted_report)
    history = fit(model, loaders, TrainConfig(epochs=5, patience=patience, device="cpu"), tmp_path)
    assert history.epoch.tolist() == list(range(1, epochs_run + 1))
    assert len(pd.read_csv(tmp_path / "history.csv")) == epochs_run
    assert torch.equal(model.fc.weight, snapshots[1])


def test_fit_rejects_patience_below_one_before_writing(tmp_path, loaders):
    with pytest.raises(ValueError, match="patience"):
        fit(ResNet18(), loaders, TrainConfig(epochs=1, patience=0, device="cpu"), tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_predict_loader_returns_labels_and_probabilities(loaders):
    y, probs = predict_loader(ResNet18(), loaders["test"], "cpu")
    assert y.tolist() == loaders["test"].dataset.labels
    assert probs.shape == (len(y), 7) and np.allclose(probs.sum(1), 1.0, atol=1e-5)


def test_build_model_names(monkeypatch):
    assert isinstance(run_nn.build_model("resnet18"), ResNet18)
    loaded = []
    monkeypatch.setattr(run_nn, "load_imagenet_weights", lambda m: loaded.append(m) or m)
    assert run_nn.build_model("resnet18_pretrained") is loaded[0]
    with pytest.raises(ValueError, match="vgg"):
        run_nn.build_model("vgg")


def test_build_model_cnn_uses_emotion_cnn_module(monkeypatch):
    stand_in = types.ModuleType("emotion.models.cnn")
    stand_in.EmotionCNN = lambda: "the cnn"
    monkeypatch.setitem(sys.modules, "emotion.models.cnn", stand_in)
    assert run_nn.build_model("cnn") == "the cnn"


def test_run_nn_end_to_end_with_one_image_left_over(tmp_path, manifest):
    df = pd.read_csv(manifest)
    assert (df.split == "train").sum() % 3 == 1  # a last batch of 1 would break BatchNorm
    run_nn.main(_args(manifest, tmp_path / "r", "--epochs", "1"))
    for name in ["config.json", "metrics.json", "predictions.csv", "history.csv", "best.pt"]:
        assert (tmp_path / "r" / name).exists()
    predictions = pd.read_csv(tmp_path / "r" / "predictions.csv")
    assert predictions.true.tolist() == df[df.split == "test"].label.tolist()


def test_run_nn_defaults_overrides_and_other_test_manifest(tmp_path, manifest, monkeypatch):
    other = pd.read_csv(manifest)
    other = other[other.split == "test"].head(3)
    other.to_csv(tmp_path / "other.csv", index=False)
    seen = []
    monkeypatch.setattr(run_nn, "load_imagenet_weights", lambda m: m)
    monkeypatch.setattr(
        run_nn, "fit", lambda model, loaders, cfg, out_dir: seen.append(cfg) or pd.DataFrame({"epoch": [1]})
    )
    test_args = ["--test-manifest", str(tmp_path / "other.csv")]
    run_nn.main(_args(manifest, tmp_path / "a", *test_args, model="resnet18_pretrained"))
    run_nn.main(_args(manifest, tmp_path / "b", "--lr", "0.01", "--epochs", "2", "--patience", "7"))

    assert [(c.lr, c.epochs, c.patience) for c in seen] == [(3e-4, 15, None), (0.01, 2, 7)]
    assert len(pd.read_csv(tmp_path / "a" / "predictions.csv")) == 3
    config = json.loads((tmp_path / "a" / "config.json").read_text(encoding="utf-8"))
    assert config["model"] == "resnet18_pretrained" and config["lr"] == 3e-4
    config = json.loads((tmp_path / "b" / "config.json").read_text(encoding="utf-8"))
    assert config["patience"] == 7 and config["epochs_run"] == 1  # the stub history has one row


def test_run_nn_without_test_images_fails_before_training(tmp_path, manifest):
    df = pd.read_csv(manifest)
    df[df.split != "test"].to_csv(tmp_path / "notest.csv", index=False)
    with pytest.raises(ValueError, match="test"):
        run_nn.main(_args(tmp_path / "notest.csv", tmp_path / "r", "--epochs", "1"))
    assert not (tmp_path / "r").exists()
