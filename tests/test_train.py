import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from emotion import run_nn
from emotion.labels import NUM_CLASSES
from emotion.models import EmotionCNN
from emotion.train import TrainConfig, fit, predict_loader


# Tạo dữ liệu giả để test fit() và predict_loader() mà không cần đọc ảnh thật
class _DS(TensorDataset):
    """TensorDataset có thêm `labels` (fit cần để tính class weights)."""

    def __init__(self, x, y):
        super().__init__(x, y)
        self.labels = y.tolist()
        self.num_classes = NUM_CLASSES


def _loaders(n_train=24, n_val=8, size=32, bs=8):
    g = torch.Generator().manual_seed(0)
    mk = lambda n: _DS(torch.randn(n, 3, size, size, generator=g), torch.arange(n) % NUM_CLASSES)
    return {
        "train": DataLoader(mk(n_train), batch_size=bs, shuffle=True, drop_last=True),
        "val": DataLoader(mk(n_val), batch_size=bs),
    }


def test_fit_records_history_and_best_checkpoint(tmp_path):
    cfg = TrainConfig(epochs=3, device="cpu")
    hist = fit(EmotionCNN(), _loaders(), cfg, tmp_path)
    assert list(hist.columns) == [
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "val_macro_f1",
    ]
    assert len(hist) == 3
    assert (tmp_path / "best.pt").exists()
    assert pd.read_csv(tmp_path / "history.csv").shape[0] == 3


def test_fit_stops_early_when_early_stopping_triggers(tmp_path):
    class _StopFirstEpoch:
        def step(self, score, model=None):
            return True

    hist = fit(
        EmotionCNN(),
        _loaders(),
        TrainConfig(epochs=5, device="cpu"),
        tmp_path,
        early_stopping=_StopFirstEpoch(),
    )
    assert len(hist) == 1
    assert (tmp_path / "best.pt").exists()


def test_predict_loader_returns_probabilities():
    y, p = predict_loader(EmotionCNN(), _loaders()["val"], "cpu")
    assert y.shape == (8,) and p.shape == (8, NUM_CLASSES)
    assert np.allclose(p.sum(1), 1.0, atol=1e-5)


def test_build_model_names(monkeypatch):
    assert isinstance(run_nn.build_model("cnn"), EmotionCNN)
    r = run_nn.build_model("resnet18")
    assert r.fc.out_features == NUM_CLASSES
    # tránh tải trọng số thật: chỉ kiểm tra weights được truyền vào
    seen = {}
    real = run_nn.models.resnet18

    def fake(weights=None):
        seen["w"] = weights
        return real(weights=None)

    monkeypatch.setattr(run_nn.models, "resnet18", fake)
    run_nn.build_model("resnet18_pretrained")
    assert seen["w"] is not None
    with pytest.raises(ValueError):
        run_nn.build_model("vgg")


def test_run_nn_end_to_end_with_odd_train_size(tmp_path):
    bs, rng = 4, np.random.default_rng(0)
    rows = []
    for split, n in [("train", 2 * bs + 1), ("val", 6), ("test", 6)]:  # 9 % 4 == 1
        for i in range(n):
            f = tmp_path / f"{split}_{i}.png"
            Image.fromarray(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)).save(f)
            rows.append(dict(path=str(f), label=i % NUM_CLASSES, split=split))
    manifest = tmp_path / "test.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    out = tmp_path / "out"
    m = run_nn.main(
        [
            "--manifest",
            str(manifest),
            "--model",
            "cnn",
            "--out-dir",
            str(out),
            "--epochs",
            "1",
            "--batch-size",
            str(bs),
            "--size",
            "32",
            "--device",
            "cpu",
        ]
    )
    assert (out / "best.pt").exists() and (out / "history.csv").exists()
    assert 0.0 <= json.loads((out / "metrics.json").read_text())["test_macro_f1"] <= 1.0
    assert "test_acc" in m
