import json
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from emotion.pca import PCA
from emotion import report, run_knn


def _make_manifest(tmp_path):
    rows = []
    for split, n_per_class in [("train", 4), ("val", 2), ("test", 2)]:
        for c in range(7):
            for i in range(n_per_class):
                rows.append({"path": f"/fake/{split}_{c}_{i}.jpg", "label": c, "split": split})
    p = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_run_writes_all_outputs(tmp_path, monkeypatch):
    manifest_path = _make_manifest(tmp_path)
    out_dir = tmp_path / "out_hog"

    def fake_load_gray(df, size=64):
        rng = np.random.default_rng(len(df))
        return rng.random((len(df), size, size), dtype=np.float32), df["label"].to_numpy(dtype=np.int64)

    monkeypatch.setattr(run_knn, "load_gray_images", fake_load_gray)
    run_knn.main([
        "--manifest", str(manifest_path),
        "--features", "hog",
        "--out-dir", str(out_dir),
        "--ks", "1,3",
    ])

    assert (out_dir / "config.json").exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "predictions.csv").exists()
    assert (out_dir / "k_curve.csv").exists()

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["confusion"]) == 7
    assert len(metrics["confusion"][0]) == 7
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert (config["model"], config["features"], config["size"]) == ("knn", "hog", 64)
    summary = report.summarize_runs(tmp_path)
    assert summary.loc[0, "model"] == "knn_hog"


def test_pca_is_fit_on_train_only(tmp_path, monkeypatch):
    manifest_path = _make_manifest(tmp_path)
    out_dir = tmp_path / "out_pca"

    def fake_load_gray(df, size=48):
        rng = np.random.default_rng(len(df))
        return rng.random((len(df), size, size), dtype=np.float32), df["label"].to_numpy(dtype=np.int64)

    monkeypatch.setattr(run_knn, "load_gray_images", fake_load_gray)

    fit_shapes = []
    orig_fit = PCA.fit

    def spy_fit(self, X):
        fit_shapes.append(X.shape[0])
        return orig_fit(self, X)

    with patch.object(PCA, "fit", spy_fit):
        run_knn.main([
            "--manifest", str(manifest_path),
            "--features", "pixel_pca",
            "--out-dir", str(out_dir),
            "--pca-dims", "10",
            "--ks", "1,3",
        ])

    assert fit_shapes == [28]  # 4 samples * 7 classes in train split only
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert (config["model"], config["features"], config["size"]) == ("knn", "pixel_pca", 48)
    assert report.summarize_runs(tmp_path).loc[0, "model"] == "knn_pixel_pca"


def test_missing_test_split_fails_before_loading_images(tmp_path):
    manifest = pd.read_csv(_make_manifest(tmp_path))
    manifest[manifest["split"] != "test"].to_csv(tmp_path / "without_test.csv", index=False)
    with pytest.raises(ValueError, match="no test images"):
        run_knn.main([
            "--manifest", str(tmp_path / "without_test.csv"),
            "--features", "hog",
            "--out-dir", str(tmp_path / "out"),
        ])
    assert not (tmp_path / "out").exists()


def test_cross_manifest_uses_only_external_test_split(tmp_path, monkeypatch):
    manifest_path = _make_manifest(tmp_path)
    external = tmp_path / "expw.csv"
    pd.DataFrame([
        {"path": f"/fake/expw_{i}.jpg", "label": i, "split": "test"}
        for i in range(7)
    ] + [{"path": "/fake/not_a_test.jpg", "label": 0, "split": "train"}]).to_csv(external, index=False)

    def fake_load_gray(df, size=64):
        return np.random.default_rng(len(df)).random((len(df), size, size), dtype=np.float32), df["label"].to_numpy()

    monkeypatch.setattr(run_knn, "load_gray_images", fake_load_gray)
    out_dir = tmp_path / "cross"
    run_knn.main([
        "--manifest", str(manifest_path), "--test-manifest", str(external),
        "--features", "hog", "--out-dir", str(out_dir), "--ks", "1,3",
    ])
    predictions = pd.read_csv(out_dir / "predictions.csv")
    assert len(predictions) == 7
    assert set(predictions["true"]) == set(range(7))
    summary = report.summarize_runs(tmp_path).set_index("run").loc["cross"]
    assert (summary["train_dataset"], summary["test_dataset"], summary["model"]) == (
        "manifest", "expw", "knn_hog"
    )
