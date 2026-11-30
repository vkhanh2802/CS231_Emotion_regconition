import json
from unittest.mock import patch
import numpy as np
import pandas as pd
from emotion.pca import PCA
from emotion import run_knn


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
