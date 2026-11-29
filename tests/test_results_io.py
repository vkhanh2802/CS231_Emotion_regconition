import json

import numpy as np
import pandas as pd
import pytest

from emotion.results_io import write_run


def _run(tmp_path, **overrides):
    probs = np.zeros((3, 7))
    probs[0, 0], probs[1, 1], probs[2, 1] = 0.9, 0.6, 0.8
    args = dict(
        out_dir=tmp_path / "run",
        config={"model": "knn", "seed": 0},
        y_true=[0, 1, 2],
        y_pred=[0, 1, 1],
        probs=probs,
        paths=["a.jpg", "b.jpg", "c.jpg"],
    )
    return write_run(**{**args, **overrides})


def test_write_run_writes_config_metrics_predictions(tmp_path):
    returned = _run(tmp_path)
    run = tmp_path / "run"
    assert json.loads((run / "config.json").read_text(encoding="utf-8")) == {"model": "knn", "seed": 0}
    saved = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert saved == returned
    assert saved["accuracy"] == pytest.approx(2 / 3)
    assert np.array(saved["confusion"]).shape == (7, 7) and saved["confusion"][2][1] == 1
    predictions = pd.read_csv(run / "predictions.csv")
    assert list(predictions.columns) == ["path", "true", "pred", "conf"]
    assert predictions.pred.tolist() == [0, 1, 1]
    assert predictions.conf.tolist() == pytest.approx([0.9, 0.6, 0.8])
    assert not (run / "history.csv").exists()


def test_write_run_stores_project_paths_as_relative(tmp_path, monkeypatch):
    monkeypatch.setattr("emotion.manifest.PROJECT_ROOT", tmp_path)
    paths = pd.Series([str(tmp_path / "datasets" / f"{name}.jpg") for name in "abc"], index=[5, 9, 2])
    _run(tmp_path, paths=paths)
    saved = pd.read_csv(tmp_path / "run" / "predictions.csv")
    assert saved.path.tolist() == ["datasets/a.jpg", "datasets/b.jpg", "datasets/c.jpg"]


def test_write_run_saves_history(tmp_path):
    _run(tmp_path, history=pd.DataFrame({"epoch": [1], "val_macro_f1": [0.5]}))
    assert pd.read_csv(tmp_path / "run" / "history.csv").val_macro_f1.tolist() == [0.5]


@pytest.mark.parametrize(
    "bad", [{"probs": np.zeros((2, 7))}, {"paths": ["a.jpg"]}, {"y_pred": [0, 1, 7]}]
)
def test_write_run_rejects_bad_inputs_before_writing(tmp_path, bad):
    with pytest.raises(ValueError):
        _run(tmp_path, **bad)
    assert not (tmp_path / "run").exists()
