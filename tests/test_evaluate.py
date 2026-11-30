import json
import shutil

import pandas as pd
import pytest

from emotion import evaluate, report


def test_evaluate_scores_a_trained_run_on_another_manifest(tmp_path, trained_run):
    shutil.copy(tmp_path / "m.csv", tmp_path / "other.csv")  # same images, so same predictions
    trained = (trained_run / "metrics.json").read_text(encoding="utf-8")
    out = tmp_path / "cross"
    evaluate.main([
        "--run-dir", str(trained_run), "--test-manifest", str(tmp_path / "other.csv"),
        "--out-dir", str(out), "--device", "cpu",
    ])
    pd.testing.assert_frame_equal(
        pd.read_csv(out / "predictions.csv"), pd.read_csv(trained_run / "predictions.csv"), atol=1e-5
    )
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["weights_from"] == trained_run.as_posix() and config["model"] == "resnet18"
    row = report.summarize_runs(tmp_path).set_index("run").loc["cross"]
    assert (row.train_dataset, row.test_dataset) == ("m", "other")
    assert (trained_run / "metrics.json").read_text(encoding="utf-8") == trained


def test_evaluate_refuses_to_overwrite_the_training_run(tmp_path, trained_run):
    before = (trained_run / "config.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        evaluate.evaluate_run(trained_run, tmp_path / "m.csv", trained_run, device="cpu")
    assert (trained_run / "config.json").read_text(encoding="utf-8") == before


def test_evaluate_rejects_a_manifest_without_test_images(tmp_path, trained_run):
    frame = pd.read_csv(tmp_path / "m.csv")
    frame[frame.split != "test"].to_csv(tmp_path / "no_test.csv", index=False)
    with pytest.raises(ValueError, match="no test images"):
        evaluate.evaluate_run(trained_run, tmp_path / "no_test.csv", tmp_path / "out", device="cpu")
    assert not (tmp_path / "out").exists()
