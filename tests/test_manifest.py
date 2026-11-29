import shutil
from pathlib import Path

import pytest

from emotion.eda import plot_class_distribution, plot_sample_grid
from emotion.labels import EMOTIONS
from emotion.manifest import (
    build_expw_manifest,
    build_rafdb_manifest,
    load_manifest,
    save_manifest,
)
from scripts.build_manifests import main


def _row(df, name):
    return df[df.path.str.endswith(name)].iloc[0]


def test_rafdb_manifest_maps_folder_to_label(fake_rafdb):
    df = build_rafdb_manifest(fake_rafdb, val_frac=0.2)
    assert set(df.columns) == {"path", "label", "split"}
    assert set(df.split) == {"train", "val", "test"}
    assert (df.split == "test").sum() == 7 and len(df) == 21
    assert _row(df, "train_00001_aligned.jpg").label == EMOTIONS.index("sad")  # folder "5"


def test_rafdb_missing_folder_raises(tmp_path):
    with pytest.raises(ValueError, match="train"):
        build_rafdb_manifest(tmp_path)


def test_expw_label_comes_from_label_file_not_filename(fake_expw):
    df = build_expw_manifest(*fake_expw)
    # code 0 in label.lst, although the filename says "afraid"
    assert _row(df, "afraid_00_0.png").label == EMOTIONS.index("anger")
    assert len(df) == 40  # label lines without images are skipped


def test_expw_source_image_never_crosses_test(fake_expw):
    df = build_expw_manifest(*fake_expw, test_frac=0.25)
    source = df.path.map(lambda p: Path(p).stem.rsplit("_", 1)[0])
    assert (df.split == "test").sum() == 10  # 5 sources x 2 faces
    assert not set(source[df.split == "test"]) & set(source[df.split != "test"])


def test_expw_caps_train_and_is_deterministic(fake_expw):
    df = build_expw_manifest(*fake_expw, max_per_class=3, seed=1)
    assert (df[df.split != "test"].groupby("label").size() <= 3).all()
    assert df.equals(build_expw_manifest(*fake_expw, max_per_class=3, seed=1))


def test_expw_low_match_rate_raises(fake_expw):
    labels, images = fake_expw
    shutil.copy(images / "afraid_00_0.png", images / "stranger_9_0.png")  # 40/41 < 0.99
    with pytest.raises(ValueError, match="stranger"):
        build_expw_manifest(labels, images)


def test_expw_empty_image_dir_raises(fake_expw, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="png"):
        build_expw_manifest(fake_expw[0], tmp_path / "empty")


def test_expw_conflicting_label_lines_are_not_guessed(fake_expw):
    labels, images = fake_expw
    with labels.open("a", encoding="utf-8") as f:
        f.write("afraid_00.png 0 0 0 48 48 50.0 3\n")  # same key afraid_00_0, different label
    with pytest.raises(ValueError, match="afraid_00_0"):
        build_expw_manifest(labels, images)


def test_script_builds_only_the_given_dataset(fake_rafdb, tmp_path):
    out, eda = tmp_path / "manifests", tmp_path / "eda"
    main(["--rafdb", str(fake_rafdb), "--out", str(out), "--eda", str(eda)])
    assert len(load_manifest(out / "rafdb.csv")) == 21 and not (out / "expw.csv").exists()
    assert (eda / "rafdb_distribution.png").exists() and (eda / "rafdb_samples.png").exists()


def test_script_rejects_half_given_expw_arguments(fake_expw):
    with pytest.raises(SystemExit):
        main(["--expw-labels", str(fake_expw[0])])


def test_val_split_keeps_every_class_and_is_deterministic(fake_rafdb):
    a = build_rafdb_manifest(fake_rafdb, val_frac=0.2, seed=1)
    b = build_rafdb_manifest(fake_rafdb, val_frac=0.2, seed=1)
    assert a.equals(b)
    assert set(a[a.split == "val"].label) == set(range(7))
    assert set(a[a.split == "train"].label) == set(range(7))
    assert not set(a[a.split == "val"].path) & set(a[a.split == "train"].path)


def test_manifest_roundtrip(tmp_path, fake_rafdb):
    df = build_rafdb_manifest(fake_rafdb)
    save_manifest(df, tmp_path / "sub" / "m.csv")
    assert load_manifest(tmp_path / "sub" / "m.csv").equals(df)


def test_saved_manifest_works_from_another_project_folder(tmp_path, fake_rafdb):
    df = build_rafdb_manifest(fake_rafdb)
    save_manifest(df, tmp_path / "m.csv", root=tmp_path)
    saved = (tmp_path / "m.csv").read_text(encoding="utf-8").splitlines()[1:]
    assert all(line.startswith("RAF_DB/") and "\\" not in line for line in saved)

    other = tmp_path / "other"  # a teammate's machine
    shutil.copytree(fake_rafdb, other / "RAF_DB")
    moved = load_manifest(tmp_path / "m.csv", root=other)
    assert all(Path(p).is_file() and Path(p).is_relative_to(other) for p in moved.path)
    assert moved[["label", "split"]].equals(df[["label", "split"]])


def test_script_warns_when_images_are_outside_project(fake_rafdb, tmp_path, monkeypatch, capsys):
    args = ["--rafdb", str(fake_rafdb), "--out", str(tmp_path / "m"), "--eda", str(tmp_path / "e")]
    main(args)
    assert "CẢNH BÁO" in capsys.readouterr().out
    monkeypatch.setattr("emotion.manifest.PROJECT_ROOT", tmp_path)
    main(args)
    assert "CẢNH BÁO" not in capsys.readouterr().out


def test_eda_writes_pngs(tmp_path, fake_rafdb):
    df = build_rafdb_manifest(fake_rafdb)
    plot_class_distribution(df, tmp_path / "d.png")
    plot_sample_grid(df, tmp_path / "g.png", per_class=2)
    assert (tmp_path / "d.png").stat().st_size > 0
    assert (tmp_path / "g.png").stat().st_size > 0
