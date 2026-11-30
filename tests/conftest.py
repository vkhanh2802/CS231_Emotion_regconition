import numpy as np
import pytest
from PIL import Image

from emotion import run_nn
from emotion.manifest import build_rafdb_manifest, save_manifest

_RNG = np.random.default_rng(0)


def _save(path, size, gray=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (size, size) if gray else (size, size, 3)
    Image.fromarray(_RNG.integers(0, 256, shape, dtype=np.uint8)).save(path)


@pytest.fixture
def fake_rafdb(tmp_path):
    """{train,test}/{1..7}/*_aligned.jpg, like datasets/RAF_DB."""
    root = tmp_path / "RAF_DB"
    train_codes = [5, 1, 2, 3, 4, 6, 7] * 2  # train_00001 is in folder "5"
    for i, code in enumerate(train_codes, 1):
        _save(root / "train" / str(code) / f"train_{i:05d}_aligned.jpg", 20)
    for i, code in enumerate(range(1, 8), 1):
        _save(root / "test" / str(code) / f"test_{i:04d}_aligned.jpg", 20)
    return root


@pytest.fixture
def trained_run(tmp_path, fake_rafdb):
    """Run folder of a one-epoch ResNet18 trained on tmp_path/m.csv."""
    save_manifest(build_rafdb_manifest(fake_rafdb), tmp_path / "m.csv")
    run_nn.main([
        "--manifest", str(tmp_path / "m.csv"), "--model", "resnet18", "--out-dir", str(tmp_path / "run"),
        "--epochs", "1", "--batch-size", "3", "--size", "32", "--device", "cpu",
    ])
    return tmp_path / "run"


@pytest.fixture
def fake_expw(tmp_path):
    """(label_file, image_dir): 20 sources x 2 faces, plus 5 label lines without images."""
    image_dir = tmp_path / "ExpwCleaned"
    lines = []
    face = 0
    for i in range(20):
        for face_id in range(2):
            _save(image_dir / f"afraid_{i:02d}_{face_id}.png", 48, gray=face == 7)
            lines.append(f"afraid_{i:02d}.jpg {face_id} 0 0 48 48 50.0 {face % 7}")
            face += 1
    lines += [f"missing_{i}.jpg 0 0 0 48 48 50.0 3" for i in range(5)]
    label_file = tmp_path / "label.lst"
    label_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return label_file, image_dir
