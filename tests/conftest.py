import numpy as np
import pytest
from PIL import Image

_RNG = np.random.default_rng(0)


def _save(path, size, gray=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (size, size) if gray else (size, size, 3)
    Image.fromarray(_RNG.integers(0, 256, shape, dtype=np.uint8)).save(path)


@pytest.fixture
def fake_rafdb(tmp_path):
    """{train,test}/{1..7}/*_aligned.jpg, giống datasets/RAF_DB."""
    root = tmp_path / "RAF_DB"
    train_codes = [5, 1, 2, 3, 4, 6, 7] * 2  # train_00001 nằm trong thư mục "5"
    for i, code in enumerate(train_codes, 1):
        _save(root / "train" / str(code) / f"train_{i:05d}_aligned.jpg", 20)
    for i, code in enumerate(range(1, 8), 1):
        _save(root / "test" / str(code) / f"test_{i:04d}_aligned.jpg", 20)
    return root


@pytest.fixture
def fake_expw(tmp_path):
    """(label_file, image_dir): 20 ảnh gốc x 2 mặt, thêm 5 dòng nhãn không có ảnh."""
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
