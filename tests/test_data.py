import numpy as np
import pytest
import torch
from PIL import Image

from emotion.data import (
    EmotionDataset,
    class_weights,
    load_gray_images,
    load_image,
    make_loaders,
    make_transform,
)
from emotion.labels import EMOTIONS
from emotion.manifest import build_rafdb_manifest


def test_grayscale_image_becomes_rgb(fake_expw):
    gray = [p for p in fake_expw[1].glob("*.png") if Image.open(p).mode == "L"][0]
    image = load_image(gray, 112)
    assert image.mode == "RGB" and image.size == (112, 112)


def test_corrupt_image_names_path(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="bad.jpg"):
        load_image(bad, 112)


def test_dataset_item_shape_and_label(fake_rafdb):
    df = build_rafdb_manifest(fake_rafdb)
    train = df[df.split == "train"]  # keep the non-contiguous index on purpose
    x, y = EmotionDataset(train, make_transform(False))[0]
    assert x.shape == (3, 112, 112) and x.dtype == torch.float32
    assert type(y) is int and y == train.label.iloc[0]


def test_eval_transform_is_deterministic_and_train_is_not():
    torch.manual_seed(0)
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (100, 100, 3), dtype=np.uint8))
    plain, augment = make_transform(False, 64), make_transform(True, 64)
    assert torch.equal(plain(image), plain(image))
    assert not torch.equal(augment(image), augment(image))
    assert augment(image).shape == (3, 64, 64)


def test_eval_transform_normalizes_with_imagenet_stats():
    white = Image.new("RGB", (10, 10), (255, 255, 255))
    x = make_transform(False, 8)(white)
    expected = (1 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    assert torch.allclose(x[:, 0, 0], expected)


def test_train_loader_drops_last_batch(fake_rafdb):
    df = build_rafdb_manifest(fake_rafdb)
    n = int((df.split == "train").sum())
    loaders = make_loaders(df, size=32, batch_size=n - 1, num_workers=0)  # 1 image left over
    assert set(loaders) == {"train", "val", "test"}
    assert [len(x) for x, _ in loaders["train"]] == [n - 1]
    assert sum(len(y) for _, y in loaders["test"]) == (df.split == "test").sum()


def test_train_smaller_than_batch_raises(fake_rafdb):
    df = build_rafdb_manifest(fake_rafdb)
    with pytest.raises(ValueError, match="batch_size"):
        make_loaders(df, batch_size=1000, num_workers=0)


def test_loader_workers_can_load_a_batch(fake_rafdb):
    df = build_rafdb_manifest(fake_rafdb)
    x, y = next(iter(make_loaders(df, size=32, batch_size=4, num_workers=1)["train"]))
    assert x.shape == (4, 3, 32, 32) and y.dtype == torch.int64


def test_class_weights_inverse_frequency():
    w = class_weights(np.array([0, 0, 0, 1]), num_classes=2)
    assert w.dtype == torch.float32
    assert w[1] == pytest.approx(3 * w[0].item())
    assert w.mean().item() == pytest.approx(1.0)


def test_class_weights_absent_class_is_zero_not_inf():
    w = class_weights(np.array([0, 0, 1]), num_classes=len(EMOTIONS))
    assert torch.isfinite(w).all() and (w[2:] == 0).all()
    assert w[:2].mean().item() == pytest.approx(1.0)


def test_load_gray_images(fake_rafdb):
    df = build_rafdb_manifest(fake_rafdb).query("split == 'test'")
    X, y = load_gray_images(df, size=48)
    assert X.shape == (len(df), 48, 48) and X.dtype == np.float32
    assert 0 <= X.min() and X.max() <= 1
    assert y.dtype == np.int64 and y.tolist() == df.label.tolist()
