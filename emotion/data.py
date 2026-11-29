"""Đọc ảnh theo manifest: loader cho nhánh deep, mảng ảnh xám cho nhánh KNN."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from emotion.labels import NUM_CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _open_image(path: str | Path, mode: str) -> Image.Image:
    try:
        with Image.open(path) as image:
            return image.convert(mode)
    except OSError as error:
        raise ValueError(f"cannot read {path}") from error


def load_image(path: str | Path, size: int) -> Image.Image:
    return _open_image(path, "RGB").resize((size, size), Image.Resampling.BILINEAR)


def make_transform(train: bool, size: int = 112) -> Callable[[Image.Image], torch.Tensor]:
    """Chỉ train mới có augmentation; val/test chỉ resize."""
    if train:
        steps = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    else:
        steps = [transforms.Resize((size, size))]
    return transforms.Compose(
        [*steps, transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    )


class EmotionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: Callable):
        self.paths = df.path.tolist()
        self.labels = df.label.tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.transform(_open_image(self.paths[i], "RGB")), int(self.labels[i])


def make_loaders(
    df: pd.DataFrame, size: int = 112, batch_size: int = 64, num_workers: int = 2, seed: int = 0
) -> dict[str, DataLoader]:
    """Khóa train/val/test. Train bỏ batch cuối bị thiếu (BatchNorm lỗi nếu batch còn 1 ảnh)."""
    loaders = {}
    for split in ("train", "val", "test"):
        train = split == "train"
        dataset = EmotionDataset(df[df.split == split], make_transform(train, size))
        if train and len(dataset) < batch_size:
            raise ValueError(f"train has {len(dataset)} images, fewer than batch_size={batch_size}")
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train,
            drop_last=train,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed),
        )
    return loaders


def class_weights(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Tỉ lệ nghịch số ảnh, trung bình 1 trên các lớp có mặt; lớp vắng mặt nhận 0."""
    counts = np.bincount(labels, minlength=num_classes)
    weights = np.divide(1.0, counts, out=np.zeros(len(counts)), where=counts > 0)
    weights /= weights[counts > 0].mean()
    return torch.tensor(weights, dtype=torch.float32)


def load_gray_images(df: pd.DataFrame, size: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """(N, size, size) float32 trong [0, 1] và nhãn (N,) int64."""
    images = np.empty((len(df), size, size), dtype=np.float32)
    for i, path in enumerate(df.path):
        gray = _open_image(path, "L").resize((size, size), Image.Resampling.BILINEAR)
        images[i] = np.asarray(gray, dtype=np.float32) / 255
    return images, df.label.to_numpy(dtype=np.int64)
