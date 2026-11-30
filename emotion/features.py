import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def hog(
    img: np.ndarray, cell: int = 8, block: int = 2, bins: int = 9
) -> np.ndarray:
    """Extract unsigned HOG descriptor from a 2D grayscale image (H, W).
    H and W must be divisible by cell. Returns 1-D float32 array.
    """
    img = np.asarray(img, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {img.shape}")
    H, W = img.shape
    if H % cell != 0 or W % cell != 0:
        raise ValueError(f"Image shape {(H, W)} must be divisible by cell={cell}")

    # Gradients using [-1, 0, 1] with replicate border padding
    padded = np.pad(img, pad_width=1, mode="edge")
    gx = padded[1:-1, 2:] - padded[1:-1, :-2]
    gy = padded[2:, 1:-1] - padded[:-2, 1:-1]

    magnitude = np.hypot(gx, gy)
    # Unsigned orientation in [0, 180)
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    bin_width = 180.0 / bins
    bin_idx = np.floor(angle / bin_width).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, bins - 1)

    n_cells_y = H // cell
    n_cells_x = W // cell

    # Reshape into cells: (n_cells_y, cell, n_cells_x, cell) -> (n_cells_y, n_cells_x, cell * cell)
    mag_cells = magnitude.reshape(n_cells_y, cell, n_cells_x, cell).transpose(0, 2, 1, 3)
    mag_cells = mag_cells.reshape(n_cells_y, n_cells_x, cell * cell)

    bin_cells = bin_idx.reshape(n_cells_y, cell, n_cells_x, cell).transpose(0, 2, 1, 3)
    bin_cells = bin_cells.reshape(n_cells_y, n_cells_x, cell * cell)

    # Hard-binning accumulation per cell via one-hot mask
    # Shape: (n_cells_y, n_cells_x, cell*cell, bins) -> sum over pixels -> (n_cells_y, n_cells_x, bins)
    one_hot = bin_cells[..., None] == np.arange(bins, dtype=np.int32)
    cell_hist = np.sum(mag_cells[..., None] * one_hot, axis=2)

    # Sliding blocks of size (block, block) with stride 1 cell
    # blocks shape: (n_blocks_y, n_blocks_x, bins, block, block) -> transpose to (n_blocks_y, n_blocks_x, block, block, bins)
    blocks = sliding_window_view(cell_hist, window_shape=(block, block), axis=(0, 1))
    blocks = blocks.transpose(0, 1, 3, 4, 2)
    n_blocks_y, n_blocks_x = blocks.shape[:2]
    blocks = blocks.reshape(n_blocks_y, n_blocks_x, block * block * bins)

    # L2 normalization per block with eps = 1e-6
    eps = 1e-6
    norms = np.sqrt(np.sum(blocks * blocks, axis=-1, keepdims=True) + eps * eps)
    blocks_norm = blocks / norms

    return blocks_norm.ravel().astype(np.float32)


def hog_batch(
    imgs: np.ndarray, cell: int = 8, block: int = 2, bins: int = 9
) -> np.ndarray:
    """Extract HOG descriptors for a batch of grayscale images (N, H, W)."""
    imgs = np.asarray(imgs, dtype=np.float32)
    if imgs.ndim != 3:
        raise ValueError(f"Expected 3D array (N, H, W), got shape {imgs.shape}")
    N = imgs.shape[0]
    if N == 0:
        return np.empty((0, 0), dtype=np.float32)
    first = hog(imgs[0], cell=cell, block=block, bins=bins)
    out = np.empty((N, first.shape[0]), dtype=np.float32)
    out[0] = first
    for i in range(1, N):
        out[i] = hog(imgs[i], cell=cell, block=block, bins=bins)
    return out
