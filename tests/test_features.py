import numpy as np
from emotion.features import hog, hog_batch


def test_output_length_64x64():
    img = np.zeros((64, 64), dtype=np.float32)
    feat = hog(img)
    assert feat.shape == (1764,)
    assert feat.dtype == np.float32


def test_constant_image_gives_zero_vector():
    img = np.full((64, 64), 0.5, dtype=np.float32)
    feat = hog(img)
    assert np.allclose(feat, 0.0)


def test_vertical_edge_energy_in_bin_zero():
    # Vertical edge: intensity changes along x -> gx != 0, gy == 0 -> angle 0 -> bin 0
    img = np.zeros((64, 64), dtype=np.float32)
    img[:, 32:] = 1.0
    feat = hog(img).reshape(-1, 9)
    bin_energy = feat.sum(axis=0)
    assert bin_energy[0] / bin_energy.sum() > 0.90


def test_horizontal_edge_energy_in_bin_four():
    # Horizontal edge: intensity changes along y -> gy != 0, gx == 0 -> angle 90 -> bin 4
    img = np.zeros((64, 64), dtype=np.float32)
    img[32:, :] = 1.0
    feat = hog(img).reshape(-1, 9)
    bin_energy = feat.sum(axis=0)
    assert bin_energy[4] / bin_energy.sum() > 0.90


def test_batch_matches_single():
    rng = np.random.default_rng(42)
    imgs = rng.random((4, 64, 64), dtype=np.float32)
    batch_out = hog_batch(imgs)
    assert batch_out.shape == (4, 1764)
    for i in range(4):
        assert np.allclose(batch_out[i], hog(imgs[i]))


def test_block_norm_bounds():
    rng = np.random.default_rng(7)
    img = rng.random((64, 64), dtype=np.float32)
    blocks = hog(img).reshape(49, 36)
    norms = np.linalg.norm(blocks, axis=1)
    assert np.all(norms <= 1.0 + 1e-6)
