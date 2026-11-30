import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA
from emotion.pca import PCA


def test_variance_ratio_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 20))
    pca = PCA(n_components=10).fit(X)
    sk = SkPCA(n_components=10).fit(X)
    assert np.allclose(pca.explained_variance_ratio_, sk.explained_variance_ratio_, atol=1e-6)


def test_projected_distances_match_sklearn_up_to_sign():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 15))
    pca = PCA(n_components=5).fit(X)
    sk = SkPCA(n_components=5).fit(X)
    assert np.allclose(np.abs(pca.transform(X)), np.abs(sk.transform(X)), atol=1e-5)


def test_full_rank_preserves_pairwise_distances():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 10))
    Z = PCA(n_components=10).fit(X).transform(X)
    d_orig = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    d_proj = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=-1)
    assert np.allclose(d_orig, d_proj, atol=1e-4)


def test_components_orthonormal_and_mean_removed():
    rng = np.random.default_rng(3)
    X = rng.normal(loc=5.0, size=(50, 12))
    pca = PCA(n_components=6).fit(X)
    gram = pca.components_ @ pca.components_.T
    assert np.allclose(gram, np.eye(6), atol=1e-6)
    Z = pca.transform(X)
    assert np.allclose(Z.mean(axis=0), 0.0, atol=1e-5)


def test_too_many_components_rejected():
    X = np.zeros((10, 5))
    with pytest.raises(ValueError):
        PCA(n_components=6).fit(X)
