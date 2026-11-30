import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from emotion.knn import KNNClassifier


def test_two_clusters_nearest_label():
    X_train = np.array([[0.0, 0.0], [0.1, 0.1], [10.0, 10.0], [10.1, 10.1]], dtype=np.float32)
    y_train = np.array([0, 0, 1, 1])
    clf = KNNClassifier(k=1, num_classes=2).fit(X_train, y_train)
    preds = clf.predict(np.array([[0.05, 0.05], [9.9, 9.9]], dtype=np.float32))
    assert np.array_equal(preds, [0, 1])


def test_matches_sklearn_on_random_data():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(120, 16)).astype(np.float32)
    y_train = rng.integers(0, 7, size=120)
    X_test = rng.normal(size=(40, 16)).astype(np.float32)

    clf = KNNClassifier(k=5, metric="euclidean", chunk=7, num_classes=7).fit(X_train, y_train)
    sk = KNeighborsClassifier(n_neighbors=5, metric="euclidean").fit(X_train, y_train)
    distances, indices = clf.kneighbors(X_test)
    ref_distances, ref_indices = sk.kneighbors(X_test)
    np.testing.assert_array_equal(indices, ref_indices)
    np.testing.assert_allclose(distances, ref_distances, rtol=1e-5)

    votes = sk.predict_proba(X_test)
    unique_winner = (votes == votes.max(axis=1, keepdims=True)).sum(axis=1) == 1
    assert unique_winner.any()
    np.testing.assert_array_equal(clf.predict(X_test[unique_winner]), sk.predict(X_test[unique_winner]))


def test_tie_broken_by_smaller_total_distance():
    # k=2: one neighbor of class 1 at dist 1.0, one of class 0 at dist 2.0 -> class 1 wins
    X_train = np.array([[2.0], [-1.0]], dtype=np.float32)
    y_train = np.array([0, 1])
    clf = KNNClassifier(k=2, num_classes=2).fit(X_train, y_train)
    pred = clf.predict(np.array([[0.0]], dtype=np.float32))
    assert pred[0] == 1


def test_proba_rows_sum_to_one():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 4)).astype(np.float32)
    y = rng.integers(0, 7, size=30)
    probs = KNNClassifier(k=4, num_classes=7).fit(X, y).predict_proba(X[:10])
    assert probs.shape == (10, 7)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_cosine_ignores_scale():
    X_train = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    y_train = np.array([0, 1])
    clf = KNNClassifier(k=1, metric="cosine", num_classes=2).fit(X_train, y_train)
    pred = clf.predict(np.array([[100.0, 0.0]], dtype=np.float32))
    assert pred[0] == 0


def test_invalid_k_and_metric():
    with pytest.raises(ValueError):
        KNNClassifier(k=1, metric="manhattan")
    X = np.zeros((3, 2), dtype=np.float32)
    y = np.array([0, 1, 0])
    with pytest.raises(ValueError):
        KNNClassifier(k=5).fit(X, y)
