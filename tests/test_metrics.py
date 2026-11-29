import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

from emotion.metrics import classification_report, confusion_matrix


def test_matches_sklearn_on_random_labels():
    rng = np.random.default_rng(0)
    yt, yp = rng.integers(0, 7, 500), rng.integers(0, 7, 500)
    cm = confusion_matrix(yt, yp)
    report = classification_report(cm)
    assert np.array_equal(cm, sk_confusion_matrix(yt, yp, labels=range(7)))
    assert report["accuracy"] == pytest.approx(accuracy_score(yt, yp))
    assert report["macro_f1"] == pytest.approx(f1_score(yt, yp, average="macro"))


def test_class_never_predicted_gives_zero_not_nan():
    yt, yp = np.array([0, 1, 2, 2]), np.array([0, 0, 0, 0])  # classes 1 and 2 never predicted
    report = classification_report(confusion_matrix(yt, yp, num_classes=3))
    assert report["per_class"][1]["precision"] == 0.0
    assert report["per_class"][2]["f1"] == 0.0
    assert not np.isnan(report["macro_f1"])


def test_class_absent_from_truth_has_zero_support():
    cm = confusion_matrix(np.array([0, 0]), np.array([0, 1]), num_classes=3)
    report = classification_report(cm)
    assert report["per_class"][2]["support"] == 0 and report["per_class"][2]["recall"] == 0.0


@pytest.mark.parametrize("yt, yp", [([0, -1], [0, 0]), ([0, 0], [0, 7]), ([0, 1], [0])])
def test_bad_labels_raise(yt, yp):
    with pytest.raises(ValueError):
        confusion_matrix(np.array(yt), np.array(yp))
