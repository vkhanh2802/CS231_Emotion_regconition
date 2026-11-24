import pytest

from emotion.labels import EMOTIONS, NUM_CLASSES, RAFDB_LABELS, normalize_label


def test_seven_classes_fixed_order():
    assert EMOTIONS == ("anger", "disgust", "fear", "happy", "neutral", "sad", "surprise")
    assert NUM_CLASSES == 7


def test_rafdb_codes_map_by_name():
    assert RAFDB_LABELS[4] == "happy" and RAFDB_LABELS[1] == "surprise"
    assert normalize_label(RAFDB_LABELS[5]) == EMOTIONS.index("sad")


def test_aliases_and_contempt():
    assert normalize_label("Happiness") == normalize_label("happy") == 3
    assert normalize_label("angry") == 0
    assert normalize_label("contempt") is None
    with pytest.raises(KeyError):
        normalize_label("bored")
