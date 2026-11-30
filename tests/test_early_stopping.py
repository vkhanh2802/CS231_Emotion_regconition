from emotion.training import EarlyStopping


def test_stops_after_patience_without_improvement():
    es = EarlyStopping(patience=3)
    flags = [es.step(v) for v in [1.0, 1.1, 1.05, 1.04, 1.03]]
    assert flags == [False, False, False, False, True]
    assert es.best_epoch == 1
    assert es.best_score == 1.1


def test_min_delta_requires_meaningful_improvement():
    es = EarlyStopping(patience=2, min_delta=0.1)
    assert [es.step(v) for v in [1.0, 1.05, 1.08]] == [False, False, True]


