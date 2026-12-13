from medml import metrics

Y_TRUE = [1, 1, 0, 0, 1, 0]
Y_PRED = [1, 0, 0, 0, 1, 1]


def test_confusion_counts():
    assert metrics.confusion(Y_TRUE, Y_PRED) == (2, 1, 2, 1)


def test_point_metrics():
    assert metrics.accuracy(Y_TRUE, Y_PRED) == 4 / 6
    assert metrics.precision(Y_TRUE, Y_PRED) == 2 / 3
    assert metrics.recall(Y_TRUE, Y_PRED) == 2 / 3
    assert abs(metrics.f1(Y_TRUE, Y_PRED) - 2 / 3) < 1e-12


def test_auc_perfect_and_reversed():
    assert metrics.roc_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert metrics.roc_auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert metrics.roc_auc([1, 0], [0.5, 0.5]) == 0.5


def test_empty_set_is_an_error():
    try:
        metrics.accuracy([], [])
    except ValueError:
        return
    raise AssertionError("accuracy of an empty set should raise")
