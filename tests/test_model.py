from medml.model import LogisticRegression


def test_learns_a_separable_problem():
    X = [[0.0, 0.0], [0.1, 0.2], [0.2, 0.1], [5.0, 5.0], [5.1, 4.9], [4.8, 5.2]]
    y = [0, 0, 0, 1, 1, 1]
    model = LogisticRegression(epochs=300, learning_rate=0.5, l2=0.0).fit(X, y)
    assert model.predict(X) == y
    assert all(0.0 <= p <= 1.0 for p in model.predict_proba(X))


def test_probabilities_are_bounded_and_ordered():
    X = [[0.0], [1.0], [2.0], [3.0]]
    y = [0, 0, 1, 1]
    model = LogisticRegression(epochs=200).fit(X, y)
    probs = model.predict_proba(X)
    assert probs == sorted(probs)
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_save_and_load_roundtrip(tmp_path):
    X = [[0.0, 1.0], [1.0, 0.0], [9.0, 8.0], [8.0, 9.0]]
    y = [0, 0, 1, 1]
    model = LogisticRegression(epochs=100).fit(X, y)
    path = tmp_path / "model.json"
    model.save(path)
    loaded = LogisticRegression.load(path)
    assert loaded.predict_proba(X) == model.predict_proba(X)
