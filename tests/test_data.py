from medml import data


def test_load_shape():
    rows = data.load()
    assert len(rows) == 569
    assert all(len(r["features"]) == 30 for r in rows)
    assert sum(r["label"] for r in rows) == 212


def test_split_is_stratified_and_deterministic():
    rows = data.load()
    train, test = data.stratified_split(rows)
    assert len(train) == 456 and len(test) == 113
    assert not ({r["id"] for r in train} & {r["id"] for r in test})
    train2, test2 = data.stratified_split(data.load())
    assert [r["id"] for r in train] == [r["id"] for r in train2]
    assert [r["id"] for r in test] == [r["id"] for r in test2]
    assert abs(sum(r["label"] for r in test) / len(test) - 212 / 569) < 0.06
