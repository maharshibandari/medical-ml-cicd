"""Train, evaluate and describe the model. One function so the README numbers have one source."""

from . import data as data_mod
from . import metrics
from .model import LogisticRegression


def run(path=None, test_fraction=0.2, seed=42, epochs=400, learning_rate=0.5, l2=0.01,
        threshold=0.5, log=None):
    rows = data_mod.load(path)
    train, test = data_mod.stratified_split(rows, test_fraction=test_fraction, seed=seed)
    model = LogisticRegression(epochs=epochs, learning_rate=learning_rate, l2=l2)
    model.fit([r["features"] for r in train], [r["label"] for r in train], log=log)
    scores = model.predict_proba([r["features"] for r in test])
    y_true = [r["label"] for r in test]
    y_pred = [1 if s >= threshold else 0 for s in scores]
    tp, fp, tn, fn = metrics.confusion(y_true, y_pred)
    return {
        "model": model,
        "rows": len(rows),
        "train_rows": len(train),
        "test_rows": len(test),
        "malignant_total": sum(r["label"] for r in rows),
        "threshold": threshold,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": metrics.accuracy(y_true, y_pred),
        "precision": metrics.precision(y_true, y_pred),
        "recall": metrics.recall(y_true, y_pred),
        "f1": metrics.f1(y_true, y_pred),
        "roc_auc": metrics.roc_auc(y_true, scores),
    }
