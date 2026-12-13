"""Logistic regression trained with gradient descent, in plain Python.

The model standardises its inputs, so the weights are comparable across features and the
threshold can be read as a probability. It is deliberately small: the point of this repo is
the pipeline around the model, not the model.
"""

import json
import math


class LogisticRegression:
    def __init__(self, epochs=400, learning_rate=0.5, l2=0.01):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.l2 = l2
        self.means = []
        self.stds = []
        self.weights = []
        self.bias = 0.0

    # -- fitting -----------------------------------------------------------------
    def _standardise(self, X):
        return [[(x - m) / s if s else 0.0 for x, m, s in zip(row, self.means, self.stds)]
                for row in X]

    def fit(self, X, y, log=None):
        n_features = len(X[0])
        self.means = [sum(col) / len(col) for col in zip(*X)]
        self.stds = []
        for idx, mean in enumerate(self.means):
            var = sum((row[idx] - mean) ** 2 for row in X) / len(X)
            self.stds.append(math.sqrt(var) or 1.0)
        Xs = self._standardise(X)
        self.weights = [0.0] * n_features
        self.bias = 0.0
        n = len(Xs)
        for epoch in range(self.epochs):
            grad_w = [0.0] * n_features
            grad_b = 0.0
            loss = 0.0
            for row, label in zip(Xs, y):
                z = self.bias + sum(w * x for w, x in zip(self.weights, row))
                p = _sigmoid(z)
                err = p - label
                loss -= label * math.log(max(p, 1e-12)) + (1 - label) * math.log(max(1 - p, 1e-12))
                for j in range(n_features):
                    grad_w[j] += err * row[j]
                grad_b += err
            for j in range(n_features):
                self.weights[j] -= self.learning_rate * (grad_w[j] / n + self.l2 * self.weights[j])
            self.bias -= self.learning_rate * grad_b / n
            if log and (epoch + 1) % 100 == 0:
                log(f"epoch {epoch + 1}: loss {loss / n:.4f}")
        return self

    # -- predicting --------------------------------------------------------------
    def predict_proba(self, X):
        Xs = self._standardise(X)
        return [_sigmoid(self.bias + sum(w * x for w, x in zip(self.weights, row))) for row in Xs]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    # -- persistence -------------------------------------------------------------
    def to_dict(self):
        return {"epochs": self.epochs, "learning_rate": self.learning_rate, "l2": self.l2,
                "means": self.means, "stds": self.stds, "weights": self.weights,
                "bias": self.bias}

    @classmethod
    def from_dict(cls, data):
        model = cls(epochs=data["epochs"], learning_rate=data["learning_rate"], l2=data["l2"])
        model.means = data["means"]
        model.stds = data["stds"]
        model.weights = data["weights"]
        model.bias = data["bias"]
        return model

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)
