"""Classification metrics, implemented directly so the numbers can be checked by hand."""


def confusion(y_true, y_pred):
    """Return (tp, fp, tn, fn) for binary labels where 1 is the positive class."""
    tp = fp = tn = fn = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            tp += 1
        elif t == 0 and p == 1:
            fp += 1
        elif t == 0 and p == 0:
            tn += 1
        else:
            fn += 1
    return tp, fp, tn, fn


def accuracy(y_true, y_pred):
    if not y_true:
        raise ValueError("accuracy of an empty set is undefined")
    tp, fp, tn, fn = confusion(y_true, y_pred)
    return (tp + tn) / (tp + fp + tn + fn)


def precision(y_true, y_pred):
    tp, fp, _, _ = confusion(y_true, y_pred)
    return tp / (tp + fp) if (tp + fp) else 0.0


def recall(y_true, y_pred):
    tp, _, _, fn = confusion(y_true, y_pred)
    return tp / (tp + fn) if (tp + fn) else 0.0


def f1(y_true, y_pred):
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def roc_auc(y_true, scores):
    """Rank-based AUC with ties averaged, the same definition as the Mann-Whitney U statistic."""
    pairs = sorted(zip(scores, y_true))
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc needs both classes present")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        rank_sum += avg_rank * sum(1 for k in range(i, j + 1) if pairs[k][1] == 1)
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
