"""Fast macro-F1 with bootstrap confidence intervals (labels are turned into numbers once)."""
import numpy as np


def _codes(labels, classes):
    index = {c: i for i, c in enumerate(classes)}
    return np.array([index.get(x, len(classes)) for x in labels])      # anything unknown gets its own code


def _macro_f1(y, p, k):
    cm = np.bincount(y * (k + 1) + p, minlength=(k + 1) ** 2).reshape(k + 1, k + 1)
    tp, support, predicted = np.diag(cm)[:k], cm.sum(1)[:k], cm.sum(0)[:k]
    return np.mean(2 * tp / np.maximum(support + predicted, 1))


def bootstrap_ci(y, p, classes, n=1000, seed=42):
    """95% interval: re-draw the test examples n times and look at the middle 95% of the scores."""
    y, p, k, rng = _codes(y, classes), _codes(p, classes), len(classes), np.random.default_rng(seed)
    scores = [_macro_f1(y[i], p[i], k) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(scores, [2.5, 97.5])


def paired_bootstrap(y, a, b, classes, n=2000, seed=42):
    """Difference in macro-F1 between model a and model b on the same re-drawn examples."""
    y, a, b, k = _codes(y, classes), _codes(a, classes), _codes(b, classes), len(classes)
    rng = np.random.default_rng(seed)
    d = np.array([_macro_f1(y[i], a[i], k) - _macro_f1(y[i], b[i], k) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))])
    return d.mean(), np.percentile(d, [2.5, 97.5]), (d <= 0).mean()
