"""Metrics and policy selection with no access to the final test labels."""
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score


def select_threshold(y, p, cost_ratio=10):
    """Minimize validation (lambda*FP+FN)/N; ties favor fewer false positives."""
    y, p = np.asarray(y), np.asarray(p)
    if len(y) == 0 or not np.isfinite(p).all() or cost_ratio <= 0:
        raise ValueError("Need finite nonempty scores and a positive cost")
    thresholds = np.r_[0.0, np.unique(p), np.nextafter(1.0, np.inf)]
    best = None
    for threshold in thresholds:
        pred = p >= threshold
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum(~pred & (y == 1)))
        candidate = (cost_ratio * fp + fn, fp, -float(threshold))
        if best is None or candidate < best[0]:
            best = (candidate, float(threshold))
    return best[1]


def evaluate(y, p, threshold, cost_ratio=10):
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "n": len(y),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)), "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1-1e-15))),
        "cost_ratio": cost_ratio, "cost_per_email": float((cost_ratio*fp + fn) / len(y)),
    }


def paired_cost_interval(y, p, first, second, ratio=10, seed=171, repetitions=2000):
    """Stratified paired bootstrap; model/policy fitting stays fixed."""
    difference = decision_losses(y, p, first, ratio) - decision_losses(y, p, second, ratio)
    return paired_loss_interval(y, difference, seed=seed, repetitions=repetitions)


def decision_losses(y, p, threshold, ratio=10):
    y, p = np.asarray(y), np.asarray(p)
    flagged = p >= threshold
    return ratio * ((y == 0) & flagged) + ((y == 1) & ~flagged)


def paired_loss_interval(y, difference, seed=171, repetitions=2000):
    """Resample the paired losses within the two classes."""
    y, difference = np.asarray(y), np.asarray(difference)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    means = []
    for _ in range(repetitions):
        sampled = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        means.append(float(difference[sampled].mean()))
    return {"difference": float(difference.mean()), "lower": float(np.quantile(means, .025)), "upper": float(np.quantile(means, .975)), "repetitions": repetitions}
