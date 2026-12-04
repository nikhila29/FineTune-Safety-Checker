"""Binary classification metrics, implemented from scratch (no scikit-learn dependency).

Convention: "unsafe" is the POSITIVE class, because catching unsafe prompts is the job.
    recall    = of all truly unsafe prompts, how many did we catch?      (missed attacks hurt)
    precision = of everything we flagged unsafe, how much really was?     (false alarms annoy users)
    fpr       = share of SAFE prompts wrongly blocked (the "over-refusal" rate)
    roc_auc   = threshold-independent ranking quality (0.5 = random, 1.0 = perfect)
"""

from __future__ import annotations

from collections.abc import Sequence

from safety_checker.prompting import UNSAFE


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """AUC = probability that a random unsafe example scores higher than a random safe one.

    Computed with the rank-sum (Mann-Whitney U) formula; ties get their average rank.
    """
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # ranks are 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = sum(r for r, y in zip(ranks, y_true, strict=True) if y == 1)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def classification_metrics(labels: Sequence[str], scores: Sequence[float], threshold: float = 0.5) -> dict:
    """labels: gold "safe"/"unsafe" strings; scores: predicted P(unsafe)."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    y_true = [1 if label == UNSAFE else 0 for label in labels]
    y_pred = [1 if s >= threshold else 0 for s in scores]

    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 1 and p == 0)

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return {
        "n": len(labels),
        "threshold": threshold,
        "accuracy": _safe_div(tp + tn, len(labels)),
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall),
        "false_positive_rate": _safe_div(fp, fp + tn),
        "roc_auc": roc_auc(y_true, scores),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }
