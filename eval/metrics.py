"""Binary classification metrics for detector evaluation."""
from __future__ import annotations

from typing import Any

import numpy as np


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if len(y_true) < 2 or len(np.unique(y_true)) < 2:
        return None
    order = np.argsort(y_score)
    y_true = y_true[order]
    ranks = np.arange(1, len(y_true) + 1, dtype=float)
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    # Mann–Whitney / Wilcoxon form of AUC
    sum_ranks_pos = ranks[pos].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _confusion_at_threshold(
    y_true: np.ndarray, y_score: np.ndarray, thr: float
) -> tuple[int, int, int, int]:
    pred = (np.asarray(y_score) >= thr).astype(int)
    yt = np.asarray(y_true).astype(int)
    tp = int(((pred == 1) & (yt == 1)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    return tp, tn, fp, fn


def eer_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float | None, float | None]:
    """Return (eer, threshold) where FPR ≈ FNR."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if len(y_true) < 2 or len(np.unique(y_true)) < 2:
        return None, None
    thresholds = np.unique(y_score)
    if len(thresholds) > 512:
        thresholds = np.quantile(y_score, np.linspace(0, 1, 512))
    best_eer, best_thr = 1.0, float(np.median(y_score))
    for thr in thresholds:
        tp, tn, fp, fn = _confusion_at_threshold(y_true, y_score, float(thr))
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        fnr = 1.0 - tpr
        eer = abs(fpr - fnr)
        if eer < best_eer:
            best_eer = float(eer)
            best_thr = float(thr)
    # Report average of FPR/FNR at that point as EER estimate
    tp, tn, fp, fn = _confusion_at_threshold(y_true, y_score, best_thr)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    return float((fpr + fnr) / 2.0), best_thr


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    if len(yt) < 2 or len(np.unique(yt)) < 2 or int((yt == 1).sum()) == 0:
        return None
    order = np.argsort(-ys)
    yt = yt[order]
    tp = np.cumsum(yt == 1)
    fp = np.cumsum(yt == 0)
    recall = tp / max(int((yt == 1).sum()), 1)
    precision = tp / np.maximum(tp + fp, 1)
    # step-wise AP
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precision, recall):
        ap += float(p) * float(r - prev_r)
        prev_r = float(r)
    return float(ap)


def fpr_at_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float = 0.95) -> float | None:
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    if len(yt) < 2 or int((yt == 1).sum()) == 0 or int((yt == 0).sum()) == 0:
        return None
    thresholds = np.unique(ys)[::-1]
    best = None
    for thr in thresholds:
        tp, tn, fp, fn = _confusion_at_threshold(yt, ys, float(thr))
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        if tpr >= target_tpr:
            best = float(fpr)
    return best


def summarize_binary(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    *,
    threshold: float | None = None,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    n = int(len(yt))
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    auc = _safe_auc(yt, ys)
    eer, eer_thr = eer_threshold(yt, ys)
    thr = float(threshold) if threshold is not None else (eer_thr if eer_thr is not None else 0.5)
    tp, tn, fp, fn = _confusion_at_threshold(yt, ys, thr)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)
    # Score discreteness: near-binary outputs inflate AUC while EER stays bad.
    uniq = np.unique(np.round(ys, 6))
    frac_hi = float(np.mean(ys >= 0.99))
    frac_lo = float(np.mean(ys <= 0.01))
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auc": auc,
        "ap": average_precision(yt, ys),
        "eer": eer,
        "fpr_at_tpr95": fpr_at_tpr(yt, ys, 0.95),
        "threshold": thr,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "n_unique_scores": int(len(uniq)),
        "frac_near_0": frac_lo,
        "frac_near_1": frac_hi,
        "score_nearly_binary": bool(frac_lo + frac_hi >= 0.9 and len(uniq) <= 4),
    }
