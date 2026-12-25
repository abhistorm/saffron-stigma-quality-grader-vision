"""Metrics and detection matching, implemented from scratch."""

from __future__ import annotations

import numpy as np

from .segmentation import Component
from .synth import Tray


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     n_classes: int = 4) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    f1 = np.zeros(cm.shape[0])
    for k in range(cm.shape[0]):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1[k] = (2 * tp / denom) if denom else 0.0
    return f1


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray,
             n_classes: int = 4) -> float:
    return float(per_class_f1(confusion_matrix(y_true, y_pred, n_classes)).mean())


def classification_report(y_true, y_pred, n_classes: int = 4) -> dict:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    f1 = per_class_f1(cm)
    return {
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "per_class_f1": [round(float(v), 4) for v in f1],
        "confusion_matrix": cm.tolist(),
        "support": [int(v) for v in cm.sum(axis=1)],
    }


def match_components(tray: Tray, components: list[Component],
                     max_distance: float = 20.0):
    """Greedy one-to-one matching of components to ground-truth threads.

    Pairs are accepted in increasing centroid-distance order.  Returns
    ``(matches, false_positives, false_negatives)`` where ``matches`` is a
    list of ``(component_index, thread_index)``.
    """
    pairs = []
    for ci, comp in enumerate(components):
        cr, cc = comp.centroid
        for ti, thread in enumerate(tray.threads):
            dist = float(np.hypot(cr - thread.centroid[0],
                                  cc - thread.centroid[1]))
            if dist <= max_distance:
                pairs.append((dist, ci, ti))
    pairs.sort()
    used_c: set[int] = set()
    used_t: set[int] = set()
    matches = []
    for _, ci, ti in pairs:
        if ci in used_c or ti in used_t:
            continue
        used_c.add(ci)
        used_t.add(ti)
        matches.append((ci, ti))
    fp = len(components) - len(matches)
    fn = len(tray.threads) - len(matches)
    return matches, fp, fn


def detection_metrics(records: list[dict]) -> dict:
    """Aggregate detection records (tp/fp/fn + counts per tray)."""
    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    exact = np.mean([r["detected"] == r["true"] for r in records])
    mae = np.mean([abs(r["detected"] - r["true"]) for r in records])
    return {
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "exact_count_tray_fraction": round(float(exact), 4),
        "mean_abs_count_error": round(float(mae), 4),
    }
