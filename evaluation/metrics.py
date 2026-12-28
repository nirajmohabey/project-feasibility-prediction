"""Multiclass metrics: ROC-AUC (OvR), precision/recall/F1, confusion matrix."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_multiclass(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    labels: list[int],
) -> dict[str, Any]:
    """
    y_proba: (n_samples, n_classes) in same order as labels.
    """
    out: dict[str, Any] = {}

    # Macro ROC-AUC one-vs-rest
    try:
        out["roc_auc_macro_ovr"] = float(
            roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=labels)
        )
    except ValueError:
        out["roc_auc_macro_ovr"] = None
    # Newer scikit-learn returns NaN instead of raising when a class is absent.
    if out["roc_auc_macro_ovr"] is not None and not np.isfinite(out["roc_auc_macro_ovr"]):
        out["roc_auc_macro_ovr"] = None

    out["precision_macro"] = float(
        precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    )
    out["recall_macro"] = float(
        recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    )
    out["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0))

    out["precision_weighted"] = float(
        precision_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
    )
    out["recall_weighted"] = float(
        recall_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
    )
    out["f1_weighted"] = float(
        f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
    )

    # Per-class F1
    f1_per = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    for i, lab in enumerate(labels):
        out[f"f1_class_{lab}"] = float(f1_per[i])

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out["confusion_matrix"] = cm.tolist()
    out["confusion_matrix_labels"] = labels

    # Per-class binary ROC-AUC (one-vs-rest)
    roc_per_class: dict[str, float] = {}
    y_true_arr = np.asarray(y_true)
    for i, lab in enumerate(labels):
        y_bin = (y_true_arr == lab).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_proba[:, i])
        roc_per_class[str(lab)] = float(auc(fpr, tpr))
    out["roc_auc_per_class_ovr"] = roc_per_class

    return out
