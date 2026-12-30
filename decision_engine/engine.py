"""
Map predicted outcome probabilities → risk score → gate decision.

Thresholds (t_low, t_high) are tuned on the validation set by minimizing
expected cost under an explicit cost table (config). No test data is used
for threshold selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ThresholdResult:
    t_low: float
    t_high: float
    expected_cost_per_project_val: float
    # Set when validation risk cannot separate projects, so one decision applies to all.
    constant_policy: str | None = None


def compute_risk_scores(
    proba: np.ndarray,
    class_order: list[int],
    weights: dict[str, float],
    label_to_name: dict[int, str],
) -> np.ndarray:
    """
    risk = sum_k w[outcome_k] * P(class k), with w[on_track]=0 typically.
    class_order aligns columns of proba with indices 0..K-1.
    """
    w_vec = np.zeros(len(class_order))
    for i, c in enumerate(class_order):
        name = label_to_name[c]
        w_vec[i] = weights.get(name, 0.0)
    return (proba * w_vec).sum(axis=1)


def _decision_for_risk(r: float, t_low: float, t_high: float) -> str:
    if r <= t_low:
        return "approve"
    if r >= t_high:
        return "reject"
    return "manual_review"


def _cost_of_decision(
    decision: str,
    y_true: int,
    costs: dict[str, dict[str, float]],
    label_names: dict[int, str],
) -> float:
    y_name = label_names[y_true]
    return float(costs[decision][y_name])


def _constant_policy(
    risk_val: np.ndarray,
    y_val: np.ndarray,
    costs: dict[str, dict[str, float]],
    label_names: dict[int, str],
) -> ThresholdResult:
    """
    Cheapest single decision for every project. Ties go to review, then reject.
    The thresholds are finite and far outside any score the weights can produce.
    """
    limit = 1e6 * (1.0 + float(np.max(np.abs(risk_val))))
    options = {
        "manual_review": (-limit, limit),
        "reject": (-2 * limit, -limit),
        "approve": (limit, 2 * limit),
    }
    mean_cost = {
        d: float(np.mean([_cost_of_decision(d, int(y), costs, label_names) for y in y_val]))
        for d in options
    }
    decision = min(options, key=mean_cost.__getitem__)
    t_low, t_high = options[decision]
    return ThresholdResult(t_low, t_high, mean_cost[decision], constant_policy=decision)


def tune_thresholds(
    risk_val: np.ndarray,
    y_val: np.ndarray,
    costs: dict[str, dict[str, float]],
    label_names: dict[int, str],
    grid_low_quantiles: np.ndarray | None = None,
    grid_high_quantiles: np.ndarray | None = None,
) -> ThresholdResult:
    """
    Search (t_low, t_high) as quantiles of risk on validation data. The search may leave
    either side open, so it can approve nobody, reject nobody or skip review. The cheapest
    single decision for every project wins unless a pair of thresholds beats it.
    """
    rq = np.asarray(risk_val, dtype=float).reshape(-1)
    if not len(rq) or len(rq) != len(y_val):
        raise ValueError("Threshold search needs one risk score per validation project.")
    if not np.isfinite(rq).all():
        raise ValueError("Validation risk scores must be finite.")
    if grid_low_quantiles is None:
        grid_low_quantiles = np.linspace(0.0, 1.0, 21)
    if grid_high_quantiles is None:
        grid_high_quantiles = np.linspace(0.0, 1.0, 21)

    y = np.asarray(y_val).astype(int)
    cost = {d: np.array([_cost_of_decision(d, int(v), costs, label_names) for v in y]) for d in costs}

    # One open end per side, so the search may approve nobody, reject nobody or skip review.
    limit = 1e6 * (1.0 + float(np.max(np.abs(rq))))
    lows = [-limit, *(float(np.quantile(rq, q)) for q in grid_low_quantiles)]
    highs = [*(float(np.quantile(rq, q)) for q in grid_high_quantiles), limit]

    best = ThresholdResult(t_low=0.0, t_high=1.0, expected_cost_per_project_val=float("inf"))
    for t_low in lows:
        for t_high in highs:
            if t_high <= t_low + 1e-9:
                continue
            approve, reject = rq <= t_low, rq >= t_high
            mean_c = float(
                np.where(approve, cost["approve"], np.where(reject, cost["reject"], cost["manual_review"])).mean()
            )
            if mean_c < best.expected_cost_per_project_val:
                best = ThresholdResult(t_low=t_low, t_high=t_high, expected_cost_per_project_val=mean_c)

    # A model-based policy has to beat treating every project the same way.
    constant = _constant_policy(rq, y, costs, label_names)
    if not best.expected_cost_per_project_val < constant.expected_cost_per_project_val:
        best = constant
    if not np.isfinite(best.expected_cost_per_project_val):
        raise ValueError("Decision costs must be finite numbers.")
    return best


def apply_decisions(
    risk: np.ndarray,
    t_low: float,
    t_high: float,
) -> list[str]:
    return [_decision_for_risk(float(r), t_low, t_high) for r in risk]


def explain_decision(
    decision: str,
    risk: float,
    t_low: float,
    t_high: float,
    proba_row: np.ndarray,
    class_order: list[int],
    label_names: dict[int, str],
) -> str:
    parts = [
        f"decision={decision}",
        f"risk_score={risk:.4f}",
        f"thresholds=(low={t_low:.4f}, high={t_high:.4f})",
    ]
    for j, c in enumerate(class_order):
        parts.append(f"P({label_names[c]})={proba_row[j]:.4f}")
    return "; ".join(parts)
