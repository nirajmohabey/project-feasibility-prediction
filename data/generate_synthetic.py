"""
Synthetic Data Generating Process (DGP) for project risk at planning time.

All features are observable when the charter is approved — no realized duration,
actual spend, or earned-value metrics.

Outcome Y ∈ {0, 1, 2}:
  0 = on_track   (deliver on time & within tolerance)
  1 = delayed    (late or significant replan)
  2 = failed     (cancelled, major write-off, or breach)

DGP (multinomial logit with shared feature vector):
  For classes k ∈ {1, 2} vs reference k=0:
    η_k = α_k + β_k^T z
  where z = [z1..z6] are derived from planning features (standardized internally).
  P(Y=0) = 1 / (1 + exp(η1) + exp(η2))
  P(Y=j) = exp(η_j) / (1 + exp(η1) + exp(η2)), j ∈ {1,2}

Feature construction (planning-time only):
  x1: log estimated duration (days)
  x2: log estimated budget (thousands USD)
  x3: team_size (FTE count)
  x4: complexity score 1–5 (ordinal)
  x5: resource_allocation ∈ [0,1] (fraction of requested capacity secured)
  x6: risk_indicator_count (pre-mortem flags, dependency risks, etc.)

Coefficients are chosen so that higher complexity, tighter resources, more risk
flags, and aggressive schedules correlate with worse outcomes — realistic direction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RNG = np.random.default_rng

LABEL_NAMES = {0: "on_track", 1: "delayed", 2: "failed"}


def _standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)


def generate_project_dataset(
    n_samples: int = 8000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Draw n_samples projects from the multinomial-logit DGP described in the module docstring.
    """
    rng = RNG(random_state)

    # --- Planning-time features (only) ---
    estimated_duration_days = rng.lognormal(mean=np.log(120), sigma=0.55, size=n_samples).clip(
        14, 800
    )
    estimated_budget_k = rng.lognormal(mean=np.log(250), sigma=0.75, size=n_samples).clip(
        10, 5000
    )
    team_size = rng.integers(2, 45, size=n_samples)
    project_complexity = rng.integers(1, 6, size=n_samples)
    resource_allocation = rng.beta(5, 3, size=n_samples)
    risk_indicator_count = rng.poisson(2.5, size=n_samples).clip(0, 25)

    x1 = np.log(estimated_duration_days)
    x2 = np.log(estimated_budget_k)
    x3 = team_size.astype(float)
    x4 = project_complexity.astype(float)
    x5 = resource_allocation
    x6 = risk_indicator_count.astype(float)

    X = np.column_stack([x1, x2, x3, x4, x5, x6])
    Z = _standardize(X)

    # Logit coefficients vs reference class 0 (on_track)
    alpha = np.array([-0.35, -1.0], dtype=float)
    B = np.array(
        [
            [0.45, 0.22, 0.08, 0.65, -1.1, 0.35],
            [0.55, 0.35, 0.12, 0.95, -1.35, 0.55],
        ]
    )

    eta = alpha + Z @ B.T
    e = np.exp(eta)
    denom = 1.0 + e.sum(axis=1, keepdims=True)
    p0 = 1.0 / denom.squeeze()
    p1 = e[:, 0] / denom.squeeze()
    p2 = e[:, 1] / denom.squeeze()
    probs = np.column_stack([p0, p1, p2])

    y = rng.multinomial(1, probs).argmax(axis=1)

    df = pd.DataFrame(
        {
            "estimated_duration_days": estimated_duration_days,
            "estimated_budget_k": estimated_budget_k,
            "team_size": team_size,
            "project_complexity": project_complexity,
            "resource_allocation": resource_allocation,
            "risk_indicator_count": risk_indicator_count,
            "outcome": y,
        }
    )
    df["outcome_label"] = df["outcome"].map(LABEL_NAMES)
    return df
