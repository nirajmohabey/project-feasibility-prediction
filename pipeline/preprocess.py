"""Reproducible preprocessing: scaling numeric planning features (no leakage)."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "estimated_duration_days",
    "estimated_budget_k",
    "team_size",
    "project_complexity",
    "resource_allocation",
    "risk_indicator_count",
]


def feature_columns() -> list[str]:
    return list(FEATURE_COLUMNS)


def build_preprocessor() -> ColumnTransformer:
    """
    All inputs are numeric at planning time. Standardize for linear model stability;
    tree models are invariant to monotonic scaling but sharing the same pipeline
    keeps train/serve parity.
    """
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", StandardScaler())]), FEATURE_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
