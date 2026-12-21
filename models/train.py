"""Train baseline and tree-based multiclass classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


@dataclass
class ModelBundle:
    logistic: LogisticRegression
    forest: RandomForestClassifier


def fit_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
    logistic_params: dict[str, Any] | None = None,
    forest_params: dict[str, Any] | None = None,
) -> ModelBundle:
    log_kw: dict[str, Any] = {
        "max_iter": 2000,
        "class_weight": "balanced",
        "random_state": random_state,
        "solver": "lbfgs",
    }
    if logistic_params:
        log_kw.update(logistic_params)

    forest_kw: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 16,
        "max_leaf_nodes": 1024,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": random_state,
        "n_jobs": 1,
    }
    if forest_params:
        forest_kw.update(forest_params)

    logistic = LogisticRegression(**log_kw)
    forest = RandomForestClassifier(**forest_kw)

    with threadpool_limits(limits=1):
        logistic.fit(X_train, y_train)
        forest.fit(X_train, y_train)

    return ModelBundle(logistic=logistic, forest=forest)


def get_estimator(bundle: ModelBundle, name: str) -> BaseEstimator:
    if name == "logistic_regression":
        return bundle.logistic
    if name == "random_forest":
        return bundle.forest
    raise ValueError(f"Unknown model: {name}")
