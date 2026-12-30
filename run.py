#!/usr/bin/env python3
"""
Single entrypoint: generate/load data → preprocess → train → evaluate → tune decisions → write outputs.
Run from repository root:  python run.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _json_sanitize(obj):
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, float)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(x) for x in obj]
    return obj
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate_synthetic import LABEL_NAMES, generate_project_dataset
from decision_engine.engine import (
    apply_decisions,
    compute_risk_scores,
    explain_decision,
    tune_thresholds,
)
from evaluation.metrics import evaluate_multiclass
from models.train import fit_models, get_estimator
from pipeline.external import read_projects
from pipeline.preprocess import build_preprocessor, feature_columns


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_or_generate_data(cfg: dict, seed: int) -> pd.DataFrame:
    ext = cfg.get("data", {}).get("external_csv")
    if ext:
        p = ROOT / ext
        if not p.is_file():
            raise FileNotFoundError(f"external_csv not found: {p}")
        return read_projects(p)
    n = int(cfg.get("n_samples", 8000))
    if n < 5000:
        raise ValueError("n_samples must be >= 5000 per project requirements.")
    return generate_project_dataset(n_samples=n, random_state=seed)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Project risk scoring pipeline")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
        help="Path to YAML config",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))

    out_dir = ROOT / cfg.get("outputs", {}).get("dir", "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_or_generate_data(cfg, seed)
    required = feature_columns() + ["outcome"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")

    snapshot_dir = ROOT / "data" / "raw"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    if not cfg.get("data", {}).get("external_csv"):
        df.to_csv(snapshot_dir / "synthetic_planning_snapshot.csv", index=False)

    X = df[feature_columns()].copy()
    y = df["outcome"].astype(int).values
    project_ids = np.arange(len(df), dtype=int)

    test_f = float(cfg["split"]["test_fraction"])
    val_f = float(cfg["split"]["val_fraction_of_trainval"])

    X_trainval, X_test, y_trainval, y_test, id_trainval, id_test = train_test_split(
        X,
        y,
        project_ids,
        test_size=test_f,
        random_state=seed,
        stratify=y,
    )
    X_train, X_val, y_train, y_val, id_train, id_val = train_test_split(
        X_trainval,
        y_trainval,
        id_trainval,
        test_size=val_f,
        random_state=seed,
        stratify=y_trainval,
    )

    pre = build_preprocessor()
    pre.fit(X_train)
    X_train_t = pre.transform(X_train)
    X_val_t = pre.transform(X_val)
    X_test_t = pre.transform(X_test)

    bundle = fit_models(X_train_t, y_train, random_state=seed)

    classes = list(bundle.logistic.classes_)
    label_names = LABEL_NAMES

    def macro_f1(est, Xt, yt) -> float:
        from sklearn.metrics import f1_score

        pred = est.predict(Xt)
        return float(f1_score(yt, pred, average="macro", labels=classes, zero_division=0))

    f1_lr = macro_f1(bundle.logistic, X_val_t, y_val)
    f1_rf = macro_f1(bundle.forest, X_val_t, y_val)

    sel_cfg = cfg.get("models", {})
    if sel_cfg.get("selected_by") == "fixed":
        model_name = sel_cfg.get("fixed_model", "random_forest")
    else:
        model_name = "logistic_regression" if f1_lr >= f1_rf else "random_forest"

    model = get_estimator(bundle, model_name)
    model_display = model_name

    y_test_pred = model.predict(X_test_t)
    y_test_proba = model.predict_proba(X_test_t)

    metrics_test = evaluate_multiclass(y_test, y_test_pred, y_test_proba, labels=classes)

    # --- Decision engine (thresholds from validation only) ---
    dec_cfg = cfg["decision"]
    weights = dec_cfg["risk_weights"]
    costs = dec_cfg["costs"]

    y_val_proba = model.predict_proba(X_val_t)
    risk_val = compute_risk_scores(y_val_proba, classes, weights, label_names)
    risk_test = compute_risk_scores(y_test_proba, classes, weights, label_names)

    tq = dec_cfg.get("threshold_search", {})
    qlow = tq.get("low_quantiles")
    qhigh = tq.get("high_quantiles")
    qlow_a = None if qlow is None else np.array(qlow, dtype=float)
    qhigh_a = None if qhigh is None else np.array(qhigh, dtype=float)

    tuned = tune_thresholds(
        risk_val,
        y_val,
        costs,
        label_names,
        grid_low_quantiles=qlow_a,
        grid_high_quantiles=qhigh_a,
    )

    decisions_test = apply_decisions(risk_test, tuned.t_low, tuned.t_high)

    # Business metrics on test
    def expected_cost(y_arr: np.ndarray, risk_arr: np.ndarray, t_lo: float, t_hi: float) -> float:
        total = 0.0
        for yi, r in zip(y_arr, risk_arr):
            d = apply_decisions(np.array([r]), t_lo, t_hi)[0]
            if d == "approve":
                key = "approve"
            elif d == "reject":
                key = "reject"
            else:
                key = "manual_review"
            yn = label_names[int(yi)]
            total += float(costs[key][yn])
        return total / len(y_arr)

    cost_policy = expected_cost(y_test, risk_test, tuned.t_low, tuned.t_high)

    # Baseline: always approve (naive PM gate)
    def cost_always(y_arr: np.ndarray, decision_key: str) -> float:
        total = 0.0
        for yi in y_arr:
            yn = label_names[int(yi)]
            total += float(costs[decision_key][yn])
        return total / len(y_arr)

    baseline_approve = cost_always(y_test, "approve")
    baseline_reject = cost_always(y_test, "reject")
    baseline_review = cost_always(y_test, "manual_review")
    simple = {"always_approve": baseline_approve, "always_reject": baseline_reject, "always_manual_review": baseline_review}
    best_simple = min(simple, key=simple.__getitem__)

    explanations = [
        explain_decision(
            decisions_test[i],
            float(risk_test[i]),
            tuned.t_low,
            tuned.t_high,
            y_test_proba[i],
            classes,
            label_names,
        )
        for i in range(len(y_test))
    ]

    pred_df = pd.DataFrame(
        {
            "project_id": id_test,
            "y_true": y_test,
            "y_true_label": [label_names[int(v)] for v in y_test],
            "y_pred": y_test_pred,
            "y_pred_label": [label_names[int(v)] for v in y_test_pred],
            "prob_on_track": y_test_proba[:, classes.index(0)],
            "prob_delayed": y_test_proba[:, classes.index(1)],
            "prob_failed": y_test_proba[:, classes.index(2)],
            "model": model_display,
        }
    )
    dec_df = pd.DataFrame(
        {
            "project_id": id_test,
            "risk_score": risk_test,
            "decision": decisions_test,
            "explanation": explanations,
            "y_true_label": [label_names[int(v)] for v in y_test],
        }
    )
    metrics_blob = {
        "random_seed": seed,
        "n_total": len(df),
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "class_distribution_total": {
            int(k): int(v) for k, v in df["outcome"].value_counts().sort_index().items()
        },
        "model_selected": model_display,
        "val_macro_f1_logistic_regression": f1_lr,
        "val_macro_f1_random_forest": f1_rf,
        "test_metrics": {
            k: v
            for k, v in metrics_test.items()
            if k not in ("confusion_matrix", "confusion_matrix_labels")
        },
        "test_confusion_matrix": metrics_test["confusion_matrix"],
        "test_confusion_matrix_labels": metrics_test["confusion_matrix_labels"],
        "decision_thresholds": {
            "t_low": tuned.t_low,
            "t_high": tuned.t_high,
            "tuned_on": "validation_set",
            "constant_policy": tuned.constant_policy,
            "expected_cost_per_project_usd_validation": tuned.expected_cost_per_project_val,
        },
        "business_metrics_test_usd_per_project": {
            "policy_tuned": cost_policy,
            "counterfactual_always_approve": baseline_approve,
            "counterfactual_always_reject": baseline_reject,
            "counterfactual_always_manual_review": baseline_review,
            "best_simple_policy": best_simple,
            "expected_loss_delta_vs_best_simple_policy": cost_policy - simple[best_simple],
            "expected_loss_delta_vs_always_approve": cost_policy - baseline_approve,
        },
        "risk_weights": weights,
        "cost_table_assumptions_note": (
            "Costs are illustrative planning assumptions for threshold search and reporting; "
            "replace with finance-approved figures before production use."
        ),
    }

    # Reject NaN and infinity before writing, so a bad run leaves the earlier files alone.
    metrics_text = json.dumps(_json_sanitize(metrics_blob), indent=2, allow_nan=False)
    if not np.isfinite(risk_test).all():
        raise ValueError("Test risk scores must be finite.")
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    dec_df.to_csv(out_dir / "decisions.csv", index=False)
    (out_dir / "metrics.json").write_text(metrics_text, encoding="utf-8")

    summary = {k: metrics_blob[k] for k in ("model_selected", "test_metrics", "decision_thresholds", "business_metrics_test_usd_per_project")}
    print(json.dumps(_json_sanitize(summary), indent=2))


if __name__ == "__main__":
    main()
