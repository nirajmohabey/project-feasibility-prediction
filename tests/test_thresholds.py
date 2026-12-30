import json

import numpy as np
import pandas as pd
import pytest
import yaml

import run
from decision_engine.engine import apply_decisions, tune_thresholds
from evaluation.metrics import evaluate_multiclass
from pipeline.external import LIMITS

NAMES = {0: "on_track", 1: "delayed", 2: "failed"}
CONFIG = yaml.safe_load((run.ROOT / "configs/default.yaml").read_text())
COSTS = CONFIG["decision"]["costs"]


@pytest.mark.parametrize("outcome,expected", [(0, "approve"), (1, "reject"), (2, "reject")])
def test_tied_scores_use_one_finite_policy(outcome, expected):
    y = np.full(50, outcome)
    tuned = tune_thresholds(np.full(50, 0.3), y, COSTS, NAMES)
    assert tuned.constant_policy == expected
    assert np.isfinite([tuned.t_low, tuned.t_high, tuned.expected_cost_per_project_val]).all()
    assert tuned.expected_cost_per_project_val == COSTS[expected][NAMES[outcome]]
    # Unseen scores must not fall outside the constant policy.
    assert set(apply_decisions(np.array([0.0, 0.3, 0.65]), tuned.t_low, tuned.t_high)) == {expected}


def test_equal_costs_prefer_review():
    costs = {d: {n: 1 for n in NAMES.values()} for d in COSTS}
    tuned = tune_thresholds(np.zeros(4), np.array([0, 1, 2, 0]), costs, NAMES)
    assert tuned.constant_policy == "manual_review"
    assert set(apply_decisions(np.array([0.0, 1.0]), tuned.t_low, tuned.t_high)) == {"manual_review"}


def test_separable_scores_still_use_quantiles():
    tuned = tune_thresholds(np.linspace(0, 0.65, 60), np.repeat([0, 1, 2], 20), COSTS, NAMES)
    assert tuned.constant_policy is None
    assert 0 < tuned.t_low < tuned.t_high < 0.65


@pytest.mark.parametrize("risk", [np.array([]), np.array([0.1, np.nan]), np.array([0.1, np.inf])])
def test_unusable_scores_are_rejected(risk):
    with pytest.raises(ValueError):
        tune_thresholds(risk, np.zeros(len(risk), dtype=int), COSTS, NAMES)


def test_undefined_auc_is_null():
    proba = np.full((3, 3), 1 / 3)
    result = evaluate_multiclass(np.zeros(3, int), np.zeros(3, int), proba, [0, 1, 2])
    assert result["roc_auc_macro_ovr"] is None
    json.dumps(result, allow_nan=False)


def project_run(tmp_path, costs=COSTS):
    data = tmp_path / "projects.csv"
    data.write_text(
        ",".join(LIMITS) + "\n" + "".join(f"120,250,5,3,0.75,2,{i % 3}\n" for i in range(150))
    )
    cfg = json.loads(json.dumps(CONFIG))
    cfg["data"]["external_csv"] = str(data)
    cfg["outputs"]["dir"] = str(tmp_path / "out")
    cfg["decision"]["costs"] = costs
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    run.main(["--config", str(path)])


def test_constant_features_run_end_to_end(tmp_path):
    project_run(tmp_path)

    def refuse(value):
        raise AssertionError(f"metrics.json contains {value}")

    metrics = json.loads((tmp_path / "out/metrics.json").read_text(), parse_constant=refuse)
    assert metrics["decision_thresholds"]["constant_policy"] == "reject"
    decisions = pd.read_csv(tmp_path / "out/decisions.csv")
    assert len(decisions) == 30 and set(decisions["decision"]) == {"reject"}


def test_failed_run_keeps_earlier_outputs(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for name in ("metrics.json", "decisions.csv", "predictions.csv"):
        (out / name).write_text("earlier")
    costs = {d: dict(v) for d, v in COSTS.items()}
    for row in costs.values():
        row["failed"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        project_run(tmp_path, costs)
    assert {p.read_text() for p in out.iterdir()} == {"earlier"}


@pytest.mark.parametrize("seed", range(5))
def test_tuned_policy_never_loses_to_a_single_decision(seed):
    """The old search always kept 5% approved and 10% in review, even when rejecting all was cheaper."""
    rng = np.random.default_rng(seed)
    y = rng.choice([0, 1, 2], 400, p=[0.5, 0.3, 0.2])
    risk = np.clip(0.1 * y + rng.normal(0.2, 0.15, 400), 0, 0.65)
    tuned = tune_thresholds(risk, y, COSTS, NAMES)
    singles = [np.mean([COSTS[d][NAMES[v]] for v in y]) for d in COSTS]
    assert tuned.expected_cost_per_project_val <= min(singles) + 1e-9


def test_useless_scores_fall_back_to_the_cheapest_decision():
    y = np.tile([0, 1, 2, 2], 50)
    risk = np.repeat(np.linspace(0.1, 0.6, 50), 4)  # Every score has the same mix of outcomes.
    tuned = tune_thresholds(risk, y, COSTS, NAMES)
    assert tuned.constant_policy == "reject"


def test_custom_quantiles_are_still_respected():
    y = np.repeat([0, 1, 2], 40)
    risk = np.linspace(0, 0.65, 120)
    narrow = tune_thresholds(risk, y, COSTS, NAMES, np.array([0.2]), np.array([0.7]))
    full = tune_thresholds(risk, y, COSTS, NAMES)
    assert full.expected_cost_per_project_val <= narrow.expected_cost_per_project_val
    if narrow.constant_policy is None:
        # Each side is the requested quantile or left open.
        assert narrow.t_low < 0 or narrow.t_low == pytest.approx(np.quantile(risk, 0.2))
        assert narrow.t_high > 1 or narrow.t_high == pytest.approx(np.quantile(risk, 0.7))
