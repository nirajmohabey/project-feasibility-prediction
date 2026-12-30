# Project risk scoring

### External training data

Supply a UTF-8 CSV of at most 6 MiB and 40,000 records, one record per line. Each line can use up to 1,024 bytes and each field up to 64 characters. Use just the six planning features and `outcome`. Omit the derived `outcome_label` column when reusing a generated snapshot.

The accepted ranges follow the synthetic generator. Use 14–800 days, a budget of 10–5,000 thousand USD, 2–44 team members, complexity 1–5, allocation 0–1 and 0–25 risk indicators. Counts, complexity and outcome must be integers. Include at least 20 records per outcome (0, 1 and 2) for the default stratified split. Training uses a single worker with 200 trees limited to depth 16 and 1,024 leaves each.

## 1. Executive summary

Estimate the likelihood that a project finishes on time, runs late, or fails. The example uses synthetic planning data to show how the cost of a wrong decision affects approval thresholds.

## 2. Problem

Organizations green-light projects with incomplete information. The goal is to use **only charter / planning observables** (duration and budget estimates, team size, complexity, committed capacity, pre-identified risk flags) to:

1. Predict **multiclass operational outcomes** after execution.
2. Convert probabilities into **gate decisions** that balance failure exposure, delay cost, and opportunity cost of false rejection.

This is **not** earned-value or retrospective forecasting: realized duration and spend are **not** model inputs.

## 3. System overview

| Stage | Location | Role |
|--------|-----------|------|
| Data | `data/generate_synthetic.py` | DGP or external CSV |
| Preprocess | `pipeline/preprocess.py` | `StandardScaler` on numeric planning features |
| Models | `models/train.py` | Logistic regression (baseline) + random forest |
| Evaluation | `evaluation/metrics.py` | Multiclass ROC-AUC (OvR macro), P/R/F1, confusion matrix |
| Decisions | `decision_engine/engine.py` | Risk score, cost-based threshold search on **val** |
| Config | `configs/default.yaml` | Seeds, splits, costs, weights |
| Entry | `run.py` | Orchestrates full pipeline |

**Outputs** (written to `outputs/`):

- `predictions.csv` — held-out test: IDs, labels, class probabilities, model name  
- `decisions.csv` — same split: risk score, decision, textual explanation  
- `metrics.json` — test metrics, chosen model, thresholds, business cost summary  

## 4. Data

### Synthetic DGP (default)

Defined in code: six **planning-only** features drive a **multinomial logit** over three outcomes (`on_track`, `delayed`, `failed`). Coefficients encode plausible stress: higher complexity, lower resource allocation, more risk indicators, and tighter schedules/budgets shift mass toward worse classes. **No** realized KPIs appear in \(X\).

- **Rows:** configurable (`n_samples` in YAML, default 8,000; minimum enforced 5,000).  
- **Reproducibility:** `seed` in YAML → fixed NumPy Generator.  
- **Snapshot:** each run saves `data/raw/synthetic_planning_snapshot.csv` (gitignored) for inspection.

### External data (optional)

Set `data.external_csv` in `configs/default.yaml` to a CSV path **relative to repo root** with columns:

`estimated_duration_days`, `estimated_budget_k`, `team_size`, `project_complexity`, `resource_allocation`, `risk_indicator_count`, `outcome` (integers 0/1/2).

You are responsible for ensuring **no leakage** (no post-outcome fields).

## 5. Modeling

- **Splits:** stratified train / validation / test (`test_fraction` = 0.2; validation = 0.25 of remaining 80%).  
- **Preprocessing:** fit on **train** only; same transformer for val/test.  
- **Class imbalance:** `class_weight='balanced'` on both estimators.  
- **Models:**  
  - Multinomial **logistic regression** (LBFGS, `max_iter=2000`)  
  - **Random forest** (200 trees, `min_samples_leaf=2`)  
- **Selection:** higher **macro F1 on validation** unless `models.selected_by: fixed` with `fixed_model`.

**Test metrics** (see `metrics.json`): macro / weighted precision, recall, F1; macro ROC-AUC OvR; per-class F1; confusion matrix; per-class OvR ROC-AUC where defined.

## 6. Decision logic

1. **Risk score** (configurable):  
   \(\text{risk} = \sum_c w_c \, P(Y=c)\) with default \(w_{\text{on\_track}}=0\), \(w_{\text{delayed}}=0.35\), \(w_{\text{failed}}=0.65\).

2. **Thresholds** `t_low`, `t_high` (absolute risk scale):  
   - `risk ≤ t_low` → **approve**  
   - `risk ≥ t_high` → **reject**  
   - else → **manual_review**

3. **Tuning:** search pairs of **quantiles** of validation risk scores, from 0 to 1, and minimize **mean cost per project** on validation using the cost table in YAML. Either side may stay open, so the policy can approve nobody, reject nobody or skip review. The pair is used only if it beats the cheapest single decision for every project.

   If the validation scores are too tied to place two thresholds, for example when every planning feature is constant, the run applies the cheapest single decision to all projects. `decision_thresholds.constant_policy` in `metrics.json` names it, and is `null` otherwise.

4. **Explainability:** each test row gets a string with decision, thresholds, and class probabilities (`decisions.csv`).

Thresholds and weights are **not** learned by the classifier; they are **policy parameters** tuned on validation — defensible in interviews (separate from model fitting).

## 7. Business impact

The YAML **cost table** encodes **illustrative USD assumptions** (delay cost, failure write-off, opportunity cost of rejecting a good project, review overhead). They are **conservative placeholders** for engineering the gate — replace with finance-approved numbers before any production use.

`metrics.json` reports on the **test** split:

- `business_metrics_test_usd_per_project.policy_tuned` — mean cost under tuned policy  
- `counterfactual_always_approve` / `counterfactual_always_reject` / `counterfactual_always_manual_review` — naive baselines
- `best_simple_policy` and `expected_loss_delta_vs_best_simple_policy` — the comparison that matters. A negative delta means the tuned policy is cheaper
- `expected_loss_delta_vs_always_approve` — incremental effect of the policy vs always-approve  

These are **counterfactual accounting exercises** on held-out labels, not claimed realized savings.

## 8. Results

After `python run.py`, inspect:

- Console summary (model, key test metrics, thresholds, business block)  
- `outputs/metrics.json` for full numbers  
- `outputs/predictions.csv` and `outputs/decisions.csv` for row-level audit  

On the default synthetic data the tuned policy costs about $14,100 per project on the test split. Rejecting every project costs $16,225 and approving every project costs $115,125. Earlier versions could not consider rejecting most projects and cost about $19,900.

Exact numbers vary slightly with sklearn version; structure and methodology are stable.

## 9. Limitations

- **Synthetic default data** are plausible but not a substitute for domain validation.  
- **Linear / tree models** on six features omit text, dependencies graph, and stakeholder signals.  
- **Cost model** is static; real programs have dynamic capacity and portfolio effects.  
- **Threshold search** is a coarse quantile grid; production systems may need constrained optimization or simulation.  
- **No online serving layer** — batch scoring API is left as a thin wrapper if needed.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
python run.py
```

Optional: `python run.py --config configs/default.yaml`

Tests: `pip install pytest`, then `python -m pytest -q`

## Layout

```
data/                 # DGP + raw snapshot directory
pipeline/             # Preprocessing
models/               # Training
evaluation/           # Metrics
decision_engine/      # Risk + thresholds
configs/              # YAML
outputs/              # Generated CSV + JSON
run.py
requirements.txt
```
