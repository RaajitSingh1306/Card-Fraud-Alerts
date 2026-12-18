# Card fraud alerts on IEEE-CIS: time split, PR-AUC, entity-safe features

Ranks card transactions by fraud risk, evaluates out-of-time on later weeks than it trains on, and models the daily fraud analyst workflow (`SQL rules -> alerts -> queue cap -> case review -> FP cost -> rule change`). Every number below and in [RESULTS.md](RESULTS.md) is generated from files in `results/` by `make_readme.py`.

**Headline (test weeks 22-26).** Base columns (set A, primary leakage-free benchmark) reach PR-AUC 0.3164 [0.253-0.386] against 0.1904 for Logistic Regression (set A), 0.0868 for a ProductCD-only rate, and 0.0348 for no skill; at a 1% alert rate set A flags 0.644 precision and 0.185 recall. Dropping raw `card1` from set A lowers valid PR-AUC by -0.0281 (nearby-week memorisation) and moves test PR-AUC by +0.0050 (to 0.3214, well inside the ~0.06 cluster CI -- no loss out-of-time; `A_base` is kept frozen as the primary ablation reference for continuity with sets B/C/D). Adding the causal entity features (set B) changes test PR-AUC by 0.0004 (95% CI [-0.022, 0.019]). Conditional on provider-computed C and D columns being available at scoring time without look-ahead, set C lifts PR-AUC to 0.5067 (0.846 precision, 0.243 recall at 1% alert rate). The evaluated `A_base` model + Platt calibrator is persisted in `models/fraud_pipeline.joblib` and served by default in `scorer.py` (`C_plus_CD` is conditional in `models/fraud_pipeline_cd.joblib`).

**Key Forensic Finding ([FORENSIC_MEMO.md](FORENSIC_MEMO.md)).** An exploratory entity probe (`uid_probe.py`) shows that entities with a prior fraud default at **66.04%** (12,220 rows) versus **0.25%** (312,456 rows) for repeat entities whose prior rows were all legitimate -- a 264x gap. Because chargeback labels arrive up to 120 days late, `prior_fraud` is banned as an ML feature and framed instead as an operational post-confirmation blocklist / step-up policy.

## Data & Time Split

Source: [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) (590,540 transactions, 20,663 frauds, 3.50% prevalence; identity table covers 24.4%; days 1.0 to 183.0, time-sorted, 0 duplicate TransactionIDs). Put raw CSVs in `data/` (git-ignored).

| split | weeks | days | rows | frauds | fraud rate |
|---|---|---|---|---|---|
| train | 4-17 | 28-126 | 307,791 | 12,186 | 3.96% |
| valid | 18-21 | 126-154 | 77,090 | 2,645 | 3.43% |
| test | 22-26 | 154-183 | 82,325 | 2,868 | 3.48% |

## Model Summary (Full tables in [RESULTS.md](RESULTS.md))

Model: sklearn HistGradientBoostingClassifier (lr 0.1, max_iter 1500, seed 42). Intervals: 1000 `card1`-cluster resamples.

| model | valid PR-AUC | valid 95% CI | test PR-AUC | test 95% CI |
|---|---|---|---|---|
| no-skill (prevalence) | 0.0343 |  | 0.0348 |  |
| ProductCD rate | 0.0771 | n/a | 0.0868 | n/a |
| amount bins | 0.0493 | n/a | 0.0542 | n/a |
| logistic regression (Set A) | 0.1729 | n/a | 0.1904 | n/a |
| A: base columns | 0.4585 | [0.415, 0.500] | 0.3164 | [0.253, 0.386] |
| B: A + causal entity features | 0.4324 | [0.386, 0.477] | 0.3168 | [0.262, 0.377] |
| C: B + C and D columns | 0.5912 | [0.548, 0.635] | 0.5067 | [0.455, 0.553] |
| D: C + V columns (sensitivity) | 0.6110 | [0.568, 0.656] | 0.5340 | [0.479, 0.584] |
| A_base without raw card1 | 0.4304 | n/a | 0.3214 | n/a |

Precision / recall on test at fixed alert rates (share of all test transactions flagged):

| model | alert rate 0.5% (k=412) | alert rate 1.0% (k=823) | alert rate 2.0% (k=1,646) |
|---|---|---|---|
| ProductCD rate | 0.134 / 0.019 | 0.141 / 0.040 | 0.129 / 0.074 |
| amount bins | 0.112 / 0.016 | 0.095 / 0.027 | 0.084 / 0.049 |
| logistic regression (Set A) | 0.473 / 0.068 | 0.393 / 0.113 | 0.346 / 0.198 |
| A: base columns | 0.803 / 0.115 | 0.644 / 0.185 | 0.448 / 0.257 |
| B: A + causal entity features | 0.767 / 0.110 | 0.620 / 0.178 | 0.458 / 0.263 |
| C: B + C and D columns | 0.886 / 0.127 | 0.846 / 0.243 | 0.681 / 0.391 |
| D: C + V columns (sensitivity) | 0.915 / 0.132 | 0.874 / 0.251 | 0.722 / 0.415 |

Detailed sensitivity (w0-17), bootstrap differences, calibration, unconstrained & capacity-constrained cost views, and weekly drift tables are in [RESULTS.md](RESULTS.md).

## SQL Rules, Case Review & Excel Model (`rules.sql`, `rules_case_review.py`, `export_excel_queue.py`)

Models the analyst workflow (`SQL rules -> deduplicated alerts -> daily queue cap -> simulated oracle case review -> FP cost -> rule change`) in SQLite on real IEEE-CIS data, with an Excel workbook export (`results/fraud_alert_queue_model.xlsx`, live `COUNTIF`/`SUMIF` pivot and review-cost sensitivity). All thresholds and priorities are chosen strictly on pre-test weeks (4-21) without `isFraud` and evaluated once on test weeks (22-26). Case review is explicitly a simulated oracle using post-alert `isFraud` ground truth. Review costs `c` in (1, 2, 5, 10) are assumptions.

Definition: **unique frauds** = confirmed frauds caught by that rule and by no other active rule in the same test split.

| rule | ver | alerts | alert rate | precision | recall | unique frauds | fraud amt | FP cost (c=2) | net (c=2) |
|---|---|---|---|---|---|---|---|---|---|
| R1: non-W amt >= 200 (frozen w4-21) | v1 | 1,422 | 1.73% | 0.127 | 0.063 | 49 | 60,276 | 2,482 | 57,432 |
| R2: rapid card1 burst (valid-tuned) | v1 | 654 | 0.79% | 0.058 | 0.013 | 16 | 13,073 | 1,232 | 11,765 |
| R3: email mismatch high amt (valid-tuned) | v2 | 491 | 0.60% | 0.088 | 0.015 | 0 | 17,800 | 896 | 16,818 |
| R4: Set A expected loss (valid 1% cutoff) | v1 | 877 | 1.07% | 0.331 | 0.101 | 180 | 130,122 | 1,174 | 128,368 |

| daily queue cap | alerts | precision | recall | fraud amt | FP cost (c=2) | net (c=2) |
|---|---|---|---|---|---|---|
| 0.5% | 410 | 0.246 | 0.035 | 62,800 | 618 | 61,980 |
| 1.0% (primary) | 824 | 0.215 | 0.062 | 88,464 | 1,294 | 86,816 |
| 2.0% | 1,634 | 0.166 | 0.095 | 121,521 | 2,726 | 118,253 |

## Claim Table

| Claim | Evidence file | Caveat |
|---|---|---|
| Feature screen uses train-to-valid PSI <= 0.25 (zero test-set peek), dropping id_13 and id_31 | `results/feature_keep.json`, `results/feature_decisions.csv` | V1-V339 excluded from primary sets due to undocumented Vesta provenance |
| Causal entity features have 0 truncate-and-compare mismatches across 20 cuts | `results/causal_test.json` | Cumulative prior counts grow with time (`card_n_prior` PSI 0.142) |
| Set A (`A_base`) reaches test PR-AUC 0.3164; Set C (`C_plus_CD`) reaches 0.5067 conditionally | `results/gbm_ablation.json`, `results/bootstrap_pr_auc.json` | Set C gain is conditional on provider C and D columns being available at scoring time without look-ahead |
| Dropping raw `card1` shows no out-of-time loss on Set A test PR-AUC (+0.0050, to 0.3214, inside ~0.06 CI) | `results/card1_ablation.json`, `card1_ablation.py` | Valid PR-AUC drops by -0.0281: `card1` helps on nearby weeks and does not survive into later weeks; kept in `A_base` only for ablation continuity |
| Persisted `models/fraud_pipeline.joblib` matches evaluated `A_base` Platt probabilities | `models/fraud_pipeline.joblib`, `scorer.py`, `tests/test_checks.py` | Retrospective labels assumed mature at train time; `C_plus_CD` is conditional in `models/fraud_pipeline_cd.joblib` |

## Limitations

- Retrospective evaluation: labels are treated as known at train time; a real system sees chargebacks weeks late.
- Label maturity is inferred from the weekly fraud rate, not verified.
- Single model fit on weeks 4-17 (plus weeks 0-17 sensitivity check), never refreshed online.
- C, D and V columns are computed by the data provider; whether they use rows after the transaction is undocumented.
- `A_base` and `D_plus_V` hit the 1500-iteration cap, so further boosting iterations were not explored.
- Bootstrap clusters are `card1` values; one real entity can span several, so intervals may be somewhat narrow.

## Scoring (`scorer.py`)

Score full-row transactions with the persisted `A_base` + Platt artifact (`models/fraud_pipeline.joblib`; pass `use_conditional_cd=True` for `C_plus_CD`):

```python
import pandas as pd
from scorer import load_artifact, score_transactions

art = load_artifact()
df = pd.DataFrame([art["sample_raw_row"]])  # full real test-set row (all kept Set A columns)
out = score_transactions(df, review_cost=2.0)
```

Returns `p_raw`, `p_fraud`, `expected_loss`, and `alert` (`expected_loss > review_cost`).

## Project Structure

| Path | Role |
|---|---|
| `run_all.py` | End-to-end pipeline and `--check` offline verification |
| `features.py`, `feature_screen.py`, `feature_decisions.py` | Causal entity features and train-valid PSI screen |
| `gbm.py`, `card1_ablation.py`, `bootstrap.py`, `calibration.py`, `cost.py`, `drift.py` | Model training, card1 ablation, cluster bootstrap, calibration, cost, drift |
| `scorer.py`, `models/fraud_pipeline.joblib` | Persisted `A_base` + Platt scorer (`C_plus_CD` conditional in `models/fraud_pipeline_cd.joblib`) |
| `rules.sql`, `rules_case_review.py`, `export_excel_queue.py` | SQLite fraud rules, daily queue cap, oracle review, and Excel pivot/cost workbook |
| `FORENSIC_MEMO.md`, `RESULTS.md` | One-page repeat-entity forensic memo and full evaluation tables |
| `claims_check.py`, `make_readme.py` | Method-claim checks and deterministic README/RESULTS generator |
| `results/`, `tests/` | Saved JSON/CSV/Excel artifacts and 8 offline tests |
| `.github/workflows/ci.yml`, `fresh_clone_test.sh`, `LICENSE` | GitHub Actions CI, fresh-clone script, MIT license |

## Reproduce & Verify

```bash
git clone https://github.com/RaajitSingh1306/Card-Fraud-Alerts.git
cd Card-Fraud-Alerts
python -m venv .venv
# Linux / macOS: source .venv/bin/activate | Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pytest
python run_all.py --check  # fast offline check against saved results (seconds)
python -m pytest -q        # runs 8 offline tests
python run_all.py          # full rebuild from data/train_transaction.csv + data/train_identity.csv
```

GitHub Actions CI (`.github/workflows/ci.yml`) and `fresh_clone_test.sh` run `python run_all.py --check && python -m pytest -q` (8 tests). `claims_check.py` checks 46 method claims against the code text (0 failed). Tolerance on PR-AUC is 5e-4. Environment of the saved run: Python 3.15.2, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1.

## License

[MIT License](LICENSE)

