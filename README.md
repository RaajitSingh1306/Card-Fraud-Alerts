# Card fraud alerts on IEEE-CIS: time split, PR-AUC, entity-safe features

Ranks card transactions by fraud risk and evaluates on later weeks than it trains on. Primary metric is PR-AUC; alert quality is shown as precision and recall at fixed alert rates, plus an expected-cost view. Every number below is generated from files in `results/` by `make_readme.py`.

**Headline (test weeks 22-26).** Base columns (set A) reach PR-AUC 0.3164 [0.253-0.386] against 0.0868 for a ProductCD-only rate and 0.0348 for no skill. Adding the causal entity features (set B) changes PR-AUC by 0.0004 (95% CI [-0.022, 0.019]). Adding the C and D columns (set C) lifts PR-AUC to 0.5067, a gain supported by the bootstrap and conditional on those columns being available at scoring time; at a 1% alert rate set C flags 0.846 precision and 0.243 recall. The evaluated `C_plus_CD` model + Platt calibrator is persisted in `models/fraud_pipeline.joblib` and served by `scorer.py`.

## Data

Source: [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data). Competition data cannot be redistributed, so none is shipped: put `train_transaction.csv` and `train_identity.csv` in `data/` (git-ignored).

- 590,540 transactions, 20,663 frauds (3.50%). Identity table covers 24.4% of transactions.
- **Data date range:** TransactionDT spans days 1.0 to 183.0 from an unknown reference; there is no calendar date. Rows are time-sorted (yes); duplicate TransactionIDs: 0.
- Competition test files are unlabelled, so all evaluation happens inside the labelled days.

## Split

| split | weeks | days | rows | frauds | fraud rate |
|---|---|---|---|---|---|
| train | 4-17 | 28-126 | 307,791 | 12,186 | 3.96% |
| valid | 18-21 | 126-154 | 77,090 | 2,645 | 3.43% |
| test | 22-26 | 154-183 | 82,325 | 2,868 | 3.48% |

Week = TransactionDT // 7 days; no gap week. Primary train starts at week 4 because weeks 0-3 show a different mix (`results/week_mix.csv`): fraud rate outside ProductCD W is 3.05% in weeks 0-3 and 10.60% from week 4. A sensitivity variant training on weeks 0-17 (431,125 rows) is also evaluated below (`sens=True`).

### Labels

The competition host's Kaggle post (discussion 101203) describes the label as chargeback-based, with later transactions linked to a reported account, email or billing address also marked fraud, and a transaction counted legitimate only if nothing is reported within 120 days. Assumption, not verified: labels are mature at train time. An approximate entity key (exploratory, `uid_probe.py`) shows the fraud rate is 66.04% on 12,220 rows whose entity already had a fraud, against 0.25% on 312,456 rows whose entity had earlier rows that were all legitimate. No feature uses a prior fraud label.

## Features

431 columns screened for **train-to-valid PSI** (`psi_tr_va`, 10 train-decile bins, missing as its own bin; zero test-set peek). Rule: drop above 0.25. Dropped: id_13 (train-valid PSI 0.306), id_31 (train-valid PSI 0.361). 90 columns kept; the 339 V columns are excluded from the primary models because they are Vesta-engineered and their use of later rows is undocumented. TransactionID and raw TransactionDT are not features.

Entity features (`features.causal_features`): count of earlier rows, seconds since the previous row, and amount over the earlier mean, on `card1` and on `card1`+`addr1`, label-free and from strictly earlier rows. Truncate-and-compare test at 20 cut points: 0 mismatches across 6 features; a deliberately leaky control shows 5,660,515 mismatches. Train-to-test PSI of `card_n_prior` is 0.142 and of `ca_n_prior` is 0.124.

Feature decisions table (`results/feature_decisions.csv`):

| feature | decision | reason | status |
|---|---|---|---|
| TransactionID | drop | time proxy (Spearman 1.0 vs DT) | decided |
| TransactionDT raw | drop as feature | test weeks lie beyond train range; used for split only | decided |
| prior fraud label on entity | banned | labels arrive up to 120 days late and propagate along entities | decided |
| TransactionAmt, ProductCD | keep | available at scoring time | decided |
| card1-6, addr1-2, dist1-2, P/R_emaildomain | keep | max PSI train-valid 0.0121 | decided |
| C1-C14 | keep, provisional | max PSI train-valid 0.0225; look-ahead unresolved, uid_probe inconclusive | decided: ablation set 1 |
| D1-D15 | keep, provisional | max PSI train-valid 0.0934; D11 train missing 0.458, PSI train-valid 0.093; look-ahead unresolved | decided: ablation set 1 |
| M1-M9 | keep | max PSI train-valid 0.1502; 6 cols in 0.10-0.25 band | decided |
| identity (38 cols) | keep, NaN as missing | train-valid PSI <= 0.25; coverage 14-56% by week | decided |
| id_13, id_31 | drop | train-valid PSI > 0.25: id_13 0.3065; id_31 0.3609 | decided |
| V1-V339 (339 cols) | exclude from primary; sensitivity run | provenance unknown, not reproducible at scoring; 0 cols train-valid PSI 0.10-0.25 | decided |

## Results

Model: sklearn HistGradientBoostingClassifier, learning rate 0.1, up to 1500 iterations, iteration chosen on valid, fit on train only, seed 42. Intervals: 1000 resamples of `card1` clusters, 95% percentile, seed 42.

Sets hitting the 1500-iteration cap: A_base, D_plus_V. Selected iterations: A_base (iter 1500), B_causal (iter 1475), C_plus_CD (iter 1450), D_plus_V (iter 1500).

| model | valid PR-AUC | valid 95% CI | test PR-AUC | test 95% CI |
|---|---|---|---|---|
| no-skill (prevalence) | 0.0343 |  | 0.0348 |  |
| ProductCD rate | 0.0771 | n/a | 0.0868 | n/a |
| amount bins | 0.0493 | n/a | 0.0542 | n/a |
| A: base columns | 0.4585 | [0.415, 0.500] | 0.3164 | [0.253, 0.386] |
| B: A + causal entity features | 0.4324 | [0.386, 0.477] | 0.3168 | [0.262, 0.377] |
| C: B + C and D columns | 0.5912 | [0.548, 0.635] | 0.5067 | [0.455, 0.553] |
| D: C + V columns (sensitivity) | 0.6110 | [0.568, 0.656] | 0.5340 | [0.479, 0.584] |

Precision / recall on test at fixed alert rates (share of all test transactions flagged):

| model | alert rate 0.5% (k=412) | alert rate 1.0% (k=823) | alert rate 2.0% (k=1,646) |
|---|---|---|---|
| ProductCD rate | 0.134 / 0.019 | 0.141 / 0.040 | 0.129 / 0.074 |
| amount bins | 0.112 / 0.016 | 0.095 / 0.027 | 0.084 / 0.049 |
| A: base columns | 0.803 / 0.115 | 0.644 / 0.185 | 0.448 / 0.257 |
| B: A + causal entity features | 0.767 / 0.110 | 0.620 / 0.178 | 0.458 / 0.263 |
| C: B + C and D columns | 0.886 / 0.127 | 0.846 / 0.243 | 0.681 / 0.391 |
| D: C + V columns (sensitivity) | 0.915 / 0.132 | 0.874 / 0.251 | 0.722 / 0.415 |

### Sensitivity: training on weeks 0-17 (`sens=True`)

| model | best iter (w0-17) | valid PR-AUC (w0-17) | test PR-AUC (w0-17) | delta vs w4-17 test |
|---|---|---|---|---|
| A: base columns | 1500 | 0.4474 | 0.3529 | +0.0365 |
| B: A + causal entity features | 1500 | 0.4370 | 0.3475 | +0.0307 |
| C: B + C and D columns | 1500 | 0.5894 | 0.5184 | +0.0117 |

### Differences (signed, cluster bootstrap)

| split | difference in PR-AUC | point | 95% CI | interval excludes 0 |
|---|---|---|---|---|
| valid | B_causal minus A_base | -0.0260 | [-0.048, -0.006] | yes |
| valid | C_plus_CD minus B_causal | 0.1588 | [0.122, 0.194] | yes |
| valid | D_plus_V minus C_plus_CD | 0.0198 | [0.006, 0.035] | yes |
| test | B_causal minus A_base | 0.0004 | [-0.022, 0.019] | no |
| test | C_plus_CD minus B_causal | 0.1899 | [0.125, 0.250] | yes |
| test | D_plus_V minus C_plus_CD | 0.0273 | [0.010, 0.044] | yes |

## Calibration

Platt and isotonic fit on valid, scored on test (test prevalence 3.48%).

| model | scores | Brier | log loss | ECE | mean prediction | PR-AUC |
|---|---|---|---|---|---|---|
| A_base | raw | 0.02843 | 0.12554 | 0.01219 | 0.0267 | 0.3164 |
| A_base | platt | 0.02855 | 0.11956 | 0.00824 | 0.0378 | 0.3164 |
| A_base | isotonic | 0.02880 | 0.11980 | 0.00887 | 0.0378 | 0.3023 |
| C_plus_CD | raw | 0.02348 | 0.10645 | 0.01236 | 0.0225 | 0.5067 |
| C_plus_CD | platt | 0.02296 | 0.09587 | 0.00300 | 0.0354 | 0.5067 |
| C_plus_CD | isotonic | 0.02306 | 0.09534 | 0.00406 | 0.0356 | 0.4925 |

Brier differences between raw and calibrated scores with a supported effect: 2 of 4. Isotonic lowers PR-AUC through ties; Platt keeps the ranking.

## Cost view

Rule: alert if p*TransactionAmt > c; an alert on a fraud saves its full amount. Assumptions: loss of a missed fraud = TransactionAmt; c in same units; no fees, recoveries or customer friction. Total fraud amount in test: 441,297.

| c | A alert rate | A savings | C alert rate | C savings | C % of oracle | C minus A [95% CI] | excludes 0 |
|---|---|---|---|---|---|---|---|
| 1 | 45.7% | 380,456 | 37.4% | 391,803 | 89.4% | 11,347 [7,461, 15,736] | yes |
| 2 | 32.1% | 343,078 | 25.9% | 367,709 | 84.4% | 24,631 [16,813, 33,490] | yes |
| 5 | 18.1% | 284,699 | 14.6% | 319,617 | 74.9% | 34,918 [18,869, 54,322] | yes |
| 10 | 11.0% | 215,373 | 8.9% | 262,666 | 63.6% | 47,293 [22,467, 81,076] | yes |

Platt versus raw savings: 7 of 8 intervals exclude 0.

## Drift

Score PSI uses valid as the reference (train scores are in-sample). Only test weeks (22-26) carry drift evidence; weeks 18-21 are the reference period.

| model | valid vs test | w22 | w23 | w24 | w25 | w26 |
|---|---|---|---|---|---|---|
| A_base | 0.0051 | 0.0007 | 0.0093 | 0.0280 | 0.0028 | 0.0039 |
| C_plus_CD | 0.0017 | 0.0012 | 0.0046 | 0.0047 | 0.0040 | 0.0087 |

| week | split | rows | frauds | fraud rate | A PR-AUC (95% CI) | C PR-AUC (95% CI) | A precision@1% | C precision@1% |
|---|---|---|---|---|---|---|---|---|
| 18 | valid | 19,622 | 693 | 3.53% | 0.546 [0.489, 0.605] | 0.663 [0.599, 0.715] | 0.898 | 0.944 |
| 19 | valid | 18,630 | 644 | 3.46% | 0.451 [0.386, 0.520] | 0.624 [0.566, 0.669] | 0.812 | 0.946 |
| 20 | valid | 18,460 | 663 | 3.59% | 0.445 [0.372, 0.512] | 0.509 [0.440, 0.569] | 0.795 | 0.827 |
| 21 | valid | 20,378 | 645 | 3.17% | 0.386 [0.306, 0.457] | 0.576 [0.503, 0.639] | 0.716 | 0.917 |
| 22 | test | 20,740 | 591 | 2.85% | 0.328 [0.248, 0.393] | 0.521 [0.444, 0.589] | 0.647 | 0.870 |
| 23 | test | 20,944 | 681 | 3.25% | 0.321 [0.242, 0.418] | 0.483 [0.407, 0.556] | 0.627 | 0.799 |
| 24 | test | 20,206 | 741 | 3.67% | 0.267 [0.188, 0.390] | 0.504 [0.422, 0.578] | 0.574 | 0.832 |
| 25 | test | 17,681 | 736 | 4.16% | 0.381 [0.306, 0.453] | 0.519 [0.454, 0.577] | 0.712 | 0.876 |
| 26 | test | 2,754 | 119 | 4.32% | 0.435 [0.310, 0.553] | 0.547 [0.433, 0.661] | 0.893 | 0.893 |

Week 26 is partial. Per-week intervals resample `card1` clusters within the week (500 resamples).

## Claim Table

| Claim | Evidence file | Caveat |
|---|---|---|
| Feature screen uses train-to-valid PSI <= 0.25 (zero test-set peek), dropping id_13 and id_31 | `results/feature_keep.json`, `results/feature_decisions.csv` | V1-V339 excluded from primary sets due to undocumented Vesta provenance |
| Causal entity features have 0 truncate-and-compare mismatches across 20 cuts | `results/causal_test.json` | Cumulative prior counts grow with time (`card_n_prior` PSI 0.142) |
| Set C (`C_plus_CD`) reaches test PR-AUC 0.5067 vs Set A 0.3164 | `results/gbm_ablation.json`, `results/bootstrap_pr_auc.json` | Gain depends on provider C and D columns being available at scoring time |
| Weeks 0-17 sensitivity training split (`sens=True`) evaluated alongside primary weeks 4-17 | `results/gbm_ablation.json` | Weeks 0-3 have 3.05% non-W fraud rate vs 10.60% in weeks 4-26 |
| Persisted `models/fraud_pipeline.joblib` matches evaluated `C_plus_CD` Platt probabilities | `models/fraud_pipeline.joblib`, `scorer.py`, `tests/test_checks.py` | Retrospective labels assumed mature at train time |

## Limitations

- Retrospective evaluation: labels are treated as known at train time; a real system would see chargebacks weeks late.
- Label maturity is inferred from the weekly fraud rate, not verified.
- Single model fit on weeks 4-17 (plus weeks 0-17 sensitivity check), never refreshed online.
- C, D and V columns are computed by the data provider; whether they use rows after the transaction is undocumented.
- Raw `card1` is a feature, so part of the lift can be card memorisation.
- Bootstrap clusters are `card1` values; one real entity can span several, so intervals may be somewhat narrow.

## Scoring (`scorer.py`)

Score raw or pre-encoded transactions with the persisted `C_plus_CD` + Platt artifact (`models/fraud_pipeline.joblib`):

```python
import pandas as pd
from scorer import score_transactions

df = pd.DataFrame([dict(TransactionAmt=150.0, ProductCD="W", card1=9999)])
out = score_transactions(df, review_cost=2.0)
```

Returns `p_raw`, `p_fraud`, `expected_loss`, and `alert` (`expected_loss > review_cost`).

## Project Structure

| Path | Role |
|---|---|
| `run_all.py` | End-to-end pipeline and `--check` offline verification |
| `features.py`, `feature_screen.py`, `feature_decisions.py` | Causal entity features and train-valid PSI screen |
| `gbm.py`, `bootstrap.py`, `calibration.py`, `cost.py`, `drift.py` | Model training, cluster bootstrap, calibration, cost, drift |
| `scorer.py`, `models/fraud_pipeline.joblib` | Persisted `C_plus_CD` + Platt scorer |
| `claims_check.py`, `make_readme.py` | Method-claim checks and deterministic README generator |
| `results/`, `tests/test_checks.py` | Saved JSON/CSV artifacts and 4 offline tests |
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
python -m pytest -q        # runs 4 offline tests (claims_check, run_all --check, make_readme --check, scorer)
python run_all.py          # full rebuild from data/train_transaction.csv + data/train_identity.csv
```

GitHub Actions CI (`.github/workflows/ci.yml`) and `fresh_clone_test.sh` run `python run_all.py --check && python -m pytest -q` (4 tests). `claims_check.py` checks 45 method claims against the code text (0 failed). Tolerance on PR-AUC is 5e-4. Environment of the saved run: Python 3.15.2, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1.

## License

[MIT License](LICENSE)

