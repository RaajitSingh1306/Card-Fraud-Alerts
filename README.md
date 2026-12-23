# Card Fraud Alerts (IEEE-CIS): Out-of-Time Ranking & Analyst Queue

**Status:** Working   ·   **Demo:** none   ·   **Repo:** [GitHub](https://github.com/RaajitSingh1306/Card-Fraud-Alerts)

Ranks card-not-present transactions by fraud risk out-of-time (test weeks 22–26, n = 82,325) and models the daily fraud analyst review queue. The primary leakage-free Set A GBM reaches **PR-AUC 0.3164** (P@1% `0.644`, R@1% `0.185`) vs **0.0868** (P@1% `0.141`, R@1% `0.040`) for the `ProductCD` rate baseline and **0.1904** (P@1% `0.393`, R@1% `0.113`) for logistic regression; Set C (conditional on provider C/D columns having no look-ahead) reaches **0.5067** (P@1% `0.846`, R@1% `0.243`).

> **Key Forensic Finding ([Section 1](#1-forensic-memo-repeat-entity-fraud-propagation)).** Entities with a prior fraud default at **66.04%** (12,220 rows) versus **0.25%** (312,456 rows) for repeat entities whose prior rows were all legitimate — a **264x** gap. Most of this gap comes from how the dataset propagates confirmed fraud labels across linked accounts, cards, emails, and addresses, so it is not an independent measure of predictive signal. Because chargeback labels arrive up to 120 days late, `prior_fraud` is banned as an ML feature and framed as an operational post-confirmation blocklist (`R_ENTITY_CONFIRMED_FRAUD`).

## Problem

Card fraud operations teams must decide which transactions to route into a **fixed-capacity daily manual review queue** (0.5%, 1%, or 2% alert rate) before chargeback labels arrive. This project supports transaction-level risk ranking, expected-loss alerting (`p × TransactionAmt > c`), and SQL rule evaluation against a deduplicated daily queue cap.

## Dataset

- **Source:** IEEE-CIS Fraud Detection via Kaggle (<https://www.kaggle.com/c/ieee-fraud-detection/data>), `train_transaction.csv` + `train_identity.csv` (not tracked in git).
- **Size & time range:** 590,540 transactions, 20,663 frauds (3.50% prevalence), days 1–183 (time-sorted, 0 duplicate `TransactionID`s); identity table covers 24.4% of rows.
- **Target:** Binary `isFraud` (chargeback-based labels propagated across linked accounts/cards/emails/addresses; legitimate confirmed after 120 days).
- **License:** Kaggle competition data terms (verify terms on the competition page before redistribution).

## Data transformations

- **Screening & filtering** (`results/feature_screen.csv`, `results/feature_decisions.csv`): 431 columns screened by train-to-valid PSI (zero test-set peek). Dropped `id_13` (`PSI 0.3065`) and `id_31` (`PSI 0.3609`). Excluded `V1–V339` from primary sets due to undocumented Vesta provenance. Kept 90 columns.
- **Time split:** Weeks 0–3 dropped from primary training (ramp-up shift). Train weeks 4–17 (307,791 rows), Valid weeks 18–21 (77,090 rows), Test weeks 22–26 (82,325 rows).
- **Leakage checks:** Dropped `TransactionID` (Spearman 1.0 vs `TransactionDT`) and raw `TransactionDT`. Banned retrospective `prior_fraud` entity labels. Truncate-and-compare causal test at 20 cuts verified **0 mismatches** across 6 causal entity features (leaky control: 5,660,515 mismatches).

## Data limitations

- **Label delay & propagation:** Chargebacks arrive up to 120 days late and propagate along entity keys; recent weeks may have immature labels.
- **Opaque vendor features:** Provenance of Vesta `C1–C14`, `D1–D15`, and `V1–V339` is undocumented, so Set C (`0.5067`) is strictly flagged as conditional on no look-ahead.
- **Identity coverage & drift:** Identity table covers only 24.4% of transactions (14%–56% by week); cumulative prior-count features grow over time (`card_n_prior` PSI 0.142).
- **Simulated case review:** SQL queue evaluation uses `isFraud` as a simulated oracle rather than real analyst disposition errors or customer friction costs.

## Approach

- **Baselines:** `ProductCD` rate, amount bins, and logistic regression on Set A.
- **Primary served model:** `HistGradientBoostingClassifier` on **Set A** (`A_base`, 61 leakage-free base features) with **Platt calibration** fit on validation (`models/fraud_pipeline.joblib`).
- **Why chosen:** Set A avoids both undocumented V-columns and potentially look-ahead C/D columns while cutting test log loss from 0.12554 to 0.11956 (Platt) and outperforming logistic regression by +0.1260 PR-AUC (0.3164 vs 0.1904).

## System design and implementation

```mermaid
flowchart LR
    A[IEEE-CIS CSVs] --> B[Time Split & PSI Screen<br/>01_make_split.py]
    B --> C[Causal Features & Ablations<br/>src/features.py]
    C --> D[HistGradientBoosting + Platt<br/>models/fraud_pipeline.joblib]
    D --> E[Scorer & SQL Queue<br/>app/scorer.py / rules.sql]
    E --> F[Case Review & Excel Export<br/>app/rules_case_review.py]
```

| Layer | Stack |
| --- | --- |
| Data & ML | Python, pandas, numpy, scikit-learn (`HistGradientBoostingClassifier`), joblib |
| Queue & Analytics | SQLite (`app/rules.sql`), openpyxl (`export_excel_queue.py`) |
| Verification | pytest, GitHub Actions CI (`run_all.py --check`, `analysis/fresh_clone_test.sh`) |

## Repository layout

```text
Card-Fraud-Alerts/
├── run_all.py         # Full pipeline runner & offline --check verifier
├── src/               # Numbered pipeline (01_ -> 07_) + shared features.py
├── analysis/          # Audit, causal test, uid_probe, bootstrap, drift, claims_check, make_results.py
├── app/               # scorer.py, rules.sql, rules_case_review.py, export_excel_queue.py
├── models/            # Served artifact (fraud_pipeline.joblib)
├── results/           # Tracked JSON/CSV/XLSX artifacts driving README tables
└── tests/             # Offline pytest suite (test_checks.py, test_rules_case_review.py)
```

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt pytest

# 2. Fast offline verification (no raw CSVs needed; matches CI)
python run_all.py --check
python -m pytest -q

# 3. Score a sample transaction using the saved bundle
python -c "import pandas as pd; from app.scorer import load_artifact, score_transactions; art = load_artifact(); print(score_transactions(pd.DataFrame([art['sample_raw_row']]), review_cost=2.0))"

# 4. Full rebuild (requires data/train_transaction.csv + data/train_identity.csv)
python run_all.py
```

**Expected output:** `run_all.py --check` prints `115 checks, 0 FAIL` (including `README matches results JSON`), and `pytest -q` passes 9 offline tests.

## Results and findings

| Model | Test PR-AUC | Precision @ 1% | Recall @ 1% | Role |
| --- | --- | --- | --- | --- |
| ProductCD rate | 0.0868 | 0.141 | 0.040 | Simple baseline |
| Logistic regression (Set A) | 0.1904 | 0.393 | 0.113 | Linear baseline |
| GBM Set A (`A_base`, leakage-free) | **0.3164** | 0.644 | 0.185 | Primary served model (`models/fraud_pipeline.joblib`) |
| GBM Set C (`B + C/D`, conditional) | 0.5067 | 0.846 | 0.243 | Conditional on provider C/D columns having no look-ahead |

**What didn't work / key caveats:**
- **Causal entity features (Set B vs Set A):** adding 6 strictly causal entity features gave no test PR-AUC gain (`0.3168` vs `0.3164`, 95% CI `[-0.022, 0.019]` includes 0) and hurt validation by `-0.0260`.
- **Isotonic calibration:** slightly degraded test PR-AUC on both Set A (`0.3164 → 0.3023`) and Set C (`0.5067 → 0.4925`); Platt scaling preserved ranking.
- **Raw `card1` identifier:** helped on adjacent validation weeks but did not survive out-of-time (`-0.0281` valid drop vs `+0.0050` test delta when dropped).
- **Boosting tree cap (`1500/1500`):** Set A (`A_base`) selected `best_iter = 1500` (equal to `max_iter = 1500`), so validation PR-AUC was still rising at the cap; `1500` trees acts as a fixed training budget across all sets.

_Full forensic memo and generated tables below come directly from `results/` via `analysis/make_results.py`._

<!-- RESULTS:START -->
_Every number in Sections 1-12 below is generated from saved files in `results/` by `analysis/make_results.py` and verified offline via `python run_all.py --check`. Do not edit by hand._

## 1. Forensic Memo: Repeat-Entity Fraud Propagation

**To:** Fraud Strategy & Risk Operations
**Dataset:** IEEE-CIS Fraud Detection (589,271 transactions with valid entity keys, 199,070 approximate entities via `analysis/uid_probe.py`)

### Executive Finding

The strongest signal in the dataset is not an individual transaction attribute -- it is **entity-level repeat fraud** (note: this 264x gap is largely produced by how the dataset propagates confirmed fraud labels across linked accounts, cards, emails, and addresses, so later rows of a flagged entity are labelled fraud largely by construction rather than as an independent measure of predictive signal):

| Prior entity history (`analysis/uid_probe.py`) | Rows | Fraud rate | Lift vs. clean repeat |
|---|---:|---:|---:|
| Entity already has >= 1 prior fraud | 12,220 | **66.04%** | **264x** |
| First observed row of entity | 264,595 | 4.45% | 17.8x |
| Entity has prior rows, all legitimate | 312,456 | **0.25%** | 1.0x |

69.3% of all transactions belong to an entity with at least two observed rows (median size 1.0, heavy right tail). Once an entity is compromised, subsequent transactions linked to that entity fail at **66.04%** -- compared to **0.25%** for repeat entities with a clean history.

### Why This Is a Policy Rule, Not an ML Feature

Per the competition host's label specification (Kaggle discussion 101203), IEEE-CIS labels are chargeback-based and propagate across linked accounts, cards, emails, and billing addresses, with legitimate status confirmed only after a 120-day window.

- **In ML training:** Using a `prior_fraud` feature on the entity is **banned** (`results/feature_decisions.csv`). In production, chargebacks arrive weeks or months late; training on retrospective `prior_fraud` leaks future chargeback confirmations into scoring time.
- **In Fraud Operations:** Once a fraud case *is* confirmed (by an analyst disposition, customer dispute, or chargeback), the risk team immediately knows the entity is compromised. That confirmation is an **operational blocklist / step-up trigger**, not a retrospective training feature.

### Proposed Policy (`R_ENTITY_CONFIRMED_FRAUD`)

1. **Trigger:** Any incoming transaction whose linked entity key (`card1` + billing address / email / device fingerprint) matches an entity with a **confirmed** fraud disposition (`case_reviews.disposition = 'FRAUD_CONFIRMED'` or confirmed chargeback) recorded strictly *before* `TransactionDT`.
2. **Action:** Auto-decline or route to Priority-1 step-up authentication (3DS / SMS OTP) outside the standard 1% manual review queue.
3. **Expected Operational Impact:** Flagging prior-fraud entities hits **66.04%** precision across 12,220 transactions (vs. 12.7% for R1 and 33.1% for R4), while leaving 312,456 clean-history repeat transactions (0.25% fraud rate) untouched. Real-world capture depends on **time-to-confirm**: same-day analyst dispositions block repeat attempts immediately, whereas 30-120 day chargeback delays let same-week bursts escape.

## 2. Data & Time Split

Source: [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) (590,540 transactions, 20,663 frauds, 3.50% prevalence; identity table covers 24.4%; days 1.0 to 183.0, time-sorted, 0 duplicate TransactionIDs).

| split | weeks | days | rows | frauds | fraud rate |
|---|---|---|---|---|---|
| train | 4-17 | 28-126 | 307,791 | 12,186 | 3.96% |
| valid | 18-21 | 126-154 | 77,090 | 2,645 | 3.43% |
| test | 22-26 | 154-183 | 82,325 | 2,868 | 3.48% |

## 3. Model Summary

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

## 4. SQL Rules, Case Review & Excel Model (`app/rules.sql`, `app/rules_case_review.py`, `app/export_excel_queue.py`)

Models the analyst workflow (`SQL rules -> deduplicated alerts -> daily queue cap -> simulated oracle case review -> FP cost -> rule change`) in SQLite on real IEEE-CIS data, with an Excel workbook export (`results/fraud_alert_queue_model.xlsx`, live `COUNTIF`/`SUMIF` pivot and review-cost sensitivity). Rule SQL never references `isFraud`. R1-R3 thresholds, the R4 expected-loss cutoff, and the unified queue ranking (`p_only`) are selected using validation weeks (18-21) only (`isFraud` labels are used to pick R1-R3 thresholds and the queue ranking); test weeks (22-26) are evaluated once. Because Platt calibration is fit on validation, it does not change `p_only` order but slightly favours `p_x_amount` during validation selection. Case review is explicitly a simulated oracle using post-alert `isFraud` ground truth. Review costs `c` in (1, 2, 5, 10) are assumptions (`net = fraud amt - total review cost on all alerts`, not just FPs).

| rule | ver | alerts | alert rate | precision | recall | unique frauds | fraud amt | FP cost (c=2) | review cost (c=2) | net (c=2) |
|---|---|---|---|---|---|---|---|---|---|---|
| R1: non-W amt >= 200 (valid-tuned) | v1 | 1,422 | 1.73% | 0.127 | 0.063 | 49 | 60,276 | 2,482 | 2,844 | 57,432 |
| R2: rapid card1 burst (valid-tuned) | v1 | 654 | 0.79% | 0.058 | 0.013 | 16 | 13,073 | 1,232 | 1,308 | 11,765 |
| R3: email mismatch high amt (valid-tuned) | v2 | 491 | 0.60% | 0.088 | 0.015 | 0 | 17,800 | 896 | 982 | 16,818 |
| R4: Set A expected loss (valid 1% cutoff) | v1 | 877 | 1.07% | 0.331 | 0.101 | 180 | 130,122 | 1,174 | 1,754 | 128,368 |

| daily queue cap (p_only) | alerts | precision | recall | fraud amt | FP cost (c=2) | review cost (c=2) | net (c=2) |
|---|---|---|---|---|---|---|---|
| 0.5% | 410 | 0.561 | 0.080 | 81,282 | 360 | 820 | 80,462 |
| 1.0% (primary) | 824 | 0.365 | 0.105 | 115,718 | 1,046 | 1,648 | 114,070 |
| 2.0% | 1,634 | 0.220 | 0.126 | 150,545 | 2,548 | 3,268 | 147,277 |
| 1.0% model-only (all test txns, p_fraud) | 824 | 0.641 | 0.184 | 74,787 | 592 | 1,648 | 73,139 |

Note: Restricting the queue to rule hits drops daily 1% precision from **0.641** (model-only) to **0.365** (rule-restricted queue). Uncapped R4 (`877` alerts, `130,122` fraud amt) also catches more fraud dollars than the daily-capped combined queue (`824` alerts, `115,718`) because daily caps drop alerts on spike days and `p_only` ranks high-probability small-dollar frauds ahead of lower-probability large-dollar ones.

Queue ranking selection on validation weeks (18-21, 1% daily cap; selection metric `net_savings_c2`, winner **`p_only`**):

| ranking | valid prec | valid fraud amt | valid net (c=2) | test prec | test fraud amt | test net (c=2) |
|---|---|---|---|---|---|---|
| current | 0.205 | 96,588 | 95,048 | 0.215 | 88,464 | 86,816 |
| p_x_amount | 0.414 | 138,901 | 137,361 | 0.318 | 123,569 | 121,921 |
| p_only (selected) | 0.448 | 140,600 | 139,060 | 0.365 | 115,718 | 114,070 |

Trade-off: although validation selected `p_only` (`139,060` vs `137,361` valid net), `p_x_amount` wins on out-of-time test net savings (`121,921` vs `114,070`) and fraud amount (`123,569` vs `115,718`), while `p_only` wins on test precision (`0.365` vs `0.318`).

## 5. Feature Screening & Decisions

431 columns screened for **train-to-valid PSI** (`psi_tr_va`, 10 train-decile bins, missing as its own bin; zero test-set peek). Rule: drop above 0.25. Dropped: id_13 (train-valid PSI 0.306), id_31 (train-valid PSI 0.361). 90 columns kept; 339 V columns excluded from primary models. Truncate-and-compare causal test at 20 cuts: 0 mismatches across 6 features (leaky control: 5,660,515 mismatches). Train-to-test PSI of `card_n_prior` is 0.142 and `ca_n_prior` is 0.124.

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

## 6. Sensitivity: Training on Weeks 0-17 (`sens=True`)

| model | best iter (w0-17) | valid PR-AUC (w0-17) | test PR-AUC (w0-17) | delta vs w4-17 test |
|---|---|---|---|---|
| A: base columns | 1500 | 0.4474 | 0.3529 | +0.0365 |
| B: A + causal entity features | 1500 | 0.4370 | 0.3475 | +0.0307 |
| C: B + C and D columns | 1500 | 0.5894 | 0.5184 | +0.0117 |

## 7. Raw `card1` Ablation (Set A)

| variant | features | best iter | valid PR-AUC | test PR-AUC | delta test |
|---|---|---|---|---|---|
| A_base (with card1) | 61 | 1500 | 0.4585 | 0.3164 | 0.0000 |
| A_base (without card1) | 60 | 1300 | 0.4304 | 0.3214 | +0.0050 |

## 8. Cluster Bootstrap Differences (PR-AUC)

| split | difference in PR-AUC | point | 95% CI | interval excludes 0 |
|---|---|---|---|---|
| valid | B_causal minus A_base | -0.0260 | [-0.048, -0.006] | yes |
| valid | C_plus_CD minus B_causal | 0.1588 | [0.122, 0.194] | yes |
| valid | D_plus_V minus C_plus_CD | 0.0198 | [0.006, 0.035] | yes |
| test | B_causal minus A_base | 0.0004 | [-0.022, 0.019] | no |
| test | C_plus_CD minus B_causal | 0.1899 | [0.125, 0.250] | yes |
| test | D_plus_V minus C_plus_CD | 0.0273 | [0.010, 0.044] | yes |

## 9. Calibration (Fit on Valid, Scored on Test)

| model | scores | Brier | log loss | ECE | mean prediction | PR-AUC |
|---|---|---|---|---|---|---|
| A_base | raw | 0.02843 | 0.12554 | 0.01219 | 0.0267 | 0.3164 |
| A_base | platt | 0.02855 | 0.11956 | 0.00824 | 0.0378 | 0.3164 |
| A_base | isotonic | 0.02880 | 0.11980 | 0.00887 | 0.0378 | 0.3023 |
| C_plus_CD | raw | 0.02348 | 0.10645 | 0.01236 | 0.0225 | 0.5067 |
| C_plus_CD | platt | 0.02296 | 0.09587 | 0.00300 | 0.0354 | 0.5067 |
| C_plus_CD | isotonic | 0.02306 | 0.09534 | 0.00406 | 0.0356 | 0.4925 |

## 10. Expected-Cost View

Rule: alert if p*TransactionAmt > c; an alert on a fraud saves its full amount. Assumptions: review costs c in (1, 2, 5, 10) are assumptions; loss of a missed fraud = TransactionAmt; no fees, recoveries or customer friction. Total fraud amount in test: 441,297.

| c | A alert rate | A savings | C alert rate | C savings | C % of oracle | C minus A [95% CI] | excludes 0 |
|---|---|---|---|---|---|---|---|
| 1 | 45.7% | 380,456 | 37.4% | 391,803 | 89.4% | 11,347 [7,461, 15,736] | yes |
| 2 | 32.1% | 343,078 | 25.9% | 367,709 | 84.4% | 24,631 [16,813, 33,490] | yes |
| 5 | 18.1% | 284,699 | 14.6% | 319,617 | 74.9% | 34,918 [18,869, 54,322] | yes |
| 10 | 11.0% | 215,373 | 8.9% | 262,666 | 63.6% | 47,293 [22,467, 81,076] | yes |

### Cost at Fixed Alert-Rate Capacities (0.5%, 1%, 2%)

| alert rate | model | c (assumed) | fraud amt caught | FP review cost | net savings |
|---|---|---|---|---|---|
| 0.5% | A_base platt | 1 | 88,572 | 251 | 88,160 |
| 0.5% | A_base platt | 2 | 88,572 | 502 | 87,748 |
| 0.5% | A_base platt | 5 | 88,572 | 1,255 | 86,512 |
| 0.5% | A_base platt | 10 | 88,572 | 2,510 | 84,452 |
| 0.5% | C_plus_CD platt | 1 | 113,557 | 197 | 113,145 |
| 0.5% | C_plus_CD platt | 2 | 113,557 | 394 | 112,733 |
| 0.5% | C_plus_CD platt | 5 | 113,557 | 985 | 111,497 |
| 0.5% | C_plus_CD platt | 10 | 113,557 | 1,970 | 109,437 |
| 1.0% | A_base platt | 1 | 124,423 | 544 | 123,600 |
| 1.0% | A_base platt | 2 | 124,423 | 1,088 | 122,777 |
| 1.0% | A_base platt | 5 | 124,423 | 2,720 | 120,308 |
| 1.0% | A_base platt | 10 | 124,423 | 5,440 | 116,193 |
| 1.0% | C_plus_CD platt | 1 | 163,755 | 435 | 162,932 |
| 1.0% | C_plus_CD platt | 2 | 163,755 | 870 | 162,109 |
| 1.0% | C_plus_CD platt | 5 | 163,755 | 2,175 | 159,640 |
| 1.0% | C_plus_CD platt | 10 | 163,755 | 4,350 | 155,525 |
| 2.0% | A_base platt | 1 | 171,508 | 1,226 | 169,862 |
| 2.0% | A_base platt | 2 | 171,508 | 2,452 | 168,216 |
| 2.0% | A_base platt | 5 | 171,508 | 6,130 | 163,278 |
| 2.0% | A_base platt | 10 | 171,508 | 12,260 | 155,048 |
| 2.0% | C_plus_CD platt | 1 | 209,969 | 1,011 | 208,323 |
| 2.0% | C_plus_CD platt | 2 | 209,969 | 2,022 | 206,677 |
| 2.0% | C_plus_CD platt | 5 | 209,969 | 5,055 | 201,739 |
| 2.0% | C_plus_CD platt | 10 | 209,969 | 10,110 | 193,509 |

## 11. Score PSI & Weekly Drift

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

## 12. Claim Table & Limitations

| Claim | Evidence file | Caveat |
|---|---|---|
| Feature screen uses train-to-valid PSI <= 0.25 (zero test-set peek), dropping id_13 and id_31 | `results/feature_keep.json`, `results/feature_decisions.csv` | V1-V339 excluded from primary sets due to undocumented Vesta provenance |
| Causal entity features have 0 truncate-and-compare mismatches across 20 cuts | `results/causal_test.json` | Cumulative prior counts grow with time (`card_n_prior` PSI 0.142) |
| Set A (`A_base`) reaches test PR-AUC 0.3164; Set C (`C_plus_CD`) reaches 0.5067 conditionally | `results/gbm_ablation.json`, `results/bootstrap_pr_auc.json` | Set C gain is conditional on provider C and D columns being available at scoring time without look-ahead |
| Dropping raw `card1` shows no out-of-time loss on Set A test PR-AUC (+0.0050, to 0.3214, inside ~0.06 CI) | `results/card1_ablation.json`, `analysis/card1_ablation.py` | Valid PR-AUC drops by -0.0281: `card1` helps on nearby weeks and does not survive into later weeks |
| Persisted `models/fraud_pipeline.joblib` matches evaluated `A_base` Platt probabilities | `models/fraud_pipeline.joblib`, `app/scorer.py`, `tests/test_checks.py` | Retrospective labels assumed mature at train time |

`analysis/claims_check.py` checks 46 method claims against the code text (0 failed). Environment of the saved run: Python 3.15.2, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1.
<!-- RESULTS:END -->

## Project limitations

- **No REST API or live stream:** Scoring is exposed as a Python function (`app/scorer.py`) and batch SQLite queue rather than a deployed streaming service.
- **Unverified vendor features:** Without documentation for Vesta `C/D/V` columns, real-world lift from Set C/D remains conditional.
- **Simplified economics:** Cost tables use assumed review costs `c` in `{1, 2, 5, 10}` and full `TransactionAmt` loss with no customer-friction or recovery model.

## Possible upgrades

1. **FastAPI scoring endpoint:** Wrap `app/scorer.py` in a low-latency HTTP service with request schema validation and rule-engine integration.
2. **Delayed-label / PU learning:** Model the 120-day chargeback confirmation lag explicitly using maturity weighting or survival analysis.
3. **Graph / entity-resolution layer:** Replace the heuristic `card1` + address/email key with deterministic + probabilistic entity linking to measure true `R_ENTITY_CONFIRMED_FRAUD` burst capture.
4. **Online feature store for velocity:** Compute rolling windowed counts (`card1` bursts, amount z-scores) instead of unbounded cumulative priors to reduce drift.
5. **Analyst-in-the-loop feedback:** Replace the simulated oracle in `app/rules_case_review.py` with realistic review accuracy and turnaround-time distributions.

## License

[MIT License](LICENSE)
