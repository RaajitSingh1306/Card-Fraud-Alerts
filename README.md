# Card fraud alerts on IEEE-CIS: time split, PR-AUC, entity-safe features

Ranks card transactions by fraud risk and evaluates on later weeks than it trains on. Primary metric is PR-AUC; alert quality is shown as precision and recall at fixed alert rates, plus an expected-cost view. Every number below is generated from files in `results/` by `make_readme.py`.

**Headline (test weeks 22-26).** Base columns (set A) reach PR-AUC 0.2902 [0.219-0.380] against 0.0868 for a ProductCD-only rate and 0.0348 for no skill. Adding the causal entity features (set B) has no supported effect (difference 0.0193, 95% CI [-0.016, 0.040]). Adding the C and D columns (set C) lifts PR-AUC to 0.5068, a gain supported by the bootstrap but conditional on those columns being available at scoring time; at a 1% alert rate set C flags 0.832 precision and 0.239 recall. Details and caveats follow.

## Data

Source: https://www.kaggle.com/c/ieee-fraud-detection/data . Competition data cannot be redistributed, so none is shipped: put `train_transaction.csv` and `train_identity.csv` in `data/` (git-ignored).

- 590,540 transactions, 20,663 frauds (3.50%). Identity table covers 24.4% of transactions.
- **Data date range:** TransactionDT spans days 1.0 to 183.0 from an unknown reference; there is no calendar date. Rows are time-sorted (yes); duplicate TransactionIDs: 0.
- Competition test files are unlabelled, so all evaluation happens inside the labelled days.

## Split

| split | weeks | days | rows | frauds | fraud rate |
|---|---|---|---|---|---|
| train | 4-17 | 28-126 | 307,791 | 12,186 | 3.96% |
| valid | 18-21 | 126-154 | 77,090 | 2,645 | 3.43% |
| test | 22-26 | 154-183 | 82,325 | 2,868 | 3.48% |

Week = TransactionDT // 7 days; no gap week. Train starts at week 4 because weeks 0-3 look like a different mix (`results/week_mix.csv`): fraud rate outside ProductCD W is 3.05% in weeks 0-3 and 10.60% from week 4. The cause is not established. A variant that trains on weeks 0-17 (431,125 rows) is defined in `split.json` but has not been run.

### Labels

The competition host's Kaggle post (discussion 101203) describes the label as chargeback-based, with later transactions linked to a reported account, email or billing address also marked fraud, and a transaction counted legitimate only if nothing is reported within 120 days. Assumption, not verified: labels are mature at train time. The weekly fraud rate shows no fall at the end of the window, and the labelling date is unknown. An approximate entity key (exploratory, `uid_probe.py`) shows the fraud rate is 66.04% on 12,220 rows whose entity already had a fraud, against 0.25% on 312,456 rows whose entity had earlier rows that were all legitimate. No feature uses a prior fraud label.

## Features

431 columns screened for train-to-test PSI (10 train-decile bins, missing as its own bin). Rule: drop above 0.25. Dropped: id_13 (PSI 0.355), id_31 (PSI 0.531). 90 columns kept; the 339 V columns are excluded from the primary models because they are Vesta-engineered and their use of later rows is undocumented. TransactionID and raw TransactionDT are not features.

Entity features (`features.causal_features`): count of earlier rows, seconds since the previous row, and amount over the earlier mean, on `card1` and on `card1`+`addr1`, label-free and from strictly earlier rows. Truncate-and-compare test at 20 cut points: 0 mismatches across 6 features; a deliberately leaky control shows 5,660,515 mismatches. Train-to-test PSI of `card_n_prior` is 0.142 and of `ca_n_prior` is 0.124 (counts grow with time).

Feature decisions table (`results/feature_decisions.csv`):

| feature | decision | reason | status |
|---|---|---|---|
| TransactionID | drop | time proxy (Spearman 1.0 vs DT) | decided |
| TransactionDT raw | drop as feature | test weeks lie beyond train range; used for split only | decided |
| prior fraud label on entity | banned | labels arrive up to 120 days late and propagate along entities | decided |
| TransactionAmt, ProductCD | keep | available at scoring time | decided |
| card1-6, addr1-2, dist1-2, P/R_emaildomain | keep | max PSI train-test 0.0228 | decided |
| C1-C14 | keep, provisional | max PSI 0.0232; look-ahead unresolved, uid_probe inconclusive | decided: ablation set 1 |
| D1-D15 | keep, provisional | max PSI 0.1569; D11 missing 0.458 train vs 0.287 test; look-ahead unresolved, uid_probe inconclusive | decided: ablation set 1 |
| M1-M9 | keep | max PSI 0.1465; 6 cols in 0.10-0.25 band | decided |
| identity (38 cols) | keep, NaN as missing | PSI <= 0.25; coverage 14-56% by week | decided |
| id_13, id_31 | drop | PSI > 0.25: id_13 0.3548; id_31 0.5307 | decided |
| V1-V339 (339 cols) | exclude from primary; sensitivity run | provenance unknown, not reproducible at scoring; 11 cols PSI 0.10-0.25; look-ahead unchecked | decided |

## Results

Model: sklearn HistGradientBoostingClassifier, learning rate 0.1, up to 800 iterations, iteration chosen on valid, fit on train only, seed 42. Intervals: 1000 resamples of `card1` clusters, 95% percentile, seed 42.

| model | valid PR-AUC | valid 95% CI | test PR-AUC | test 95% CI |
|---|---|---|---|---|
| no-skill (prevalence) | 0.0343 |  | 0.0348 |  |
| ProductCD rate | 0.0771 | n/a | 0.0868 | n/a |
| amount bins | 0.0493 | n/a | 0.0542 | n/a |
| A: base columns | 0.4356 | [0.394, 0.479] | 0.2902 | [0.219, 0.380] |
| B: A + causal entity features | 0.4297 | [0.383, 0.477] | 0.3095 | [0.253, 0.370] |
| C: B + C and D columns | 0.5888 | [0.545, 0.634] | 0.5068 | [0.456, 0.554] |
| D: C + V columns (sensitivity) | 0.6040 | [0.560, 0.647] | 0.5348 | [0.480, 0.585] |

Precision / recall on test at fixed alert rates (share of all test transactions flagged). Recall at k is at most k over the number of frauds.

| model | alert rate 0.5% (k=412) | alert rate 1.0% (k=823) | alert rate 2.0% (k=1,646) |
|---|---|---|---|
| ProductCD rate | 0.134 / 0.019 | 0.141 / 0.040 | 0.129 / 0.074 |
| amount bins | 0.112 / 0.016 | 0.095 / 0.027 | 0.084 / 0.049 |
| A: base columns | 0.740 / 0.106 | 0.555 / 0.159 | 0.403 / 0.232 |
| B: A + causal entity features | 0.726 / 0.104 | 0.599 / 0.172 | 0.448 / 0.257 |
| C: B + C and D columns | 0.888 / 0.128 | 0.832 / 0.239 | 0.676 / 0.388 |
| D: C + V columns (sensitivity) | 0.934 / 0.134 | 0.868 / 0.249 | 0.708 / 0.407 |

### Differences (signed, cluster bootstrap)

| split | difference in PR-AUC | point | 95% CI | interval excludes 0 |
|---|---|---|---|---|
| valid | B_causal minus A_base | -0.0059 | [-0.024, 0.011] | no |
| valid | C_plus_CD minus B_causal | 0.1591 | [0.126, 0.192] | yes |
| valid | D_plus_V minus C_plus_CD | 0.0152 | [0.003, 0.029] | yes |
| test | B_causal minus A_base | 0.0193 | [-0.016, 0.040] | no |
| test | C_plus_CD minus B_causal | 0.1972 | [0.135, 0.255] | yes |
| test | D_plus_V minus C_plus_CD | 0.0280 | [0.010, 0.044] | yes |

Adding C and D columns (set C minus B) is supported on both splits; this is conditional on those columns being computable at scoring time. The causal entity features (B minus A) have no supported effect.

### Sensitivity to boosting settings

| model | test PR-AUC, lr 0.1 cap 800 | test PR-AUC, lr 0.05 cap 1500 |
|---|---|---|
| A: base columns | 0.2902 (iter 800) | 0.3431 (iter 1500) |
| B: A + causal entity features | 0.3095 (iter 750) | 0.3020 (iter 1425) |
| C: B + C and D columns | 0.5068 (iter 775) | 0.5105 (iter 1500) |
| D: C + V columns (sensitivity) | 0.5348 (iter 800) | 0.5367 (iter 1500) |

An iteration equal to the cap means the model was still improving. The ordering of A and B changes between the two settings.

## Calibration

Platt and isotonic fit on valid, scored on test (test prevalence 3.48%).

| model | scores | Brier | log loss | ECE | mean prediction | PR-AUC |
|---|---|---|---|---|---|---|
| A_base | raw | 0.02944 | 0.12187 | 0.01016 | 0.0317 | 0.2902 |
| A_base | platt | 0.02976 | 0.12041 | 0.00831 | 0.0400 | 0.2902 |
| A_base | isotonic | 0.02996 | 0.12098 | 0.00944 | 0.0400 | 0.2796 |
| C_plus_CD | raw | 0.02330 | 0.09828 | 0.00812 | 0.0267 | 0.5068 |
| C_plus_CD | platt | 0.02312 | 0.09505 | 0.00321 | 0.0365 | 0.5068 |
| C_plus_CD | isotonic | 0.02316 | 0.09441 | 0.00497 | 0.0367 | 0.4931 |

Brier differences between raw and calibrated scores with a supported effect: 0 of 4. Isotonic lowers PR-AUC through ties; Platt keeps the ranking.

## Cost view

Rule: alert if p*TransactionAmt > c; an alert on a fraud saves its full amount. Assumptions: loss of a missed fraud = TransactionAmt; c in same units; no fees, recoveries or customer friction. Total fraud amount in test: 441,297. The review cost c is a parameter swept here, not a finding; the currency of TransactionAmt is not documented.

| c | A alert rate | A savings | C alert rate | C savings | C % of oracle | C minus A [95% CI] | excludes 0 |
|---|---|---|---|---|---|---|---|
| 1 | 46.9% | 380,906 | 38.1% | 392,477 | 89.5% | 11,571 [8,400, 15,284] | yes |
| 2 | 32.8% | 348,766 | 26.4% | 370,302 | 85.0% | 21,536 [15,701, 27,232] | yes |
| 5 | 18.5% | 287,069 | 14.9% | 322,393 | 75.5% | 35,324 [19,363, 55,421] | yes |
| 10 | 11.0% | 224,366 | 9.2% | 273,666 | 66.3% | 49,301 [25,980, 83,968] | yes |

Platt versus raw savings: 1 of 8 intervals exclude 0. The C minus A difference bundles the causal features with the C and D columns.

## Drift

Score PSI uses valid as the reference (train scores are in-sample). Only test weeks (22-26) carry drift evidence; weeks 18-21 are the reference period.

| model | valid vs test | w22 | w23 | w24 | w25 | w26 |
|---|---|---|---|---|---|---|
| A_base | 0.0064 | 0.0006 | 0.0111 | 0.0281 | 0.0033 | 0.0039 |
| C_plus_CD | 0.0033 | 0.0010 | 0.0076 | 0.0098 | 0.0045 | 0.0083 |

| week | split | rows | frauds | fraud rate | A PR-AUC (95% CI) | C PR-AUC (95% CI) | A precision@1% | C precision@1% |
|---|---|---|---|---|---|---|---|---|
| 18 | valid | 19,622 | 693 | 3.53% | 0.518 [0.459, 0.576] | 0.655 [0.589, 0.708] | 0.867 | 0.954 |
| 19 | valid | 18,630 | 644 | 3.46% | 0.425 [0.363, 0.493] | 0.626 [0.571, 0.668] | 0.747 | 0.930 |
| 20 | valid | 18,460 | 663 | 3.59% | 0.414 [0.341, 0.473] | 0.514 [0.444, 0.575] | 0.751 | 0.816 |
| 21 | valid | 20,378 | 645 | 3.17% | 0.380 [0.302, 0.452] | 0.570 [0.494, 0.634] | 0.696 | 0.912 |
| 22 | test | 20,740 | 591 | 2.85% | 0.320 [0.242, 0.386] | 0.521 [0.446, 0.588] | 0.594 | 0.870 |
| 23 | test | 20,944 | 681 | 3.25% | 0.292 [0.203, 0.408] | 0.478 [0.402, 0.552] | 0.560 | 0.770 |
| 24 | test | 20,206 | 741 | 3.67% | 0.237 [0.151, 0.392] | 0.509 [0.426, 0.584] | 0.485 | 0.812 |
| 25 | test | 17,681 | 736 | 4.16% | 0.367 [0.293, 0.437] | 0.520 [0.459, 0.575] | 0.684 | 0.859 |
| 26 | test | 2,754 | 119 | 4.32% | 0.421 [0.310, 0.539] | 0.540 [0.412, 0.661] | 0.750 | 0.857 |

Week 26 is partial. Per-week intervals resample `card1` clusters within the week (500 resamples).

## Limitations

- Retrospective evaluation: labels are treated as known at train time; a real system would see them months late.
- Label maturity is inferred from the weekly fraud rate, not verified.
- Single model fit on weeks 4-17, never refreshed; ranking quality varies by week with wide intervals.
- C, D and V columns are computed by the data provider; whether they use rows after the transaction is undocumented and the probe was inconclusive. Headline claims therefore separate sets A and B from C.
- Raw `card1` is a feature, so part of the lift can be card memorisation.
- The entity key in `uid_probe.py` is approximate and exploratory; entity features use `card1` and `card1`+`addr1` only.
- Bootstrap clusters are `card1` values; one real entity can span several, so intervals may be somewhat narrow.
- One seed. The wider training variant has not been run. No scoring API is built.

## Reproduce

```
python run_all.py          # reruns every script in order (runtime is dominated by gbm.py and varied several-fold between runs on one machine), then checks 101 frozen values
python run_all.py --check  # checks the saved files only (seconds)
```

`claims_check.py` checks 41 method claims against the code text (0 failed). Tolerance on PR-AUC is 5e-4; timings vary between runs. Environment of the saved run: Python 3.15.2, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1.

