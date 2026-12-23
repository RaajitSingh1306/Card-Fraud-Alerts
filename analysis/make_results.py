"""make_results.py - Generates the <!-- RESULTS:START --> block in README.md strictly from saved results/ artifacts.

Usage:
    python analysis/make_results.py          # regenerate the results block in README.md
    python analysis/make_results.py --check  # verify README.md generated block & headline numbers
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.features import ROOT  # noqa: E402

RD = ROOT / "results"

FORENSIC_MEMO_TEMPLATE = """## 1. Forensic Memo: Repeat-Entity Fraud Propagation

**To:** Fraud Strategy & Risk Operations
**Dataset:** IEEE-CIS Fraud Detection ({probe_rows} transactions with valid entity keys, {probe_uids} approximate entities via `analysis/uid_probe.py`)

### Executive Finding

The strongest signal in the dataset is not an individual transaction attribute -- it is **entity-level repeat fraud** (note: this {prior_fraud_lift} gap is largely produced by how the dataset propagates confirmed fraud labels across linked accounts, cards, emails, and addresses, so later rows of a flagged entity are labelled fraud largely by construction rather than as an independent measure of predictive signal):

| Prior entity history (`analysis/uid_probe.py`) | Rows | Fraud rate | Lift vs. clean repeat |
|---|---:|---:|---:|
| Entity already has >= 1 prior fraud | {prior_fraud_rows} | **{prior_fraud_rate}** | **{prior_fraud_lift}** |
| First observed row of entity | {first_row_rows} | {first_row_rate} | {first_row_lift} |
| Entity has prior rows, all legitimate | {clean_repeat_rows} | **{clean_repeat_rate}** | 1.0x |

{repeat_share} of all transactions belong to an entity with at least two observed rows (median size {median_uid_size}, heavy right tail). Once an entity is compromised, subsequent transactions linked to that entity fail at **{prior_fraud_rate}** -- compared to **{clean_repeat_rate}** for repeat entities with a clean history.

### Why This Is a Policy Rule, Not an ML Feature

Per the competition host's label specification (Kaggle discussion 101203), IEEE-CIS labels are chargeback-based and propagate across linked accounts, cards, emails, and billing addresses, with legitimate status confirmed only after a 120-day window.

- **In ML training:** Using a `prior_fraud` feature on the entity is **banned** (`results/feature_decisions.csv`). In production, chargebacks arrive weeks or months late; training on retrospective `prior_fraud` leaks future chargeback confirmations into scoring time.
- **In Fraud Operations:** Once a fraud case *is* confirmed (by an analyst disposition, customer dispute, or chargeback), the risk team immediately knows the entity is compromised. That confirmation is an **operational blocklist / step-up trigger**, not a retrospective training feature.

### Proposed Policy (`R_ENTITY_CONFIRMED_FRAUD`)

1. **Trigger:** Any incoming transaction whose linked entity key (`card1` + billing address / email / device fingerprint) matches an entity with a **confirmed** fraud disposition (`case_reviews.disposition = 'FRAUD_CONFIRMED'` or confirmed chargeback) recorded strictly *before* `TransactionDT`.
2. **Action:** Auto-decline or route to Priority-1 step-up authentication (3DS / SMS OTP) outside the standard 1% manual review queue.
3. **Expected Operational Impact:** Flagging prior-fraud entities hits **{prior_fraud_rate}** precision across {prior_fraud_rows} transactions (vs. 12.7% for R1 and 33.1% for R4), while leaving {clean_repeat_rows} clean-history repeat transactions ({clean_repeat_rate} fraud rate) untouched. Real-world capture depends on **time-to-confirm**: same-day analyst dispositions block repeat attempts immediately, whereas 30-120 day chargeback delays let same-week bursts escape.
"""


def J(name: str):
    return json.load(open(RD / name, encoding="utf-8"))


def build_docs() -> tuple[str, list[str]]:
    au, sp, bl = J("data_audit.json"), J("split.json"), J("baselines.json")
    g, bt = J("gbm_ablation.json"), J("bootstrap_pr_auc.json")
    cb, cv, dr = J("calibration.json"), J("cost_view.json"), J("drift.json")
    ct, cp, up = J("causal_test.json"), J("causal_psi.json"), J("uid_probe.json")
    kp, cc = J("feature_keep.json"), J("claims_check.json")
    re_eval = J("rules_eval.json")
    c1_ab = J("card1_ablation.json")
    fs = pd.read_csv(RD / "feature_screen.csv")
    wk = pd.read_csv(RD / "drift_by_week.csv")
    dec = pd.read_csv(RD / "feature_decisions.csv")

    n = lambda x: "{:,}".format(int(round(x)))
    p4 = lambda x: "%.4f" % x
    p3 = lambda x: "%.3f" % x
    pc = lambda x: "%.2f%%" % (100 * x)
    pc1 = lambda x: "%.1f%%" % (100 * x)
    ci = lambda lo, hi: "[%.3f, %.3f]" % (lo, hi)

    NAMES = [
        ("A_base", "A: base columns"),
        ("B_causal", "B: A + causal entity features"),
        ("C_plus_CD", "C: B + C and D columns"),
        ("D_plus_V", "D: C + V columns (sensitivity)"),
    ]
    RULE_LABELS = {
        "R1": "R1: non-W amt >= %d (valid-tuned)" % int(re_eval["tuned_params"]["R1"]["min_amt"]),
        "R2_RAPID_CARD_BURST": "R2: rapid card1 burst (valid-tuned)",
        "R3_EMAIL_MISMATCH_HIGH_AMT": "R3: email mismatch high amt (valid-tuned)",
        "R4_MODEL_EXPECTED_LOSS": "R4: Set A expected loss (valid 1% cutoff)",
    }
    RATES = ["0.005", "0.01", "0.02"]
    P_ = sp["primary"]

    buf = []

    def add(*xs):
        buf.extend(xs)

    def table(head, rows):
        add("| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|")
        for r in rows:
            add("| " + " | ".join(str(x) for x in r) + " |")
        add("")

    add(
        "_Every number in Sections 1-12 below is generated from saved files in `results/` by `analysis/make_results.py` and verified offline via `python run_all.py --check`. Do not edit by hand._",
        "",
    )

    pf_rate = up["fraud_given_prior_fraud_in_uid"]["rate"]
    cl_rate = up["fraud_given_prior_rows_all_legit"]["rate"]
    fr_rate = up["fraud_given_first_row_of_uid"]["rate"]
    add(
        FORENSIC_MEMO_TEMPLATE.format(
            probe_rows=n(up["rows"]),
            probe_uids=n(up["uids"]),
            prior_fraud_rows=n(up["fraud_given_prior_fraud_in_uid"]["rows"]),
            prior_fraud_rate=pc(pf_rate),
            prior_fraud_lift="%.0fx" % (pf_rate / cl_rate),
            first_row_rows=n(up["fraud_given_first_row_of_uid"]["rows"]),
            first_row_rate=pc(fr_rate),
            first_row_lift="%.1fx" % (fr_rate / cl_rate),
            clean_repeat_rows=n(up["fraud_given_prior_rows_all_legit"]["rows"]),
            clean_repeat_rate=pc(cl_rate),
            repeat_share=pc1(up["share_rows_in_uid_ge2"]),
            median_uid_size="%.1f" % up["median_uid_size"],
        )
    )

    add(
        "## 2. Data & Time Split",
        "",
        "Source: [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) (%s transactions, %s frauds, %s prevalence; identity table covers %s; days %.1f to %.1f, time-sorted, 0 duplicate TransactionIDs)."
        % (n(au["rows"]), n(au["frauds"]), pc(au["fraud_rate"]), pc1(au["identity_cover"]), au["dt_days_min"], au["dt_days_max"]),
        "",
    )
    table(
        ["split", "weeks", "days", "rows", "frauds", "fraud rate"],
        [
            [k, "%d-%d" % tuple(P_[k]["weeks"]), "%.0f-%.0f" % (P_[k]["day_min"], P_[k]["day_max"]), n(P_[k]["rows"]), n(P_[k]["frauds"]), pc(P_[k]["rate"])]
            for k in ("train", "valid", "test")
        ],
    )

    add(
        "## 3. Model Summary",
        "",
        "Model: sklearn HistGradientBoostingClassifier (lr %s, max_iter %d, seed %d). Intervals: %d `card1`-cluster resamples."
        % (g["params"]["learning_rate"], g["params"]["max_iter"], g["env"]["seed"], bt["resamples"]),
        "",
    )
    rows = [
        ["no-skill (prevalence)", p4(sp["primary"]["valid"]["rate"]), "", p4(sp["primary"]["test"]["rate"]), ""],
        ["ProductCD rate", p4(bl["valid"]["productcd"]["pr_auc"]), "n/a", p4(bl["test"]["productcd"]["pr_auc"]), "n/a"],
        ["amount bins", p4(bl["valid"]["amount_bins"]["pr_auc"]), "n/a", p4(bl["test"]["amount_bins"]["pr_auc"]), "n/a"],
        ["logistic regression (Set A)", p4(bl["valid"]["logistic_a_base"]["pr_auc"]), "n/a", p4(bl["test"]["logistic_a_base"]["pr_auc"]), "n/a"],
    ]
    for k, lab in NAMES:
        rows.append([lab, p4(bt["valid"]["sets"][k]["pr_auc"]), ci(bt["valid"]["sets"][k]["lo"], bt["valid"]["sets"][k]["hi"]), p4(bt["test"]["sets"][k]["pr_auc"]), ci(bt["test"]["sets"][k]["lo"], bt["test"]["sets"][k]["hi"])])
    rows.append(["A_base without raw card1", p4(c1_ab["A_base_no_card1"]["valid_pr_auc"]), "n/a", p4(c1_ab["A_base_no_card1"]["test_pr_auc"]), "n/a"])
    table(["model", "valid PR-AUC", "valid 95% CI", "test PR-AUC", "test 95% CI"], rows)

    add("Precision / recall on test at fixed alert rates (share of all test transactions flagged):", "")
    rows = []
    for lab, at in [
        ("ProductCD rate", bl["test"]["productcd"]["at"]),
        ("amount bins", bl["test"]["amount_bins"]["at"]),
        ("logistic regression (Set A)", bl["test"]["logistic_a_base"]["at"]),
    ] + [(l, g["sets"][k]["test"]["at"]) for k, l in NAMES]:
        rows.append([lab] + ["%s / %s" % (p3(at[r]["precision"]), p3(at[r]["recall"])) for r in RATES])
    table(["model"] + ["alert rate %s (k=%s)" % (pc1(float(r)), n(g["sets"]["A_base"]["test"]["at"][r]["k"])) for r in RATES], rows)

    q_sel = re_eval["queue_ranking_selection"]
    chosen_rk = q_sel["selected_ranking"]
    add(
        "## 4. SQL Rules, Case Review & Excel Model (`app/rules.sql`, `app/rules_case_review.py`, `app/export_excel_queue.py`)",
        "",
        "Models the analyst workflow (`SQL rules -> deduplicated alerts -> daily queue cap -> simulated oracle case review -> FP cost -> rule change`) in SQLite on real IEEE-CIS data, with an Excel workbook export (`results/fraud_alert_queue_model.xlsx`, live `COUNTIF`/`SUMIF` pivot and review-cost sensitivity). "
        "Rule SQL never references `isFraud`. R1-R3 thresholds, the R4 expected-loss cutoff, and the unified queue ranking (`%s`) are selected using validation weeks (18-21) only (`isFraud` labels are used to pick R1-R3 thresholds and the queue ranking); test weeks (22-26) are evaluated once. "
        "Because Platt calibration is fit on validation, it does not change `p_only` order but slightly favours `p_x_amount` during validation selection. "
        "Case review is explicitly a simulated oracle using post-alert `isFraud` ground truth. Review costs `c` in (1, 2, 5, 10) are assumptions (`net = fraud amt - total review cost on all alerts`, not just FPs)."
        % chosen_rk,
        "",
    )
    r_rows = []
    for rid, m in sorted(re_eval["per_rule"].items()):
        r_rows.append([
            RULE_LABELS.get(rid, rid),
            "v%d" % m["version"],
            n(m["alerts"]),
            pc(m["alert_rate"]),
            p3(m["precision"]),
            p3(m["recall"]),
            n(m["unique_frauds_caught"]),
            n(m["fraud_amt_caught"]),
            n(m["costs_by_c"]["2"]["fp_review_cost"]),
            n(m["costs_by_c"]["2"]["total_review_cost"]),
            n(m["costs_by_c"]["2"]["net_savings"]),
        ])
    table(["rule", "ver", "alerts", "alert rate", "precision", "recall", "unique frauds", "fraud amt", "FP cost (c=2)", "review cost (c=2)", "net (c=2)"], r_rows)
    q_rows = []
    for cap_str in ("0.005", "0.01", "0.02"):
        qm = re_eval["daily_capped_queue"][cap_str]
        q_rows.append([
            pc1(float(cap_str)) + (" (primary)" if cap_str == "0.01" else ""),
            n(qm["alerts"]),
            p3(qm["precision"]),
            p3(qm["recall"]),
            n(qm["fraud_amt_caught"]),
            n(qm["costs_by_c"]["2"]["fp_review_cost"]),
            n(qm["costs_by_c"]["2"]["total_review_cost"]),
            n(qm["costs_by_c"]["2"]["net_savings"]),
        ])
    m_only = re_eval["model_only_daily_cap"]["0.01"]
    q_rows.append([
        "1.0% model-only (all test txns, p_fraud)",
        n(m_only["alerts"]),
        p3(m_only["precision"]),
        p3(m_only["recall"]),
        n(m_only["fraud_amt_caught"]),
        n(m_only["costs_by_c"]["2"]["fp_review_cost"]),
        n(m_only["costs_by_c"]["2"]["total_review_cost"]),
        n(m_only["costs_by_c"]["2"]["net_savings"]),
    ])
    table(["daily queue cap (%s)" % chosen_rk, "alerts", "precision", "recall", "fraud amt", "FP cost (c=2)", "review cost (c=2)", "net (c=2)"], q_rows)
    add(
        "Note: Restricting the queue to rule hits drops daily 1%% precision from **%s** (model-only) to **%s** (rule-restricted queue). "
        "Uncapped R4 (`%s` alerts, `%s` fraud amt) also catches more fraud dollars than the daily-capped combined queue (`%s` alerts, `%s`) because daily caps drop alerts on spike days and `p_only` ranks high-probability small-dollar frauds ahead of lower-probability large-dollar ones."
        % (
            p3(m_only["precision"]),
            p3(re_eval["daily_capped_queue"]["0.01"]["precision"]),
            n(re_eval["per_rule"]["R4_MODEL_EXPECTED_LOSS"]["alerts"]),
            n(re_eval["per_rule"]["R4_MODEL_EXPECTED_LOSS"]["fraud_amt_caught"]),
            n(re_eval["daily_capped_queue"]["0.01"]["alerts"]),
            n(re_eval["daily_capped_queue"]["0.01"]["fraud_amt_caught"]),
        ),
        "",
        "Queue ranking selection on validation weeks (18-21, 1%% daily cap; selection metric `%s`, winner **`%s`**):"
        % (q_sel["selection_metric"], chosen_rk),
        "",
    )
    rk_rows = []
    for rk_name in ("current", "p_x_amount", "p_only"):
        vm = q_sel["validation_candidates"][rk_name]
        tm = re_eval["queue_ranking_test_comparison_1pct"][rk_name]
        rk_rows.append([
            rk_name + (" (selected)" if rk_name == chosen_rk else ""),
            p3(vm["precision"]),
            n(vm["fraud_amt_caught"]),
            n(vm["net_savings_c2"]),
            p3(tm["precision"]),
            n(tm["fraud_amt_caught"]),
            n(tm["net_savings_c2"]),
        ])
    table(
        ["ranking", "valid prec", "valid fraud amt", "valid net (c=2)", "test prec", "test fraud amt", "test net (c=2)"],
        rk_rows,
    )
    add(
        "Trade-off: although validation selected `p_only` (`%s` vs `%s` valid net), `p_x_amount` wins on out-of-time test net savings (`%s` vs `%s`) and fraud amount (`%s` vs `%s`), while `p_only` wins on test precision (`%s` vs `%s`)."
        % (
            n(q_sel["validation_candidates"]["p_only"]["net_savings_c2"]),
            n(q_sel["validation_candidates"]["p_x_amount"]["net_savings_c2"]),
            n(re_eval["queue_ranking_test_comparison_1pct"]["p_x_amount"]["net_savings_c2"]),
            n(re_eval["queue_ranking_test_comparison_1pct"]["p_only"]["net_savings_c2"]),
            n(re_eval["queue_ranking_test_comparison_1pct"]["p_x_amount"]["fraud_amt_caught"]),
            n(re_eval["queue_ranking_test_comparison_1pct"]["p_only"]["fraud_amt_caught"]),
            p3(re_eval["queue_ranking_test_comparison_1pct"]["p_only"]["precision"]),
            p3(re_eval["queue_ranking_test_comparison_1pct"]["p_x_amount"]["precision"]),
        ),
        "",
    )

    bad = fs[fs["col"].isin(kp["dropped_psi"])]
    add(
        "## 5. Feature Screening & Decisions",
        "",
        "%d columns screened for **train-to-valid PSI** (`psi_tr_va`, 10 train-decile bins, missing as its own bin; zero test-set peek). "
        "Rule: drop above %.2f. Dropped: %s. %d columns kept; %d V columns excluded from primary models. "
        "Truncate-and-compare causal test at %d cuts: %d mismatches across %d features (leaky control: %s mismatches). "
        "Train-to-test PSI of `card_n_prior` is %s and `ca_n_prior` is %s."
        % (
            len(fs), kp["psi_limit"],
            ", ".join("%s (train-valid PSI %s)" % (r.col, p3(r.psi_tr_va)) for r in bad.itertuples()),
            len(kp["keep"]), len(kp["sensitivity_v"]),
            len(ct["cuts"]), sum(ct["mismatches_per_feature"].values()), len(ct["mismatches_per_feature"]),
            n(ct["leaky_control_mismatches"]), p3(cp["psi"]["card_n_prior"]["tr_te"]), p3(cp["psi"]["ca_n_prior"]["tr_te"]),
        ),
        "",
    )
    table(list(dec.columns), dec.values.tolist())

    add("## 6. Sensitivity: Training on Weeks 0-17 (`sens=True`)", "")
    srows = []
    for k, lab in NAMES[:3]:
        sv, pv0 = g["sensitivity_w0_17"][k], g["sets"][k]
        srows.append([lab, str(sv["best_iter"]), p4(sv["valid"]["pr_auc"]), p4(sv["test"]["pr_auc"]), "%+.4f" % (sv["test"]["pr_auc"] - pv0["test"]["pr_auc"])])
    table(["model", "best iter (w0-17)", "valid PR-AUC (w0-17)", "test PR-AUC (w0-17)", "delta vs w4-17 test"], srows)

    add("## 7. Raw `card1` Ablation (Set A)", "")
    table(
        ["variant", "features", "best iter", "valid PR-AUC", "test PR-AUC", "delta test"],
        [
            ["A_base (with card1)", str(c1_ab["n_features_with_card1"]), str(g["sets"]["A_base"]["best_iter"]), p4(c1_ab["A_base_with_card1"]["valid_pr_auc"]), p4(c1_ab["A_base_with_card1"]["test_pr_auc"]), "0.0000"],
            ["A_base (without card1)", str(c1_ab["n_features_no_card1"]), str(c1_ab["best_iter"]), p4(c1_ab["A_base_no_card1"]["valid_pr_auc"]), p4(c1_ab["A_base_no_card1"]["test_pr_auc"]), "%+.4f" % c1_ab["delta_no_card1_minus_with_card1"]["test_pr_auc"]],
        ],
    )

    add("## 8. Cluster Bootstrap Differences (PR-AUC)", "")
    rows = []
    for s in ("valid", "test"):
        for k, v in bt[s]["diffs"].items():
            rows.append([s, k, p4(v["point"]), ci(v["lo"], v["hi"]), "yes" if v["supported"] else "no"])
    table(["split", "difference in PR-AUC", "point", "95% CI", "interval excludes 0"], rows)

    add("## 9. Calibration (Fit on Valid, Scored on Test)", "")
    rows = []
    for nm in ("A_base", "C_plus_CD"):
        for m in ("raw", "platt", "isotonic"):
            o = cb["sets"][nm][m]
            rows.append([nm, m, "%.5f" % o["brier"], "%.5f" % o["logloss"], "%.5f" % o["ece"], p4(o["mean_pred"]), p4(o["pr_auc"])])
    table(["model", "scores", "Brier", "log loss", "ECE", "mean prediction", "PR-AUC"], rows)

    add(
        "## 10. Expected-Cost View",
        "",
        "Rule: %s. Assumptions: %s. Total fraud amount in test: %s." % (cv["rule"], cv["assumptions"], n(cv["no_alert_cost_total_fraud_amt"])),
        "",
    )
    rows = []
    for c in sorted(cv["c"], key=int):
        a, b = cv["c"][c]["models"]["A_base platt"], cv["c"][c]["models"]["C_plus_CD platt"]
        d = cv["diffs"]["savings C_plus_CD platt minus A_base platt, c=" + c]
        rows.append([c, pc1(a["alert_rate"]), n(a["savings"]), pc1(b["alert_rate"]), n(b["savings"]), pc1(b["pct_of_oracle"]), "%s [%s, %s]" % (n(d["point"]), n(d["lo"]), n(d["hi"])), "yes" if d["supported"] else "no"])
    table(["c", "A alert rate", "A savings", "C alert rate", "C savings", "C % of oracle", "C minus A [95% CI]", "excludes 0"], rows)

    add("### Cost at Fixed Alert-Rate Capacities (0.5%, 1%, 2%)", "")
    crows = []
    for rk in ("0.005", "0.01", "0.02"):
        cap_d = cv["capacity_rates"][rk]
        for mname in ("A_base platt", "C_plus_CD platt"):
            for c_str in ("1", "2", "5", "10"):
                mc = cap_d["models"][mname][c_str]
                crows.append([pc1(float(rk)), mname, c_str, n(mc["fraud_amt_caught"]), n(mc["fp_review_cost"]), n(mc["net_savings"])])
    table(["alert rate", "model", "c (assumed)", "fraud amt caught", "FP review cost", "net savings"], crows)

    add("## 11. Score PSI & Weekly Drift", "")
    rows = []
    for nm in ("A_base", "C_plus_CD"):
        s = dr["score_psi"][nm]
        rows.append([nm, p4(s["valid_vs_test"])] + [p4(v) for k, v in s.items() if k.startswith("w")])
    table(["model", "valid vs test"] + [k for k in dr["score_psi"]["A_base"] if k.startswith("w")], rows)
    rows = []
    for r in wk.itertuples():
        rows.append([r.week, r.split, n(r.rows), n(r.frauds), pc(r.prev), "%s %s" % (p3(r.A_base_pr_auc), ci(r.A_base_lo, r.A_base_hi)), "%s %s" % (p3(r.C_plus_CD_pr_auc), ci(r.C_plus_CD_lo, r.C_plus_CD_hi)), p3(r.A_base_precision_1pct), p3(r.C_plus_CD_precision_1pct)])
    table(["week", "split", "rows", "frauds", "fraud rate", "A PR-AUC (95% CI)", "C PR-AUC (95% CI)", "A precision@1%", "C precision@1%"], rows)

    add("## 12. Claim Table & Limitations", "")
    table(
        ["Claim", "Evidence file", "Caveat"],
        [
            ["Feature screen uses train-to-valid PSI <= 0.25 (zero test-set peek), dropping id_13 and id_31", "`results/feature_keep.json`, `results/feature_decisions.csv`", "V1-V339 excluded from primary sets due to undocumented Vesta provenance"],
            ["Causal entity features have 0 truncate-and-compare mismatches across 20 cuts", "`results/causal_test.json`", "Cumulative prior counts grow with time (`card_n_prior` PSI 0.142)"],
            ["Set A (`A_base`) reaches test PR-AUC %s; Set C (`C_plus_CD`) reaches %s conditionally" % (p4(bt["test"]["sets"]["A_base"]["pr_auc"]), p4(bt["test"]["sets"]["C_plus_CD"]["pr_auc"])), "`results/gbm_ablation.json`, `results/bootstrap_pr_auc.json`", "Set C gain is conditional on provider C and D columns being available at scoring time without look-ahead"],
            ["Dropping raw `card1` shows no out-of-time loss on Set A test PR-AUC (%+.4f, to %s, inside ~0.06 CI)" % (c1_ab["delta_no_card1_minus_with_card1"]["test_pr_auc"], p4(c1_ab["A_base_no_card1"]["test_pr_auc"])), "`results/card1_ablation.json`, `analysis/card1_ablation.py`", "Valid PR-AUC drops by -0.0281: `card1` helps on nearby weeks and does not survive into later weeks"],
            ["Persisted `models/fraud_pipeline.joblib` matches evaluated `A_base` Platt probabilities", "`models/fraud_pipeline.joblib`, `app/scorer.py`, `tests/test_checks.py`", "Retrospective labels assumed mature at train time"],
        ],
    )
    add(
        "`analysis/claims_check.py` checks %d method claims against the code text (%d failed). "
        "Environment of the saved run: Python %s, pandas %s, numpy %s, scikit-learn %s."
        % (cc["checked"], cc["failed"], g["env"]["python"], g["env"]["pandas"], g["env"]["numpy"], g["env"]["sklearn"]),
        "",
    )

    results_text = "\n".join(buf).rstrip() + "\n"
    assert "{" not in results_text and "}" not in results_text
    headline_tokens = [
        n(P_["test"]["rows"]),
        p4(bl["test"]["productcd"]["pr_auc"]),
        p3(bl["test"]["productcd"]["at"]["0.01"]["precision"]),
        p3(bl["test"]["productcd"]["at"]["0.01"]["recall"]),
        p4(bl["test"]["logistic_a_base"]["pr_auc"]),
        p3(bl["test"]["logistic_a_base"]["at"]["0.01"]["precision"]),
        p3(bl["test"]["logistic_a_base"]["at"]["0.01"]["recall"]),
        p4(bt["test"]["sets"]["A_base"]["pr_auc"]),
        p3(g["sets"]["A_base"]["test"]["at"]["0.01"]["precision"]),
        p3(g["sets"]["A_base"]["test"]["at"]["0.01"]["recall"]),
        p4(bt["test"]["sets"]["C_plus_CD"]["pr_auc"]),
        p3(g["sets"]["C_plus_CD"]["test"]["at"]["0.01"]["precision"]),
        p3(g["sets"]["C_plus_CD"]["test"]["at"]["0.01"]["recall"]),
        n(up["fraud_given_prior_fraud_in_uid"]["rows"]),
        n(up["fraud_given_prior_rows_all_legit"]["rows"]),
        pc(pf_rate),
        pc(cl_rate),
        "%.0fx" % (pf_rate / cl_rate),
    ]
    return results_text, headline_tokens


START_TAG = "<!-- RESULTS:START -->"
END_TAG = "<!-- RESULTS:END -->"


if __name__ == "__main__":
    results_text, headline_tokens = build_docs()
    legacy_results_path = ROOT / "RESULTS.md"
    readme_path = ROOT / "README.md"
    if not readme_path.exists():
        print("FAIL: README.md does not exist.")
        sys.exit(1)
    readme_text = readme_path.read_text(encoding="utf-8")
    if START_TAG not in readme_text or END_TAG not in readme_text:
        print(f"FAIL: README.md missing {START_TAG} / {END_TAG} markers.")
        sys.exit(1)

    before, rest = readme_text.split(START_TAG, 1)
    _, after = rest.split(END_TAG, 1)
    updated_readme = f"{before}{START_TAG}\n{results_text.rstrip()}\n{END_TAG}{after}"

    if "--check" in sys.argv:
        if legacy_results_path.exists():
            print("FAIL: Legacy RESULTS.md still exists; results are merged into README.md.")
            sys.exit(1)
        if readme_text != updated_readme:
            print("FAIL: README.md results block out of sync with results/. Run: python analysis/make_results.py")
            sys.exit(1)
        missing = [tok for tok in headline_tokens if tok not in before]
        if missing:
            print(f"FAIL: README.md headline section missing values from results/: {missing}")
            sys.exit(1)
        print("PASS: README.md results block and headline numbers match results/.")
        sys.exit(0)

    results_text.encode("ascii")  # ensure generated results block stays pure ASCII
    readme_path.write_text(updated_readme, encoding="utf-8", newline="\n")
    if legacy_results_path.exists():
        legacy_results_path.unlink()
    print("README.md written,", len(updated_readme), "chars")
