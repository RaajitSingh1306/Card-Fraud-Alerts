"""Rerun every pipeline script in order and verify frozen numbers against saved artifacts.

Usage:
    python run_all.py --check   # assert frozen numbers against saved files only (seconds)
    python run_all.py           # rerun everything (about 25-30 min, foreground), then check
"""
import json
import os
import subprocess
import sys
import time

import pandas as pd

SCRIPTS = [
    "analysis/audit.py",
    "src/01_make_split.py",
    "src/04_baselines.py",
    "src/02_feature_screen.py",
    "src/03_feature_decisions.py",
    "analysis/causal_test.py",
    "analysis/causal_psi.py",
    "analysis/uid_probe.py",
    "src/05_gbm.py",
    "analysis/bootstrap.py",
    "src/06_calibration.py",
    "src/07_cost.py",
    "analysis/drift.py",
    "analysis/claims_check.py",
    ["app/rules_case_review.py", "--eval"],
    "app/export_excel_queue.py",
    "analysis/make_results.py",
]
TOL_PR = 5e-4
RESULTS_DIR = "results/"
_cache = {}


def load_json(path):
    if path not in _cache:
        _cache[path] = json.load(open(path, encoding="utf-8"))
    return _cache[path]


def load_csv(path):
    if path not in _cache:
        _cache[path] = pd.read_csv(path)
    return _cache[path]


def load_result_json(filename):
    return load_json(RESULTS_DIR + filename)


def weekly_value(col, week):
    drift_df = load_csv(RESULTS_DIR + "drift_by_week.csv")
    return float(drift_df.loc[drift_df["week"] == week, col].iloc[0])


CHECKS = []


def add(label, getter, expected, tol=0.0):
    CHECKS.append((label, getter, expected, tol))


# data audit and split
add("audit rows", lambda: load_result_json("data_audit.json")["rows"], 590540)
add("audit frauds", lambda: load_result_json("data_audit.json")["frauds"], 20663)
add(
    "audit mismatches vs brief",
    lambda: sum(1 for check in load_result_json("data_audit.json")["checks"] if not check["match"]),
    0,
)
for split_name, expected in (("train", 307791), ("valid", 77090), ("test", 82325)):
    add(
        "split %s rows" % split_name,
        lambda split_name=split_name: load_result_json("split.json")["primary"][split_name]["rows"],
        expected,
    )
for split_name, expected in (("train", 12186), ("valid", 2645), ("test", 2868)):
    add(
        "split %s frauds" % split_name,
        lambda split_name=split_name: load_result_json("split.json")["primary"][split_name]["frauds"],
        expected,
    )
add("nonW fraud rate w0-3", lambda: load_result_json("split.json")["nonW_fraud_rate_w0_3"], 0.0305, 1e-4)
add("nonW fraud rate w4-26", lambda: load_result_json("split.json")["nonW_fraud_rate_w4_26"], 0.106, 1e-4)
add("TransactionID Spearman vs DT", lambda: load_result_json("split.json")["transactionid_spearman_vs_dt"], 1.0)

# baselines
for split_name, name, expected in (
    ("valid", "productcd", 0.0771),
    ("valid", "amount_bins", 0.0493),
    ("test", "productcd", 0.0868),
    ("test", "amount_bins", 0.0542),
):
    add(
        "baseline %s %s PR-AUC" % (split_name, name),
        lambda split_name=split_name, name=name: load_result_json("baselines.json")[split_name][name]["pr_auc"],
        expected,
        TOL_PR,
    )

# feature screen and decisions (validation-only PSI rule: zero test peek)
add("screen columns", lambda: len(load_csv(RESULTS_DIR + "feature_screen.csv")), 431)
add(
    "screen PSI_tr_va>0.25 columns",
    lambda: sorted(load_csv(RESULTS_DIR + "feature_screen.csv").query("psi_tr_va > 0.25")["col"].tolist()),
    ["id_13", "id_31"],
)
add(
    "id_31 PSI train-valid",
    lambda: float(load_csv(RESULTS_DIR + "feature_screen.csv").set_index("col").loc["id_31", "psi_tr_va"]),
    0.3609,
    TOL_PR,
)
add(
    "id_13 PSI train-valid",
    lambda: float(load_csv(RESULTS_DIR + "feature_screen.csv").set_index("col").loc["id_13", "psi_tr_va"]),
    0.3065,
    TOL_PR,
)
add("feature_keep screen_metric", lambda: load_result_json("feature_keep.json")["screen_metric"], "psi_tr_va")
add("keep columns", lambda: len(load_result_json("feature_keep.json")["keep"]), 90)
add("V sensitivity columns", lambda: len(load_result_json("feature_keep.json")["sensitivity_v"]), 339)
add("PSI-dropped columns", lambda: load_result_json("feature_keep.json")["dropped_psi"], ["id_13", "id_31"])
add("decision table rows", lambda: len(load_csv(RESULTS_DIR + "feature_decisions.csv")), 11)

# causal features
add("causal test pass", lambda: load_result_json("causal_test.json")["pass"], True)
add(
    "causal mismatches total",
    lambda: sum(load_result_json("causal_test.json")["mismatches_per_feature"].values()),
    0,
)
add("leaky control mismatches", lambda: load_result_json("causal_test.json")["leaky_control_mismatches"], 5660515)
add(
    "card_n_prior PSI train-test",
    lambda: load_result_json("causal_psi.json")["psi"]["card_n_prior"]["tr_te"],
    0.142,
    TOL_PR,
)
add(
    "ca_n_prior PSI train-test",
    lambda: load_result_json("causal_psi.json")["psi"]["ca_n_prior"]["tr_te"],
    0.1237,
    TOL_PR,
)

# entity probe (exploratory)
add("probe uids", lambda: load_result_json("uid_probe.json")["uids"], 199070)
add(
    "probe rows prior fraud",
    lambda: load_result_json("uid_probe.json")["fraud_given_prior_fraud_in_uid"]["rows"],
    12220,
)
add(
    "probe rate prior fraud",
    lambda: load_result_json("uid_probe.json")["fraud_given_prior_fraud_in_uid"]["rate"],
    0.6604,
    1e-4,
)
add(
    "probe rows prior all legit",
    lambda: load_result_json("uid_probe.json")["fraud_given_prior_rows_all_legit"]["rows"],
    312456,
)
add(
    "probe rate prior all legit",
    lambda: load_result_json("uid_probe.json")["fraud_given_prior_rows_all_legit"]["rate"],
    0.0025,
    1e-4,
)
add(
    "probe rows first row",
    lambda: load_result_json("uid_probe.json")["fraud_given_first_row_of_uid"]["rows"],
    264595,
)
add(
    "probe rate first row",
    lambda: load_result_json("uid_probe.json")["fraud_given_first_row_of_uid"]["rate"],
    0.0445,
    1e-4,
)

# gradient boosting, frozen config
add("gbm learning_rate", lambda: load_result_json("gbm_ablation.json")["params"]["learning_rate"], 0.1)
add("gbm max_iter", lambda: load_result_json("gbm_ablation.json")["params"]["max_iter"], 1500)
for name, valid_pr, test_pr, best_iter, precision_1pct in (
    ("A_base", 0.4585, 0.3164, 1500, 0.644),
    ("B_causal", 0.4324, 0.3168, 1475, 0.6197),
    ("C_plus_CD", 0.5912, 0.5067, 1450, 0.8457),
    ("D_plus_V", 0.611, 0.534, 1500, 0.8736),
):
    add(
        "%s valid PR-AUC" % name,
        lambda name=name: load_result_json("gbm_ablation.json")["sets"][name]["valid"]["pr_auc"],
        valid_pr,
        TOL_PR,
    )
    add(
        "%s test PR-AUC" % name,
        lambda name=name: load_result_json("gbm_ablation.json")["sets"][name]["test"]["pr_auc"],
        test_pr,
        TOL_PR,
    )
    add(
        "%s best_iter" % name,
        lambda name=name: load_result_json("gbm_ablation.json")["sets"][name]["best_iter"],
        best_iter,
    )
    add(
        "%s test precision@1%%" % name,
        lambda name=name: load_result_json("gbm_ablation.json")["sets"][name]["test"]["at"]["0.01"]["precision"],
        precision_1pct,
        TOL_PR,
    )

# sensitivity w0-17 ablation & persisted production bundle
for name, valid_pr, test_pr in (
    ("A_base", 0.4474, 0.3529),
    ("B_causal", 0.437, 0.3475),
    ("C_plus_CD", 0.5894, 0.5184),
):
    add(
        "sens_w0_17 %s valid PR-AUC" % name,
        lambda name=name: load_result_json("gbm_ablation.json")["sensitivity_w0_17"][name]["valid"]["pr_auc"],
        valid_pr,
        TOL_PR,
    )
    add(
        "sens_w0_17 %s test PR-AUC" % name,
        lambda name=name: load_result_json("gbm_ablation.json")["sensitivity_w0_17"][name]["test"]["pr_auc"],
        test_pr,
        TOL_PR,
    )
add("persisted fraud_pipeline.joblib exists", lambda: os.path.isfile("models/fraud_pipeline.joblib"), True)

# bootstrap of PR-AUC differences
BOOTSTRAP_EXPECTED = {
    "valid": {
        "B_causal minus A_base": (-0.026, True),
        "C_plus_CD minus B_causal": (0.1588, True),
        "D_plus_V minus C_plus_CD": (0.0198, True),
    },
    "test": {
        "B_causal minus A_base": (0.0004, False),
        "C_plus_CD minus B_causal": (0.1899, True),
        "D_plus_V minus C_plus_CD": (0.0273, True),
    },
}
for split_name, expected_diffs in BOOTSTRAP_EXPECTED.items():
    for key, (point_est, supported) in expected_diffs.items():
        add(
            "boot %s %s point" % (split_name, key),
            lambda split_name=split_name, key=key: load_result_json("bootstrap_pr_auc.json")[split_name]["diffs"][key]["point"],
            point_est,
            TOL_PR,
        )
        add(
            "boot %s %s supported" % (split_name, key),
            lambda split_name=split_name, key=key: load_result_json("bootstrap_pr_auc.json")[split_name]["diffs"][key]["supported"],
            supported,
        )

# calibration
for name, brier_vals, supported_count in (
    ("A_base", (0.02843, 0.02855, 0.0288), 0),
    ("C_plus_CD", (0.02348, 0.02296, 0.02306), 2),
):
    for method, expected in zip(("raw", "platt", "isotonic"), brier_vals):
        add(
            "calib %s %s Brier" % (name, method),
            lambda name=name, method=method: load_result_json("calibration.json")["sets"][name][method]["brier"],
            expected,
            6e-5,
        )
    add(
        "calib %s platt PR-AUC equals raw" % name,
        lambda name=name: load_result_json("calibration.json")["sets"][name]["platt_pr_auc_matches_raw"],
        True,
    )
    add(
        "calib %s supported Brier diffs" % name,
        lambda name=name: sum(
            1 for val in load_result_json("calibration.json")["sets"][name]["diffs"].values() if val["supported"]
        ),
        supported_count,
    )

# cost view
for cost, c_savings, a_savings in (
    ("1", 391803.23, 380456.37),
    ("2", 367709.32, 343078.23),
    ("5", 319616.74, 284698.58),
    ("10", 262666.02, 215372.53),
):
    add(
        "cost c=%s C platt savings" % cost,
        lambda cost=cost: load_result_json("cost_view.json")["c"][cost]["models"]["C_plus_CD platt"]["savings"],
        c_savings,
        0.5,
    )
    add(
        "cost c=%s A platt savings" % cost,
        lambda cost=cost: load_result_json("cost_view.json")["c"][cost]["models"]["A_base platt"]["savings"],
        a_savings,
        0.5,
    )
    add(
        "cost c=%s C minus A supported" % cost,
        lambda cost=cost: load_result_json("cost_view.json")["diffs"]["savings C_plus_CD platt minus A_base platt, c=" + cost]["supported"],
        True,
    )
add(
    "cost platt-vs-raw supported (of 8)",
    lambda: sum(
        1 for key, val in load_result_json("cost_view.json")["diffs"].items() if "raw" in key and val["supported"]
    ),
    7,
)

# drift
add("score PSI A valid-test", lambda: load_result_json("drift.json")["score_psi"]["A_base"]["valid_vs_test"], 0.0051, TOL_PR)
add("score PSI C valid-test", lambda: load_result_json("drift.json")["score_psi"]["C_plus_CD"]["valid_vs_test"], 0.0017, TOL_PR)
add(
    "score PSI max weekly A",
    lambda: max(val for key, val in load_result_json("drift.json")["score_psi"]["A_base"].items() if key.startswith("w")),
    0.028,
    TOL_PR,
)
add("w26 rows", lambda: int(weekly_value("rows", 26)), 2754)
add("w26 frauds", lambda: int(weekly_value("frauds", 26)), 119)
add("A w24 PR-AUC", lambda: weekly_value("A_base_pr_auc", 24), 0.2667, TOL_PR)
add("C w18 PR-AUC", lambda: weekly_value("C_plus_CD_pr_auc", 18), 0.6633, TOL_PR)
for week, expected in ((22, 0.8696), (23, 0.799), (24, 0.8317), (25, 0.8757), (26, 0.8929)):
    add(
        "C w%d precision@1%%" % week,
        lambda week=week: weekly_value("C_plus_CD_precision_1pct", week),
        expected,
        TOL_PR,
    )
# rules evaluation & unified queue ranking (selected on validation)
add("rules R1 min_amt tuned", lambda: load_result_json("rules_eval.json")["tuned_params"]["R1"]["min_amt"], 200.0)
add(
    "rules queue_ranking selected",
    lambda: load_result_json("rules_eval.json")["queue_ranking_selection"]["selected_ranking"],
    "p_only",
)
add(
    "rules queue test 1% precision",
    lambda: load_result_json("rules_eval.json")["daily_capped_queue"]["0.01"]["precision"],
    0.3653,
    TOL_PR,
)
add(
    "rules queue test 1% fraud amt",
    lambda: load_result_json("rules_eval.json")["daily_capped_queue"]["0.01"]["fraud_amt_caught"],
    115718.09,
    0.5,
)
add(
    "rules queue current 1% precision",
    lambda: load_result_json("rules_eval.json")["queue_ranking_test_comparison_1pct"]["current"]["precision"],
    0.2148,
    TOL_PR,
)
add(
    "README matches results JSON",
    lambda: subprocess.run([sys.executable, "analysis/make_results.py", "--check"], capture_output=True).returncode,
    0,
)


def run_check():
    num_failures = 0
    print("%-6s %-46s %-12s %s" % ("RESULT", "check", "expected", "actual"))
    for label, getter, expected, tol in CHECKS:
        try:
            actual = getter()
            ok = (abs(actual - expected) <= tol) if (isinstance(expected, float) and tol > 0) else (actual == expected)
        except Exception as exc:
            actual, ok = "ERR " + type(exc).__name__, False
        num_failures += not ok
        print("%-6s %-46s %-12s %s" % ("PASS" if ok else "FAIL", label[:46], str(expected)[:12], str(actual)[:40]))
    print("%d checks, %d FAIL" % (len(CHECKS), num_failures))
    return num_failures


if __name__ == "__main__":
    full = "--check" not in sys.argv
    if full:
        start_all = time.time()
        for script in SCRIPTS:
            cmd = [sys.executable, *script] if isinstance(script, (list, tuple)) else [sys.executable, script]
            label = " ".join(script) if isinstance(script, (list, tuple)) else script
            start_script = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            print("%-34s %s %4d s" % (label, "ok" if proc.returncode == 0 else "FAILED", time.time() - start_script), flush=True)
            if proc.returncode != 0:
                print(proc.stderr[-2000:])
                sys.exit(2)
        print("rerun total %d s" % (time.time() - start_all))
        _cache.clear()
    num_failures = run_check()
    if full:
        print("results files changed vs HEAD (empty means byte-identical):")
        print(subprocess.run(["git", "status", "--short", "results"], capture_output=True, text=True).stdout)
    sys.exit(1 if num_failures else 0)
