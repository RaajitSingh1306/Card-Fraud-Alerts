# run_all.py - rerun every script in order, then check frozen numbers.
#   python run_all.py --check   assert frozen numbers against saved files only (seconds)
#   python run_all.py           rerun everything (about 25-30 min, foreground), then check
import json, os, subprocess, sys, time
import pandas as pd

SCRIPTS = ["analysis/audit.py", "src/01_make_split.py", "src/04_baselines.py", "src/02_feature_screen.py", "src/03_feature_decisions.py",
           "analysis/causal_test.py", "analysis/causal_psi.py", "analysis/uid_probe.py", "src/05_gbm.py", "analysis/bootstrap.py",
           "src/06_calibration.py", "src/07_cost.py", "analysis/drift.py", "analysis/claims_check.py", "analysis/make_results.py"]
TOL_PR = 5e-4
RD = "results/"
_cache = {}

def J(p):
    if p not in _cache:
        _cache[p] = json.load(open(p, encoding="utf-8"))
    return _cache[p]

def CSV(p):
    if p not in _cache:
        _cache[p] = pd.read_csv(p)
    return _cache[p]

def P(f):
    return J(RD + f)

def wkv(col, week):
    d = CSV(RD + "drift_by_week.csv")
    return float(d.loc[d["week"] == week, col].iloc[0])

CHECKS = []
def add(label, get, exp, tol=0.0):
    CHECKS.append((label, get, exp, tol))

# data audit and split
add("audit rows", lambda: P("data_audit.json")["rows"], 590540)
add("audit frauds", lambda: P("data_audit.json")["frauds"], 20663)
add("audit mismatches vs brief", lambda: sum(1 for c in P("data_audit.json")["checks"] if not c["match"]), 0)
for k, e in (("train", 307791), ("valid", 77090), ("test", 82325)):
    add("split %s rows" % k, lambda k=k: P("split.json")["primary"][k]["rows"], e)
for k, e in (("train", 12186), ("valid", 2645), ("test", 2868)):
    add("split %s frauds" % k, lambda k=k: P("split.json")["primary"][k]["frauds"], e)
add("nonW fraud rate w0-3", lambda: P("split.json")["nonW_fraud_rate_w0_3"], 0.0305, 1e-4)
add("nonW fraud rate w4-26", lambda: P("split.json")["nonW_fraud_rate_w4_26"], 0.106, 1e-4)
add("TransactionID Spearman vs DT", lambda: P("split.json")["transactionid_spearman_vs_dt"], 1.0)

# baselines
for sp, nm, e in (("valid", "productcd", 0.0771), ("valid", "amount_bins", 0.0493),
                  ("test", "productcd", 0.0868), ("test", "amount_bins", 0.0542)):
    add("baseline %s %s PR-AUC" % (sp, nm), lambda sp=sp, nm=nm: P("baselines.json")[sp][nm]["pr_auc"], e, TOL_PR)

# feature screen and decisions (validation-only PSI rule: zero test peek)
add("screen columns", lambda: len(CSV(RD + "feature_screen.csv")), 431)
add("screen PSI_tr_va>0.25 columns", lambda: sorted(CSV(RD + "feature_screen.csv").query("psi_tr_va > 0.25")["col"].tolist()), ["id_13", "id_31"])
add("id_31 PSI train-valid", lambda: float(CSV(RD + "feature_screen.csv").set_index("col").loc["id_31", "psi_tr_va"]), 0.3609, TOL_PR)
add("id_13 PSI train-valid", lambda: float(CSV(RD + "feature_screen.csv").set_index("col").loc["id_13", "psi_tr_va"]), 0.3065, TOL_PR)
add("feature_keep screen_metric", lambda: P("feature_keep.json")["screen_metric"], "psi_tr_va")
add("keep columns", lambda: len(P("feature_keep.json")["keep"]), 90)
add("V sensitivity columns", lambda: len(P("feature_keep.json")["sensitivity_v"]), 339)
add("PSI-dropped columns", lambda: P("feature_keep.json")["dropped_psi"], ["id_13", "id_31"])
add("decision table rows", lambda: len(CSV(RD + "feature_decisions.csv")), 11)

# causal features
add("causal test pass", lambda: P("causal_test.json")["pass"], True)
add("causal mismatches total", lambda: sum(P("causal_test.json")["mismatches_per_feature"].values()), 0)
add("leaky control mismatches", lambda: P("causal_test.json")["leaky_control_mismatches"], 5660515)
add("card_n_prior PSI train-test", lambda: P("causal_psi.json")["psi"]["card_n_prior"]["tr_te"], 0.142, TOL_PR)
add("ca_n_prior PSI train-test", lambda: P("causal_psi.json")["psi"]["ca_n_prior"]["tr_te"], 0.1237, TOL_PR)

# entity probe (exploratory)
add("probe uids", lambda: P("uid_probe.json")["uids"], 199070)
add("probe rows prior fraud", lambda: P("uid_probe.json")["fraud_given_prior_fraud_in_uid"]["rows"], 12220)
add("probe rate prior fraud", lambda: P("uid_probe.json")["fraud_given_prior_fraud_in_uid"]["rate"], 0.6604, 1e-4)
add("probe rows prior all legit", lambda: P("uid_probe.json")["fraud_given_prior_rows_all_legit"]["rows"], 312456)
add("probe rate prior all legit", lambda: P("uid_probe.json")["fraud_given_prior_rows_all_legit"]["rate"], 0.0025, 1e-4)
add("probe rows first row", lambda: P("uid_probe.json")["fraud_given_first_row_of_uid"]["rows"], 264595)
add("probe rate first row", lambda: P("uid_probe.json")["fraud_given_first_row_of_uid"]["rate"], 0.0445, 1e-4)

# gradient boosting, frozen config
add("gbm learning_rate", lambda: P("gbm_ablation.json")["params"]["learning_rate"], 0.1)
add("gbm max_iter", lambda: P("gbm_ablation.json")["params"]["max_iter"], 1500)
for nm, v, t, it, pr in (("A_base", 0.4585, 0.3164, 1500, 0.644), ("B_causal", 0.4324, 0.3168, 1475, 0.6197),
                         ("C_plus_CD", 0.5912, 0.5067, 1450, 0.8457), ("D_plus_V", 0.611, 0.534, 1500, 0.8736)):
    add("%s valid PR-AUC" % nm, lambda nm=nm: P("gbm_ablation.json")["sets"][nm]["valid"]["pr_auc"], v, TOL_PR)
    add("%s test PR-AUC" % nm, lambda nm=nm: P("gbm_ablation.json")["sets"][nm]["test"]["pr_auc"], t, TOL_PR)
    add("%s best_iter" % nm, lambda nm=nm: P("gbm_ablation.json")["sets"][nm]["best_iter"], it)
    add("%s test precision@1%%" % nm, lambda nm=nm: P("gbm_ablation.json")["sets"][nm]["test"]["at"]["0.01"]["precision"], pr, TOL_PR)

# sensitivity w0-17 ablation & persisted production bundle
for nm, v, t in (("A_base", 0.4474, 0.3529), ("B_causal", 0.437, 0.3475), ("C_plus_CD", 0.5894, 0.5184)):
    add("sens_w0_17 %s valid PR-AUC" % nm, lambda nm=nm: P("gbm_ablation.json")["sensitivity_w0_17"][nm]["valid"]["pr_auc"], v, TOL_PR)
    add("sens_w0_17 %s test PR-AUC" % nm, lambda nm=nm: P("gbm_ablation.json")["sensitivity_w0_17"][nm]["test"]["pr_auc"], t, TOL_PR)
add("persisted fraud_pipeline.joblib exists", lambda: os.path.isfile("models/fraud_pipeline.joblib"), True)

# bootstrap of PR-AUC differences
BD = {"valid": {"B_causal minus A_base": (-0.026, True), "C_plus_CD minus B_causal": (0.1588, True), "D_plus_V minus C_plus_CD": (0.0198, True)},
      "test": {"B_causal minus A_base": (0.0004, False), "C_plus_CD minus B_causal": (0.1899, True), "D_plus_V minus C_plus_CD": (0.0273, True)}}
for sp, dd in BD.items():
    for key, (pt, sup) in dd.items():
        add("boot %s %s point" % (sp, key), lambda sp=sp, key=key: P("bootstrap_pr_auc.json")[sp]["diffs"][key]["point"], pt, TOL_PR)
        add("boot %s %s supported" % (sp, key), lambda sp=sp, key=key: P("bootstrap_pr_auc.json")[sp]["diffs"][key]["supported"], sup)

# calibration
for nm, vals, sup_cnt in (("A_base", (0.02843, 0.02855, 0.0288), 0), ("C_plus_CD", (0.02348, 0.02296, 0.02306), 2)):
    for m, e in zip(("raw", "platt", "isotonic"), vals):
        add("calib %s %s Brier" % (nm, m), lambda nm=nm, m=m: P("calibration.json")["sets"][nm][m]["brier"], e, 6e-5)
    add("calib %s platt PR-AUC equals raw" % nm, lambda nm=nm: P("calibration.json")["sets"][nm]["platt_pr_auc_matches_raw"], True)
    add("calib %s supported Brier diffs" % nm, lambda nm=nm: sum(1 for v in P("calibration.json")["sets"][nm]["diffs"].values() if v["supported"]), sup_cnt)

# cost view
for c, ca, aa in (("1", 391803.23, 380456.37), ("2", 367709.32, 343078.23), ("5", 319616.74, 284698.58), ("10", 262666.02, 215372.53)):
    add("cost c=%s C platt savings" % c, lambda c=c: P("cost_view.json")["c"][c]["models"]["C_plus_CD platt"]["savings"], ca, 0.5)
    add("cost c=%s A platt savings" % c, lambda c=c: P("cost_view.json")["c"][c]["models"]["A_base platt"]["savings"], aa, 0.5)
    add("cost c=%s C minus A supported" % c, lambda c=c: P("cost_view.json")["diffs"]["savings C_plus_CD platt minus A_base platt, c=" + c]["supported"], True)
add("cost platt-vs-raw supported (of 8)", lambda: sum(1 for k, v in P("cost_view.json")["diffs"].items() if "raw" in k and v["supported"]), 7)

# drift
add("score PSI A valid-test", lambda: P("drift.json")["score_psi"]["A_base"]["valid_vs_test"], 0.0051, TOL_PR)
add("score PSI C valid-test", lambda: P("drift.json")["score_psi"]["C_plus_CD"]["valid_vs_test"], 0.0017, TOL_PR)
add("score PSI max weekly A", lambda: max(v for k, v in P("drift.json")["score_psi"]["A_base"].items() if k.startswith("w")), 0.028, TOL_PR)
add("w26 rows", lambda: int(wkv("rows", 26)), 2754)
add("w26 frauds", lambda: int(wkv("frauds", 26)), 119)
add("A w24 PR-AUC", lambda: wkv("A_base_pr_auc", 24), 0.2667, TOL_PR)
add("C w18 PR-AUC", lambda: wkv("C_plus_CD_pr_auc", 18), 0.6633, TOL_PR)
for w, e in ((22, 0.8696), (23, 0.799), (24, 0.8317), (25, 0.8757), (26, 0.8929)):
    add("C w%d precision@1%%" % w, lambda w=w: wkv("C_plus_CD_precision_1pct", w), e, TOL_PR)
add("RESULTS/README matches results JSON", lambda: subprocess.run([sys.executable, "analysis/make_results.py", "--check"], capture_output=True).returncode, 0)

def run_check():
    n_fail = 0
    print("%-6s %-46s %-12s %s" % ("RESULT", "check", "expected", "actual"))
    for label, get, exp, tol in CHECKS:
        try:
            act = get()
            ok = (abs(act - exp) <= tol) if (isinstance(exp, float) and tol > 0) else (act == exp)
        except Exception as e:
            act, ok = "ERR " + type(e).__name__, False
        n_fail += (not ok)
        print("%-6s %-46s %-12s %s" % ("PASS" if ok else "FAIL", label[:46], str(exp)[:12], str(act)[:40]))
    print("%d checks, %d FAIL" % (len(CHECKS), n_fail))
    return n_fail

if __name__ == "__main__":
    full = "--check" not in sys.argv
    if full:
        t0 = time.time()
        for s in SCRIPTS:
            t = time.time()
            r = subprocess.run([sys.executable, s], capture_output=True, text=True)
            print("%-22s %s %4d s" % (s, "ok" if r.returncode == 0 else "FAILED", time.time() - t), flush=True)
            if r.returncode != 0:
                print(r.stderr[-2000:])
                sys.exit(2)
        print("rerun total %d s" % (time.time() - t0))
        _cache.clear()
    n = run_check()
    if full:
        print("results files changed vs HEAD (empty means byte-identical):")
        print(subprocess.run(["git", "status", "--short", "results"], capture_output=True, text=True).stdout)
    sys.exit(1 if n else 0)
