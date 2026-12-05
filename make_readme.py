# make_readme.py - builds README.md from saved results; no number is typed by hand
import json
import pandas as pd
import run_all

def J(p):
    return json.load(open("results/" + p, encoding="utf-8"))

au, sp, bl = J("data_audit.json"), J("split.json"), J("baselines.json")
g, g5, bt = J("gbm_ablation.json"), J("gbm_ablation_lr005_it1500.json"), J("bootstrap_pr_auc.json")
cb, cv, dr = J("calibration.json"), J("cost_view.json"), J("drift.json")
ct, cp, up = J("causal_test.json"), J("causal_psi.json"), J("uid_probe.json")
kp, cc = J("feature_keep.json"), J("claims_check.json")
fs = pd.read_csv("results/feature_screen.csv")
wk = pd.read_csv("results/drift_by_week.csv")
dec = pd.read_csv("results/feature_decisions.csv")

n = lambda x: "{:,}".format(int(round(x)))
p4 = lambda x: "%.4f" % x
p3 = lambda x: "%.3f" % x
pc = lambda x: "%.2f%%" % (100 * x)
pc1 = lambda x: "%.1f%%" % (100 * x)
ci = lambda lo, hi: "[%.3f, %.3f]" % (lo, hi)
NAMES = [("A_base", "A: base columns"), ("B_causal", "B: A + causal entity features"),
         ("C_plus_CD", "C: B + C and D columns"), ("D_plus_V", "D: C + V columns (sensitivity)")]
RATES = ["0.005", "0.01", "0.02"]
L = []
def add(*xs):
    L.extend(xs)
def table(head, rows):
    add("| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|")
    for r in rows:
        add("| " + " | ".join(str(x) for x in r) + " |")
    add("")

P_ = sp["primary"]
add("# Card fraud alerts on IEEE-CIS: time split, PR-AUC, entity-safe features", "",
    "Ranks card transactions by fraud risk and evaluates on later weeks than it trains on. Primary metric is PR-AUC; "
    "alert quality is shown as precision and recall at fixed alert rates, plus an expected-cost view. "
    "Every number below is generated from files in `results/` by `make_readme.py`.", "")
add("**Headline (test weeks %d-%d).** Base columns (set A) reach PR-AUC %s [%s] against %s for a ProductCD-only rate and %s for no skill. Adding the causal entity features (set B) has no supported effect (difference %s, 95%% CI %s). Adding the C and D columns (set C) lifts PR-AUC to %s, a gain supported by the bootstrap but conditional on those columns being available at scoring time; at a 1%% alert rate set C flags %s precision and %s recall. Details and caveats follow." % (P_["test"]["weeks"][0], P_["test"]["weeks"][1], p4(bt["test"]["sets"]["A_base"]["pr_auc"]), "%.3f-%.3f" % (bt["test"]["sets"]["A_base"]["lo"], bt["test"]["sets"]["A_base"]["hi"]), p4(bl["test"]["productcd"]["pr_auc"]), p4(sp["primary"]["test"]["rate"]), p4(bt["test"]["diffs"]["B_causal minus A_base"]["point"]), ci(bt["test"]["diffs"]["B_causal minus A_base"]["lo"], bt["test"]["diffs"]["B_causal minus A_base"]["hi"]), p4(bt["test"]["sets"]["C_plus_CD"]["pr_auc"]), p3(g["sets"]["C_plus_CD"]["test"]["at"]["0.01"]["precision"]), p3(g["sets"]["C_plus_CD"]["test"]["at"]["0.01"]["recall"])), "")
add("## Data", "",
    "Source: https://www.kaggle.com/c/ieee-fraud-detection/data . Competition data cannot be redistributed, so none is shipped: "
    "put `train_transaction.csv` and `train_identity.csv` in `data/` (git-ignored).", "",
    "- %s transactions, %s frauds (%s). Identity table covers %s of transactions." % (n(au["rows"]), n(au["frauds"]), pc(au["fraud_rate"]), pc1(au["identity_cover"])),
    "- **Data date range:** TransactionDT spans days %.1f to %.1f from an unknown reference; there is no calendar date. Rows are time-sorted (%s); duplicate TransactionIDs: %s." % (au["dt_days_min"], au["dt_days_max"], "yes" if au["sorted_by_time"] else "no", au["dup_transaction_id"]),
    "- Competition test files are unlabelled, so all evaluation happens inside the labelled days.", "")
add("## Split", "")
table(["split", "weeks", "days", "rows", "frauds", "fraud rate"],
      [[k, "%d-%d" % tuple(P_[k]["weeks"]), "%.0f-%.0f" % (P_[k]["day_min"], P_[k]["day_max"]), n(P_[k]["rows"]), n(P_[k]["frauds"]), pc(P_[k]["rate"])] for k in ("train", "valid", "test")])
add("Week = TransactionDT // 7 days; no gap week. Train starts at week %d because weeks 0-%d look like a different mix (`results/week_mix.csv`): "
    "fraud rate outside ProductCD W is %s in weeks 0-%d and %s from week %d. The cause is not established. "
    "A variant that trains on weeks %d-%d (%s rows) is defined in `split.json` but has not been run." % (P_["train"]["weeks"][0], P_["train"]["weeks"][0] - 1, pc(sp["nonW_fraud_rate_w0_3"]), P_["train"]["weeks"][0] - 1, pc(sp["nonW_fraud_rate_w4_26"]), P_["train"]["weeks"][0], sp["sensitivity_train_w0_17"]["weeks"][0], sp["sensitivity_train_w0_17"]["weeks"][1], n(sp["sensitivity_train_w0_17"]["rows"])), "")
add("### Labels", "",
    "The competition host's Kaggle post (discussion 101203) describes the label as chargeback-based, with later transactions linked to a reported account, email or billing address also marked fraud, and a transaction counted legitimate only if nothing is reported within 120 days. "
    "Assumption, not verified: labels are mature at train time. The weekly fraud rate shows no fall at the end of the window, and the labelling date is unknown. "
    "An approximate entity key (exploratory, `uid_probe.py`) shows the fraud rate is %s on %s rows whose entity already had a fraud, against %s on %s rows whose entity had earlier rows that were all legitimate. "
    "No feature uses a prior fraud label." % (pc(up["fraud_given_prior_fraud_in_uid"]["rate"]), n(up["fraud_given_prior_fraud_in_uid"]["rows"]), pc(up["fraud_given_prior_rows_all_legit"]["rate"]), n(up["fraud_given_prior_rows_all_legit"]["rows"])), "")
bad = fs[fs["col"].isin(kp["dropped_psi"])]
add("## Features", "",
    "%d columns screened for train-to-test PSI (10 train-decile bins, missing as its own bin). Rule: drop above %.2f. Dropped: %s. %d columns kept; the %d V columns are excluded from the primary models because they are Vesta-engineered and their use of later rows is undocumented. "
    "TransactionID and raw TransactionDT are not features." % (len(fs), kp["psi_limit"], ", ".join("%s (PSI %s)" % (r.col, p3(r.psi_tr_te)) for r in bad.itertuples()), len(kp["keep"]), len(kp["sensitivity_v"])), "")
add("Entity features (`features.causal_features`): count of earlier rows, seconds since the previous row, and amount over the earlier mean, on `card1` and on `card1`+`addr1`, label-free and from strictly earlier rows. "
    "Truncate-and-compare test at %d cut points: %d mismatches across %d features; a deliberately leaky control shows %s mismatches. "
    "Train-to-test PSI of `card_n_prior` is %s and of `ca_n_prior` is %s (counts grow with time)." % (len(ct["cuts"]), sum(ct["mismatches_per_feature"].values()), len(ct["mismatches_per_feature"]), n(ct["leaky_control_mismatches"]), p3(cp["psi"]["card_n_prior"]["tr_te"]), p3(cp["psi"]["ca_n_prior"]["tr_te"])), "")
add("Feature decisions table (`results/feature_decisions.csv`):", "")
table(list(dec.columns), dec.values.tolist())
add("## Results", "",
    "Model: sklearn HistGradientBoostingClassifier, learning rate %s, up to %d iterations, iteration chosen on valid, fit on train only, seed %d. Intervals: %d resamples of `card1` clusters, 95%% percentile, seed %d." % (g["params"]["learning_rate"], g["params"]["max_iter"], g["env"]["seed"], bt["resamples"], bt["seed"]), "")
rows = [["no-skill (prevalence)", p4(sp["primary"]["valid"]["rate"]), "", p4(sp["primary"]["test"]["rate"]), ""],
        ["ProductCD rate", p4(bl["valid"]["productcd"]["pr_auc"]), "n/a", p4(bl["test"]["productcd"]["pr_auc"]), "n/a"],
        ["amount bins", p4(bl["valid"]["amount_bins"]["pr_auc"]), "n/a", p4(bl["test"]["amount_bins"]["pr_auc"]), "n/a"]]
for k, lab in NAMES:
    rows.append([lab, p4(bt["valid"]["sets"][k]["pr_auc"]), ci(bt["valid"]["sets"][k]["lo"], bt["valid"]["sets"][k]["hi"]),
                 p4(bt["test"]["sets"][k]["pr_auc"]), ci(bt["test"]["sets"][k]["lo"], bt["test"]["sets"][k]["hi"])])
table(["model", "valid PR-AUC", "valid 95% CI", "test PR-AUC", "test 95% CI"], rows)
add("Precision / recall on test at fixed alert rates (share of all test transactions flagged). Recall at k is at most k over the number of frauds.", "")
rows = []
for lab, at in [("ProductCD rate", bl["test"]["productcd"]["at"]), ("amount bins", bl["test"]["amount_bins"]["at"])] + [(l, g["sets"][k]["test"]["at"]) for k, l in NAMES]:
    rows.append([lab] + ["%s / %s" % (p3(at[r]["precision"]), p3(at[r]["recall"])) for r in RATES])
table(["model"] + ["alert rate %s (k=%s)" % (pc1(float(r)), n(g["sets"]["A_base"]["test"]["at"][r]["k"])) for r in RATES], rows)
add("### Differences (signed, cluster bootstrap)", "")
rows = []
for s in ("valid", "test"):
    for k, v in bt[s]["diffs"].items():
        rows.append([s, k, p4(v["point"]), ci(v["lo"], v["hi"]), "yes" if v["supported"] else "no"])
table(["split", "difference in PR-AUC", "point", "95% CI", "interval excludes 0"], rows)
add("Adding C and D columns (set C minus B) is supported on both splits; this is conditional on those columns being computable at scoring time. The causal entity features (B minus A) have no supported effect.", "")
add("### Sensitivity to boosting settings", "")
rows = []
for k, lab in NAMES:
    rows.append([lab, "%s (iter %d)" % (p4(g["sets"][k]["test"]["pr_auc"]), g["sets"][k]["best_iter"]), "%s (iter %d)" % (p4(g5["sets"][k]["test"]["pr_auc"]), g5["sets"][k]["best_iter"])])
table(["model", "test PR-AUC, lr %s cap %d" % (g["params"]["learning_rate"], g["params"]["max_iter"]), "test PR-AUC, lr %s cap %d" % (g5["params"]["learning_rate"], g5["params"]["max_iter"])], rows)
add("An iteration equal to the cap means the model was still improving. The ordering of A and B changes between the two settings.", "")
add("## Calibration", "",
    "Platt and isotonic fit on valid, scored on test (test prevalence %s)." % pc(cb["test_prevalence"]), "")
rows = []
for nm in ("A_base", "C_plus_CD"):
    for m in ("raw", "platt", "isotonic"):
        o = cb["sets"][nm][m]
        rows.append([nm, m, "%.5f" % o["brier"], "%.5f" % o["logloss"], "%.5f" % o["ece"], p4(o["mean_pred"]), p4(o["pr_auc"])])
table(["model", "scores", "Brier", "log loss", "ECE", "mean prediction", "PR-AUC"], rows)
sup = sum(1 for nm in cb["sets"] for v in cb["sets"][nm]["diffs"].values() if v["supported"])
add("Brier differences between raw and calibrated scores with a supported effect: %d of %d. Isotonic lowers PR-AUC through ties; Platt keeps the ranking." % (sup, sum(len(cb["sets"][nm]["diffs"]) for nm in cb["sets"])), "")
add("## Cost view", "",
    "Rule: %s. Assumptions: %s. Total fraud amount in test: %s. The review cost c is a parameter swept here, not a finding; the currency of TransactionAmt is not documented." % (cv["rule"], cv["assumptions"], n(cv["no_alert_cost_total_fraud_amt"])), "")
rows = []
for c in sorted(cv["c"], key=int):
    a, b = cv["c"][c]["models"]["A_base platt"], cv["c"][c]["models"]["C_plus_CD platt"]
    d = cv["diffs"]["savings C_plus_CD platt minus A_base platt, c=" + c]
    rows.append([c, pc1(a["alert_rate"]), n(a["savings"]), pc1(b["alert_rate"]), n(b["savings"]), pc1(b["pct_of_oracle"]),
                 "%s [%s, %s]" % (n(d["point"]), n(d["lo"]), n(d["hi"])), "yes" if d["supported"] else "no"])
table(["c", "A alert rate", "A savings", "C alert rate", "C savings", "C % of oracle", "C minus A [95% CI]", "excludes 0"], rows)
nraw = [v for k, v in cv["diffs"].items() if "raw" in k]
add("Platt versus raw savings: %d of %d intervals exclude 0. The C minus A difference bundles the causal features with the C and D columns." % (sum(1 for v in nraw if v["supported"]), len(nraw)), "")
add("## Drift", "",
    "Score PSI uses valid as the reference (train scores are in-sample). Only test weeks (%d-%d) carry drift evidence; weeks %d-%d are the reference period." % (P_["test"]["weeks"][0], P_["test"]["weeks"][1], P_["valid"]["weeks"][0], P_["valid"]["weeks"][1]), "")
rows = []
for nm in ("A_base", "C_plus_CD"):
    s = dr["score_psi"][nm]
    rows.append([nm, p4(s["valid_vs_test"])] + [p4(v) for k, v in s.items() if k.startswith("w")])
table(["model", "valid vs test"] + [k for k in dr["score_psi"]["A_base"] if k.startswith("w")], rows)
rows = []
for r in wk.itertuples():
    rows.append([r.week, r.split, n(r.rows), n(r.frauds), pc(r.prev), "%s %s" % (p3(r.A_base_pr_auc), ci(r.A_base_lo, r.A_base_hi)),
                 "%s %s" % (p3(r.C_plus_CD_pr_auc), ci(r.C_plus_CD_lo, r.C_plus_CD_hi)), p3(r.A_base_precision_1pct), p3(r.C_plus_CD_precision_1pct)])
table(["week", "split", "rows", "frauds", "fraud rate", "A PR-AUC (95% CI)", "C PR-AUC (95% CI)", "A precision@1%", "C precision@1%"], rows)
add("Week %d is partial. Per-week intervals resample `card1` clusters within the week (%d resamples)." % (wk["week"].max(), dr["resamples"]), "")
add("## Limitations", "",
    "- Retrospective evaluation: labels are treated as known at train time; a real system would see them months late.",
    "- Label maturity is inferred from the weekly fraud rate, not verified.",
    "- Single model fit on weeks %d-%d, never refreshed; ranking quality varies by week with wide intervals." % tuple(P_["train"]["weeks"]),
    "- C, D and V columns are computed by the data provider; whether they use rows after the transaction is undocumented and the probe was inconclusive. Headline claims therefore separate sets A and B from C.",
    "- Raw `card1` is a feature, so part of the lift can be card memorisation.",
    "- The entity key in `uid_probe.py` is approximate and exploratory; entity features use `card1` and `card1`+`addr1` only.",
    "- Bootstrap clusters are `card1` values; one real entity can span several, so intervals may be somewhat narrow.",
    "- One seed. The wider training variant has not been run. No scoring API is built.", "")
add("## Reproduce", "",
    "```", "python run_all.py          # reruns every script in order (runtime is dominated by gbm.py and varied several-fold between runs on one machine), then checks %d frozen values" % len(run_all.CHECKS),
    "python run_all.py --check  # checks the saved files only (seconds)", "```", "",
    "`claims_check.py` checks %d method claims against the code text (%d failed). Tolerance on PR-AUC is 5e-4; timings vary between runs. "
    "Environment of the saved run: Python %s, pandas %s, numpy %s, scikit-learn %s." % (cc["checked"], cc["failed"], g["env"]["python"], g["env"]["pandas"], g["env"]["numpy"], g["env"]["sklearn"]), "")
text = "\n".join(L) + "\n"
assert "{" not in text and "}" not in text
open("README.md", "w", encoding="ascii", newline="\n").write(text)
print("README.md written,", len(text), "chars")
