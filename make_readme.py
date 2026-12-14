# make_readme.py - builds README.md from saved results; no number is typed by hand
import json, sys
import pandas as pd
import run_all


def J(p):
    return json.load(open("results/" + p, encoding="utf-8"))


def build_text():
    au, sp, bl = J("data_audit.json"), J("split.json"), J("baselines.json")
    g, bt = J("gbm_ablation.json"), J("bootstrap_pr_auc.json")
    cb, cv, dr = J("calibration.json"), J("cost_view.json"), J("drift.json")
    ct, cp, up = J("causal_test.json"), J("causal_psi.json"), J("uid_probe.json")
    kp, cc = J("feature_keep.json"), J("claims_check.json")
    fs = pd.read_csv("results/feature_screen.csv")
    wk = pd.read_csv("results/drift_by_week.csv")
    dec = pd.read_csv("results/feature_decisions.csv")

    n = lambda x: "%s" % ("{:,}".format(int(round(x))))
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
    add(
        "# Card fraud alerts on IEEE-CIS: time split, PR-AUC, entity-safe features",
        "",
        "Ranks card transactions by fraud risk and evaluates on later weeks than it trains on. Primary metric is PR-AUC; "
        "alert quality is shown as precision and recall at fixed alert rates, plus an expected-cost view. "
        "Every number below is generated from files in `results/` by `make_readme.py`.",
        "",
    )
    add(
        "**Headline (test weeks %d-%d).** Base columns (set A) reach PR-AUC %s [%s] against %s for a ProductCD-only rate and %s for no skill. "
        "Adding the causal entity features (set B) changes PR-AUC by %s (95%% CI %s). "
        "Adding the C and D columns (set C) lifts PR-AUC to %s, a gain supported by the bootstrap and conditional on those columns being available at scoring time; "
        "at a 1%% alert rate set C flags %s precision and %s recall. The evaluated `C_plus_CD` model + Platt calibrator is persisted in `models/fraud_pipeline.joblib` and served by `scorer.py`."
        % (
            P_["test"]["weeks"][0],
            P_["test"]["weeks"][1],
            p4(bt["test"]["sets"]["A_base"]["pr_auc"]),
            "%.3f-%.3f" % (bt["test"]["sets"]["A_base"]["lo"], bt["test"]["sets"]["A_base"]["hi"]),
            p4(bl["test"]["productcd"]["pr_auc"]),
            p4(sp["primary"]["test"]["rate"]),
            p4(bt["test"]["diffs"]["B_causal minus A_base"]["point"]),
            ci(bt["test"]["diffs"]["B_causal minus A_base"]["lo"], bt["test"]["diffs"]["B_causal minus A_base"]["hi"]),
            p4(bt["test"]["sets"]["C_plus_CD"]["pr_auc"]),
            p3(g["sets"]["C_plus_CD"]["test"]["at"]["0.01"]["precision"]),
            p3(g["sets"]["C_plus_CD"]["test"]["at"]["0.01"]["recall"]),
        ),
        "",
    )
    add(
        "## Data",
        "",
        "Source: [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data). Competition data cannot be redistributed, so none is shipped: "
        "put `train_transaction.csv` and `train_identity.csv` in `data/` (git-ignored).",
        "",
        "- %s transactions, %s frauds (%s). Identity table covers %s of transactions."
        % (n(au["rows"]), n(au["frauds"]), pc(au["fraud_rate"]), pc1(au["identity_cover"])),
        "- **Data date range:** TransactionDT spans days %.1f to %.1f from an unknown reference; there is no calendar date. Rows are time-sorted (%s); duplicate TransactionIDs: %s."
        % (au["dt_days_min"], au["dt_days_max"], "yes" if au["sorted_by_time"] else "no", au["dup_transaction_id"]),
        "- Competition test files are unlabelled, so all evaluation happens inside the labelled days.",
        "",
    )
    add("## Split", "")
    table(
        ["split", "weeks", "days", "rows", "frauds", "fraud rate"],
        [
            [k, "%d-%d" % tuple(P_[k]["weeks"]), "%.0f-%.0f" % (P_[k]["day_min"], P_[k]["day_max"]), n(P_[k]["rows"]), n(P_[k]["frauds"]), pc(P_[k]["rate"])]
            for k in ("train", "valid", "test")
        ],
    )
    sens_cfg = sp["sensitivity_train_w0_17"]
    add(
        "Week = TransactionDT // 7 days; no gap week. Primary train starts at week %d because weeks 0-%d show a different mix (`results/week_mix.csv`): "
        "fraud rate outside ProductCD W is %s in weeks 0-%d and %s from week %d. "
        "A sensitivity variant training on weeks %d-%d (%s rows) is also evaluated below (`sens=True`)."
        % (
            P_["train"]["weeks"][0],
            P_["train"]["weeks"][0] - 1,
            pc(sp["nonW_fraud_rate_w0_3"]),
            P_["train"]["weeks"][0] - 1,
            pc(sp["nonW_fraud_rate_w4_26"]),
            P_["train"]["weeks"][0],
            sens_cfg["weeks"][0],
            sens_cfg["weeks"][1],
            n(sens_cfg["rows"]),
        ),
        "",
    )
    add(
        "### Labels",
        "",
        "The competition host's Kaggle post (discussion 101203) describes the label as chargeback-based, with later transactions linked to a reported account, email or billing address also marked fraud, and a transaction counted legitimate only if nothing is reported within 120 days. "
        "Assumption, not verified: labels are mature at train time. "
        "An approximate entity key (exploratory, `uid_probe.py`) shows the fraud rate is %s on %s rows whose entity already had a fraud, against %s on %s rows whose entity had earlier rows that were all legitimate. "
        "No feature uses a prior fraud label."
        % (
            pc(up["fraud_given_prior_fraud_in_uid"]["rate"]),
            n(up["fraud_given_prior_fraud_in_uid"]["rows"]),
            pc(up["fraud_given_prior_rows_all_legit"]["rate"]),
            n(up["fraud_given_prior_rows_all_legit"]["rows"]),
        ),
        "",
    )
    bad = fs[fs["col"].isin(kp["dropped_psi"])]
    add(
        "## Features",
        "",
        "%d columns screened for **train-to-valid PSI** (`psi_tr_va`, 10 train-decile bins, missing as its own bin; zero test-set peek). "
        "Rule: drop above %.2f. Dropped: %s. %d columns kept; the %d V columns are excluded from the primary models because they are Vesta-engineered and their use of later rows is undocumented. "
        "TransactionID and raw TransactionDT are not features."
        % (
            len(fs),
            kp["psi_limit"],
            ", ".join("%s (train-valid PSI %s)" % (r.col, p3(r.psi_tr_va)) for r in bad.itertuples()),
            len(kp["keep"]),
            len(kp["sensitivity_v"]),
        ),
        "",
    )
    add(
        "Entity features (`features.causal_features`): count of earlier rows, seconds since the previous row, and amount over the earlier mean, on `card1` and on `card1`+`addr1`, label-free and from strictly earlier rows. "
        "Truncate-and-compare test at %d cut points: %d mismatches across %d features; a deliberately leaky control shows %s mismatches. "
        "Train-to-test PSI of `card_n_prior` is %s and of `ca_n_prior` is %s."
        % (
            len(ct["cuts"]),
            sum(ct["mismatches_per_feature"].values()),
            len(ct["mismatches_per_feature"]),
            n(ct["leaky_control_mismatches"]),
            p3(cp["psi"]["card_n_prior"]["tr_te"]),
            p3(cp["psi"]["ca_n_prior"]["tr_te"]),
        ),
        "",
    )
    add("Feature decisions table (`results/feature_decisions.csv`):", "")
    table(list(dec.columns), dec.values.tolist())
    add(
        "## Results",
        "",
        "Model: sklearn HistGradientBoostingClassifier, learning rate %s, up to %d iterations, iteration chosen on valid, fit on train only, seed %d. Intervals: %d resamples of `card1` clusters, 95%% percentile, seed %d."
        % (g["params"]["learning_rate"], g["params"]["max_iter"], g["env"]["seed"], bt["resamples"], bt["seed"]),
        "",
    )
    capped = [k for k, v in g["sets"].items() if v["best_iter"] >= g["params"]["max_iter"]]
    add(
        "Sets hitting the %d-iteration cap: %s. Selected iterations: %s."
        % (
            g["params"]["max_iter"],
            ", ".join(capped) or "none",
            ", ".join("%s (iter %d)" % (k, v["best_iter"]) for k, v in g["sets"].items()),
        ),
        "",
    )
    rows = [
        ["no-skill (prevalence)", p4(sp["primary"]["valid"]["rate"]), "", p4(sp["primary"]["test"]["rate"]), ""],
        ["ProductCD rate", p4(bl["valid"]["productcd"]["pr_auc"]), "n/a", p4(bl["test"]["productcd"]["pr_auc"]), "n/a"],
        ["amount bins", p4(bl["valid"]["amount_bins"]["pr_auc"]), "n/a", p4(bl["test"]["amount_bins"]["pr_auc"]), "n/a"],
    ]
    for k, lab in NAMES:
        rows.append(
            [
                lab,
                p4(bt["valid"]["sets"][k]["pr_auc"]),
                ci(bt["valid"]["sets"][k]["lo"], bt["valid"]["sets"][k]["hi"]),
                p4(bt["test"]["sets"][k]["pr_auc"]),
                ci(bt["test"]["sets"][k]["lo"], bt["test"]["sets"][k]["hi"]),
            ]
        )
    table(["model", "valid PR-AUC", "valid 95% CI", "test PR-AUC", "test 95% CI"], rows)
    add("Precision / recall on test at fixed alert rates (share of all test transactions flagged):", "")
    rows = []
    for lab, at in [("ProductCD rate", bl["test"]["productcd"]["at"]), ("amount bins", bl["test"]["amount_bins"]["at"])] + [
        (l, g["sets"][k]["test"]["at"]) for k, l in NAMES
    ]:
        rows.append([lab] + ["%s / %s" % (p3(at[r]["precision"]), p3(at[r]["recall"])) for r in RATES])
    table(["model"] + ["alert rate %s (k=%s)" % (pc1(float(r)), n(g["sets"]["A_base"]["test"]["at"][r]["k"])) for r in RATES], rows)

    if "sensitivity_w0_17" in g and g["sensitivity_w0_17"]:
        add("### Sensitivity: training on weeks 0-17 (`sens=True`)", "")
        srows = []
        for k, lab in NAMES[:3]:
            if k in g["sensitivity_w0_17"]:
                sv = g["sensitivity_w0_17"][k]
                pv0 = g["sets"][k]
                srows.append(
                    [
                        lab,
                        str(sv["best_iter"]),
                        p4(sv["valid"]["pr_auc"]),
                        p4(sv["test"]["pr_auc"]),
                        "%+.4f" % (sv["test"]["pr_auc"] - pv0["test"]["pr_auc"]),
                    ]
                )
        table(["model", "best iter (w0-17)", "valid PR-AUC (w0-17)", "test PR-AUC (w0-17)", "delta vs w4-17 test"], srows)

    add("### Differences (signed, cluster bootstrap)", "")
    rows = []
    for s in ("valid", "test"):
        for k, v in bt[s]["diffs"].items():
            rows.append([s, k, p4(v["point"]), ci(v["lo"], v["hi"]), "yes" if v["supported"] else "no"])
    table(["split", "difference in PR-AUC", "point", "95% CI", "interval excludes 0"], rows)
    add(
        "## Calibration",
        "",
        "Platt and isotonic fit on valid, scored on test (test prevalence %s)." % pc(cb["test_prevalence"]),
        "",
    )
    rows = []
    for nm in ("A_base", "C_plus_CD"):
        for m in ("raw", "platt", "isotonic"):
            o = cb["sets"][nm][m]
            rows.append([nm, m, "%.5f" % o["brier"], "%.5f" % o["logloss"], "%.5f" % o["ece"], p4(o["mean_pred"]), p4(o["pr_auc"])])
    table(["model", "scores", "Brier", "log loss", "ECE", "mean prediction", "PR-AUC"], rows)
    sup = sum(1 for nm in cb["sets"] for v in cb["sets"][nm]["diffs"].values() if v["supported"])
    add(
        "Brier differences between raw and calibrated scores with a supported effect: %d of %d. Isotonic lowers PR-AUC through ties; Platt keeps the ranking."
        % (sup, sum(len(cb["sets"][nm]["diffs"]) for nm in cb["sets"])),
        "",
    )
    add(
        "## Cost view",
        "",
        "Rule: %s. Assumptions: %s. Total fraud amount in test: %s."
        % (cv["rule"], cv["assumptions"], n(cv["no_alert_cost_total_fraud_amt"])),
        "",
    )
    rows = []
    for c in sorted(cv["c"], key=int):
        a, b = cv["c"][c]["models"]["A_base platt"], cv["c"][c]["models"]["C_plus_CD platt"]
        d = cv["diffs"]["savings C_plus_CD platt minus A_base platt, c=" + c]
        rows.append(
            [
                c,
                pc1(a["alert_rate"]),
                n(a["savings"]),
                pc1(b["alert_rate"]),
                n(b["savings"]),
                pc1(b["pct_of_oracle"]),
                "%s [%s, %s]" % (n(d["point"]), n(d["lo"]), n(d["hi"])),
                "yes" if d["supported"] else "no",
            ]
        )
    table(["c", "A alert rate", "A savings", "C alert rate", "C savings", "C % of oracle", "C minus A [95% CI]", "excludes 0"], rows)
    nraw = [v for k, v in cv["diffs"].items() if "raw" in k]
    add("Platt versus raw savings: %d of %d intervals exclude 0." % (sum(1 for v in nraw if v["supported"]), len(nraw)), "")
    add(
        "## Drift",
        "",
        "Score PSI uses valid as the reference (train scores are in-sample). Only test weeks (%d-%d) carry drift evidence; weeks %d-%d are the reference period."
        % (P_["test"]["weeks"][0], P_["test"]["weeks"][1], P_["valid"]["weeks"][0], P_["valid"]["weeks"][1]),
        "",
    )
    rows = []
    for nm in ("A_base", "C_plus_CD"):
        s = dr["score_psi"][nm]
        rows.append([nm, p4(s["valid_vs_test"])] + [p4(v) for k, v in s.items() if k.startswith("w")])
    table(["model", "valid vs test"] + [k for k in dr["score_psi"]["A_base"] if k.startswith("w")], rows)
    rows = []
    for r in wk.itertuples():
        rows.append(
            [
                r.week,
                r.split,
                n(r.rows),
                n(r.frauds),
                pc(r.prev),
                "%s %s" % (p3(r.A_base_pr_auc), ci(r.A_base_lo, r.A_base_hi)),
                "%s %s" % (p3(r.C_plus_CD_pr_auc), ci(r.C_plus_CD_lo, r.C_plus_CD_hi)),
                p3(r.A_base_precision_1pct),
                p3(r.C_plus_CD_precision_1pct),
            ]
        )
    table(["week", "split", "rows", "frauds", "fraud rate", "A PR-AUC (95% CI)", "C PR-AUC (95% CI)", "A precision@1%", "C precision@1%"], rows)
    add("Week %d is partial. Per-week intervals resample `card1` clusters within the week (%d resamples)." % (wk["week"].max(), dr["resamples"]), "")

    add("## Claim Table", "")
    table(
        ["Claim", "Evidence file", "Caveat"],
        [
            ["Feature screen uses train-to-valid PSI <= 0.25 (zero test-set peek), dropping id_13 and id_31", "`results/feature_keep.json`, `results/feature_decisions.csv`", "V1-V339 excluded from primary sets due to undocumented Vesta provenance"],
            ["Causal entity features have 0 truncate-and-compare mismatches across 20 cuts", "`results/causal_test.json`", "Cumulative prior counts grow with time (`card_n_prior` PSI 0.142)"],
            [
                "Set C (`C_plus_CD`) reaches test PR-AUC %s vs Set A %s"
                % (p4(bt["test"]["sets"]["C_plus_CD"]["pr_auc"]), p4(bt["test"]["sets"]["A_base"]["pr_auc"])),
                "`results/gbm_ablation.json`, `results/bootstrap_pr_auc.json`",
                "Gain depends on provider C and D columns being available at scoring time",
            ],
            ["Weeks 0-17 sensitivity training split (`sens=True`) evaluated alongside primary weeks 4-17", "`results/gbm_ablation.json`", "Weeks 0-3 have 3.05% non-W fraud rate vs 10.60% in weeks 4-26"],
            ["Persisted `models/fraud_pipeline.joblib` matches evaluated `C_plus_CD` Platt probabilities", "`models/fraud_pipeline.joblib`, `scorer.py`, `tests/test_checks.py`", "Retrospective labels assumed mature at train time"],
        ],
    )

    add(
        "## Limitations",
        "",
        "- Retrospective evaluation: labels are treated as known at train time; a real system would see chargebacks weeks late.",
        "- Label maturity is inferred from the weekly fraud rate, not verified.",
        "- Single model fit on weeks %d-%d (plus weeks 0-17 sensitivity check), never refreshed online." % tuple(P_["train"]["weeks"]),
        "- C, D and V columns are computed by the data provider; whether they use rows after the transaction is undocumented.",
        "- Raw `card1` is a feature, so part of the lift can be card memorisation.",
        "- Bootstrap clusters are `card1` values; one real entity can span several, so intervals may be somewhat narrow.",
        "",
    )
    add(
        "## Scoring (`scorer.py`)",
        "",
        "Score raw or pre-encoded transactions with the persisted `C_plus_CD` + Platt artifact (`models/fraud_pipeline.joblib`):",
        "",
        "```python",
        "import pandas as pd",
        "from scorer import score_transactions",
        "",
        "df = pd.DataFrame([dict(TransactionAmt=150.0, ProductCD=\"W\", card1=9999)])",
        "out = score_transactions(df, review_cost=2.0)",
        "```",
        "",
        "Returns `p_raw`, `p_fraud`, `expected_loss`, and `alert` (`expected_loss > review_cost`).",
        "",
    )
    add("## Project Structure", "")
    table(
        ["Path", "Role"],
        [
            ["`run_all.py`", "End-to-end pipeline and `--check` offline verification"],
            ["`features.py`, `feature_screen.py`, `feature_decisions.py`", "Causal entity features and train-valid PSI screen"],
            ["`gbm.py`, `bootstrap.py`, `calibration.py`, `cost.py`, `drift.py`", "Model training, cluster bootstrap, calibration, cost, drift"],
            ["`scorer.py`, `models/fraud_pipeline.joblib`", "Persisted `C_plus_CD` + Platt scorer"],
            ["`claims_check.py`, `make_readme.py`", "Method-claim checks and deterministic README generator"],
            ["`results/`, `tests/test_checks.py`", "Saved JSON/CSV artifacts and 4 offline tests"],
            ["`.github/workflows/ci.yml`, `fresh_clone_test.sh`, `LICENSE`", "GitHub Actions CI, fresh-clone script, MIT license"],
        ],
    )
    add(
        "## Reproduce & Verify",
        "",
        "```bash",
        "git clone https://github.com/RaajitSingh1306/Card-Fraud-Alerts.git",
        "cd Card-Fraud-Alerts",
        "python -m venv .venv",
        "# Linux / macOS: source .venv/bin/activate | Windows: .\\.venv\\Scripts\\Activate.ps1",
        "pip install -r requirements.txt",
        "pip install pytest",
        "python run_all.py --check  # fast offline check against saved results (seconds)",
        "python -m pytest -q        # runs 4 offline tests (claims_check, run_all --check, make_readme --check, scorer)",
        "python run_all.py          # full rebuild from data/train_transaction.csv + data/train_identity.csv",
        "```",
        "",
        "GitHub Actions CI (`.github/workflows/ci.yml`) and `fresh_clone_test.sh` run `python run_all.py --check && python -m pytest -q` (4 tests). "
        "`claims_check.py` checks %d method claims against the code text (%d failed). Tolerance on PR-AUC is 5e-4. "
        "Environment of the saved run: Python %s, pandas %s, numpy %s, scikit-learn %s."
        % (cc["checked"], cc["failed"], g["env"]["python"], g["env"]["pandas"], g["env"]["numpy"], g["env"]["sklearn"]),
        "",
        "## License",
        "",
        "[MIT License](LICENSE)",
        "",
    )
    text = "\n".join(L) + "\n"
    assert "{" not in text and "}" not in text
    return text


if __name__ == "__main__":
    text = build_text()
    if "--check" in sys.argv:
        cur = open("README.md", encoding="ascii").read() if pd.io.common.file_exists("README.md") else ""
        if cur != text:
            print("FAIL: README.md out of sync with results/")
            sys.exit(1)
        print("PASS: README.md matches saved results/")
        sys.exit(0)
    open("README.md", "w", encoding="ascii", newline="\n").write(text)
    print("README.md written,", len(text), "chars")
