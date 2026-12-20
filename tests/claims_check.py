# claims_check.py - method claims in the README, checked against the code text
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def rd(f):
    return open(f, encoding="utf-8").read()


HAS = [
    ("make_split.py", 'wk = (tx["TransactionDT"] // (7 * 86400)).astype(int)'),
    ("make_split.py", '"primary": {"train": sp(4, 17), "valid": sp(18, 21), "test": sp(22, 26)},'),
    ("make_split.py", '"gap_weeks": 0,'),
    ("features.py", 'p = cfg["primary"]'),
    ("features.py", "SEED = 42"),
    ("features.py", "RATES = (0.005, 0.01, 0.02)"),
    ("features.py", "np.lexsort((r, -s))"),
    ("features.py", "amt.groupby(k).cumcount()"),
    ("features.py", 'df["TransactionDT"].groupby(k).diff()'),
    ("baselines.py", 'tr = df[df["split"] == "train"]'),
    ("baselines.py", 'm = tr.groupby("ProductCD")["isFraud"].mean()'),
    ("baselines.py", "np.linspace(0, 1, 21)[1:-1]"),
    ("baselines.py", "LogisticRegression("),
    ("feature_screen.py", "np.linspace(0, 1, 11)[1:-1]"),
    ("feature_decisions.py", "LIM = 0.25"),
    ("feature_decisions.py", 'r["psi_tr_va"] <= LIM'),
    ("feature_decisions.py", "exclude from primary; sensitivity run"),
    ("gbm.py", "P = dict(max_iter=1500, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0)"),
    ("gbm.py", "random_state=SEED"),
    ("gbm.py", "early_stopping=False"),
    ("gbm.py", "clf.fit(X[train_mask], y[train_mask])"),
    ("gbm.py", "clf.staged_predict_proba(X[va])"),
    ("gbm.py", "if i % 25 == 0:"),
    ("gbm.py", "if i == best_it:"),
    ("gbm.py", "X.loc[train_mask, c].value_counts().index[:50]"),
    ("gbm.py", 'keep["keep"]'),
    ("gbm.py", "load(sens=True)"),
    ("gbm.py", "models/fraud_pipeline.joblib"),
    ("tests/bootstrap.py", "NB = 1000"),
    ("tests/bootstrap.py", "np.random.default_rng(SEED)"),
    ("tests/bootstrap.py", 'cid, uniq = pd.factorize(d["card1"])'),
    ("tests/bootstrap.py", "ap(y, s[n], sample_weight=w)"),
    ("calibration.py", "LogisticRegression(C=1e6, max_iter=1000).fit(logit(sv).reshape(-1, 1), yv)"),
    ("calibration.py", 'IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sv, yv)'),
    ("calibration.py", "def ece(y, p, bins=10):"),
    ("cost.py", "alert = p * amt > c"),
    ("cost.py", "CS = [1, 2, 5, 10]"),
    ("tests/drift.py", "NB = 500"),
    ("tests/drift.py", "psi(sv, st)"),
]
ABSENT = [
    ("features.py", "prior_fraud"),
    ("feature_decisions.py", "psi_tr_te"),
    ("gbm.py", "clf.fit(X[va]"),
    ("gbm.py", "clf.fit(X[te]"),
    ("calibration.py", "fit(logit(st)"),
]
rows = []
for f, s in HAS:
    rows.append((rd(f) is not None and s in rd(f), "has    " + f, s))
for f, s in ABSENT:
    rows.append((s not in rd(f), "absent " + f, s))
ft = rd("features.py")
seg = ft[ft.index("def causal_features") :]
rows.append(("isFraud" not in seg, "absent features.py::causal_features", "isFraud (no labels in entity features)"))
keep = json.load(open("results/feature_keep.json", encoding="utf-8"))["keep"]
rows.append((not ({"TransactionID", "TransactionDT", "isFraud"} & set(keep)), "absent feature_keep.json", "TransactionID, TransactionDT, isFraud"))
nf = 0
for ok, a, b in rows:
    nf += not ok
    print("PASS  " if ok else "FAIL  ", a, "|", b[:70])
print(len(rows), "claims checked,", nf, "FAIL")
with open("results/claims_check.json", "w", encoding="utf-8", newline="") as fh:
    json.dump({"checked": len(rows), "failed": nf}, fh)
sys.exit(1 if nf else 0)
