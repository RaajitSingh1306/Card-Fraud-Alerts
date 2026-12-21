# claims_check.py - method claims in the README, checked against the code text
import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.features import ROOT  # noqa: E402


def rd(f):
    return (ROOT / f).read_text(encoding="utf-8")


HAS = [
    ("src/01_make_split.py", 'wk = (tx["TransactionDT"] // (7 * 86400)).astype(int)'),
    ("src/01_make_split.py", '"primary": {"train": sp(4, 17), "valid": sp(18, 21), "test": sp(22, 26)},'),
    ("src/01_make_split.py", '"gap_weeks": 0,'),
    ("src/features.py", 'p = cfg["primary"]'),
    ("src/features.py", "SEED = 42"),
    ("src/features.py", "RATES = (0.005, 0.01, 0.02)"),
    ("src/features.py", "np.lexsort((r, -s))"),
    ("src/features.py", "amt.groupby(k).cumcount()"),
    ("src/features.py", 'df["TransactionDT"].groupby(k).diff()'),
    ("src/04_baselines.py", 'tr = df[df["split"] == "train"]'),
    ("src/04_baselines.py", 'm = tr.groupby("ProductCD")["isFraud"].mean()'),
    ("src/04_baselines.py", "np.linspace(0, 1, 21)[1:-1]"),
    ("src/04_baselines.py", "LogisticRegression("),
    ("src/features.py", "np.linspace(0, 1, 11)[1:-1]"),
    ("src/03_feature_decisions.py", "LIM = 0.25"),
    ("src/03_feature_decisions.py", 'r["psi_tr_va"] <= LIM'),
    ("src/03_feature_decisions.py", "exclude from primary; sensitivity run"),
    ("src/05_gbm.py", "P = dict(max_iter=1500, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0)"),
    ("src/05_gbm.py", "random_state=SEED"),
    ("src/05_gbm.py", "early_stopping=False"),
    ("src/05_gbm.py", "clf.fit(X[train_mask], y[train_mask])"),
    ("src/05_gbm.py", "clf.staged_predict_proba(X[va])"),
    ("src/05_gbm.py", "if i % 25 == 0:"),
    ("src/05_gbm.py", "if i == best_it:"),
    ("src/05_gbm.py", "X.loc[train_mask, c].value_counts().index[:50]"),
    ("src/05_gbm.py", 'keep["keep"]'),
    ("src/05_gbm.py", "load(sens=True)"),
    ("src/05_gbm.py", "models/fraud_pipeline.joblib"),
    ("analysis/bootstrap.py", "NB = 1000"),
    ("analysis/bootstrap.py", "np.random.default_rng(SEED)"),
    ("analysis/bootstrap.py", 'cid, uniq = pd.factorize(d["card1"])'),
    ("analysis/bootstrap.py", "ap(y, s[n], sample_weight=w)"),
    ("src/06_calibration.py", "LogisticRegression(C=1e6, max_iter=1000).fit(logit(sv).reshape(-1, 1), yv)"),
    ("src/06_calibration.py", 'IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sv, yv)'),
    ("src/06_calibration.py", "def ece(y, p, bins=10):"),
    ("src/07_cost.py", "alert = p * amt > c"),
    ("src/07_cost.py", "CS = [1, 2, 5, 10]"),
    ("analysis/drift.py", "NB = 500"),
    ("analysis/drift.py", "psi(sv, st)"),
]
ABSENT = [
    ("src/features.py", "prior_fraud"),
    ("src/03_feature_decisions.py", "psi_tr_te"),
    ("src/05_gbm.py", "clf.fit(X[va]"),
    ("src/05_gbm.py", "clf.fit(X[te]"),
    ("src/06_calibration.py", "fit(logit(st)"),
]
rows = []
for f, s in HAS:
    rows.append((rd(f) is not None and s in rd(f), "has    " + f, s))
for f, s in ABSENT:
    rows.append((s not in rd(f), "absent " + f, s))
ft = rd("src/features.py")
seg = ft[ft.index("def causal_features") :]
rows.append(("isFraud" not in seg, "absent src/features.py::causal_features", "isFraud (no labels in entity features)"))
keep = json.load(open(ROOT / "results/feature_keep.json", encoding="utf-8"))["keep"]
rows.append((not ({"TransactionID", "TransactionDT", "isFraud"} & set(keep)), "absent feature_keep.json", "TransactionID, TransactionDT, isFraud"))
nf = 0
for ok, a, b in rows:
    nf += not ok
    print("PASS  " if ok else "FAIL  ", a, "|", b[:70])
print(len(rows), "claims checked,", nf, "FAIL")
with open(ROOT / "results/claims_check.json", "w", encoding="utf-8", newline="") as fh:
    json.dump({"checked": len(rows), "failed": nf}, fh)
sys.exit(1 if nf else 0)
