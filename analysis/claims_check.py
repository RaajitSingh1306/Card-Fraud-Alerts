"""Verify README method claims against the source code text.

Inputs:
    src/*.py, analysis/*.py, and results/feature_keep.json.
Outputs:
    results/claims_check.json (and non-zero exit code if any claim fails).
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.features import ROOT  # noqa: E402


def read_text(rel_path):
    return (ROOT / rel_path).read_text(encoding="utf-8")


HAS = [
    ("src/01_make_split.py", 'week = (transactions["TransactionDT"] // (7 * 86400)).astype(int)'),
    ("src/01_make_split.py", '"primary": {"train": summarize_split(4, 17), "valid": summarize_split(18, 21), "test": summarize_split(22, 26)},'),
    ("src/01_make_split.py", '"gap_weeks": 0,'),
    ("src/features.py", 'primary_split = split_config["primary"]'),
    ("src/features.py", "SEED = 42"),
    ("src/features.py", "RATES = (0.005, 0.01, 0.02)"),
    ("src/features.py", "np.lexsort((tie_breaker, -scores))"),
    ("src/features.py", "amt.groupby(key).cumcount()"),
    ("src/features.py", 'df["TransactionDT"].groupby(key).diff()'),
    ("src/04_baselines.py", 'train_df = df[df["split"] == "train"]'),
    ("src/04_baselines.py", 'product_rates = train_df.groupby("ProductCD")["isFraud"].mean()'),
    ("src/04_baselines.py", "np.linspace(0, 1, 21)[1:-1]"),
    ("src/04_baselines.py", "LogisticRegression("),
    ("src/features.py", "np.linspace(0, 1, 11)[1:-1]"),
    ("src/03_feature_decisions.py", "PSI_LIMIT = 0.25"),
    ("src/03_feature_decisions.py", 'screen_df["psi_tr_va"] <= PSI_LIMIT'),
    ("src/03_feature_decisions.py", "exclude from primary; sensitivity run"),
    ("src/05_gbm.py", "GBM_PARAMS = dict(max_iter=1500, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0)"),
    ("src/05_gbm.py", "random_state=SEED"),
    ("src/05_gbm.py", "early_stopping=False"),
    ("src/05_gbm.py", "model.fit(X[train_mask], y[train_mask])"),
    ("src/05_gbm.py", "model.staged_predict_proba(X[is_valid])"),
    ("src/05_gbm.py", "if i % 25 == 0:"),
    ("src/05_gbm.py", "if i == best_iter:"),
    ("src/05_gbm.py", "X.loc[train_mask, col].value_counts().index[:50]"),
    ("src/05_gbm.py", 'keep["keep"]'),
    ("src/05_gbm.py", "load(sens=True)"),
    ("src/05_gbm.py", "models/fraud_pipeline.joblib"),
    ("analysis/bootstrap.py", "N_BOOTSTRAPS = 1000"),
    ("analysis/bootstrap.py", "np.random.default_rng(SEED)"),
    ("analysis/bootstrap.py", 'card_codes, unique_cards = pd.factorize(split_df["card1"])'),
    ("analysis/bootstrap.py", "ap(y, split_scores[model_name], sample_weight=sample_weights)"),
    (
        "src/06_calibration.py",
        "LogisticRegression(C=1e6, max_iter=1000).fit(logit(valid_scores).reshape(-1, 1), y_valid)",
    ),
    (
        "src/06_calibration.py",
        'IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(valid_scores, y_valid)',
    ),
    ("src/06_calibration.py", "def ece(y, probs, bins=10):"),
    ("src/07_cost.py", "alert = preds * amounts > cost"),
    ("src/07_cost.py", "REVIEW_COSTS = [1, 2, 5, 10]"),
    ("analysis/drift.py", "N_BOOTSTRAPS = 500"),
    ("analysis/drift.py", "psi(valid_scores, test_scores)"),
]
ABSENT = [
    ("src/features.py", "prior_fraud"),
    ("src/03_feature_decisions.py", "psi_tr_te"),
    ("src/05_gbm.py", "model.fit(X[is_valid]"),
    ("src/05_gbm.py", "model.fit(X[is_test]"),
    ("src/06_calibration.py", "fit(logit(test_scores)"),
]

rows = []
for rel_path, snippet in HAS:
    rows.append((read_text(rel_path) is not None and snippet in read_text(rel_path), "has    " + rel_path, snippet))
for rel_path, snippet in ABSENT:
    rows.append((snippet not in read_text(rel_path), "absent " + rel_path, snippet))

features_text = read_text("src/features.py")
causal_section = features_text[features_text.index("def causal_features") :]
rows.append(
    ("isFraud" not in causal_section, "absent src/features.py::causal_features", "isFraud (no labels in entity features)")
)
keep = json.load(open(ROOT / "results/feature_keep.json", encoding="utf-8"))["keep"]
rows.append(
    (
        not ({"TransactionID", "TransactionDT", "isFraud"} & set(keep)),
        "absent feature_keep.json",
        "TransactionID, TransactionDT, isFraud",
    )
)

num_failures = 0
for ok, label, detail in rows:
    num_failures += not ok
    print("PASS  " if ok else "FAIL  ", label, "|", detail[:70])
print(len(rows), "claims checked,", num_failures, "FAIL")
with open(ROOT / "results/claims_check.json", "w", encoding="utf-8", newline="") as fh:
    json.dump({"checked": len(rows), "failed": num_failures}, fh)
sys.exit(1 if num_failures else 0)
