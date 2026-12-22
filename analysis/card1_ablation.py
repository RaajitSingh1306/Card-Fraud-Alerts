"""Drop raw card1 from Set A (A_base) and measure the valid/test PR-AUC delta.

Inputs:
    data/train_transaction.csv, data/train_identity.csv, results/feature_keep.json, and results/gbm_ablation.json.
Outputs:
    results/card1_ablation.json.
"""
import json
import re
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.ensemble import HistGradientBoostingClassifier

from src.features import ROOT, SEED, at_rates, env, load, pr_auc  # noqa: E402

GBM_PARAMS = dict(
    max_iter=1500,
    learning_rate=0.1,
    max_leaf_nodes=31,
    min_samples_leaf=100,
    l2_regularization=1.0,
)


def main():
    start_time = time.time()
    keep = json.load(open(ROOT / "results/feature_keep.json", encoding="utf-8"))

    def is_c_or_d_column(col):
        return re.fullmatch(r"[CD]\d+", col) is not None

    base_cols = [col for col in keep["keep"] if not is_c_or_d_column(col)]
    no_card1_cols = [col for col in base_cols if col != "card1"]

    transactions = pd.read_csv(ROOT / "data/train_transaction.csv")
    identity = pd.read_csv(ROOT / "data/train_identity.csv")
    splits = load()[["TransactionID", "split"]]
    df = (
        transactions.merge(identity, on="TransactionID", how="left")
        .merge(splits, on="TransactionID", how="left")
    )
    del transactions, identity

    is_train = (df["split"] == "train").values
    is_valid = (df["split"] == "valid").values
    is_test = (df["split"] == "test").values
    y = df["isFraud"].values

    X = df[no_card1_cols].copy()
    cat_flags = []
    for col in no_card1_cols:
        if is_numeric_dtype(X[col]):
            cat_flags.append(False)
            continue
        top = X.loc[is_train, col].value_counts().index[:50]
        categories = sorted(set(top) | {"other"})
        filled = X[col].where(X[col].isin(top) | X[col].isna(), "other")
        codes = pd.Categorical(filled, categories=categories).codes.astype("float32")
        codes[codes < 0] = np.nan
        X[col] = codes
        cat_flags.append(True)
    X = X.astype("float32")
    cat_flags = np.array(cat_flags)

    model = HistGradientBoostingClassifier(
        categorical_features=cat_flags if cat_flags.any() else None,
        early_stopping=False,
        random_state=SEED,
        **GBM_PARAMS,
    )
    model.fit(X[is_train], y[is_train])
    best_iter, best_pr_auc, valid_scores = 0, -1.0, None
    for i, proba in enumerate(model.staged_predict_proba(X[is_valid]), 1):
        if i % 25 == 0:
            score = pr_auc(y[is_valid], proba[:, 1])
            if score > best_pr_auc:
                best_iter, best_pr_auc, valid_scores = i, score, proba[:, 1].copy()
    test_scores = None
    for i, proba in enumerate(model.staged_predict_proba(X[is_test]), 1):
        if i == best_iter:
            test_scores = proba[:, 1].copy()
            break

    gbm_results = json.load(open(ROOT / "results/gbm_ablation.json", encoding="utf-8"))
    a_base_valid = gbm_results["sets"]["A_base"]["valid"]["pr_auc"]
    a_base_test = gbm_results["sets"]["A_base"]["test"]["pr_auc"]
    no_card1_valid_pr = round(best_pr_auc, 4)
    no_card1_test_pr = round(pr_auc(y[is_test], test_scores), 4)

    out = {
        "env": env(),
        "n_features_with_card1": len(base_cols),
        "n_features_no_card1": len(no_card1_cols),
        "best_iter": best_iter,
        "A_base_with_card1": {"valid_pr_auc": a_base_valid, "test_pr_auc": a_base_test},
        "A_base_no_card1": {
            "valid_pr_auc": no_card1_valid_pr,
            "test_pr_auc": no_card1_test_pr,
            "valid_at": at_rates(y[is_valid], valid_scores),
            "test_at": at_rates(y[is_test], test_scores),
        },
        "delta_no_card1_minus_with_card1": {
            "valid_pr_auc": round(no_card1_valid_pr - a_base_valid, 4),
            "test_pr_auc": round(no_card1_test_pr - a_base_test, 4),
        },
        "seconds": round(time.time() - start_time),
    }
    with open(ROOT / "results/card1_ablation.json", "w", encoding="utf-8", newline="") as fh:
        json.dump(out, fh, indent=2)
    print("A_base with card1: valid", a_base_valid, "test", a_base_test)
    print(
        "A_base no card1:   valid",
        no_card1_valid_pr,
        "test",
        no_card1_test_pr,
        "delta test:",
        out["delta_no_card1_minus_with_card1"]["test_pr_auc"],
    )


if __name__ == "__main__":
    main()
