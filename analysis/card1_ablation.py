"""card1_ablation.py - Drop raw card1 from Set A (A_base) and measure PR-AUC change."""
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

P = dict(max_iter=1500, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0)


def main():
    t0 = time.time()
    keep = json.load(open(ROOT / "results/feature_keep.json", encoding="utf-8"))
    isCD = lambda c: re.fullmatch(r"[CD]\d+", c) is not None
    base = [c for c in keep["keep"] if not isCD(c)]
    no_card1 = [c for c in base if c != "card1"]

    tx = pd.read_csv(ROOT / "data/train_transaction.csv")
    idn = pd.read_csv(ROOT / "data/train_identity.csv")
    sp = load()[["TransactionID", "split"]]
    df = tx.merge(idn, on="TransactionID", how="left").merge(sp, on="TransactionID", how="left")
    del tx, idn

    tr = (df["split"] == "train").values
    va = (df["split"] == "valid").values
    te = (df["split"] == "test").values
    y = df["isFraud"].values

    X = df[no_card1].copy()
    cat = []
    for c in no_card1:
        if is_numeric_dtype(X[c]):
            cat.append(False)
            continue
        top = X.loc[tr, c].value_counts().index[:50]
        categories = sorted(set(top) | {"other"})
        s = X[c].where(X[c].isin(top) | X[c].isna(), "other")
        codes = pd.Categorical(s, categories=categories).codes.astype("float32")
        codes[codes < 0] = np.nan
        X[c] = codes
        cat.append(True)
    X = X.astype("float32")
    cat = np.array(cat)

    clf = HistGradientBoostingClassifier(
        categorical_features=cat if cat.any() else None,
        early_stopping=False,
        random_state=SEED,
        **P,
    )
    clf.fit(X[tr], y[tr])
    best_it, best_pr, pv = 0, -1.0, None
    for i, p in enumerate(clf.staged_predict_proba(X[va]), 1):
        if i % 25 == 0:
            s = pr_auc(y[va], p[:, 1])
            if s > best_pr:
                best_it, best_pr, pv = i, s, p[:, 1].copy()
    pt = None
    for i, p in enumerate(clf.staged_predict_proba(X[te]), 1):
        if i == best_it:
            pt = p[:, 1].copy()
            break

    g = json.load(open(ROOT / "results/gbm_ablation.json", encoding="utf-8"))
    a_val = g["sets"]["A_base"]["valid"]["pr_auc"]
    a_test = g["sets"]["A_base"]["test"]["pr_auc"]
    v_pr = round(best_pr, 4)
    t_pr = round(pr_auc(y[te], pt), 4)

    out = {
        "env": env(),
        "n_features_with_card1": len(base),
        "n_features_no_card1": len(no_card1),
        "best_iter": best_it,
        "A_base_with_card1": {"valid_pr_auc": a_val, "test_pr_auc": a_test},
        "A_base_no_card1": {
            "valid_pr_auc": v_pr,
            "test_pr_auc": t_pr,
            "valid_at": at_rates(y[va], pv),
            "test_at": at_rates(y[te], pt),
        },
        "delta_no_card1_minus_with_card1": {
            "valid_pr_auc": round(v_pr - a_val, 4),
            "test_pr_auc": round(t_pr - a_test, 4),
        },
        "seconds": round(time.time() - t0),
    }
    with open(ROOT / "results/card1_ablation.json", "w", encoding="utf-8", newline="") as f:
        json.dump(out, f, indent=2)
    print("A_base with card1: valid", a_val, "test", a_test)
    print("A_base no card1:   valid", v_pr, "test", t_pr, "delta test:", out["delta_no_card1_minus_with_card1"]["test_pr_auc"])


if __name__ == "__main__":
    main()
