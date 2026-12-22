"""Fit ProductCD-rate, amount-bin, and Set A logistic regression baselines on train only.

Inputs:
    data/train_transaction.csv, data/train_identity.csv, results/split.json, and results/feature_keep.json.
Outputs:
    results/baselines.json.
"""
import json
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.features import ROOT, SEED, at_rates, env, load, pr_auc  # noqa: E402

df = load()
train_df = df[df["split"] == "train"]
prior = float(train_df["isFraud"].mean())
product_rates = train_df.groupby("ProductCD")["isFraud"].mean()
edges = np.unique(np.quantile(train_df["TransactionAmt"], np.linspace(0, 1, 21)[1:-1]))


def amount_bin(values):
    return np.digitize(values, edges)


amount_bin_rates = (
    pd.Series(train_df["isFraud"].values)
    .groupby(amount_bin(train_df["TransactionAmt"].values))
    .mean()
)

# Logistic regression baseline on Set A (A_base) columns, fit on train only
keep = json.load(open(ROOT / "results/feature_keep.json", encoding="utf-8"))
is_c_or_d_column = lambda col: re.fullmatch(r"[CD]\d+", col) is not None
base_cols = [col for col in keep["keep"] if not is_c_or_d_column(col)]
transactions_full = pd.read_csv(ROOT / "data/train_transaction.csv")
identity_full = pd.read_csv(ROOT / "data/train_identity.csv")
full = (
    df[["TransactionID", "split", "isFraud"]]
    .merge(transactions_full, on=["TransactionID", "isFraud"], how="left")
    .merge(identity_full, on="TransactionID", how="left")
)
del transactions_full, identity_full
is_train = (full["split"] == "train").values
is_valid = (full["split"] == "valid").values
is_test = (full["split"] == "test").values
X_lr = full[base_cols].copy()
for col in base_cols:
    if not is_numeric_dtype(X_lr[col]):
        freq = X_lr.loc[is_train, col].value_counts(normalize=True)
        X_lr[col] = X_lr[col].map(freq).fillna(0.0).astype("float32")
    else:
        X_lr[col] = pd.to_numeric(X_lr[col], errors="coerce").astype("float32")
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
X_train = scaler.fit_transform(imputer.fit_transform(X_lr[is_train]))
X_valid = scaler.transform(imputer.transform(X_lr[is_valid]))
X_test = scaler.transform(imputer.transform(X_lr[is_test]))
logreg = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
logreg.fit(X_train, full.loc[is_train, "isFraud"].values)
lr_scores = {
    "valid": logreg.predict_proba(X_valid)[:, 1],
    "test": logreg.predict_proba(X_test)[:, 1],
}
del full, X_lr, X_train, X_valid, X_test

out = {
    "env": env(),
    "train_rows": int(len(train_df)),
    "train_prevalence": round(prior, 4),
    "amount_bins": int(len(edges) + 1),
}
for name in ("valid", "test"):
    split_df = df[df["split"] == name]
    y = split_df["isFraud"].values
    product_scores = split_df["ProductCD"].map(product_rates).fillna(prior).values
    amount_scores = (
        pd.Series(amount_bin(split_df["TransactionAmt"].values))
        .map(amount_bin_rates)
        .fillna(prior)
        .values
    )
    logreg_scores = lr_scores[name]
    out[name] = {
        "rows": int(len(split_df)),
        "frauds": int(y.sum()),
        "prevalence": round(float(y.mean()), 4),
        "productcd": {"pr_auc": round(pr_auc(y, product_scores), 4), "at": at_rates(y, product_scores)},
        "amount_bins": {"pr_auc": round(pr_auc(y, amount_scores), 4), "at": at_rates(y, amount_scores)},
        "logistic_a_base": {"pr_auc": round(pr_auc(y, logreg_scores), 4), "at": at_rates(y, logreg_scores)},
    }
with open(ROOT / "results/baselines.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(out, fh, indent=2)
for name in ("valid", "test"):
    split_metrics = out[name]
    print(name, "prev", split_metrics["prevalence"])
    for model_name in ("productcd", "amount_bins", "logistic_a_base"):
        print(
            "  ",
            model_name,
            "PR-AUC",
            split_metrics[model_name]["pr_auc"],
            {rate: (val["precision"], val["recall"]) for rate, val in split_metrics[model_name]["at"].items()},
        )
