# baselines.py - ProductCD-only, amount-only, and Set A logistic regression baselines, fit on train only
import json, re, sys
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
tr = df[df["split"] == "train"]
prior = float(tr["isFraud"].mean())
m = tr.groupby("ProductCD")["isFraud"].mean()
edges = np.unique(np.quantile(tr["TransactionAmt"], np.linspace(0, 1, 21)[1:-1]))
def abin(x):
    return np.digitize(x, edges)
am = pd.Series(tr["isFraud"].values).groupby(abin(tr["TransactionAmt"].values)).mean()

# Logistic regression baseline on Set A (A_base) columns, fit on train only
keep = json.load(open(ROOT / "results/feature_keep.json", encoding="utf-8"))
isCD = lambda c: re.fullmatch(r"[CD]\d+", c) is not None
base_cols = [c for c in keep["keep"] if not isCD(c)]
tx_full = pd.read_csv(ROOT / "data/train_transaction.csv")
id_full = pd.read_csv(ROOT / "data/train_identity.csv")
full = df[["TransactionID", "split", "isFraud"]].merge(tx_full, on=["TransactionID", "isFraud"], how="left").merge(id_full, on="TransactionID", how="left")
del tx_full, id_full
tr_m = (full["split"] == "train").values
va_m = (full["split"] == "valid").values
te_m = (full["split"] == "test").values
X_lr = full[base_cols].copy()
for c in base_cols:
    if not is_numeric_dtype(X_lr[c]):
        freq = X_lr.loc[tr_m, c].value_counts(normalize=True)
        X_lr[c] = X_lr[c].map(freq).fillna(0.0).astype("float32")
    else:
        X_lr[c] = pd.to_numeric(X_lr[c], errors="coerce").astype("float32")
imp = SimpleImputer(strategy="median")
scaler = StandardScaler()
X_tr = scaler.fit_transform(imp.fit_transform(X_lr[tr_m]))
X_va = scaler.transform(imp.transform(X_lr[va_m]))
X_te = scaler.transform(imp.transform(X_lr[te_m]))
lr = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
lr.fit(X_tr, full.loc[tr_m, "isFraud"].values)
lr_scores = {"valid": lr.predict_proba(X_va)[:, 1], "test": lr.predict_proba(X_te)[:, 1]}
del full, X_lr, X_tr, X_va, X_te

out = {"env": env(), "train_rows": int(len(tr)), "train_prevalence": round(prior, 4), "amount_bins": int(len(edges) + 1)}
for name in ("valid", "test"):
    d = df[df["split"] == name]
    y = d["isFraud"].values
    s1 = d["ProductCD"].map(m).fillna(prior).values
    s2 = pd.Series(abin(d["TransactionAmt"].values)).map(am).fillna(prior).values
    s3 = lr_scores[name]
    out[name] = {"rows": int(len(d)), "frauds": int(y.sum()), "prevalence": round(float(y.mean()), 4),
                 "productcd": {"pr_auc": round(pr_auc(y, s1), 4), "at": at_rates(y, s1)},
                 "amount_bins": {"pr_auc": round(pr_auc(y, s2), 4), "at": at_rates(y, s2)},
                 "logistic_a_base": {"pr_auc": round(pr_auc(y, s3), 4), "at": at_rates(y, s3)}}
with open(ROOT / "results/baselines.json", "w", encoding="utf-8", newline="") as f:
    json.dump(out, f, indent=2)
for name in ("valid", "test"):
    o = out[name]
    print(name, "prev", o["prevalence"])
    for k in ("productcd", "amount_bins", "logistic_a_base"):
        print("  ", k, "PR-AUC", o[k]["pr_auc"], {r: (v["precision"], v["recall"]) for r, v in o[k]["at"].items()})
