# baselines.py - ProductCD-only and amount-only rate baselines, fit on train only
import json
import numpy as np
import pandas as pd
from features import load, pr_auc, at_rates, env

df = load()
tr = df[df["split"] == "train"]
prior = float(tr["isFraud"].mean())
m = tr.groupby("ProductCD")["isFraud"].mean()
edges = np.unique(np.quantile(tr["TransactionAmt"], np.linspace(0, 1, 21)[1:-1]))
def abin(x):
    return np.digitize(x, edges)
am = pd.Series(tr["isFraud"].values).groupby(abin(tr["TransactionAmt"].values)).mean()
out = {"env": env(), "train_rows": int(len(tr)), "train_prevalence": round(prior, 4), "amount_bins": int(len(edges) + 1)}
for name in ("valid", "test"):
    d = df[df["split"] == name]
    y = d["isFraud"].values
    s1 = d["ProductCD"].map(m).fillna(prior).values
    s2 = pd.Series(abin(d["TransactionAmt"].values)).map(am).fillna(prior).values
    out[name] = {"rows": int(len(d)), "frauds": int(y.sum()), "prevalence": round(float(y.mean()), 4),
                 "productcd": {"pr_auc": round(pr_auc(y, s1), 4), "at": at_rates(y, s1)},
                 "amount_bins": {"pr_auc": round(pr_auc(y, s2), 4), "at": at_rates(y, s2)}}
with open("results/baselines.json", "w", encoding="utf-8", newline="") as f:
    json.dump(out, f, indent=2)
for name in ("valid", "test"):
    o = out[name]
    print(name, "prev", o["prevalence"])
    for k in ("productcd", "amount_bins"):
        print("  ", k, "PR-AUC", o[k]["pr_auc"], {r: (v["precision"], v["recall"]) for r, v in o[k]["at"].items()})
