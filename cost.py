# cost.py - expected-cost view on test. Rule: alert if p * amount > c.
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from features import load, SEED
NB = 1000
EPS = 1e-6
CS = [1, 2, 5, 10]
df = load(cols=["card1"])
dv, dt = df[df["split"] == "valid"], df[df["split"] == "test"]
yv, yt = dv["isFraud"].values, dt["isFraud"].values
amt = dt["TransactionAmt"].values
cid, uniq = pd.factorize(dt["card1"])
nC = len(uniq)
rng = np.random.default_rng(SEED)
draws = [np.bincount(rng.integers(0, nC, nC), minlength=nC) for _ in range(NB)]
def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))
probs = {}
for name in ("A_base", "C_plus_CD"):
    z = np.load("scores/" + name + ".npz")
    sv, st = z["valid"].astype(float), z["test"].astype(float)
    pl = LogisticRegression(C=1e6, max_iter=1000).fit(logit(sv).reshape(-1, 1), yv)
    probs[name + " platt"] = pl.predict_proba(logit(st).reshape(-1, 1))[:, 1]
    probs[name + " raw"] = st
fraud_amt = float((yt * amt).sum())
out = {"rule": "alert if p*TransactionAmt > c; an alert on a fraud saves its full amount",
       "assumptions": "loss of a missed fraud = TransactionAmt; c in same units; no fees, recoveries or customer friction",
       "test_rows": int(len(yt)), "test_frauds": int(yt.sum()), "no_alert_cost_total_fraud_amt": round(fraud_amt, 2), "c": {}}
V = {}
for c in CS:
    oracle = float(np.maximum(amt - c, 0)[yt == 1].sum())
    o = {"oracle_savings": round(oracle, 2), "models": {}}
    for m, p in probs.items():
        alert = p * amt > c
        v = np.where(alert, yt * amt - c, 0.0)
        V[(m, c)] = v
        o["models"][m] = {"alerts": int(alert.sum()), "alert_rate": round(float(alert.mean()), 4),
                          "frauds_caught": int((alert & (yt == 1)).sum()),
                          "fraud_amt_caught": round(float((yt * amt)[alert].sum()), 2),
                          "savings": round(float(v.sum()), 2), "pct_of_oracle": round(float(v.sum()) / oracle, 4)}
    out["c"][str(c)] = o
dif = [("C_plus_CD platt", "A_base platt"), ("A_base platt", "A_base raw"), ("C_plus_CD platt", "C_plus_CD raw")]
boot = {(a, b, c): np.empty(NB) for a, b in dif for c in CS}
for i, dr in enumerate(draws):
    w = dr[cid]
    for a, b in dif:
        for c in CS:
            boot[(a, b, c)][i] = w @ (V[(a, c)] - V[(b, c)])
out["diffs"] = {}
for a, b in dif:
    for c in CS:
        lo, hi = np.percentile(boot[(a, b, c)], [2.5, 97.5])
        pt = float(V[(a, c)].sum() - V[(b, c)].sum())
        out["diffs"]["savings %s minus %s, c=%s" % (a, b, c)] = {"point": round(pt, 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2), "supported": bool(lo > 0 or hi < 0)}
with open("results/cost_view.json", "w", encoding="utf-8", newline="") as f:
    json.dump(out, f, indent=2)
print("test frauds", out["test_frauds"], "total fraud amt", out["no_alert_cost_total_fraud_amt"])
for c in CS:
    o = out["c"][str(c)]
    print("c =", c, "oracle savings", o["oracle_savings"])
    for m in probs:
        print("  ", m, o["models"][m])
for k, v in out["diffs"].items():
    print(k, v)
