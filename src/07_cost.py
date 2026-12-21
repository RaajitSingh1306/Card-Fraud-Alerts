# cost.py - expected-cost view on test. Rule: alert if p * amount > c.
import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from src.features import ROOT, SEED, load  # noqa: E402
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
    z = np.load(ROOT / ("scores/" + name + ".npz"))
    sv, st = z["valid"].astype(float), z["test"].astype(float)
    pl = LogisticRegression(C=1e6, max_iter=1000).fit(logit(sv).reshape(-1, 1), yv)
    probs[name + " platt"] = pl.predict_proba(logit(st).reshape(-1, 1))[:, 1]
    probs[name + " raw"] = st
fraud_amt = float((yt * amt).sum())
out = {"rule": "alert if p*TransactionAmt > c; an alert on a fraud saves its full amount",
       "assumptions": "review costs c in (1, 2, 5, 10) are assumptions; loss of a missed fraud = TransactionAmt; no fees, recoveries or customer friction",
       "test_rows": int(len(yt)), "test_frauds": int(yt.sum()), "no_alert_cost_total_fraud_amt": round(fraud_amt, 2), "c": {}, "capacity_rates": {}}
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

# Capacity-constrained cost view at 0.5%, 1%, 2% alert rates (ranked by expected loss p * TransactionAmt)
for r in (0.005, 0.01, 0.02):
    k = int(round(r * len(yt)))
    rk = str(r)
    out["capacity_rates"][rk] = {"k": k, "models": {}}
    for m in ("A_base platt", "C_plus_CD platt"):
        p = probs[m]
        idx = np.argpartition(p * amt, -k)[-k:]
        alert = np.zeros(len(yt), dtype=bool)
        alert[idx] = True
        fraud_amt_caught = float((yt * amt)[alert].sum())
        fp_count = int((alert & (yt == 0)).sum())
        by_c = {}
        for c in CS:
            fp_cost = round(float(fp_count * c), 2)
            all_rev_cost = round(float(k * c), 2)
            net_savings = round(fraud_amt_caught - all_rev_cost, 2)
            by_c[str(c)] = {
                "fraud_amt_caught": round(fraud_amt_caught, 2),
                "fp_review_cost": fp_cost,
                "total_review_cost": all_rev_cost,
                "net_savings": net_savings,
            }
        out["capacity_rates"][rk]["models"][m] = by_c

with open(ROOT / "results/cost_view.json", "w", encoding="utf-8", newline="") as f:
    json.dump(out, f, indent=2)
print("test frauds", out["test_frauds"], "total fraud amt", out["no_alert_cost_total_fraud_amt"])
for c in CS:
    o = out["c"][str(c)]
    print("c =", c, "oracle savings", o["oracle_savings"])
    for m in probs:
        print("  ", m, o["models"][m])
for k, v in out["diffs"].items():
    print(k, v)
