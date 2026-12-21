# calibration.py - Platt and isotonic fit on valid, evaluated on test
import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as ap
from src.features import ROOT, SEED, load  # noqa: E402
NB = 1000
EPS = 1e-6
df = load(cols=["card1"])
dv, dt = df[df["split"] == "valid"], df[df["split"] == "test"]
yv, yt = dv["isFraud"].values, dt["isFraud"].values
cid, uniq = pd.factorize(dt["card1"])
nC = len(uniq)
def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))
def brier(y, p, w=None):
    return float(np.average((p - y) ** 2, weights=w))
def logloss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
def ece(y, p, bins=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))
    return float((g["n"] * (g["p"] - g["y"]).abs()).sum() / g["n"].sum()), g
rng = np.random.default_rng(SEED)
weights = [np.bincount(rng.integers(0, nC, nC), minlength=nC)[cid] for _ in range(NB)]
out = {"fit_on": "valid", "eval_on": "test", "resamples": NB, "seed": SEED, "unit": "card1 clusters",
       "valid_prevalence": round(float(yv.mean()), 4), "test_prevalence": round(float(yt.mean()), 4), "sets": {}}
rows = []
for name in ("A_base", "C_plus_CD"):
    z = np.load(ROOT / ("scores/" + name + ".npz"))
    sv, st = z["valid"].astype(float), z["test"].astype(float)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(sv).reshape(-1, 1), yv)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sv, yv)
    cal = {"raw": st, "platt": platt.predict_proba(logit(st).reshape(-1, 1))[:, 1], "isotonic": iso.predict(st)}
    o = {}
    for m, p in cal.items():
        e, g = ece(yt, p)
        o[m] = {"brier": round(brier(yt, p), 5), "logloss": round(logloss(yt, p), 5), "ece": round(e, 5),
                "mean_pred": round(float(p.mean()), 4), "pr_auc": round(float(ap(yt, p)), 4)}
        for q, r in g.iterrows():
            rows.append({"set": name, "method": m, "bin": int(q), "n": int(r["n"]),
                         "mean_pred": round(float(r["p"]), 5), "obs_rate": round(float(r["y"]), 5)})
    o["platt_pr_auc_matches_raw"] = bool(abs(o["platt"]["pr_auc"] - o["raw"]["pr_auc"]) < 1e-4)
    bb = {m: np.array([brier(yt, p, w) for w in weights]) for m, p in cal.items()}
    o["diffs"] = {}
    for m in ("platt", "isotonic"):
        d = bb["raw"] - bb[m]
        lo, hi = np.percentile(d, [2.5, 97.5])
        o["diffs"]["brier raw minus " + m] = {"point": round(o["raw"]["brier"] - o[m]["brier"], 5),
            "lo": round(float(lo), 5), "hi": round(float(hi), 5), "supported": bool(lo > 0 or hi < 0)}
    out["sets"][name] = o
    print(name)
    for m in ("raw", "platt", "isotonic"):
        print("  ", m, o[m])
    print("   platt PR-AUC matches raw:", o["platt_pr_auc_matches_raw"])
    for k, v in o["diffs"].items():
        print("  ", k, v)
print("valid prev", out["valid_prevalence"], "test prev", out["test_prevalence"])
with open(ROOT / "results/calibration.json", "w", encoding="utf-8", newline="") as f:
    json.dump(out, f, indent=2)
pd.DataFrame(rows).to_csv(ROOT / "results/calibration_bins.csv", index=False)
