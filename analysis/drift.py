# drift.py - score PSI (reference = valid) and performance by week
import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from src.features import ROOT, SEED, at_rates, load, psi  # noqa: E402
NB = 500
names = ["A_base", "C_plus_CD"]
df = load(cols=["card1"])
dv, dt = df[df["split"] == "valid"], df[df["split"] == "test"]
sc = {n: np.load(ROOT / ("scores/" + n + ".npz")) for n in names}
rng = np.random.default_rng(SEED)
out = {"reference_for_score_psi": "valid", "resamples": NB, "seed": SEED,
       "unit": "card1 clusters within week", "week_26_partial": True, "score_psi": {}}
for n in names:
    sv = pd.Series(sc[n]["valid"].astype(float))
    st = pd.Series(sc[n]["test"].astype(float))
    o = {"valid_vs_test": round(psi(sv, st), 4)}
    for w in sorted(dt["week"].unique()):
        m = (dt["week"] == w).values
        o["w%d" % w] = round(psi(sv, st[m].reset_index(drop=True)), 4)
    out["score_psi"][n] = o
rows = []
for split, d in (("valid", dv), ("test", dt)):
    for w in sorted(d["week"].unique()):
        m = (d["week"] == w).values
        y = d["isFraud"].values[m]
        cid, uniq = pd.factorize(d["card1"].values[m])
        nC = len(uniq)
        draws = [np.bincount(rng.integers(0, nC, nC), minlength=nC)[cid] for _ in range(NB)]
        row = {"week": int(w), "split": split, "rows": int(m.sum()), "frauds": int(y.sum()), "prev": round(float(y.mean()), 4)}
        for n in names:
            s = sc[n][split].astype(float)[m]
            bs = np.array([ap(y, s, sample_weight=wt) for wt in draws])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            row[n + "_pr_auc"] = round(float(ap(y, s)), 4)
            row[n + "_lo"] = round(float(lo), 4)
            row[n + "_hi"] = round(float(hi), 4)
            row[n + "_recall_1pct"] = at_rates(y, s, (0.01,))["0.01"]["recall"]
            row[n + "_precision_1pct"] = at_rates(y, s, (0.01,))["0.01"]["precision"]
        rows.append(row)
tab = pd.DataFrame(rows)
tab.to_csv(ROOT / "results/drift_by_week.csv", index=False)
with open(ROOT / "results/drift.json", "w", encoding="utf-8", newline="") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out["score_psi"], indent=1))
print(tab.to_string(index=False))
