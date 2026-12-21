# bootstrap.py - cluster bootstrap (card1) of PR-AUC and signed differences
import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from src.features import ROOT, SEED, load  # noqa: E402
NB = 1000
df = load(cols=["card1"])
res = json.load(open(ROOT / "results/gbm_ablation.json", encoding="utf-8"))
names = ["A_base", "B_causal", "C_plus_CD", "D_plus_V"]
sc = {n: np.load(ROOT / ("scores/" + n + ".npz")) for n in names}
pairs = [("B_causal", "A_base"), ("C_plus_CD", "B_causal"), ("D_plus_V", "C_plus_CD")]
rng = np.random.default_rng(SEED)
out = {"resamples": NB, "seed": SEED, "unit": "card1 clusters", "interval": "95% percentile",
       "rule": "supported only if interval excludes 0"}
for split in ("valid", "test"):
    d = df[df["split"] == split]
    y = d["isFraud"].values
    cid, uniq = pd.factorize(d["card1"])
    nC = len(uniq)
    s = {n: sc[n][split].astype(float) for n in names}
    for n in names:
        assert len(s[n]) == len(y)
    pt = {n: float(ap(y, s[n])) for n in names}
    saved = {n: res["sets"][n][split]["pr_auc"] for n in names}
    boots = {n: np.empty(NB) for n in names}
    for b in range(NB):
        w = np.bincount(rng.integers(0, nC, nC), minlength=nC)[cid]
        for n in names:
            boots[n][b] = ap(y, s[n], sample_weight=w)
    o = {"rows": int(len(y)), "clusters": int(nC), "sets": {}, "diffs": {}}
    for n in names:
        lo, hi = np.percentile(boots[n], [2.5, 97.5])
        o["sets"][n] = {"pr_auc": round(pt[n], 4), "saved_in_gbm_json": saved[n],
                        "reproduces": bool(abs(pt[n] - saved[n]) < 5e-4),
                        "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
    for a, b2 in pairs:
        dd = boots[a] - boots[b2]
        lo, hi = np.percentile(dd, [2.5, 97.5])
        o["diffs"][a + " minus " + b2] = {"point": round(pt[a] - pt[b2], 4), "lo": round(float(lo), 4),
                                            "hi": round(float(hi), 4), "supported": bool(lo > 0 or hi < 0)}
    out[split] = o
    print(split, "clusters", nC)
    for n in names:
        r = o["sets"][n]
        print("  ", n, r["pr_auc"], "[", r["lo"], r["hi"], "]", "reproduces" if r["reproduces"] else "DIFF vs " + str(r["saved_in_gbm_json"]))
    for k, v in o["diffs"].items():
        print("  ", k, v["point"], "[", v["lo"], v["hi"], "]", "supported" if v["supported"] else "not supported")
with open(ROOT / "results/bootstrap_pr_auc.json", "w", encoding="utf-8", newline="") as f:
    json.dump(out, f, indent=2)
