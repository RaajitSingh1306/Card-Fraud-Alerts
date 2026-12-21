# causal_psi.py - drift of causal features, train vs valid and test
import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import pandas as pd
from src.features import ROOT, causal_features, load, psi  # noqa: E402
df = pd.read_csv(ROOT / "data/train_transaction.csv", usecols=["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1"])
df = df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
df = df.merge(load()[["TransactionID", "split"]], on="TransactionID", how="left")
cf = causal_features(df[["TransactionDT", "TransactionAmt", "card1", "addr1"]])
tr, va, te = (df["split"] == k for k in ("train", "valid", "test"))
out = {"psi": {}, "median": {}}
for c in cf.columns:
    out["psi"][c] = {"tr_va": round(psi(cf.loc[tr, c], cf.loc[va, c]), 4), "tr_te": round(psi(cf.loc[tr, c], cf.loc[te, c]), 4)}
    out["median"][c] = {k: round(float(cf.loc[m, c].median()), 2) for k, m in (("train", tr), ("valid", va), ("test", te))}
with open(ROOT / "results/causal_psi.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(out, fh, indent=2)
for c in cf.columns:
    print(c, out["psi"][c], out["median"][c])
