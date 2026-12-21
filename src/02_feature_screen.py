# feature_screen.py - missing rate and PSI per column, train vs valid and test
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np, pandas as pd
from pandas.api.types import is_numeric_dtype
from src.features import ROOT, load, psi  # noqa: E402

def grp(c):
    if c[0] == "V" and c[1:].isdigit(): return "V"
    if c[0] in "CDM" and c[1:].isdigit(): return c[0]
    if c.startswith("card"): return "card"
    if c.startswith("addr") or c.startswith("dist"): return "addr_dist"
    if "email" in c: return "email"
    if c.startswith("id_") or c.startswith("Device"): return "identity"
    return "other"

if __name__ == "__main__":
    tx = pd.read_csv(ROOT / "data/train_transaction.csv")
    idn = pd.read_csv(ROOT / "data/train_identity.csv")
    sp = load()[["TransactionID", "split"]]
    df = tx.merge(idn, on="TransactionID", how="left").merge(sp, on="TransactionID", how="left")
    skip = {"TransactionID", "isFraud", "TransactionDT", "split"}
    cols = [c for c in df.columns if c not in skip]
    tr, va, te = (df[df["split"] == k] for k in ("train", "valid", "test"))
    rows = []
    for c in cols:
        rows.append({"col": c, "group": grp(c), "dtype": "num" if is_numeric_dtype(df[c]) else "cat",
                     "miss_train": round(float(tr[c].isna().mean()), 4), "miss_test": round(float(te[c].isna().mean()), 4),
                     "nunique_train": int(tr[c].nunique()),
                     "psi_tr_va": round(psi(tr[c], va[c]), 4), "psi_tr_te": round(psi(tr[c], te[c]), 4)})
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results/feature_screen.csv", index=False)
    s = r.groupby("group").agg(n=("col", "size"), psi_gt_025=("psi_tr_te", lambda x: int((x > 0.25).sum())),
                               psi_01_025=("psi_tr_te", lambda x: int(((x > 0.1) & (x <= 0.25)).sum())),
                               med_miss=("miss_train", "median"))
    print(s.to_string())
    print(r.sort_values("psi_tr_te", ascending=False).head(15)[["col", "group", "miss_train", "miss_test", "psi_tr_va", "psi_tr_te"]].to_string(index=False))
    keep = r[r["group"].isin(["card", "addr_dist", "email"]) | r["col"].isin(["D%d" % i for i in range(1, 16)])]
    print(keep[["col", "dtype", "nunique_train", "miss_train", "miss_test", "psi_tr_va", "psi_tr_te"]].to_string(index=False))
