# feature_screen.py - missing rate and PSI per column, train vs valid and test
import numpy as np, pandas as pd
from pandas.api.types import is_numeric_dtype
from features import load

def grp(c):
    if c[0] == "V" and c[1:].isdigit(): return "V"
    if c[0] in "CDM" and c[1:].isdigit(): return c[0]
    if c.startswith("card"): return "card"
    if c.startswith("addr") or c.startswith("dist"): return "addr_dist"
    if "email" in c: return "email"
    if c.startswith("id_") or c.startswith("Device"): return "identity"
    return "other"

def bins(a, b):
    if not is_numeric_dtype(a):
        top = set(a.dropna().value_counts().index[:20])
        f = lambda s: s.astype(object).where(s.notna(), "__na__").where(lambda x: x.isin(top | {"__na__"}), "other")
        return f(a), f(b)
    edges = np.unique(a.dropna().quantile(np.linspace(0, 1, 11)[1:-1]).values)
    f = lambda s: pd.Series(np.where(s.isna().values, -1, np.digitize(s.values.astype(float), edges)))
    return f(a), f(b)

def psi(a, b):
    ga, gb = bins(a, b)
    pa, pb = ga.value_counts(normalize=True), gb.value_counts(normalize=True)
    i = pa.index.union(pb.index)
    pa, pb = pa.reindex(i).fillna(0) + 1e-4, pb.reindex(i).fillna(0) + 1e-4
    return float(((pb - pa) * np.log(pb / pa)).sum())

if __name__ == "__main__":
    tx = pd.read_csv("data/train_transaction.csv")
    idn = pd.read_csv("data/train_identity.csv")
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
    r.to_csv("results/feature_screen.csv", index=False)
    s = r.groupby("group").agg(n=("col", "size"), psi_gt_025=("psi_tr_te", lambda x: int((x > 0.25).sum())),
                               psi_01_025=("psi_tr_te", lambda x: int(((x > 0.1) & (x <= 0.25)).sum())),
                               med_miss=("miss_train", "median"))
    print(s.to_string())
    print(r.sort_values("psi_tr_te", ascending=False).head(15)[["col", "group", "miss_train", "miss_test", "psi_tr_va", "psi_tr_te"]].to_string(index=False))
    keep = r[r["group"].isin(["card", "addr_dist", "email"]) | r["col"].isin(["D%d" % i for i in range(1, 16)])]
    print(keep[["col", "dtype", "nunique_train", "miss_train", "miss_test", "psi_tr_va", "psi_tr_te"]].to_string(index=False))
