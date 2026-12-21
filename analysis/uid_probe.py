# uid_probe.py - exploratory entity probe: label propagation and C-column look-ahead
import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import pandas as pd
from src.features import ROOT  # noqa: E402
cs = ["C%d" % i for i in range(1, 15)]
df = pd.read_csv(ROOT / "data/train_transaction.csv", usecols=["TransactionID", "isFraud", "TransactionDT", "card1", "addr1", "D1"] + cs)
df = df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
df = df[df["D1"].notna()].copy()
df["start"] = (df["TransactionDT"] // 86400 - df["D1"]).round().astype(int)
df["uid"] = df["card1"].astype(str) + "_" + df["addr1"].astype(str) + "_" + df["start"].astype(str)
g = df.groupby("uid")["isFraud"]
size = g.transform("size")
prior = g.cumsum() - df["isFraud"]
has_prior = g.cumcount() > 0
def rate(m):
    return {"rows": int(m.sum()), "rate": round(float(df.loc[m, "isFraud"].mean()), 4)}
out = {"rows": int(len(df)), "uids": int(df["uid"].nunique()),
       "median_uid_size": float(size.groupby(df["uid"]).first().median()),
       "share_rows_in_uid_ge2": round(float((size >= 2).mean()), 3),
       "fraud_given_prior_fraud_in_uid": rate(prior > 0),
       "fraud_given_prior_rows_all_legit": rate(has_prior & (prior == 0)),
       "fraud_given_first_row_of_uid": rate(~has_prior)}
big = df[size >= 5]
gb = big.groupby("uid")
res = {}
for c in cs:
    const = gb[c].transform("max") == gb[c].transform("min")
    neg = (gb[c].diff() < 0).groupby(big["uid"]).transform("max")
    u = pd.DataFrame({"uid": big["uid"], "const": const, "neg": neg}).drop_duplicates("uid")
    res[c] = {"uids": int(len(u)), "constant": round(float(u["const"].mean()), 3),
              "nondecr_varying": round(float(((~u["const"]) & (~u["neg"])).mean()), 3),
              "decreases": round(float(u["neg"].mean()), 3)}
out["c_probe_uid_size_ge5"] = res
with open(ROOT / "results/uid_probe.json", "w", encoding="utf-8", newline="") as f:
    json.dump(out, f, indent=2)
print({k: v for k, v in out.items() if k != "c_probe_uid_size_ge5"})
print(pd.DataFrame(res).T.to_string())
