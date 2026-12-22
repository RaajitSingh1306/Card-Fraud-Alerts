"""Run exploratory entity-level probe for repeat fraud propagation and C-column monotonicity.

Inputs:
    data/train_transaction.csv.
Outputs:
    results/uid_probe.json.
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.features import ROOT  # noqa: E402

c_cols = ["C%d" % i for i in range(1, 15)]
df = pd.read_csv(
    ROOT / "data/train_transaction.csv",
    usecols=["TransactionID", "isFraud", "TransactionDT", "card1", "addr1", "D1"] + c_cols,
)
df = df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
df = df[df["D1"].notna()].copy()
df["start"] = (df["TransactionDT"] // 86400 - df["D1"]).round().astype(int)
df["uid"] = df["card1"].astype(str) + "_" + df["addr1"].astype(str) + "_" + df["start"].astype(str)
uid_fraud_groups = df.groupby("uid")["isFraud"]
size = uid_fraud_groups.transform("size")
prior = uid_fraud_groups.cumsum() - df["isFraud"]
has_prior = uid_fraud_groups.cumcount() > 0


def summarize_rate(mask):
    return {"rows": int(mask.sum()), "rate": round(float(df.loc[mask, "isFraud"].mean()), 4)}


out = {
    "rows": int(len(df)),
    "uids": int(df["uid"].nunique()),
    "median_uid_size": float(size.groupby(df["uid"]).first().median()),
    "share_rows_in_uid_ge2": round(float((size >= 2).mean()), 3),
    "fraud_given_prior_fraud_in_uid": summarize_rate(prior > 0),
    "fraud_given_prior_rows_all_legit": summarize_rate(has_prior & (prior == 0)),
    "fraud_given_first_row_of_uid": summarize_rate(~has_prior),
}
large_uid_df = df[size >= 5]
large_uid_groups = large_uid_df.groupby("uid")
c_probe = {}
for col in c_cols:
    is_constant = large_uid_groups[col].transform("max") == large_uid_groups[col].transform("min")
    has_decrease = (large_uid_groups[col].diff() < 0).groupby(large_uid_df["uid"]).transform("max")
    uid_summary = pd.DataFrame(
        {"uid": large_uid_df["uid"], "const": is_constant, "neg": has_decrease}
    ).drop_duplicates("uid")
    c_probe[col] = {
        "uids": int(len(uid_summary)),
        "constant": round(float(uid_summary["const"].mean()), 3),
        "nondecr_varying": round(float(((~uid_summary["const"]) & (~uid_summary["neg"])).mean()), 3),
        "decreases": round(float(uid_summary["neg"].mean()), 3),
    }
out["c_probe_uid_size_ge5"] = c_probe
with open(ROOT / "results/uid_probe.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(out, fh, indent=2)
print({key: val for key, val in out.items() if key != "c_probe_uid_size_ge5"})
print(pd.DataFrame(c_probe).T.to_string())
