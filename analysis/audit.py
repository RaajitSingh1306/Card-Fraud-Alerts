# audit.py - data facts, weekly table, weekly mix (frozen expectations come from the project brief)
import json, os, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import pandas as pd
from src.features import ROOT  # noqa: E402
os.makedirs(ROOT / "results", exist_ok=True)
tx = pd.read_csv(ROOT / "data/train_transaction.csv", usecols=["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD"])
idn = pd.read_csv(ROOT / "data/train_identity.csv", usecols=["TransactionID"])
day = 86400
wk = (tx["TransactionDT"] // (7 * day)).astype(int)
weekly = tx.groupby(wk)["isFraud"].agg(rows="size", frauds="sum", rate="mean")
weekly.index.name = "week"
weekly.to_csv(ROOT / "results/weekly_table.csv", float_format="%.5f")
prod = tx.groupby("ProductCD")["isFraud"].agg(rows="size", rate="mean")
a = {
 "rows": int(len(tx)), "frauds": int(tx["isFraud"].sum()),
 "fraud_rate": float(tx["isFraud"].mean()),
 "dt_days_min": float(tx["TransactionDT"].min() / day),
 "dt_days_max": float(tx["TransactionDT"].max() / day),
 "sorted_by_time": bool(tx["TransactionDT"].is_monotonic_increasing),
 "dup_transaction_id": int(tx["TransactionID"].duplicated().sum()),
 "identity_rows": int(len(idn)),
 "identity_cover": float(tx["TransactionID"].isin(idn["TransactionID"]).mean()),
 "amt_median": float(tx["TransactionAmt"].median()),
 "amt_max": float(tx["TransactionAmt"].max()),
 "productcd": {k: {"rows": int(r.rows), "rate": float(r.rate)} for k, r in prod.iterrows()},
 "weekly_rows_w0_w4_w26": [int(weekly.loc[i, "rows"]) for i in (0, 1, 2, 3, 4, 26)],
}
chk = [
 ("rows", 590540, a["rows"]), ("frauds", 20663, a["frauds"]),
 ("fraud_rate_pct_2dp", 3.50, round(a["fraud_rate"] * 100, 2)),
 ("dt_days_min_1dp", 1.0, round(a["dt_days_min"], 1)),
 ("dt_days_max_1dp", 183.0, round(a["dt_days_max"], 1)),
 ("sorted", True, a["sorted_by_time"]), ("dup_ids", 0, a["dup_transaction_id"]),
 ("identity_rows", 144233, a["identity_rows"]),
 ("identity_cover_pct_1dp", 24.4, round(a["identity_cover"] * 100, 1)),
 ("amt_median_2dp", 68.77, round(a["amt_median"], 2)), ("amt_max", 31937, round(a["amt_max"])),
 ("C_rows", 68519, a["productcd"]["C"]["rows"]), ("W_rows", 439670, a["productcd"]["W"]["rows"]),
 ("C_rate_pct_1dp", 11.7, round(a["productcd"]["C"]["rate"] * 100, 1)),
 ("S_rate_pct_1dp", 5.9, round(a["productcd"]["S"]["rate"] * 100, 1)),
 ("H_rate_pct_1dp", 4.8, round(a["productcd"]["H"]["rate"] * 100, 1)),
 ("R_rate_pct_1dp", 3.8, round(a["productcd"]["R"]["rate"] * 100, 1)),
 ("W_rate_pct_1dp", 2.0, round(a["productcd"]["W"]["rate"] * 100, 1)),
 ("w0_rows", 23810, a["weekly_rows_w0_w4_w26"][0]), ("w1_rows", 27803, a["weekly_rows_w0_w4_w26"][1]),
 ("w2_rows", 34470, a["weekly_rows_w0_w4_w26"][2]), ("w3_rows", 37251, a["weekly_rows_w0_w4_w26"][3]),
 ("w4_rows", 24041, a["weekly_rows_w0_w4_w26"][4]), ("w26_rows", 2754, a["weekly_rows_w0_w4_w26"][5]),
]
a["checks"] = [{"name": n, "expected": e, "actual": v, "match": e == v} for n, e, v in chk]
with open(ROOT / "results/data_audit.json", "w", encoding="utf-8", newline="") as f:
    json.dump(a, f, indent=2)
tx["week"] = wk
tx["has_id"] = tx["TransactionID"].isin(idn["TransactionID"])
g = tx.groupby("week")
w = tx[tx["ProductCD"] == "W"]
n = tx[tx["ProductCD"] != "W"]
mix = pd.DataFrame({
 "rows": g.size(), "rate": g["isFraud"].mean(),
 "shareW": g["ProductCD"].apply(lambda s: (s == "W").mean()),
 "shareC": g["ProductCD"].apply(lambda s: (s == "C").mean()),
 "id_cover": g["has_id"].mean(), "med_amt": g["TransactionAmt"].median(),
 "rate_W": w.groupby("week")["isFraud"].mean(),
 "rate_nonW": n.groupby("week")["isFraud"].mean(),
})
mix.to_csv(ROOT / "results/week_mix.csv", float_format="%.4f")
print("MISMATCHES:", sum(1 for c in a["checks"] if not c["match"]))
