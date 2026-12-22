"""Audit core dataset facts against project brief expectations and write weekly summary tables.

Inputs:
    data/train_transaction.csv and data/train_identity.csv.
Outputs:
    results/weekly_table.csv, results/week_mix.csv, and results/data_audit.json.
"""
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.features import ROOT  # noqa: E402

os.makedirs(ROOT / "results", exist_ok=True)
transactions = pd.read_csv(
    ROOT / "data/train_transaction.csv",
    usecols=["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD"],
)
identity = pd.read_csv(ROOT / "data/train_identity.csv", usecols=["TransactionID"])
SECONDS_PER_DAY = 86400
week = (transactions["TransactionDT"] // (7 * SECONDS_PER_DAY)).astype(int)
weekly = transactions.groupby(week)["isFraud"].agg(rows="size", frauds="sum", rate="mean")
weekly.index.name = "week"
weekly.to_csv(ROOT / "results/weekly_table.csv", float_format="%.5f")
by_product = transactions.groupby("ProductCD")["isFraud"].agg(rows="size", rate="mean")
audit_summary = {
    "rows": int(len(transactions)),
    "frauds": int(transactions["isFraud"].sum()),
    "fraud_rate": float(transactions["isFraud"].mean()),
    "dt_days_min": float(transactions["TransactionDT"].min() / SECONDS_PER_DAY),
    "dt_days_max": float(transactions["TransactionDT"].max() / SECONDS_PER_DAY),
    "sorted_by_time": bool(transactions["TransactionDT"].is_monotonic_increasing),
    "dup_transaction_id": int(transactions["TransactionID"].duplicated().sum()),
    "identity_rows": int(len(identity)),
    "identity_cover": float(transactions["TransactionID"].isin(identity["TransactionID"]).mean()),
    "amt_median": float(transactions["TransactionAmt"].median()),
    "amt_max": float(transactions["TransactionAmt"].max()),
    "productcd": {
        code: {"rows": int(row.rows), "rate": float(row.rate)}
        for code, row in by_product.iterrows()
    },
    "weekly_rows_w0_w4_w26": [int(weekly.loc[i, "rows"]) for i in (0, 1, 2, 3, 4, 26)],
}
brief_checks = [
    ("rows", 590540, audit_summary["rows"]),
    ("frauds", 20663, audit_summary["frauds"]),
    ("fraud_rate_pct_2dp", 3.50, round(audit_summary["fraud_rate"] * 100, 2)),
    ("dt_days_min_1dp", 1.0, round(audit_summary["dt_days_min"], 1)),
    ("dt_days_max_1dp", 183.0, round(audit_summary["dt_days_max"], 1)),
    ("sorted", True, audit_summary["sorted_by_time"]),
    ("dup_ids", 0, audit_summary["dup_transaction_id"]),
    ("identity_rows", 144233, audit_summary["identity_rows"]),
    ("identity_cover_pct_1dp", 24.4, round(audit_summary["identity_cover"] * 100, 1)),
    ("amt_median_2dp", 68.77, round(audit_summary["amt_median"], 2)),
    ("amt_max", 31937, round(audit_summary["amt_max"])),
    ("C_rows", 68519, audit_summary["productcd"]["C"]["rows"]),
    ("W_rows", 439670, audit_summary["productcd"]["W"]["rows"]),
    ("C_rate_pct_1dp", 11.7, round(audit_summary["productcd"]["C"]["rate"] * 100, 1)),
    ("S_rate_pct_1dp", 5.9, round(audit_summary["productcd"]["S"]["rate"] * 100, 1)),
    ("H_rate_pct_1dp", 4.8, round(audit_summary["productcd"]["H"]["rate"] * 100, 1)),
    ("R_rate_pct_1dp", 3.8, round(audit_summary["productcd"]["R"]["rate"] * 100, 1)),
    ("W_rate_pct_1dp", 2.0, round(audit_summary["productcd"]["W"]["rate"] * 100, 1)),
    ("w0_rows", 23810, audit_summary["weekly_rows_w0_w4_w26"][0]),
    ("w1_rows", 27803, audit_summary["weekly_rows_w0_w4_w26"][1]),
    ("w2_rows", 34470, audit_summary["weekly_rows_w0_w4_w26"][2]),
    ("w3_rows", 37251, audit_summary["weekly_rows_w0_w4_w26"][3]),
    ("w4_rows", 24041, audit_summary["weekly_rows_w0_w4_w26"][4]),
    ("w26_rows", 2754, audit_summary["weekly_rows_w0_w4_w26"][5]),
]
audit_summary["checks"] = [
    {"name": name, "expected": expected, "actual": actual, "match": expected == actual}
    for name, expected, actual in brief_checks
]
with open(ROOT / "results/data_audit.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(audit_summary, fh, indent=2)

transactions["week"] = week
transactions["has_id"] = transactions["TransactionID"].isin(identity["TransactionID"])
by_week = transactions.groupby("week")
product_w = transactions[transactions["ProductCD"] == "W"]
product_non_w = transactions[transactions["ProductCD"] != "W"]
week_mix = pd.DataFrame(
    {
        "rows": by_week.size(),
        "rate": by_week["isFraud"].mean(),
        "shareW": by_week["ProductCD"].apply(lambda series: (series == "W").mean()),
        "shareC": by_week["ProductCD"].apply(lambda series: (series == "C").mean()),
        "id_cover": by_week["has_id"].mean(),
        "med_amt": by_week["TransactionAmt"].median(),
        "rate_W": product_w.groupby("week")["isFraud"].mean(),
        "rate_nonW": product_non_w.groupby("week")["isFraud"].mean(),
    }
)
week_mix.to_csv(ROOT / "results/week_mix.csv", float_format="%.4f")
print("MISMATCHES:", sum(1 for check in audit_summary["checks"] if not check["match"]))
