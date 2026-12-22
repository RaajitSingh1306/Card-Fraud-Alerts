"""Lock the out-of-time train/valid/test split from weekly transaction timestamps.

Inputs:
    data/train_transaction.csv.
Outputs:
    results/split_candidates.csv and results/split.json.
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.features import ROOT  # noqa: E402

transactions = pd.read_csv(
    ROOT / "data/train_transaction.csv",
    usecols=["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD"],
)
week = (transactions["TransactionDT"] // (7 * 86400)).astype(int)


def summarize_split(start_week, end_week):
    mask = (week >= start_week) & (week <= end_week)
    subset = transactions[mask]
    return {
        "weeks": [start_week, end_week],
        "dt_start_s": start_week * 7 * 86400,
        "dt_end_excl_s": (end_week + 1) * 7 * 86400,
        "day_min": round(float(subset["TransactionDT"].min() / 86400), 2),
        "day_max": round(float(subset["TransactionDT"].max() / 86400), 2),
        "rows": int(len(subset)),
        "frauds": int(subset["isFraud"].sum()),
        "rate": round(float(subset["isFraud"].mean()), 4),
    }


candidate_ranges = {
    "A_train0_17": (0, 17),
    "B_train4_17": (4, 17),
    "valid18_21": (18, 21),
    "test22_26": (22, 26),
}
candidates = []
for split_name, (start_week, end_week) in candidate_ranges.items():
    subset = transactions[(week >= start_week) & (week <= end_week)]
    candidates.append(
        {
            "split": split_name,
            "rows": len(subset),
            "frauds": int(subset["isFraud"].sum()),
            "rate": round(subset["isFraud"].mean(), 4),
        }
    )
pd.DataFrame(candidates).to_csv(ROOT / "results/split_candidates.csv", index=False)

is_non_w = transactions["ProductCD"] != "W"
split_summary = {
    "primary": {"train": summarize_split(4, 17), "valid": summarize_split(18, 21), "test": summarize_split(22, 26)},
    "sensitivity_train_w0_17": summarize_split(0, 17),
    "gap_weeks": 0,
    "nonW_fraud_rate_w0_3": round(float(transactions[is_non_w & (week <= 3)]["isFraud"].mean()), 4),
    "nonW_fraud_rate_w4_26": round(float(transactions[is_non_w & (week >= 4)]["isFraud"].mean()), 4),
    "transactionid_monotone_in_time": bool(transactions["TransactionID"].is_monotonic_increasing),
    "transactionid_spearman_vs_dt": round(
        float(transactions["TransactionID"].corr(transactions["TransactionDT"], method="spearman")), 4
    ),
    "label_assumption": (
        "labels assumed mature at train time; host says legit = nothing reported within 120 days "
        "(Kaggle discussion 101203); weekly rate shows no trailing fall; labelling date unknown"
    ),
}
with open(ROOT / "results/split.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(split_summary, fh, indent=2)
print(
    "split written:",
    split_summary["primary"]["train"]["rows"],
    split_summary["primary"]["valid"]["rows"],
    split_summary["primary"]["test"]["rows"],
)
