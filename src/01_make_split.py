# make_split.py - locked time split (decision made from week_mix.csv, see README)
import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.features import ROOT  # noqa: E402

tx = pd.read_csv(ROOT / "data/train_transaction.csv", usecols=["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD"])
wk = (tx["TransactionDT"] // (7 * 86400)).astype(int)
def sp(a, b):
    m = (wk >= a) & (wk <= b)
    s = tx[m]
    return {"weeks": [a, b], "dt_start_s": a * 7 * 86400, "dt_end_excl_s": (b + 1) * 7 * 86400,
            "day_min": round(float(s["TransactionDT"].min() / 86400), 2), "day_max": round(float(s["TransactionDT"].max() / 86400), 2),
            "rows": int(len(s)), "frauds": int(s["isFraud"].sum()), "rate": round(float(s["isFraud"].mean()), 4)}
opts = {"A_train0_17": (0, 17), "B_train4_17": (4, 17), "valid18_21": (18, 21), "test22_26": (22, 26)}
cand = []
for k, (a, b) in opts.items():
    s = tx[(wk >= a) & (wk <= b)]
    cand.append({"split": k, "rows": len(s), "frauds": int(s["isFraud"].sum()), "rate": round(s["isFraud"].mean(), 4)})
pd.DataFrame(cand).to_csv(ROOT / "results/split_candidates.csv", index=False)
nonw = tx["ProductCD"] != "W"
out = {
 "primary": {"train": sp(4, 17), "valid": sp(18, 21), "test": sp(22, 26)},
 "sensitivity_train_w0_17": sp(0, 17),
 "gap_weeks": 0,
 "nonW_fraud_rate_w0_3": round(float(tx[nonw & (wk <= 3)]["isFraud"].mean()), 4),
 "nonW_fraud_rate_w4_26": round(float(tx[nonw & (wk >= 4)]["isFraud"].mean()), 4),
 "transactionid_monotone_in_time": bool(tx["TransactionID"].is_monotonic_increasing),
 "transactionid_spearman_vs_dt": round(float(tx["TransactionID"].corr(tx["TransactionDT"], method="spearman")), 4),
 "label_assumption": "labels assumed mature at train time; host says legit = nothing reported within 120 days (Kaggle discussion 101203); weekly rate shows no trailing fall; labelling date unknown",
}
with open(ROOT / "results/split.json", "w", encoding="utf-8", newline="") as f:
    json.dump(out, f, indent=2)
print("split written:", out["primary"]["train"]["rows"], out["primary"]["valid"]["rows"], out["primary"]["test"]["rows"])
