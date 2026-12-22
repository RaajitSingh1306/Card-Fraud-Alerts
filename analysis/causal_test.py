"""Verify causal_features has zero look-ahead via truncate-and-compare across 20 time cuts.

Inputs:
    data/train_transaction.csv.
Outputs:
    results/causal_test.json.
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from src.features import ROOT, causal_features  # noqa: E402

df = pd.read_csv(
    ROOT / "data/train_transaction.csv",
    usecols=["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1"],
)
df = df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
full_features = causal_features(df)
leaky_full = df["TransactionAmt"].groupby(df["card1"]).transform("mean").to_numpy()
cuts = [int(frac) for frac in np.linspace(0.05, 0.95, 20) * len(df)]
mismatches = {col: 0 for col in full_features.columns}
leaky_mismatches = 0
for cut in cuts:
    truncated_df = df.iloc[:cut]
    truncated_features = causal_features(truncated_df)
    for col in full_features.columns:
        matches = np.isclose(
            full_features[col].iloc[:cut].to_numpy(),
            truncated_features[col].to_numpy(),
            rtol=1e-9,
            atol=0,
            equal_nan=True,
        )
        mismatches[col] += int((~matches).sum())
    leaky_truncated = truncated_df["TransactionAmt"].groupby(truncated_df["card1"]).transform("mean").to_numpy()
    leaky_mismatches += int(
        (~np.isclose(leaky_full[:cut], leaky_truncated, rtol=1e-9, atol=0, equal_nan=True)).sum()
    )
out = {
    "rows": int(len(df)),
    "cuts": cuts,
    "mismatches_per_feature": mismatches,
    "leaky_control_mismatches": leaky_mismatches,
    "pass": bool(all(count == 0 for count in mismatches.values()) and leaky_mismatches > 0),
}
with open(ROOT / "results/causal_test.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps({key: val for key, val in out.items() if key != "cuts"}, indent=1))
