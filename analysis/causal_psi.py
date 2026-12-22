"""Compute train-to-valid/test PSI and split medians for the engineered causal features.

Inputs:
    data/train_transaction.csv and results/split.json.
Outputs:
    results/causal_psi.json.
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.features import ROOT, causal_features, load, psi  # noqa: E402

df = pd.read_csv(
    ROOT / "data/train_transaction.csv",
    usecols=["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1"],
)
df = df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
df = df.merge(load()[["TransactionID", "split"]], on="TransactionID", how="left")
causal_features_df = causal_features(df[["TransactionDT", "TransactionAmt", "card1", "addr1"]])
is_train, is_valid, is_test = (df["split"] == name for name in ("train", "valid", "test"))
out = {"psi": {}, "median": {}}
for col in causal_features_df.columns:
    out["psi"][col] = {
        "tr_va": round(psi(causal_features_df.loc[is_train, col], causal_features_df.loc[is_valid, col]), 4),
        "tr_te": round(psi(causal_features_df.loc[is_train, col], causal_features_df.loc[is_test, col]), 4),
    }
    out["median"][col] = {
        split_name: round(float(causal_features_df.loc[mask, col].median()), 2)
        for split_name, mask in (("train", is_train), ("valid", is_valid), ("test", is_test))
    }
with open(ROOT / "results/causal_psi.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(out, fh, indent=2)
for col in causal_features_df.columns:
    print(col, out["psi"][col], out["median"][col])
