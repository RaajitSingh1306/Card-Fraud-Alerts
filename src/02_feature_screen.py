"""Screen every candidate feature for missingness, cardinality, and train-to-valid/test PSI.

Inputs:
    data/train_transaction.csv, data/train_identity.csv, and results/split.json.
Outputs:
    results/feature_screen.csv.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.features import ROOT, load, psi  # noqa: E402


def feature_group(col):
    if col[0] == "V" and col[1:].isdigit():
        return "V"
    if col[0] in "CDM" and col[1:].isdigit():
        return col[0]
    if col.startswith("card"):
        return "card"
    if col.startswith("addr") or col.startswith("dist"):
        return "addr_dist"
    if "email" in col:
        return "email"
    if col.startswith("id_") or col.startswith("Device"):
        return "identity"
    return "other"


if __name__ == "__main__":
    transactions = pd.read_csv(ROOT / "data/train_transaction.csv")
    identity = pd.read_csv(ROOT / "data/train_identity.csv")
    splits = load()[["TransactionID", "split"]]
    df = (
        transactions.merge(identity, on="TransactionID", how="left")
        .merge(splits, on="TransactionID", how="left")
    )
    skip = {"TransactionID", "isFraud", "TransactionDT", "split"}
    cols = [col for col in df.columns if col not in skip]
    train_df, valid_df, test_df = (df[df["split"] == name] for name in ("train", "valid", "test"))
    rows = []
    for col in cols:
        rows.append(
            {
                "col": col,
                "group": feature_group(col),
                "dtype": "num" if is_numeric_dtype(df[col]) else "cat",
                "miss_train": round(float(train_df[col].isna().mean()), 4),
                "miss_test": round(float(test_df[col].isna().mean()), 4),
                "nunique_train": int(train_df[col].nunique()),
                "psi_tr_va": round(psi(train_df[col], valid_df[col]), 4),
                "psi_tr_te": round(psi(train_df[col], test_df[col]), 4),
            }
        )
    screen_df = pd.DataFrame(rows)
    screen_df.to_csv(ROOT / "results/feature_screen.csv", index=False)
    summary_df = screen_df.groupby("group").agg(
        n=("col", "size"),
        psi_gt_025=("psi_tr_te", lambda val: int((val > 0.25).sum())),
        psi_01_025=("psi_tr_te", lambda val: int(((val > 0.1) & (val <= 0.25)).sum())),
        med_miss=("miss_train", "median"),
    )
    print(summary_df.to_string())
    print(
        screen_df.sort_values("psi_tr_te", ascending=False)
        .head(15)[["col", "group", "miss_train", "miss_test", "psi_tr_va", "psi_tr_te"]]
        .to_string(index=False)
    )
    keep_preview = screen_df[
        screen_df["group"].isin(["card", "addr_dist", "email"])
        | screen_df["col"].isin(["D%d" % i for i in range(1, 16)])
    ]
    print(
        keep_preview[
            ["col", "dtype", "nunique_train", "miss_train", "miss_test", "psi_tr_va", "psi_tr_te"]
        ].to_string(index=False)
    )
