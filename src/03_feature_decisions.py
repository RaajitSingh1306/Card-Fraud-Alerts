"""Apply the validation-only PSI screening rule (zero test peek) to feature_screen.csv.

Inputs:
    results/feature_screen.csv.
Outputs:
    results/feature_decisions.csv and results/feature_keep.json.
"""
import csv
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.features import ROOT  # noqa: E402

screen_df = pd.read_csv(ROOT / "results/feature_screen.csv")
PSI_LIMIT = 0.25
groups = screen_df["group"]
kept_df = screen_df[screen_df["psi_tr_va"] <= PSI_LIMIT]
dropped_df = screen_df[screen_df["psi_tr_va"] > PSI_LIMIT]
keep_cols = kept_df[
    kept_df["group"].isin(["other", "card", "addr_dist", "email", "C", "D", "M", "identity"])
]["col"].tolist()
v_cols = screen_df[groups == "V"]["col"].tolist()


def max_psi_tr_va(mask):
    return round(float(screen_df[mask]["psi_tr_va"].max()), 4)


def count_moderate_psi(mask):
    vals = screen_df[mask]["psi_tr_va"]
    return int(((vals > 0.1) & (vals <= PSI_LIMIT)).sum())


d11_row = screen_df[screen_df["col"] == "D11"].iloc[0]
num_identity_cols = int((kept_df["group"] == "identity").sum())
rows = [
    ("feature", "decision", "reason", "status"),
    ("TransactionID", "drop", "time proxy (Spearman 1.0 vs DT)", "decided"),
    ("TransactionDT raw", "drop as feature", "test weeks lie beyond train range; used for split only", "decided"),
    ("prior fraud label on entity", "banned", "labels arrive up to 120 days late and propagate along entities", "decided"),
    ("TransactionAmt, ProductCD", "keep", "available at scoring time", "decided"),
    (
        "card1-6, addr1-2, dist1-2, P/R_emaildomain",
        "keep",
        f"max PSI train-valid {max_psi_tr_va(groups.isin(['card', 'addr_dist', 'email']))}",
        "decided",
    ),
    (
        "C1-C14",
        "keep, provisional",
        f"max PSI train-valid {max_psi_tr_va(groups == 'C')}; look-ahead unresolved, uid_probe inconclusive",
        "decided: ablation set 1",
    ),
    (
        "D1-D15",
        "keep, provisional",
        f"max PSI train-valid {max_psi_tr_va(groups == 'D')}; D11 train missing {d11_row['miss_train']:.3f}, "
        f"PSI train-valid {d11_row['psi_tr_va']:.3f}; look-ahead unresolved",
        "decided: ablation set 1",
    ),
    (
        "M1-M9",
        "keep",
        f"max PSI train-valid {max_psi_tr_va(groups == 'M')}; {count_moderate_psi(groups == 'M')} cols in 0.10-0.25 band",
        "decided",
    ),
    (
        f"identity ({num_identity_cols} cols)",
        "keep, NaN as missing",
        "train-valid PSI <= 0.25; coverage 14-56% by week",
        "decided",
    ),
    (
        ", ".join(dropped_df["col"]),
        "drop",
        "train-valid PSI > 0.25: "
        + "; ".join(f"{col} {psi_val}" for col, psi_val in zip(dropped_df["col"], dropped_df["psi_tr_va"])),
        "decided",
    ),
    (
        f"V1-V339 ({len(v_cols)} cols)",
        "exclude from primary; sensitivity run",
        f"provenance unknown, not reproducible at scoring; {count_moderate_psi(groups == 'V')} cols train-valid PSI 0.10-0.25",
        "decided",
    ),
]
with open(ROOT / "results/feature_decisions.csv", "w", encoding="utf-8", newline="") as fh:
    csv.writer(fh, lineterminator="\n").writerows(rows)
with open(ROOT / "results/feature_keep.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(
        {
            "psi_limit": PSI_LIMIT,
            "screen_metric": "psi_tr_va",
            "keep": keep_cols,
            "sensitivity_v": v_cols,
            "dropped_psi": dropped_df["col"].tolist(),
        },
        fh,
        indent=1,
    )
for row in rows[1:]:
    print(" | ".join(row))
print("keep cols:", len(keep_cols), "V cols:", len(v_cols), "dropped (train-valid PSI):", dropped_df["col"].tolist())
