# feature_decisions.py - applies the train-to-valid PSI rule to results/feature_screen.csv (no test peek)
import csv, json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from src.features import ROOT  # noqa: E402

r = pd.read_csv(ROOT / "results/feature_screen.csv")
LIM = 0.25
g = r["group"]
ok = r[r["psi_tr_va"] <= LIM]
bad = r[r["psi_tr_va"] > LIM]
keep = ok[ok["group"].isin(["other", "card", "addr_dist", "email", "C", "D", "M", "identity"])]["col"].tolist()
vcols = r[g == "V"]["col"].tolist()


def mx(mask):
    return round(float(r[mask]["psi_tr_va"].max()), 4)


def band(mask):
    s = r[mask]["psi_tr_va"]
    return int(((s > 0.1) & (s <= LIM)).sum())


d11 = r[r["col"] == "D11"].iloc[0]
n_id = int((ok["group"] == "identity").sum())
rows = [
    ("feature", "decision", "reason", "status"),
    ("TransactionID", "drop", "time proxy (Spearman 1.0 vs DT)", "decided"),
    ("TransactionDT raw", "drop as feature", "test weeks lie beyond train range; used for split only", "decided"),
    ("prior fraud label on entity", "banned", "labels arrive up to 120 days late and propagate along entities", "decided"),
    ("TransactionAmt, ProductCD", "keep", "available at scoring time", "decided"),
    ("card1-6, addr1-2, dist1-2, P/R_emaildomain", "keep", f"max PSI train-valid {mx(g.isin(['card','addr_dist','email']))}", "decided"),
    ("C1-C14", "keep, provisional", f"max PSI train-valid {mx(g == 'C')}; look-ahead unresolved, uid_probe inconclusive", "decided: ablation set 1"),
    ("D1-D15", "keep, provisional", f"max PSI train-valid {mx(g == 'D')}; D11 train missing {d11['miss_train']:.3f}, PSI train-valid {d11['psi_tr_va']:.3f}; look-ahead unresolved", "decided: ablation set 1"),
    ("M1-M9", "keep", f"max PSI train-valid {mx(g == 'M')}; {band(g == 'M')} cols in 0.10-0.25 band", "decided"),
    (f"identity ({n_id} cols)", "keep, NaN as missing", "train-valid PSI <= 0.25; coverage 14-56% by week", "decided"),
    (", ".join(bad["col"]), "drop", "train-valid PSI > 0.25: " + "; ".join(f"{c} {p}" for c, p in zip(bad["col"], bad["psi_tr_va"])), "decided"),
    (f"V1-V339 ({len(vcols)} cols)", "exclude from primary; sensitivity run", f"provenance unknown, not reproducible at scoring; {band(g == 'V')} cols train-valid PSI 0.10-0.25", "decided"),
]
with open(ROOT / "results/feature_decisions.csv", "w", encoding="utf-8", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
with open(ROOT / "results/feature_keep.json", "w", encoding="utf-8", newline="") as f:
    json.dump(
        {
            "psi_limit": LIM,
            "screen_metric": "psi_tr_va",
            "keep": keep,
            "sensitivity_v": vcols,
            "dropped_psi": bad["col"].tolist(),
        },
        f,
        indent=1,
    )
for x in rows[1:]:
    print(" | ".join(x))
print("keep cols:", len(keep), "V cols:", len(vcols), "dropped (train-valid PSI):", bad["col"].tolist())
