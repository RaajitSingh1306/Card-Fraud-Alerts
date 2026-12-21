# causal_test.py - truncate-and-compare look-ahead test for causal_features
import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import numpy as np, pandas as pd
from src.features import ROOT, causal_features  # noqa: E402
df = pd.read_csv(ROOT / "data/train_transaction.csv", usecols=["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1"])
df = df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
full = causal_features(df)
leak_full = df["TransactionAmt"].groupby(df["card1"]).transform("mean").to_numpy()
cuts = [int(x) for x in np.linspace(0.05, 0.95, 20) * len(df)]
bad = {c: 0 for c in full.columns}
leak_bad = 0
for cut in cuts:
    t = df.iloc[:cut]
    f = causal_features(t)
    for c in full.columns:
        ok = np.isclose(full[c].iloc[:cut].to_numpy(), f[c].to_numpy(), rtol=1e-9, atol=0, equal_nan=True)
        bad[c] += int((~ok).sum())
    lt = t["TransactionAmt"].groupby(t["card1"]).transform("mean").to_numpy()
    leak_bad += int((~np.isclose(leak_full[:cut], lt, rtol=1e-9, atol=0, equal_nan=True)).sum())
out = {"rows": int(len(df)), "cuts": cuts, "mismatches_per_feature": bad,
       "leaky_control_mismatches": leak_bad,
       "pass": bool(all(v == 0 for v in bad.values()) and leak_bad > 0)}
with open(ROOT / "results/causal_test.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "cuts"}, indent=1))
