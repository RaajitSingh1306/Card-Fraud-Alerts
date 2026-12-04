# features.py - shared loader, split, metrics (card fraud project)
import json, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score

BASE = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD"]
KEEP_NUM = ["TransactionAmt"]
KEEP_CAT = ["ProductCD"]
SEED = 42
RATES = (0.005, 0.01, 0.02)


def load(path="data/train_transaction.csv", cols=None, sens=False):
    cols = sorted(set(cols or []) | set(BASE))
    df = pd.read_csv(path, usecols=cols)
    cfg = json.load(open("results/split.json", encoding="utf-8"))
    p = cfg["primary"]
    df["week"] = (df["TransactionDT"] // (7 * 86400)).astype(int)
    df["split"] = "unused"
    tr = cfg["sensitivity_train_w0_17"]["weeks"] if sens else p["train"]["weeks"]
    spans = {"train": tr, "valid": p["valid"]["weeks"], "test": p["test"]["weeks"]}
    for name, (a, b) in spans.items():
        df.loc[(df["week"] >= a) & (df["week"] <= b), "split"] = name
    return df


def pr_auc(y, s):
    return float(average_precision_score(y, s))


def at_rates(y, s, rates=RATES, seed=SEED):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    r = np.random.default_rng(seed).random(len(s))
    order = np.lexsort((r, -s))  # score desc, seeded random tie-break
    tp_cum = np.cumsum(y[order])
    pos = int(y.sum())
    out = {}
    for q in rates:
        k = int(round(q * len(s)))
        tp = int(tp_cum[k - 1])
        out[str(q)] = {"k": k, "tp": tp, "precision": round(tp / k, 4), "recall": round(tp / pos, 4)}
    return out


def env():
    return {"python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__, "seed": SEED}


def causal_features(df):
    """df sorted by time. Label-free; each row sees only earlier rows of its key."""
    assert df["TransactionDT"].is_monotonic_increasing
    out = pd.DataFrame(index=df.index)
    amt = df["TransactionAmt"]
    keys = {"card": df["card1"].astype(str),
            "ca": df["card1"].astype(str) + "_" + df["addr1"].astype(str)}
    for name, k in keys.items():
        n = amt.groupby(k).cumcount()
        out[name + "_n_prior"] = n
        prev_mean = (amt.groupby(k).cumsum() - amt) / n.replace(0, np.nan)
        out[name + "_amt_ratio"] = amt / prev_mean
        out[name + "_gap_s"] = df["TransactionDT"].groupby(k).diff()
    return out
