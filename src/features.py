"""Shared data loader, time-split assignment, evaluation metrics, causal features, and PSI helpers.

Inputs:
    data/train_transaction.csv (default) and results/split.json.
Outputs:
    In-memory DataFrames, metric dicts, and drift scores consumed by src/, analysis/, and app/.
"""
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
BASE = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD"]
KEEP_NUM = ["TransactionAmt"]
KEEP_CAT = ["ProductCD"]
SEED = 42
RATES = (0.005, 0.01, 0.02)


def load(path=None, cols=None, sens=False):
    path = ROOT / "data/train_transaction.csv" if path is None else path
    cols = sorted(set(cols or []) | set(BASE))
    df = pd.read_csv(path, usecols=cols)
    split_config = json.load(open(ROOT / "results/split.json", encoding="utf-8"))
    primary_split = split_config["primary"]
    df["week"] = (df["TransactionDT"] // (7 * 86400)).astype(int)
    df["split"] = "unused"
    train_weeks = (
        split_config["sensitivity_train_w0_17"]["weeks"]
        if sens
        else primary_split["train"]["weeks"]
    )
    spans = {
        "train": train_weeks,
        "valid": primary_split["valid"]["weeks"],
        "test": primary_split["test"]["weeks"],
    }
    for name, (start_week, end_week) in spans.items():
        df.loc[(df["week"] >= start_week) & (df["week"] <= end_week), "split"] = name
    return df


def pr_auc(y, scores):
    return float(average_precision_score(y, scores))


def at_rates(y, scores, rates=RATES, seed=SEED):
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    tie_breaker = np.random.default_rng(seed).random(len(scores))
    order = np.lexsort((tie_breaker, -scores))  # score desc, seeded random tie-break
    tp_cum = np.cumsum(y[order])
    positives = int(y.sum())
    out = {}
    for rate in rates:
        k = int(round(rate * len(scores)))
        tp = int(tp_cum[k - 1])
        out[str(rate)] = {
            "k": k,
            "tp": tp,
            "precision": round(tp / k, 4),
            "recall": round(tp / positives, 4),
        }
    return out


def env():
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "seed": SEED,
    }


def causal_features(df):
    """Compute label-free causal features; df must be sorted by TransactionDT."""
    assert df["TransactionDT"].is_monotonic_increasing
    out = pd.DataFrame(index=df.index)
    amt = df["TransactionAmt"]
    keys = {
        "card": df["card1"].astype(str),
        "ca": df["card1"].astype(str) + "_" + df["addr1"].astype(str),
    }
    for name, key in keys.items():
        prior_count = amt.groupby(key).cumcount()
        out[name + "_n_prior"] = prior_count
        prev_mean = (amt.groupby(key).cumsum() - amt) / prior_count.replace(0, np.nan)
        out[name + "_amt_ratio"] = amt / prev_mean
        out[name + "_gap_s"] = df["TransactionDT"].groupby(key).diff()
    return out


def bins(a, b):
    if not is_numeric_dtype(a):
        top = set(a.dropna().value_counts().index[:20])
        allowed = top | {"__na__"}

        def bucketize(series):
            filled = series.astype(object).where(series.notna(), "__na__")
            return filled.where(lambda val: val.isin(allowed), "other")

        return bucketize(a), bucketize(b)

    edges = np.unique(a.dropna().quantile(np.linspace(0, 1, 11)[1:-1]).values)

    def digitize_series(series):
        return pd.Series(
            np.where(series.isna().values, -1, np.digitize(series.values.astype(float), edges))
        )

    return digitize_series(a), digitize_series(b)


def psi(a, b):
    binned_a, binned_b = bins(a, b)
    dist_a = binned_a.value_counts(normalize=True)
    dist_b = binned_b.value_counts(normalize=True)
    all_bins = dist_a.index.union(dist_b.index)
    dist_a = dist_a.reindex(all_bins).fillna(0) + 1e-4
    dist_b = dist_b.reindex(all_bins).fillna(0) + 1e-4
    return float(((dist_b - dist_a) * np.log(dist_b / dist_a)).sum())
