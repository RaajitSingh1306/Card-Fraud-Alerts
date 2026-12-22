"""Evaluate expected-cost alert savings on test weeks under p * TransactionAmt > c and fixed caps.

Inputs:
    data/train_transaction.csv, results/split.json, and scores/{A_base,C_plus_CD}.npz.
Outputs:
    results/cost_view.json.
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features import ROOT, SEED, load  # noqa: E402

N_BOOTSTRAPS = 1000
EPS = 1e-6
REVIEW_COSTS = [1, 2, 5, 10]

df = load(cols=["card1"])
valid_df = df[df["split"] == "valid"]
test_df = df[df["split"] == "test"]
y_valid = valid_df["isFraud"].values
y_test = test_df["isFraud"].values
amounts = test_df["TransactionAmt"].values
card_codes, unique_cards = pd.factorize(test_df["card1"])
n_clusters = len(unique_cards)
rng = np.random.default_rng(SEED)
draws = [
    np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
    for _ in range(N_BOOTSTRAPS)
]


def logit(probs):
    clipped = np.clip(probs, EPS, 1 - EPS)
    return np.log(clipped / (1 - clipped))


probs = {}
for name in ("A_base", "C_plus_CD"):
    npz = np.load(ROOT / ("scores/" + name + ".npz"))
    valid_scores = npz["valid"].astype(float)
    test_scores = npz["test"].astype(float)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(valid_scores).reshape(-1, 1), y_valid)
    probs[name + " platt"] = platt.predict_proba(logit(test_scores).reshape(-1, 1))[:, 1]
    probs[name + " raw"] = test_scores

fraud_amt = float((y_test * amounts).sum())
out = {
    "rule": "alert if p*TransactionAmt > c; an alert on a fraud saves its full amount",
    "assumptions": (
        "review costs c in (1, 2, 5, 10) are assumptions; loss of a missed fraud = TransactionAmt; "
        "no fees, recoveries or customer friction"
    ),
    "test_rows": int(len(y_test)),
    "test_frauds": int(y_test.sum()),
    "no_alert_cost_total_fraud_amt": round(fraud_amt, 2),
    "c": {},
    "capacity_rates": {},
}
net_value_by_model_cost = {}
for cost in REVIEW_COSTS:
    oracle = float(np.maximum(amounts - cost, 0)[y_test == 1].sum())
    cost_summary = {"oracle_savings": round(oracle, 2), "models": {}}
    for model_name, preds in probs.items():
        alert = preds * amounts > cost
        row_net_value = np.where(alert, y_test * amounts - cost, 0.0)
        net_value_by_model_cost[(model_name, cost)] = row_net_value
        cost_summary["models"][model_name] = {
            "alerts": int(alert.sum()),
            "alert_rate": round(float(alert.mean()), 4),
            "frauds_caught": int((alert & (y_test == 1)).sum()),
            "fraud_amt_caught": round(float((y_test * amounts)[alert].sum()), 2),
            "savings": round(float(row_net_value.sum()), 2),
            "pct_of_oracle": round(float(row_net_value.sum()) / oracle, 4),
        }
    out["c"][str(cost)] = cost_summary

model_pairs = [
    ("C_plus_CD platt", "A_base platt"),
    ("A_base platt", "A_base raw"),
    ("C_plus_CD platt", "C_plus_CD raw"),
]
boot_diffs = {(a, b, cost): np.empty(N_BOOTSTRAPS) for a, b in model_pairs for cost in REVIEW_COSTS}
for i, draw in enumerate(draws):
    sample_weights = draw[card_codes]
    for a, b in model_pairs:
        for cost in REVIEW_COSTS:
            boot_diffs[(a, b, cost)][i] = sample_weights @ (
                net_value_by_model_cost[(a, cost)] - net_value_by_model_cost[(b, cost)]
            )

out["diffs"] = {}
for a, b in model_pairs:
    for cost in REVIEW_COSTS:
        lo, hi = np.percentile(boot_diffs[(a, b, cost)], [2.5, 97.5])
        point_est = float(
            net_value_by_model_cost[(a, cost)].sum() - net_value_by_model_cost[(b, cost)].sum()
        )
        out["diffs"]["savings %s minus %s, c=%s" % (a, b, cost)] = {
            "point": round(point_est, 2),
            "lo": round(float(lo), 2),
            "hi": round(float(hi), 2),
            "supported": bool(lo > 0 or hi < 0),
        }

# Capacity-constrained cost view at 0.5%, 1%, 2% alert rates (ranked by expected loss p * TransactionAmt)
for rate in (0.005, 0.01, 0.02):
    k = int(round(rate * len(y_test)))
    rate_key = str(rate)
    out["capacity_rates"][rate_key] = {"k": k, "models": {}}
    for model_name in ("A_base platt", "C_plus_CD platt"):
        preds = probs[model_name]
        top_idx = np.argpartition(preds * amounts, -k)[-k:]
        alert = np.zeros(len(y_test), dtype=bool)
        alert[top_idx] = True
        fraud_amt_caught = float((y_test * amounts)[alert].sum())
        fp_count = int((alert & (y_test == 0)).sum())
        by_c = {}
        for cost in REVIEW_COSTS:
            fp_cost = round(float(fp_count * cost), 2)
            all_rev_cost = round(float(k * cost), 2)
            net_savings = round(fraud_amt_caught - all_rev_cost, 2)
            by_c[str(cost)] = {
                "fraud_amt_caught": round(fraud_amt_caught, 2),
                "fp_review_cost": fp_cost,
                "total_review_cost": all_rev_cost,
                "net_savings": net_savings,
            }
        out["capacity_rates"][rate_key]["models"][model_name] = by_c

with open(ROOT / "results/cost_view.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(out, fh, indent=2)
print("test frauds", out["test_frauds"], "total fraud amt", out["no_alert_cost_total_fraud_amt"])
for cost in REVIEW_COSTS:
    cost_summary = out["c"][str(cost)]
    print("c =", cost, "oracle savings", cost_summary["oracle_savings"])
    for model_name in probs:
        print("  ", model_name, cost_summary["models"][model_name])
for key, val in out["diffs"].items():
    print(key, val)
