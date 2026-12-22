"""Fit Platt and isotonic calibration on validation scores and evaluate on test scores.

Inputs:
    data/train_transaction.csv, results/split.json, and scores/{A_base,C_plus_CD}.npz.
Outputs:
    results/calibration.json and results/calibration_bins.csv.
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap

from src.features import ROOT, SEED, load  # noqa: E402

N_BOOTSTRAPS = 1000
EPS = 1e-6

df = load(cols=["card1"])
valid_df = df[df["split"] == "valid"]
test_df = df[df["split"] == "test"]
y_valid = valid_df["isFraud"].values
y_test = test_df["isFraud"].values
card_codes, unique_cards = pd.factorize(test_df["card1"])
n_clusters = len(unique_cards)


def logit(probs):
    clipped = np.clip(probs, EPS, 1 - EPS)
    return np.log(clipped / (1 - clipped))


def brier(y, probs, weights=None):
    return float(np.average((probs - y) ** 2, weights=weights))


def logloss(y, probs):
    clipped = np.clip(probs, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)))


def ece(y, probs, bins=10):
    bin_idx = pd.qcut(pd.Series(probs).rank(method="first"), bins, labels=False)
    bin_stats = (
        pd.DataFrame({"y": y, "p": probs, "q": bin_idx})
        .groupby("q")
        .agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))
    )
    ece_value = float((bin_stats["n"] * (bin_stats["p"] - bin_stats["y"]).abs()).sum() / bin_stats["n"].sum())
    return ece_value, bin_stats


rng = np.random.default_rng(SEED)
weight_draws = [
    np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)[card_codes]
    for _ in range(N_BOOTSTRAPS)
]
out = {
    "fit_on": "valid",
    "eval_on": "test",
    "resamples": N_BOOTSTRAPS,
    "seed": SEED,
    "unit": "card1 clusters",
    "valid_prevalence": round(float(y_valid.mean()), 4),
    "test_prevalence": round(float(y_test.mean()), 4),
    "sets": {},
}
rows = []
for name in ("A_base", "C_plus_CD"):
    npz = np.load(ROOT / ("scores/" + name + ".npz"))
    valid_scores = npz["valid"].astype(float)
    test_scores = npz["test"].astype(float)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(valid_scores).reshape(-1, 1), y_valid)
    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(valid_scores, y_valid)
    calibrated_scores = {
        "raw": test_scores,
        "platt": platt.predict_proba(logit(test_scores).reshape(-1, 1))[:, 1],
        "isotonic": isotonic.predict(test_scores),
    }
    set_results = {}
    for method, preds in calibrated_scores.items():
        ece_val, bin_stats = ece(y_test, preds)
        set_results[method] = {
            "brier": round(brier(y_test, preds), 5),
            "logloss": round(logloss(y_test, preds), 5),
            "ece": round(ece_val, 5),
            "mean_pred": round(float(preds.mean()), 4),
            "pr_auc": round(float(ap(y_test, preds)), 4),
        }
        for bin_idx, row in bin_stats.iterrows():
            rows.append(
                {
                    "set": name,
                    "method": method,
                    "bin": int(bin_idx),
                    "n": int(row["n"]),
                    "mean_pred": round(float(row["p"]), 5),
                    "obs_rate": round(float(row["y"]), 5),
                }
            )
    set_results["platt_pr_auc_matches_raw"] = bool(
        abs(set_results["platt"]["pr_auc"] - set_results["raw"]["pr_auc"]) < 1e-4
    )
    brier_boots = {
        method: np.array([brier(y_test, preds, sample_weights) for sample_weights in weight_draws])
        for method, preds in calibrated_scores.items()
    }
    set_results["diffs"] = {}
    for method in ("platt", "isotonic"):
        diff = brier_boots["raw"] - brier_boots[method]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        set_results["diffs"]["brier raw minus " + method] = {
            "point": round(set_results["raw"]["brier"] - set_results[method]["brier"], 5),
            "lo": round(float(lo), 5),
            "hi": round(float(hi), 5),
            "supported": bool(lo > 0 or hi < 0),
        }
    out["sets"][name] = set_results
    print(name)
    for method in ("raw", "platt", "isotonic"):
        print("  ", method, set_results[method])
    print("   platt PR-AUC matches raw:", set_results["platt_pr_auc_matches_raw"])
    for key, val in set_results["diffs"].items():
        print("  ", key, val)
print("valid prev", out["valid_prevalence"], "test prev", out["test_prevalence"])
with open(ROOT / "results/calibration.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(out, fh, indent=2)
pd.DataFrame(rows).to_csv(ROOT / "results/calibration_bins.csv", index=False)
