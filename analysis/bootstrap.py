"""Compute card1-cluster bootstrap confidence intervals for PR-AUC and pairwise differences.

Inputs:
    data/train_transaction.csv, results/gbm_ablation.json, and scores/{A_base,B_causal,C_plus_CD,D_plus_V}.npz.
Outputs:
    results/bootstrap_pr_auc.json.
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

from src.features import ROOT, SEED, load  # noqa: E402

N_BOOTSTRAPS = 1000
df = load(cols=["card1"])
gbm_results = json.load(open(ROOT / "results/gbm_ablation.json", encoding="utf-8"))
names = ["A_base", "B_causal", "C_plus_CD", "D_plus_V"]
score_files = {model_name: np.load(ROOT / ("scores/" + model_name + ".npz")) for model_name in names}
pairs = [("B_causal", "A_base"), ("C_plus_CD", "B_causal"), ("D_plus_V", "C_plus_CD")]
rng = np.random.default_rng(SEED)
out = {
    "resamples": N_BOOTSTRAPS,
    "seed": SEED,
    "unit": "card1 clusters",
    "interval": "95% percentile",
    "rule": "supported only if interval excludes 0",
}
for split in ("valid", "test"):
    split_df = df[df["split"] == split]
    y = split_df["isFraud"].values
    card_codes, unique_cards = pd.factorize(split_df["card1"])
    n_clusters = len(unique_cards)
    split_scores = {model_name: score_files[model_name][split].astype(float) for model_name in names}
    for model_name in names:
        assert len(split_scores[model_name]) == len(y)
    point_estimates = {model_name: float(ap(y, split_scores[model_name])) for model_name in names}
    saved = {model_name: gbm_results["sets"][model_name][split]["pr_auc"] for model_name in names}
    boots = {model_name: np.empty(N_BOOTSTRAPS) for model_name in names}
    for boot_idx in range(N_BOOTSTRAPS):
        sample_weights = np.bincount(
            rng.integers(0, n_clusters, n_clusters), minlength=n_clusters
        )[card_codes]
        for model_name in names:
            boots[model_name][boot_idx] = ap(y, split_scores[model_name], sample_weight=sample_weights)
    split_results = {"rows": int(len(y)), "clusters": int(n_clusters), "sets": {}, "diffs": {}}
    for model_name in names:
        lo, hi = np.percentile(boots[model_name], [2.5, 97.5])
        split_results["sets"][model_name] = {
            "pr_auc": round(point_estimates[model_name], 4),
            "saved_in_gbm_json": saved[model_name],
            "reproduces": bool(abs(point_estimates[model_name] - saved[model_name]) < 5e-4),
            "lo": round(float(lo), 4),
            "hi": round(float(hi), 4),
        }
    for model_a, model_b in pairs:
        diff_boot = boots[model_a] - boots[model_b]
        lo, hi = np.percentile(diff_boot, [2.5, 97.5])
        split_results["diffs"][model_a + " minus " + model_b] = {
            "point": round(point_estimates[model_a] - point_estimates[model_b], 4),
            "lo": round(float(lo), 4),
            "hi": round(float(hi), 4),
            "supported": bool(lo > 0 or hi < 0),
        }
    out[split] = split_results
    print(split, "clusters", n_clusters)
    for model_name in names:
        metrics = split_results["sets"][model_name]
        print(
            "  ",
            model_name,
            metrics["pr_auc"],
            "[",
            metrics["lo"],
            metrics["hi"],
            "]",
            "reproduces" if metrics["reproduces"] else "DIFF vs " + str(metrics["saved_in_gbm_json"]),
        )
    for diff_name, metrics in split_results["diffs"].items():
        print(
            "  ",
            diff_name,
            metrics["point"],
            "[",
            metrics["lo"],
            metrics["hi"],
            "]",
            "supported" if metrics["supported"] else "not supported",
        )
with open(ROOT / "results/bootstrap_pr_auc.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(out, fh, indent=2)
