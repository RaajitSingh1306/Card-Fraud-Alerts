"""Measure score PSI (reference = valid) and weekly PR-AUC / precision@1% drift.

Inputs:
    data/train_transaction.csv, results/split.json, and scores/{A_base,C_plus_CD}.npz.
Outputs:
    results/drift_by_week.csv and results/drift.json.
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

from src.features import ROOT, SEED, at_rates, load, psi  # noqa: E402

N_BOOTSTRAPS = 500
names = ["A_base", "C_plus_CD"]
df = load(cols=["card1"])
valid_df = df[df["split"] == "valid"]
test_df = df[df["split"] == "test"]
score_files = {model_name: np.load(ROOT / ("scores/" + model_name + ".npz")) for model_name in names}
rng = np.random.default_rng(SEED)
out = {
    "reference_for_score_psi": "valid",
    "resamples": N_BOOTSTRAPS,
    "seed": SEED,
    "unit": "card1 clusters within week",
    "week_26_partial": True,
    "score_psi": {},
}
for model_name in names:
    valid_scores = pd.Series(score_files[model_name]["valid"].astype(float))
    test_scores = pd.Series(score_files[model_name]["test"].astype(float))
    psi_by_window = {"valid_vs_test": round(psi(valid_scores, test_scores), 4)}
    for week in sorted(test_df["week"].unique()):
        mask = (test_df["week"] == week).values
        psi_by_window["w%d" % week] = round(
            psi(valid_scores, test_scores[mask].reset_index(drop=True)), 4
        )
    out["score_psi"][model_name] = psi_by_window

rows = []
for split, split_df in (("valid", valid_df), ("test", test_df)):
    for week in sorted(split_df["week"].unique()):
        mask = (split_df["week"] == week).values
        y = split_df["isFraud"].values[mask]
        card_codes, unique_cards = pd.factorize(split_df["card1"].values[mask])
        n_clusters = len(unique_cards)
        draws = [
            np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)[card_codes]
            for _ in range(N_BOOTSTRAPS)
        ]
        row = {
            "week": int(week),
            "split": split,
            "rows": int(mask.sum()),
            "frauds": int(y.sum()),
            "prev": round(float(y.mean()), 4),
        }
        for model_name in names:
            week_scores = score_files[model_name][split].astype(float)[mask]
            boot_scores = np.array(
                [ap(y, week_scores, sample_weight=sample_weights) for sample_weights in draws]
            )
            lo, hi = np.percentile(boot_scores, [2.5, 97.5])
            row[model_name + "_pr_auc"] = round(float(ap(y, week_scores)), 4)
            row[model_name + "_lo"] = round(float(lo), 4)
            row[model_name + "_hi"] = round(float(hi), 4)
            row[model_name + "_recall_1pct"] = at_rates(y, week_scores, (0.01,))["0.01"]["recall"]
            row[model_name + "_precision_1pct"] = at_rates(y, week_scores, (0.01,))["0.01"]["precision"]
        rows.append(row)

weekly_df = pd.DataFrame(rows)
weekly_df.to_csv(ROOT / "results/drift_by_week.csv", index=False)
with open(ROOT / "results/drift.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out["score_psi"], indent=1))
print(weekly_df.to_string(index=False))
