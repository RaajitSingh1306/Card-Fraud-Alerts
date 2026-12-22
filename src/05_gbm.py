"""Train the gradient-boosting ablation (A/B/C/D), sensitivity w0-17 run, and production bundle.

Inputs:
    data/train_transaction.csv, data/train_identity.csv, results/split.json, and results/feature_keep.json.
Outputs:
    scores/*.npz, results/gbm_ablation.json, and models/fraud_pipeline.joblib (Set A + Platt calibrator).
"""
import json
import os
import re
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.features import ROOT, SEED, at_rates, causal_features, env, load, pr_auc  # noqa: E402

os.makedirs(ROOT / "scores", exist_ok=True)
os.makedirs(ROOT / "models", exist_ok=True)

keep = json.load(open(ROOT / "results/feature_keep.json", encoding="utf-8"))
transactions = pd.read_csv(ROOT / "data/train_transaction.csv")
identity = pd.read_csv(ROOT / "data/train_identity.csv")
split_primary = load()[["TransactionID", "split"]]
split_sensitivity = load(sens=True)[["TransactionID", "split"]].rename(columns={"split": "split_sens"})
df = (
    transactions.merge(identity, on="TransactionID", how="left")
    .merge(split_primary, on="TransactionID", how="left")
    .merge(split_sensitivity, on="TransactionID", how="left")
)
del transactions, identity
assert df["TransactionDT"].is_monotonic_increasing and df["TransactionID"].is_monotonic_increasing
causal_features_df = causal_features(df[["TransactionDT", "TransactionAmt", "card1", "addr1"]])
df = pd.concat([df, causal_features_df], axis=1)
causal_cols = causal_features_df.columns.tolist()


def is_c_or_d_column(col):
    return re.fullmatch(r"[CD]\d+", col) is not None


base_cols = [col for col in keep["keep"] if not is_c_or_d_column(col)]
cd_cols = [col for col in keep["keep"] if is_c_or_d_column(col)]
feature_sets = {
    "A_base": base_cols,
    "B_causal": base_cols + causal_cols,
    "C_plus_CD": base_cols + causal_cols + cd_cols,
    "D_plus_V": base_cols + causal_cols + cd_cols + keep["sensitivity_v"],
}

is_train = (df["split"] == "train").values
is_valid = (df["split"] == "valid").values
is_test = (df["split"] == "test").values
is_train_sens = (df["split_sens"] == "train").values
y = df["isFraud"].values

GBM_PARAMS = dict(max_iter=1500, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0)


def encode_features(cols, train_mask):
    X = df[cols].copy()
    cat_flags = []
    vocabs = {}
    for col in cols:
        if is_numeric_dtype(X[col]):
            cat_flags.append(False)
            continue
        top = X.loc[train_mask, col].value_counts().index[:50]
        categories = sorted(set(top) | {"other"})
        vocabs[col] = {"top": list(top), "categories": categories}
        filled = X[col].where(X[col].isin(top) | X[col].isna(), "other")
        codes = pd.Categorical(filled, categories=categories).codes.astype("float32")
        codes[codes < 0] = np.nan
        X[col] = codes
        cat_flags.append(True)
    return X.astype("float32"), np.array(cat_flags), vocabs


def fit_and_eval(cols, train_mask):
    start_time = time.time()
    X, cat_flags, vocabs = encode_features(cols, train_mask)
    model = HistGradientBoostingClassifier(
        categorical_features=cat_flags if cat_flags.any() else None,
        early_stopping=False,
        random_state=SEED,
        **GBM_PARAMS,
    )
    model.fit(X[train_mask], y[train_mask])
    best_iter, best_pr_auc, valid_scores = 0, -1.0, None
    for i, proba in enumerate(model.staged_predict_proba(X[is_valid]), 1):
        if i % 25 == 0:
            score = pr_auc(y[is_valid], proba[:, 1])
            if score > best_pr_auc:
                best_iter, best_pr_auc, valid_scores = i, score, proba[:, 1].copy()
    test_scores = None
    for i, proba in enumerate(model.staged_predict_proba(X[is_test]), 1):
        if i == best_iter:
            test_scores = proba[:, 1].copy()
            break
    info = {
        "n_features": len(cols),
        "best_iter": best_iter,
        "valid": {"pr_auc": round(best_pr_auc, 4), "at": at_rates(y[is_valid], valid_scores)},
        "test": {
            "pr_auc": round(pr_auc(y[is_test], test_scores), 4),
            "at": at_rates(y[is_test], test_scores),
        },
        "seconds": round(time.time() - start_time),
    }
    return model, X, cat_flags, vocabs, valid_scores, test_scores, info


resume = "--resume" in sys.argv
previous_results = (
    json.load(open(ROOT / "results/gbm_ablation.json", encoding="utf-8"))
    if (resume and (ROOT / "results/gbm_ablation.json").exists())
    else {}
)
results = {
    "env": env(),
    "model": "HistGradientBoostingClassifier",
    "params": GBM_PARAMS,
    "split": "primary",
    "sets": {},
    "sensitivity_w0_17": {},
}

for name, cols in feature_sets.items():
    if (
        resume
        and previous_results.get("params") == GBM_PARAMS
        and name in previous_results.get("sets", {})
        and (ROOT / ("scores/" + name + ".npz")).exists()
        and name not in ("A_base", "C_plus_CD")
    ):
        results["sets"][name] = previous_results["sets"][name]
        print("reused", name, results["sets"][name]["best_iter"])
        continue
    model, X, cat_flags, vocabs, valid_scores, test_scores, info = fit_and_eval(cols, is_train)
    np.savez_compressed(
        ROOT / ("scores/" + name + ".npz"),
        valid=valid_scores.astype("float32"),
        test=test_scores.astype("float32"),
    )
    results["sets"][name] = info

    if name == "A_base":
        # Truncate predictor list to best_iter so predict_proba matches staged_predict_proba
        # (n_iter_ is a read-only property returning len(self._predictors))
        model._predictors = model._predictors[: info["best_iter"]]
        test_scores_check = model.predict_proba(X[is_test])[:, 1]
        assert np.max(np.abs(test_scores_check - test_scores)) < 1e-6, (
            "Truncated model mismatch vs staged_predict_proba"
        )
        eps = 1e-6
        valid_scores_clipped = np.clip(valid_scores.astype(float), eps, 1.0 - eps)
        valid_logits = np.log(valid_scores_clipped / (1.0 - valid_scores_clipped)).reshape(-1, 1)
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(valid_logits, y[is_valid])
        sample_test_X = X[is_test].iloc[:5].copy()
        sample_raw_row = {
            col: (None if pd.isna(val) else (val.item() if hasattr(val, "item") else val))
            for col, val in df.loc[is_test, cols].iloc[0].items()
        }
        test_scores_clipped = np.clip(test_scores[:5].astype(float), eps, 1.0 - eps)
        test_logits = np.log(test_scores_clipped / (1.0 - test_scores_clipped)).reshape(-1, 1)
        sample_probs = platt.predict_proba(test_logits)[:, 1]
        artifact = {
            "model_set": name,
            "model": model,
            "platt": platt,
            "features": cols,
            "cat_mask": cat_flags.tolist(),
            "vocabs": vocabs,
            "best_iter": info["best_iter"],
            "valid_pr_auc": info["valid"]["pr_auc"],
            "test_pr_auc": info["test"]["pr_auc"],
            "sample_X": sample_test_X.to_dict(orient="list"),
            "sample_raw_row": sample_raw_row,
            "sample_calibrated_probs": [round(float(val), 6) for val in sample_probs],
            "env": env(),
        }
        out_path = "models/fraud_pipeline.joblib"
        joblib.dump(artifact, ROOT / out_path, compress=3)

    with open(ROOT / "results/gbm_ablation.json", "w", encoding="utf-8", newline="") as fh:
        json.dump(results, fh, indent=2)
    print(
        name,
        info["n_features"],
        "iter",
        info["best_iter"],
        "PR valid",
        info["valid"]["pr_auc"],
        "test",
        info["test"]["pr_auc"],
        "test@1%",
        info["test"]["at"]["0.01"],
        info["seconds"],
        "s",
        flush=True,
    )

# Sensitivity run: train on weeks 0-17 (sens=True) for primary sets A_base, B_causal, C_plus_CD
for name in ("A_base", "B_causal", "C_plus_CD"):
    if (
        resume
        and previous_results.get("params") == GBM_PARAMS
        and name in previous_results.get("sensitivity_w0_17", {})
        and (ROOT / ("scores/sens_" + name + ".npz")).exists()
    ):
        results["sensitivity_w0_17"][name] = previous_results["sensitivity_w0_17"][name]
        print("reused [sens w0-17]", name, results["sensitivity_w0_17"][name]["best_iter"])
        continue
    cols = feature_sets[name]
    _, _, _, _, valid_scores_sens, test_scores_sens, info_sens = fit_and_eval(cols, is_train_sens)
    np.savez_compressed(
        ROOT / ("scores/sens_" + name + ".npz"),
        valid=valid_scores_sens.astype("float32"),
        test=test_scores_sens.astype("float32"),
    )
    results["sensitivity_w0_17"][name] = info_sens
    with open(ROOT / "results/gbm_ablation.json", "w", encoding="utf-8", newline="") as fh:
        json.dump(results, fh, indent=2)
    print(
        "[sens w0-17]",
        name,
        "iter",
        info_sens["best_iter"],
        "PR valid",
        info_sens["valid"]["pr_auc"],
        "test",
        info_sens["test"]["pr_auc"],
        info_sens["seconds"],
        "s",
        flush=True,
    )

baselines = json.load(open(ROOT / "results/baselines.json", encoding="utf-8"))
with open(ROOT / "results/gbm_ablation.json", "w", encoding="utf-8", newline="") as fh:
    json.dump(results, fh, indent=2)
print(
    "baseline ProductCD PR-AUC valid",
    baselines["valid"]["productcd"]["pr_auc"],
    "test",
    baselines["test"]["productcd"]["pr_auc"],
)
