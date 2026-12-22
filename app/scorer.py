"""Offline/serving scorer backed by the persisted Set A (A_base) artifact (models/fraud_pipeline.joblib).

Inputs:
    Raw or pre-encoded transaction DataFrame and models/fraud_pipeline.joblib.
Outputs:
    DataFrame with p_raw, p_fraud, expected_loss, and alert columns.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = Path(__file__).resolve().parents[1] / "models" / "fraud_pipeline.joblib"
_ARTIFACT_CACHE = {}


def load_artifact(path: Path = ARTIFACT_PATH):
    key = str(path)
    if key not in _ARTIFACT_CACHE:
        _ARTIFACT_CACHE[key] = joblib.load(path)
    return _ARTIFACT_CACHE[key]


def prepare_features(raw_df: pd.DataFrame, art: dict | None = None) -> pd.DataFrame:
    artifact = art or load_artifact()
    feature_cols = artifact["features"]
    vocabs = artifact["vocabs"]
    X = pd.DataFrame(index=raw_df.index)
    for col in feature_cols:
        if col not in raw_df.columns:
            X[col] = np.nan
            continue
        if col in vocabs:
            top = set(vocabs[col]["top"])
            categories = vocabs[col]["categories"]
            filled = raw_df[col].where(raw_df[col].isin(top) | raw_df[col].isna(), "other")
            codes = pd.Categorical(filled, categories=categories).codes.astype("float32")
            codes[codes < 0] = np.nan
            X[col] = codes
        else:
            X[col] = pd.to_numeric(raw_df[col], errors="coerce")
    return X[feature_cols].astype("float32")


def score_transactions(
    raw_df: pd.DataFrame,
    review_cost: float = 2.0,
    preencoded: bool = False,
) -> pd.DataFrame:
    artifact = load_artifact(ARTIFACT_PATH)
    X = raw_df[artifact["features"]].astype("float32") if preencoded else prepare_features(raw_df, artifact)
    raw_probs = artifact["model"].predict_proba(X)[:, 1]
    eps = 1e-6
    clipped = np.clip(raw_probs, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    calibrated_probs = artifact["platt"].predict_proba(logits)[:, 1]
    amounts = (
        pd.to_numeric(raw_df["TransactionAmt"], errors="coerce").fillna(0.0).to_numpy()
        if "TransactionAmt" in raw_df.columns
        else np.zeros(len(X))
    )
    expected_loss = calibrated_probs * amounts
    return pd.DataFrame(
        {
            "p_raw": np.round(raw_probs, 6),
            "p_fraud": np.round(calibrated_probs, 6),
            "expected_loss": np.round(expected_loss, 2),
            "alert": expected_loss > float(review_cost),
        },
        index=raw_df.index,
    )
