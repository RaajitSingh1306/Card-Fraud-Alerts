"""scorer.py - offline/serving scorer backed by the persisted Set A (A_base) artifact (models/fraud_pipeline.joblib)."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = Path(__file__).resolve().parent / "models" / "fraud_pipeline.joblib"
ARTIFACT_CD_PATH = Path(__file__).resolve().parent / "models" / "fraud_pipeline_cd.joblib"
_ART_CACHE = {}


def load_artifact(path: Path = ARTIFACT_PATH):
    key = str(path)
    if key not in _ART_CACHE:
        _ART_CACHE[key] = joblib.load(path)
    return _ART_CACHE[key]


def prepare_features(raw_df: pd.DataFrame, art: dict | None = None) -> pd.DataFrame:
    art = art or load_artifact()
    cols = art["features"]
    vocabs = art["vocabs"]
    X = pd.DataFrame(index=raw_df.index)
    for c in cols:
        if c not in raw_df.columns:
            X[c] = np.nan
            continue
        if c in vocabs:
            top = set(vocabs[c]["top"])
            categories = vocabs[c]["categories"]
            s = raw_df[c].where(raw_df[c].isin(top) | raw_df[c].isna(), "other")
            codes = pd.Categorical(s, categories=categories).codes.astype("float32")
            codes[codes < 0] = np.nan
            X[c] = codes
        else:
            X[c] = pd.to_numeric(raw_df[c], errors="coerce")
    return X[cols].astype("float32")


def score_transactions(
    raw_df: pd.DataFrame,
    review_cost: float = 2.0,
    preencoded: bool = False,
    use_conditional_cd: bool = False,
) -> pd.DataFrame:
    path = ARTIFACT_CD_PATH if use_conditional_cd else ARTIFACT_PATH
    art = load_artifact(path)
    X = raw_df[art["features"]].astype("float32") if preencoded else prepare_features(raw_df, art)
    raw_p = art["model"].predict_proba(X)[:, 1]
    eps = 1e-6
    clipped = np.clip(raw_p, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    cal_p = art["platt"].predict_proba(logits)[:, 1]
    amt = pd.to_numeric(raw_df["TransactionAmt"], errors="coerce").fillna(0.0).to_numpy() if "TransactionAmt" in raw_df.columns else np.zeros(len(X))
    exp_loss = cal_p * amt
    return pd.DataFrame(
        {
            "p_raw": np.round(raw_p, 6),
            "p_fraud": np.round(cal_p, 6),
            "expected_loss": np.round(exp_loss, 2),
            "alert": exp_loss > float(review_cost),
        },
        index=raw_df.index,
    )
