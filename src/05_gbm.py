# gbm.py - gradient-boosting ablation A/B/C/D, fit on train, iteration chosen on valid
# Also runs the weeks 0-17 sensitivity training split (sens=True) and persists models/fraud_pipeline.joblib.
import json, os, re, sys, time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import joblib
import numpy as np, pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from src.features import ROOT, SEED, at_rates, causal_features, env, load, pr_auc  # noqa: E402

os.makedirs(ROOT / "scores", exist_ok=True)
os.makedirs(ROOT / "models", exist_ok=True)

keep = json.load(open(ROOT / "results/feature_keep.json", encoding="utf-8"))
tx = pd.read_csv(ROOT / "data/train_transaction.csv")
idn = pd.read_csv(ROOT / "data/train_identity.csv")
sp_prim = load()[["TransactionID", "split"]]
sp_sens = load(sens=True)[["TransactionID", "split"]].rename(columns={"split": "split_sens"})
df = tx.merge(idn, on="TransactionID", how="left").merge(sp_prim, on="TransactionID", how="left").merge(sp_sens, on="TransactionID", how="left")
del tx, idn
assert df["TransactionDT"].is_monotonic_increasing and df["TransactionID"].is_monotonic_increasing
cf = causal_features(df[["TransactionDT", "TransactionAmt", "card1", "addr1"]])
df = pd.concat([df, cf], axis=1)
cfc = cf.columns.tolist()
isCD = lambda c: re.fullmatch(r"[CD]\d+", c) is not None
base = [c for c in keep["keep"] if not isCD(c)]
cd = [c for c in keep["keep"] if isCD(c)]
sets = {"A_base": base, "B_causal": base + cfc, "C_plus_CD": base + cfc + cd, "D_plus_V": base + cfc + cd + keep["sensitivity_v"]}

tr = (df["split"] == "train").values
va = (df["split"] == "valid").values
te = (df["split"] == "test").values
tr_sens = (df["split_sens"] == "train").values
y = df["isFraud"].values

P = dict(max_iter=1500, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0)


def prep(cols, train_mask):
    X = df[cols].copy()
    cat = []
    vocabs = {}
    for c in cols:
        if is_numeric_dtype(X[c]):
            cat.append(False)
            continue
        top = X.loc[train_mask, c].value_counts().index[:50]
        categories = sorted(set(top) | {"other"})
        vocabs[c] = {"top": list(top), "categories": categories}
        s = X[c].where(X[c].isin(top) | X[c].isna(), "other")
        codes = pd.Categorical(s, categories=categories).codes.astype("float32")
        codes[codes < 0] = np.nan
        X[c] = codes
        cat.append(True)
    return X.astype("float32"), np.array(cat), vocabs


def fit_and_eval(cols, train_mask):
    t0 = time.time()
    X, cat, vocabs = prep(cols, train_mask)
    clf = HistGradientBoostingClassifier(categorical_features=cat if cat.any() else None, early_stopping=False, random_state=SEED, **P)
    clf.fit(X[train_mask], y[train_mask])
    best_it, best_pr, pv = 0, -1.0, None
    for i, p in enumerate(clf.staged_predict_proba(X[va]), 1):
        if i % 25 == 0:
            s = pr_auc(y[va], p[:, 1])
            if s > best_pr:
                best_it, best_pr, pv = i, s, p[:, 1].copy()
    pt = None
    for i, p in enumerate(clf.staged_predict_proba(X[te]), 1):
        if i == best_it:
            pt = p[:, 1].copy()
            break
    info = {
        "n_features": len(cols),
        "best_iter": best_it,
        "valid": {"pr_auc": round(best_pr, 4), "at": at_rates(y[va], pv)},
        "test": {"pr_auc": round(pr_auc(y[te], pt), 4), "at": at_rates(y[te], pt)},
        "seconds": round(time.time() - t0),
    }
    return clf, X, cat, vocabs, pv, pt, info


resume = "--resume" in sys.argv
prev = json.load(open(ROOT / "results/gbm_ablation.json", encoding="utf-8")) if (resume and (ROOT / "results/gbm_ablation.json").exists()) else {}
res = {"env": env(), "model": "HistGradientBoostingClassifier", "params": P, "split": "primary", "sets": {}, "sensitivity_w0_17": {}}

for name, cols in sets.items():
    if (
        resume
        and prev.get("params") == P
        and name in prev.get("sets", {})
        and (ROOT / ("scores/" + name + ".npz")).exists()
        and name not in ("A_base", "C_plus_CD")
    ):
        res["sets"][name] = prev["sets"][name]
        print("reused", name, res["sets"][name]["best_iter"])
        continue
    clf, X, cat, vocabs, pv, pt, info = fit_and_eval(cols, tr)
    np.savez_compressed(ROOT / ("scores/" + name + ".npz"), valid=pv.astype("float32"), test=pt.astype("float32"))
    res["sets"][name] = info

    if name == "A_base":
        # Truncate predictor list to best_it so predict_proba matches staged_predict_proba at best_it
        # (n_iter_ is a read-only property returning len(self._predictors))
        clf._predictors = clf._predictors[: info["best_iter"]]
        pt_check = clf.predict_proba(X[te])[:, 1]
        assert np.max(np.abs(pt_check - pt)) < 1e-6, "Truncated model mismatch vs staged_predict_proba"
        eps = 1e-6
        sv_clip = np.clip(pv.astype(float), eps, 1.0 - eps)
        logit_sv = np.log(sv_clip / (1.0 - sv_clip)).reshape(-1, 1)
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit_sv, y[va])
        sample_te = X[te].iloc[:5].copy()
        sample_raw_row = {
            c: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
            for c, v in df.loc[te, cols].iloc[0].items()
        }
        sample_probs = platt.predict_proba(
            np.log(np.clip(pt[:5].astype(float), eps, 1 - eps) / (1 - np.clip(pt[:5].astype(float), eps, 1 - eps))).reshape(-1, 1)
        )[:, 1]
        artifact = {
            "model_set": name,
            "model": clf,
            "platt": platt,
            "features": cols,
            "cat_mask": cat.tolist(),
            "vocabs": vocabs,
            "best_iter": info["best_iter"],
            "valid_pr_auc": info["valid"]["pr_auc"],
            "test_pr_auc": info["test"]["pr_auc"],
            "sample_X": sample_te.to_dict(orient="list"),
            "sample_raw_row": sample_raw_row,
            "sample_calibrated_probs": [round(float(v), 6) for v in sample_probs],
            "env": env(),
        }
        out_path = "models/fraud_pipeline.joblib"
        joblib.dump(artifact, ROOT / out_path, compress=3)

    with open(ROOT / "results/gbm_ablation.json", "w", encoding="utf-8", newline="") as f:
        json.dump(res, f, indent=2)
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
    if resume and prev.get("params") == P and name in prev.get("sensitivity_w0_17", {}) and (ROOT / ("scores/sens_" + name + ".npz")).exists():
        res["sensitivity_w0_17"][name] = prev["sensitivity_w0_17"][name]
        print("reused [sens w0-17]", name, res["sensitivity_w0_17"][name]["best_iter"])
        continue
    cols = sets[name]
    _, _, _, _, pv_s, pt_s, info_s = fit_and_eval(cols, tr_sens)
    np.savez_compressed(ROOT / ("scores/sens_" + name + ".npz"), valid=pv_s.astype("float32"), test=pt_s.astype("float32"))
    res["sensitivity_w0_17"][name] = info_s
    with open(ROOT / "results/gbm_ablation.json", "w", encoding="utf-8", newline="") as f:
        json.dump(res, f, indent=2)
    print(
        "[sens w0-17]",
        name,
        "iter",
        info_s["best_iter"],
        "PR valid",
        info_s["valid"]["pr_auc"],
        "test",
        info_s["test"]["pr_auc"],
        info_s["seconds"],
        "s",
        flush=True,
    )

b = json.load(open(ROOT / "results/baselines.json", encoding="utf-8"))
with open(ROOT / "results/gbm_ablation.json", "w", encoding="utf-8", newline="") as f:
    json.dump(res, f, indent=2)
print("baseline ProductCD PR-AUC valid", b["valid"]["productcd"]["pr_auc"], "test", b["test"]["productcd"]["pr_auc"])
