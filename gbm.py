# gbm.py - gradient-boosting ablation A/B/C/D, fit on train, iteration chosen on valid
import json, re, time
import numpy as np, pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.ensemble import HistGradientBoostingClassifier
from features import load, causal_features, pr_auc, at_rates, env, SEED

keep = json.load(open("results/feature_keep.json", encoding="utf-8"))
tx = pd.read_csv("data/train_transaction.csv")
idn = pd.read_csv("data/train_identity.csv")
df = tx.merge(idn, on="TransactionID", how="left").merge(load()[["TransactionID", "split"]], on="TransactionID", how="left")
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
y = df["isFraud"].values
P = dict(max_iter=800, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0)

def prep(cols):
    X = df[cols].copy()
    cat = []
    for c in cols:
        if is_numeric_dtype(X[c]):
            cat.append(False)
            continue
        top = X.loc[tr, c].value_counts().index[:50]
        s = X[c].where(X[c].isin(top) | X[c].isna(), "other")
        codes = pd.Categorical(s, categories=sorted(set(top) | {"other"})).codes.astype("float32")
        codes[codes < 0] = np.nan
        X[c] = codes
        cat.append(True)
    return X.astype("float32"), np.array(cat)

res = {"env": env(), "model": "HistGradientBoostingClassifier", "params": P, "split": "primary", "sets": {}}
for name, cols in sets.items():
    t0 = time.time()
    X, cat = prep(cols)
    clf = HistGradientBoostingClassifier(categorical_features=cat if cat.any() else None, early_stopping=False, random_state=SEED, **P)
    clf.fit(X[tr], y[tr])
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
    np.savez_compressed("scores/" + name + ".npz", valid=pv.astype("float32"), test=pt.astype("float32"))
    res["sets"][name] = {"n_features": len(cols), "best_iter": best_it,
        "valid": {"pr_auc": round(best_pr, 4), "at": at_rates(y[va], pv)},
        "test": {"pr_auc": round(pr_auc(y[te], pt), 4), "at": at_rates(y[te], pt)},
        "seconds": round(time.time() - t0)}
    with open("results/gbm_ablation.json", "w", encoding="utf-8", newline="") as f:
        json.dump(res, f, indent=2)
    o = res["sets"][name]
    print(name, o["n_features"], "iter", best_it, "PR valid", o["valid"]["pr_auc"], "test", o["test"]["pr_auc"],
          "test@1%", o["test"]["at"]["0.01"], o["seconds"], "s", flush=True)
b = json.load(open("results/baselines.json", encoding="utf-8"))
print("baseline ProductCD PR-AUC valid", b["valid"]["productcd"]["pr_auc"], "test", b["test"]["productcd"]["pr_auc"])
