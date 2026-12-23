"""SQL rules -> deduplicated alerts -> daily queue cap -> simulated oracle case review -> FP cost -> rule change.

Strict leakage rules:
- No rule SQL may reference isFraud.
- No threshold, ranking choice, or priority rule selection may use test weeks (weeks 22-26).
- Threshold tuning (R1-R3) and queue-ranking selection use isFraud labels on validation weeks (18-21) only.
- Case review is explicitly a simulated oracle using post-alert isFraud ground truth.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.features import ROOT, causal_features, load  # noqa: E402

SCHEMA_PATH = Path(__file__).resolve().parent / "rules.sql"
REVIEW_COSTS = (1, 2, 5, 10)  # Assumed per-alert review costs
QUEUE_CAP_RATES = (0.005, 0.01, 0.02)  # 1% primary daily cap; 0.5% and 2% also reported
PRIMARY_QUEUE_CAP = 0.01
QUEUE_RANKINGS = ("current", "p_x_amount", "p_only")
PRIMARY_RANKING_METRIC = "net_savings_c2"


# ---------------------------------------------------------------------------
# R1 (non-W high amount, tuned on valid_df weeks 18-21)
# ---------------------------------------------------------------------------

def choose_r1_threshold(valid_df: pd.DataFrame, target_min_rate: float = 0.005) -> dict:
    """Choose R1 (non-W high amount) threshold on valid_df to maximize precision with >= target_min_rate."""
    _assert_no_test_weeks(valid_df)
    best_amt = 200.0
    best_prec = -1.0
    n = len(valid_df)
    non_w = valid_df["ProductCD"] != "W"
    for min_amt in (100.0, 150.0, 200.0, 300.0, 500.0):
        mask = non_w & (valid_df["TransactionAmt"] >= min_amt)
        cnt = int(mask.sum())
        if cnt < max(20, int(target_min_rate * n)):
            continue
        prec = float(valid_df.loc[mask, "isFraud"].mean())
        if prec > best_prec:
            best_prec = prec
            best_amt = min_amt
    return {"min_amt": best_amt}


def r1_sql_query() -> str:
    """Return SQL INSERT/SELECT for R1 using rule_versions join (no isFraud)."""
    return """
    INSERT OR IGNORE INTO alerts (TransactionID, rule_id, rule_version, priority_score, created_at_dt)
    SELECT t.TransactionID, 'R1', r.version, t.TransactionAmt, t.TransactionDT
    FROM transactions t
    JOIN rule_versions r ON r.rule_id = 'R1' AND r.active = 1
    WHERE t.ProductCD != 'W'
      AND t.TransactionAmt >= r.min_amt
    """


# ---------------------------------------------------------------------------
# Threshold selection (strictly on valid_df, weeks 18-21; never test weeks)
# ---------------------------------------------------------------------------

def _assert_no_test_weeks(df: pd.DataFrame) -> None:
    if "split" in df.columns and (df["split"] == "test").any():
        raise ValueError("Leakage guard: threshold selection received test-week rows.")


def choose_r2_threshold(valid_df: pd.DataFrame) -> dict:
    """Choose R2 (rapid card burst) thresholds on valid_df to maximize precision with >= 0.3% alert rate."""
    _assert_no_test_weeks(valid_df)
    best = {"min_amt": 50.0, "min_prior_cnt": 2, "max_gap_s": 120.0}
    best_prec = -1.0
    n = len(valid_df)
    for min_amt in (50.0, 100.0, 150.0):
        for min_prior in (2, 3, 5):
            for max_gap in (60.0, 120.0, 300.0):
                mask = (
                    (valid_df["TransactionAmt"] >= min_amt)
                    & (valid_df["card_n_prior"] >= min_prior)
                    & valid_df["card_gap_s"].notna()
                    & (valid_df["card_gap_s"] <= max_gap)
                )
                cnt = int(mask.sum())
                if cnt < max(20, int(0.003 * n)):
                    continue
                prec = float(valid_df.loc[mask, "isFraud"].mean())
                if prec > best_prec:
                    best_prec = prec
                    best = {"min_amt": min_amt, "min_prior_cnt": min_prior, "max_gap_s": max_gap}
    return best


def choose_r3_threshold(valid_df: pd.DataFrame, target_min_rate: float = 0.005) -> dict:
    """Choose R3 (email domain mismatch + high amount) threshold on valid_df."""
    _assert_no_test_weeks(valid_df)
    best_amt = 150.0
    best_prec = -1.0
    n = len(valid_df)
    mismatch = (
        valid_df["P_emaildomain"].notna()
        & valid_df["R_emaildomain"].notna()
        & (valid_df["P_emaildomain"] != valid_df["R_emaildomain"])
    )
    for min_amt in (100.0, 150.0, 200.0, 300.0, 500.0):
        mask = mismatch & (valid_df["TransactionAmt"] >= min_amt)
        cnt = int(mask.sum())
        if cnt < max(20, int(target_min_rate * n)):
            continue
        prec = float(valid_df.loc[mask, "isFraud"].mean())
        if prec > best_prec:
            best_prec = prec
            best_amt = min_amt
    return {"min_amt": best_amt}


def choose_r4_threshold(valid_df: pd.DataFrame, target_rate: float = 0.01) -> dict:
    """Choose R4 (Set A model expected loss p_fraud * TransactionAmt) threshold on valid_df."""
    _assert_no_test_weeks(valid_df)
    exp_loss = (valid_df["p_fraud"].fillna(0.0) * valid_df["TransactionAmt"]).to_numpy()
    thresh = float(np.quantile(exp_loss, 1.0 - target_rate))
    return {"min_expected_loss": round(thresh, 4)}


# ---------------------------------------------------------------------------
# SQLite DB, rule execution, simulated oracle review, queue cap
# ---------------------------------------------------------------------------

RULE_SQL = {
    "R2_RAPID_CARD_BURST": """
        INSERT OR IGNORE INTO alerts (TransactionID, rule_id, rule_version, priority_score, created_at_dt)
        SELECT TransactionID, ?, ?, TransactionAmt / (card_gap_s + 1.0), TransactionDT
        FROM transactions
        WHERE TransactionAmt >= ?
          AND card_n_prior >= ?
          AND card_gap_s IS NOT NULL
          AND card_gap_s <= ?
    """,
    "R3_EMAIL_MISMATCH_HIGH_AMT": """
        INSERT OR IGNORE INTO alerts (TransactionID, rule_id, rule_version, priority_score, created_at_dt)
        SELECT TransactionID, ?, ?, TransactionAmt, TransactionDT
        FROM transactions
        WHERE P_emaildomain IS NOT NULL
          AND R_emaildomain IS NOT NULL
          AND P_emaildomain != R_emaildomain
          AND TransactionAmt >= ?
    """,
    "R4_MODEL_EXPECTED_LOSS": """
        INSERT OR IGNORE INTO alerts (TransactionID, rule_id, rule_version, priority_score, created_at_dt)
        SELECT TransactionID, ?, ?, COALESCE(p_fraud, 0.0) * TransactionAmt, TransactionDT
        FROM transactions
        WHERE p_fraud IS NOT NULL
          AND (p_fraud * TransactionAmt) >= ?
    """,
}


def init_db(db_path: str | Path = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()
    return conn


def register_rule(
    conn: sqlite3.Connection,
    rule_id: str,
    version: int,
    description: str,
    min_amt: float = 0.0,
    min_prior_cnt: int = 0,
    max_gap_s: float | None = None,
    min_expected_loss: float | None = None,
    tuned_on: str = "valid_w18_21",
) -> None:
    conn.execute("UPDATE rule_versions SET active = 0 WHERE rule_id = ?", (rule_id,))
    conn.execute(
        """
        INSERT OR REPLACE INTO rule_versions
        (rule_id, version, description, min_amt, min_prior_cnt, max_gap_s, min_expected_loss, tuned_on, active)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
        """,
        (rule_id, version, description, min_amt, min_prior_cnt, max_gap_s, min_expected_loss, tuned_on),
    )
    conn.commit()


def load_transactions(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    cols = [
        "TransactionID", "TransactionDT", "day", "split", "TransactionAmt", "ProductCD",
        "card1", "addr1", "P_emaildomain", "R_emaildomain",
        "card_n_prior", "card_gap_s", "card_amt_ratio",
        "ca_n_prior", "ca_gap_s", "ca_amt_ratio", "p_fraud", "isFraud",
    ]
    work = df.copy()
    if "day" not in work.columns:
        work["day"] = (work["TransactionDT"] // 86400).astype(int)
    for col in cols:
        if col not in work.columns:
            work[col] = None
    for col in ("card_n_prior", "ca_n_prior"):
        work[col] = work[col].fillna(0).astype(int)
    for col in ("card_amt_ratio", "ca_amt_ratio"):
        work[col] = work[col].fillna(1.0).astype(float)
    rows = work[cols].where(pd.notnull(work[cols]), None).values.tolist()
    conn.executemany(
        f"INSERT OR REPLACE INTO transactions ({', '.join(cols)}) VALUES ({', '.join(['?'] * len(cols))})",
        rows,
    )
    conn.commit()
    return len(rows)


def run_sql_rules(conn: sqlite3.Connection, include_r1: bool = True) -> int:
    """Execute active SQL rules. Uses INSERT OR IGNORE so re-runs never duplicate alerts."""
    active_rules = conn.execute(
        "SELECT * FROM rule_versions WHERE active = 1 ORDER BY rule_id, version"
    ).fetchall()
    inserted = 0
    for rule in active_rules:
        rule_id, version = rule["rule_id"], rule["version"]
        if rule_id == "R1":
            if not include_r1:
                continue
            sql = r1_sql_query()
            assert "isfraud" not in sql.lower(), "Rule SQL must not reference isFraud"
            cur = conn.execute(sql)
        elif rule_id == "R2_RAPID_CARD_BURST":
            cur = conn.execute(RULE_SQL[rule_id], (rule_id, version, rule["min_amt"], rule["min_prior_cnt"], rule["max_gap_s"]))
        elif rule_id == "R3_EMAIL_MISMATCH_HIGH_AMT":
            cur = conn.execute(RULE_SQL[rule_id], (rule_id, version, rule["min_amt"]))
        elif rule_id == "R4_MODEL_EXPECTED_LOSS":
            cur = conn.execute(RULE_SQL[rule_id], (rule_id, version, rule["min_expected_loss"]))
        else:
            continue
        inserted += cur.rowcount
    conn.commit()
    return inserted


def simulate_oracle_case_review(conn: sqlite3.Connection) -> int:
    """Simulated oracle review: marks unreviewed alerts using post-alert isFraud ground truth."""
    pending = conn.execute(
        """
        SELECT a.alert_id, t.TransactionAmt, t.isFraud
        FROM alerts a
        JOIN transactions t ON t.TransactionID = a.TransactionID
        LEFT JOIN case_reviews cr ON cr.alert_id = a.alert_id
        WHERE cr.review_id IS NULL
        """
    ).fetchall()
    rows = []
    for row in pending:
        if row["isFraud"] == 1:
            rows.append((row["alert_id"], "FRAUD_CONFIRMED", float(row["TransactionAmt"])))
        elif row["isFraud"] == 0:
            rows.append((row["alert_id"], "FALSE_POSITIVE", 0.0))
        else:
            rows.append((row["alert_id"], "ESCALATED", 0.0))
    conn.executemany(
        "INSERT OR IGNORE INTO case_reviews (alert_id, disposition, loss_avoided) VALUES (?, ?, ?)",
        rows,
    )
    conn.commit()
    return len(rows)


def _rank_alerts_df(alerts_df: pd.DataFrame, ranking: str) -> pd.DataFrame:
    """Collapse multi-rule alerts to one row per TransactionID with a unified rank_score."""
    if ranking not in QUEUE_RANKINGS:
        raise ValueError(f"Unknown ranking {ranking!r}; expected one of {QUEUE_RANKINGS}")
    if not len(alerts_df):
        return pd.DataFrame(columns=["TransactionID", "day", "TransactionAmt", "isFraud", "p_fraud", "rank_score"])
    if ranking == "current":
        txn_prio = (
            alerts_df.groupby(["TransactionID", "day", "TransactionAmt", "isFraud"], as_index=False)["priority_score"]
            .max()
            .rename(columns={"priority_score": "rank_score"})
        )
        return txn_prio
    txn_prio = alerts_df.drop_duplicates("TransactionID")[
        ["TransactionID", "day", "TransactionAmt", "isFraud", "p_fraud"]
    ].copy()
    p_vals = txn_prio["p_fraud"].fillna(0.0).astype(float)
    if ranking == "p_x_amount":
        txn_prio["rank_score"] = p_vals * txn_prio["TransactionAmt"].astype(float)
    elif ranking == "p_only":
        txn_prio["rank_score"] = p_vals
    return txn_prio


def _queue_metrics_for_cap(
    txn_prio: pd.DataFrame,
    daily_counts: dict,
    n_tx: int,
    total_frauds: int,
    cap: float,
    review_costs: tuple[int, ...],
) -> dict:
    selected = []
    for day_val, dg in txn_prio.groupby("day"):
        k_day = max(1, int(round(cap * daily_counts[day_val])))
        selected.append(dg.sort_values(["rank_score", "TransactionID"], ascending=[False, True]).head(k_day))
    qdf = pd.concat(selected, ignore_index=True) if selected else txn_prio.iloc[:0]
    n_q = len(qdf)
    tp_q = int((qdf["isFraud"] == 1).sum())
    fp_q = int((qdf["isFraud"] == 0).sum())
    amt_q = float((qdf["isFraud"] * qdf["TransactionAmt"]).sum())
    q_costs = {}
    for c in review_costs:
        tot_cost = round(n_q * float(c), 2)
        q_costs[str(c)] = {
            "fp_review_cost": round(fp_q * float(c), 2),
            "total_review_cost": tot_cost,
            "net_savings": round(amt_q - tot_cost, 2),
        }
    return {
        "alerts": n_q,
        "alert_rate": round(n_q / n_tx, 4) if n_tx else 0.0,
        "frauds_caught": tp_q,
        "false_positives": fp_q,
        "precision": round(tp_q / n_q, 4) if n_q else 0.0,
        "recall": round(tp_q / total_frauds, 4) if total_frauds else 0.0,
        "fraud_amt_caught": round(amt_q, 2),
        "costs_by_c": q_costs,
    }


def choose_queue_ranking(
    conn: sqlite3.Connection,
    valid_split: str = "valid",
    cap_rate: float = PRIMARY_QUEUE_CAP,
    metric: str = PRIMARY_RANKING_METRIC,
    review_costs: tuple[int, ...] = REVIEW_COSTS,
) -> dict:
    """Choose queue ranking strictly on validation split at cap_rate using metric."""
    if valid_split == "test":
        raise ValueError("Leakage guard: queue ranking selection received test-week rows.")
    tx_df = pd.read_sql_query(
        "SELECT TransactionID, day, TransactionAmt, isFraud FROM transactions WHERE split = ?",
        conn,
        params=(valid_split,),
    )
    alerts_df = pd.read_sql_query(
        """
        SELECT a.TransactionID, a.rule_id, a.rule_version, a.priority_score,
               t.day, t.TransactionAmt, t.isFraud, t.p_fraud
        FROM alerts a
        JOIN transactions t ON t.TransactionID = a.TransactionID
        JOIN rule_versions rv ON rv.rule_id = a.rule_id AND rv.version = a.rule_version AND rv.active = 1
        WHERE t.split = ?
        """,
        conn,
        params=(valid_split,),
    )
    n_tx = len(tx_df)
    total_frauds = int(tx_df["isFraud"].sum())
    daily_counts = tx_df.groupby("day").size().to_dict()

    candidates = {}
    best_ranking = None
    best_score = float("-inf")
    for rk in QUEUE_RANKINGS:
        txn_prio = _rank_alerts_df(alerts_df, rk)
        m = _queue_metrics_for_cap(txn_prio, daily_counts, n_tx, total_frauds, cap_rate, review_costs)
        net_c2 = m["costs_by_c"]["2"]["net_savings"]
        candidates[rk] = {
            "alerts": m["alerts"],
            "precision": m["precision"],
            "recall": m["recall"],
            "fraud_amt_caught": m["fraud_amt_caught"],
            "net_savings_c2": net_c2,
        }
        if metric == "net_savings_c2":
            val = net_c2
        elif metric == "fraud_amt_caught":
            val = m["fraud_amt_caught"]
        elif metric == "precision":
            val = m["precision"]
        else:
            raise ValueError(f"Unknown selection metric {metric!r}")
        if val > best_score:
            best_score = val
            best_ranking = rk

    return {
        "selected_ranking": best_ranking,
        "selection_metric": metric,
        "cap_rate": cap_rate,
        "split": valid_split,
        "validation_candidates": candidates,
    }


def evaluate_split_rules(
    conn: sqlite3.Connection,
    split: str = "test",
    review_costs: tuple[int, ...] = REVIEW_COSTS,
    cap_rates: tuple[float, ...] = QUEUE_CAP_RATES,
    ranking: str = "current",
) -> dict:
    """Compute per-rule metrics, unique fraud overlap, and daily queue-capped metrics."""
    tx_df = pd.read_sql_query(
        "SELECT TransactionID, day, TransactionAmt, isFraud FROM transactions WHERE split = ?",
        conn,
        params=(split,),
    )
    alerts_df = pd.read_sql_query(
        """
        SELECT a.TransactionID, a.rule_id, a.rule_version, a.priority_score,
               t.day, t.TransactionAmt, t.isFraud, t.p_fraud
        FROM alerts a
        JOIN transactions t ON t.TransactionID = a.TransactionID
        JOIN rule_versions rv ON rv.rule_id = a.rule_id AND rv.version = a.rule_version AND rv.active = 1
        WHERE t.split = ?
        """,
        conn,
        params=(split,),
    )
    n_tx = len(tx_df)
    total_frauds = int(tx_df["isFraud"].sum())
    total_fraud_amt = float((tx_df["isFraud"] * tx_df["TransactionAmt"]).sum())

    per_rule = {}
    rule_fraud_sets = {}
    for rid, g in alerts_df.groupby("rule_id"):
        g_uniq = g.drop_duplicates("TransactionID")
        n_alerts = len(g_uniq)
        tp = int((g_uniq["isFraud"] == 1).sum())
        fp = int((g_uniq["isFraud"] == 0).sum())
        caught_amt = float((g_uniq["isFraud"] * g_uniq["TransactionAmt"]).sum())
        rule_fraud_sets[rid] = set(g_uniq.loc[g_uniq["isFraud"] == 1, "TransactionID"].tolist())
        costs = {}
        for c in review_costs:
            fp_cost = round(fp * float(c), 2)
            tot_cost = round(n_alerts * float(c), 2)
            costs[str(c)] = {
                "fp_review_cost": fp_cost,
                "total_review_cost": tot_cost,
                "net_savings": round(caught_amt - tot_cost, 2),
            }
        per_rule[rid] = {
            "version": int(g_uniq["rule_version"].iloc[0]),
            "alerts": n_alerts,
            "alert_rate": round(n_alerts / n_tx, 4) if n_tx else 0.0,
            "frauds_caught": tp,
            "false_positives": fp,
            "precision": round(tp / n_alerts, 4) if n_alerts else 0.0,
            "recall": round(tp / total_frauds, 4) if total_frauds else 0.0,
            "fraud_amt_caught": round(caught_amt, 2),
            "costs_by_c": costs,
        }

    # Overlap: frauds uniquely caught by each rule on top of all other active rules
    for rid, fset in rule_fraud_sets.items():
        others = set().union(*(s for k, s in rule_fraud_sets.items() if k != rid)) if len(rule_fraud_sets) > 1 else set()
        per_rule[rid]["unique_frauds_caught"] = len(fset - others)

    # Combined queue capped at 0.5%, 1%, 2% of daily transactions using unified ranking score
    queue_by_cap = {}
    txn_prio = _rank_alerts_df(alerts_df, ranking)
    daily_counts = tx_df.groupby("day").size().to_dict()

    for cap in cap_rates:
        queue_by_cap[str(cap)] = _queue_metrics_for_cap(
            txn_prio, daily_counts, n_tx, total_frauds, cap, review_costs
        )

    return {
        "split": split,
        "rows": n_tx,
        "total_frauds": total_frauds,
        "total_fraud_amt": round(total_fraud_amt, 2),
        "review_cost_assumptions": list(review_costs),
        "queue_ranking": ranking,
        "per_rule": per_rule,
        "daily_capped_queue": queue_by_cap,
    }


def run_real_eval() -> dict:
    """Load IEEE-CIS + Set A Platt scores, tune R2-R4 on valid (w18-21) only, evaluate on test (w22-26)."""
    transactions = pd.read_csv(
        ROOT / "data/train_transaction.csv",
        usecols=["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "addr1", "P_emaildomain", "R_emaildomain", "isFraud"],
    )
    splits = load()[["TransactionID", "split"]]
    df = transactions.merge(splits, on="TransactionID", how="inner")
    assert df["TransactionDT"].is_monotonic_increasing
    causal_features_df = causal_features(df[["TransactionDT", "TransactionAmt", "card1", "addr1"]])
    df = pd.concat([df, causal_features_df], axis=1)
    df["day"] = (df["TransactionDT"] // 86400).astype(int)

    # Fit Platt calibrator on valid Set A scores only (no test peek)
    npz = np.load(ROOT / "scores/A_base.npz")
    eps = 1e-6
    valid_scores_clipped = np.clip(npz["valid"].astype(float), eps, 1.0 - eps)
    test_scores_clipped = np.clip(npz["test"].astype(float), eps, 1.0 - eps)
    valid_logits = np.log(valid_scores_clipped / (1.0 - valid_scores_clipped)).reshape(-1, 1)
    test_logits = np.log(test_scores_clipped / (1.0 - test_scores_clipped)).reshape(-1, 1)
    y_valid = df.loc[df["split"] == "valid", "isFraud"].to_numpy()
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(valid_logits, y_valid)
    df["p_fraud"] = np.nan
    df.loc[df["split"] == "valid", "p_fraud"] = platt.predict_proba(valid_logits)[:, 1]
    df.loc[df["split"] == "test", "p_fraud"] = platt.predict_proba(test_logits)[:, 1]

    valid_df = df[df["split"] == "valid"].copy()
    r1_params = choose_r1_threshold(valid_df)
    r2_params = choose_r2_threshold(valid_df)
    r3_params = choose_r3_threshold(valid_df)
    r4_params = choose_r4_threshold(valid_df, target_rate=PRIMARY_QUEUE_CAP)

    vt_df = df[df["split"].isin(["valid", "test"])].copy()
    conn = init_db()
    load_transactions(conn, vt_df)

    # Rule change comparison: R3 v1 (initial $100) vs R3 v2 (valid-tuned min_amt)
    register_rule(conn, "R1", 1, f"Non-W amount >= ${r1_params['min_amt']:.0f} (valid-tuned)", tuned_on="valid_w18_21", **r1_params)
    register_rule(conn, "R2_RAPID_CARD_BURST", 1, "Rapid card1 burst (valid-tuned)", **r2_params)
    register_rule(conn, "R3_EMAIL_MISMATCH_HIGH_AMT", 1, "Email mismatch >= $100 (initial)", min_amt=100.0)
    register_rule(conn, "R4_MODEL_EXPECTED_LOSS", 1, "Set A expected loss >= valid 1% cutoff", **r4_params)
    run_sql_rules(conn)
    simulate_oracle_case_review(conn)
    before_r3 = evaluate_split_rules(conn, split="test")["per_rule"].get("R3_EMAIL_MISMATCH_HIGH_AMT", {})

    # Apply valid-tuned R3 v2
    register_rule(conn, "R3_EMAIL_MISMATCH_HIGH_AMT", 2, f"Email mismatch >= ${r3_params['min_amt']:.0f} (valid-tuned)", **r3_params)
    run_sql_rules(conn)
    simulate_oracle_case_review(conn)

    # Select queue ranking strictly on validation weeks (18-21)
    ranking_sel = choose_queue_ranking(conn, valid_split="valid", cap_rate=PRIMARY_QUEUE_CAP)
    chosen_ranking = ranking_sel["selected_ranking"]

    res = evaluate_split_rules(conn, split="test", ranking=chosen_ranking)
    test_comparison = {}
    for rk in QUEUE_RANKINGS:
        rk_q = evaluate_split_rules(conn, split="test", cap_rates=(PRIMARY_QUEUE_CAP,), ranking=rk)["daily_capped_queue"][str(PRIMARY_QUEUE_CAP)]
        test_comparison[rk] = {
            "alerts": rk_q["alerts"],
            "precision": rk_q["precision"],
            "recall": rk_q["recall"],
            "fraud_amt_caught": rk_q["fraud_amt_caught"],
            "net_savings_c2": rk_q["costs_by_c"]["2"]["net_savings"],
        }

    # Model-only daily-capped benchmark (ranks ALL test transactions by p_fraud, no rule filter)
    test_all = df[df["split"] == "test"][["TransactionID", "day", "TransactionAmt", "isFraud", "p_fraud"]].copy()
    test_all["rank_score"] = test_all["p_fraud"].fillna(0.0).astype(float)
    test_daily_counts = test_all.groupby("day").size().to_dict()
    model_only_daily_cap = {}
    for cap in QUEUE_CAP_RATES:
        model_only_daily_cap[str(cap)] = _queue_metrics_for_cap(
            test_all, test_daily_counts, len(test_all), int(test_all["isFraud"].sum()), cap, REVIEW_COSTS
        )

    res["model_only_daily_cap"] = model_only_daily_cap
    res["queue_ranking_selection"] = ranking_sel
    res["queue_ranking_test_comparison_1pct"] = test_comparison
    res["tuned_params"] = {"R1": r1_params, "R2": r2_params, "R3_v1": {"min_amt": 100.0}, "R3_v2": r3_params, "R4": r4_params}
    res["r3_rule_change_test"] = {"before_v1": before_r3, "after_v2": res["per_rule"].get("R3_EMAIL_MISMATCH_HIGH_AMT", {})}
    res["r1_status"] = f"active (non-W, min_amt={r1_params['min_amt']}, valid-tuned w18-21)"
    conn.close()

    out_path = ROOT / "results/rules_eval.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    if "--eval" in sys.argv:
        out = run_real_eval()
        print("Test rows:", out["rows"], "frauds:", out["total_frauds"])
        for rule_id, metrics in out["per_rule"].items():
            print(f"  {rule_id} v{metrics['version']}: alerts={metrics['alerts']} prec={metrics['precision']} rec={metrics['recall']} uniq={metrics['unique_frauds_caught']} amt={metrics['fraud_amt_caught']}")
        sel = out["queue_ranking_selection"]
        print(f"Queue ranking chosen on valid ({sel['selection_metric']} @ {sel['cap_rate']}): {sel['selected_ranking']}")
        print("Valid candidates:", sel["validation_candidates"])
        print("Test 1% comparison:", out["queue_ranking_test_comparison_1pct"])
        print("Daily queue caps:", {cap: (val["alerts"], val["precision"], val["recall"], val["fraud_amt_caught"]) for cap, val in out["daily_capped_queue"].items()})
    else:
        print("Run with --eval to evaluate R2-R4 on IEEE-CIS valid/test weeks and write results/rules_eval.json.")
