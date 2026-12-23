import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import rules_case_review as rcr  # noqa: E402


def _sample_df():
    rows = []
    # 100 valid rows across 1 day, 100 test rows across 1 day
    for split, base_dt in (("valid", 18 * 7 * 86400), ("test", 22 * 7 * 86400)):
        for i in range(100):
            tid = (1000 if split == "valid" else 2000) + i
            is_f = 1 if i < 10 else 0
            rows.append(
                dict(
                    TransactionID=tid,
                    TransactionDT=base_dt + i * 10,
                    split=split,
                    TransactionAmt=350.0 if i < 8 else 40.0,
                    ProductCD="C" if i < 12 else "W",
                    card1=100 + (i % 5),
                    addr1=200.0,
                    P_emaildomain="a.com",
                    R_emaildomain="b.com" if i < 6 else "a.com",
                    card_n_prior=3 if i < 10 else 0,
                    card_gap_s=20.0 if i < 10 else 5000.0,
                    p_fraud=0.60 if i < 8 else 0.02,
                    isFraud=is_f,
                )
            )
    return pd.DataFrame(rows)


def test_no_isfraud_in_rule_sql():
    for rid, sql in rcr.RULE_SQL.items():
        assert "isfraud" not in sql.lower(), f"{rid} SQL must not reference isFraud"


def test_threshold_selection_rejects_test_weeks():
    df = _sample_df()
    with pytest.raises(ValueError, match="test-week"):
        rcr.choose_r2_threshold(df[df["split"] == "test"])
    with pytest.raises(ValueError, match="test-week"):
        rcr.choose_r3_threshold(df[df["split"] == "test"])
    with pytest.raises(ValueError, match="test-week"):
        rcr.choose_r4_threshold(df[df["split"] == "test"])


def test_deduplicated_alerts_and_priority_independent_of_isfraud():
    df = _sample_df()
    valid_df = df[df["split"] == "valid"]
    r2_p = rcr.choose_r2_threshold(valid_df)
    r3_p = rcr.choose_r3_threshold(valid_df, target_min_rate=0.02)
    r4_p = rcr.choose_r4_threshold(valid_df, target_rate=0.05)

    def run_once(frame):
        conn = rcr.init_db()
        rcr.load_transactions(conn, frame)
        rcr.register_rule(conn, "R2_RAPID_CARD_BURST", 1, "R2", **r2_p)
        rcr.register_rule(conn, "R3_EMAIL_MISMATCH_HIGH_AMT", 1, "R3", **r3_p)
        rcr.register_rule(conn, "R4_MODEL_EXPECTED_LOSS", 1, "R4", **r4_p)
        n1 = rcr.run_sql_rules(conn)
        n2 = rcr.run_sql_rules(conn)
        assert n2 == 0, "Re-running rules must not create duplicate alerts"
        assert n1 > 0
        rcr.simulate_oracle_case_review(conn)
        res = rcr.evaluate_split_rules(conn, split="test")
        q_rows = conn.execute(
            "SELECT TransactionID, priority_score FROM alerts ORDER BY priority_score DESC, TransactionID ASC"
        ).fetchall()
        conn.close()
        return res, [(r["TransactionID"], r["priority_score"]) for r in q_rows]

    res1, q1 = run_once(df)
    df_flipped = df.copy()
    df_flipped.loc[df_flipped["split"] == "test", "isFraud"] = 1 - df_flipped.loc[df_flipped["split"] == "test", "isFraud"]
    _, q2 = run_once(df_flipped)
    assert q1 == q2, "Priority ranking must not depend on isFraud"
    assert set(res1["daily_capped_queue"].keys()) == {"0.005", "0.01", "0.02"}
    assert res1["review_cost_assumptions"] == [1, 2, 5, 10]


def test_r1_sql_and_threshold():
    df = _sample_df()
    valid_df = df[df["split"] == "valid"]
    # 0. Threshold choice must reject test weeks
    with pytest.raises(ValueError, match="test-week"):
        rcr.choose_r1_threshold(df[df["split"] == "test"])
    # 1. Threshold choice runs on valid_df and selects from the configured grid
    params = rcr.choose_r1_threshold(valid_df)
    assert params["min_amt"] in (100.0, 150.0, 200.0, 300.0, 500.0)
    # 2. SQL must not reference isFraud
    sql = rcr.r1_sql_query()
    assert "isfraud" not in sql.lower()
    # 3. Execute R1 end-to-end without duplicates
    conn = rcr.init_db()
    rcr.load_transactions(conn, df)
    rcr.register_rule(conn, "R1", 1, "Non-W amount", min_amt=float(params["min_amt"]))
    inserted = rcr.run_sql_rules(conn, include_r1=True)
    assert inserted > 0
    assert rcr.run_sql_rules(conn, include_r1=True) == 0
    conn.close()


def test_queue_ranking_selection_rejects_test_and_ranks_consistently():
    df = _sample_df()
    valid_df = df[df["split"] == "valid"]
    r2_p = rcr.choose_r2_threshold(valid_df)
    r3_p = rcr.choose_r3_threshold(valid_df, target_min_rate=0.02)
    r4_p = rcr.choose_r4_threshold(valid_df, target_rate=0.05)

    conn = rcr.init_db()
    rcr.load_transactions(conn, df)
    rcr.register_rule(conn, "R2_RAPID_CARD_BURST", 1, "R2", **r2_p)
    rcr.register_rule(conn, "R3_EMAIL_MISMATCH_HIGH_AMT", 1, "R3", **r3_p)
    rcr.register_rule(conn, "R4_MODEL_EXPECTED_LOSS", 1, "R4", **r4_p)
    rcr.run_sql_rules(conn)

    with pytest.raises(ValueError, match="test-week"):
        rcr.choose_queue_ranking(conn, valid_split="test")

    sel = rcr.choose_queue_ranking(conn, valid_split="valid", cap_rate=0.05)
    assert sel["selected_ranking"] in rcr.QUEUE_RANKINGS
    assert set(sel["validation_candidates"].keys()) == set(rcr.QUEUE_RANKINGS)

    alerts_df = pd.read_sql_query(
        """
        SELECT a.TransactionID, a.rule_id, a.rule_version, a.priority_score,
               t.day, t.TransactionAmt, t.isFraud, t.p_fraud
        FROM alerts a
        JOIN transactions t ON t.TransactionID = a.TransactionID
        WHERE t.split = 'test'
        """,
        conn,
    )
    for rk in rcr.QUEUE_RANKINGS:
        ranked = rcr._rank_alerts_df(alerts_df, rk)
        assert ranked["TransactionID"].is_unique
    conn.close()
