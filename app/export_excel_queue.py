"""Export the SQLite fraud rule alert queue to Excel with live formula pivot and review-cost model.

Inputs:
    data/train_transaction.csv, results/split.json, and scores/A_base.npz.
Outputs:
    results/fraud_alert_queue_model.xlsx.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd
from sklearn.linear_model import LogisticRegression

from app import rules_case_review as rcr  # noqa: E402
from src.features import ROOT, causal_features, load  # noqa: E402

OUT_XLSX = ROOT / "results" / "fraud_alert_queue_model.xlsx"


def build_workbook() -> Path:
    transactions = pd.read_csv(
        ROOT / "data/train_transaction.csv",
        usecols=[
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "ProductCD",
            "card1",
            "addr1",
            "P_emaildomain",
            "R_emaildomain",
            "isFraud",
        ],
    )
    splits = load()[["TransactionID", "split"]]
    df = transactions.merge(splits, on="TransactionID", how="inner")
    causal_features_df = causal_features(df[["TransactionDT", "TransactionAmt", "card1", "addr1"]])
    df = pd.concat([df, causal_features_df], axis=1)
    df["day"] = (df["TransactionDT"] // 86400).astype(int)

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
    r1_params = rcr.choose_r1_threshold(valid_df)
    r2_params = rcr.choose_r2_threshold(valid_df)
    r3_params = rcr.choose_r3_threshold(valid_df)
    r4_params = rcr.choose_r4_threshold(valid_df, target_rate=rcr.PRIMARY_QUEUE_CAP)

    conn = rcr.init_db()
    rcr.load_transactions(conn, df[df["split"].isin(["valid", "test"])].copy())
    rcr.register_rule(conn, "R1", 1, f"Non-W amount >= ${r1_params['min_amt']:.0f} (valid-tuned)", tuned_on="valid_w18_21", **r1_params)
    rcr.register_rule(conn, "R2_RAPID_CARD_BURST", 1, "Rapid card1 burst (valid-tuned)", **r2_params)
    rcr.register_rule(conn, "R3_EMAIL_MISMATCH_HIGH_AMT", 2, "Email mismatch high amount (valid-tuned)", **r3_params)
    rcr.register_rule(conn, "R4_MODEL_EXPECTED_LOSS", 1, "Set A expected loss >= valid 1% cutoff", **r4_params)
    rcr.run_sql_rules(conn)
    rcr.simulate_oracle_case_review(conn)

    chosen_ranking = rcr.choose_queue_ranking(conn, valid_split="valid", cap_rate=rcr.PRIMARY_QUEUE_CAP)["selected_ranking"]
    if chosen_ranking == "p_x_amount":
        prio_expr = "ROUND(COALESCE(p_fraud, 0.0) * TransactionAmt, 4)"
    elif chosen_ranking == "p_only":
        prio_expr = "ROUND(COALESCE(p_fraud, 0.0), 5)"
    else:
        prio_expr = "ROUND(priority_score, 4)"

    queue_df = pd.read_sql_query(
        f"""
        SELECT alert_id, rule_id, rule_version, {prio_expr} AS priority_score,
               TransactionID, day, ROUND(TransactionAmt, 2) AS TransactionAmt, ProductCD,
               ROUND(p_fraud, 5) AS p_fraud, disposition, ROUND(loss_avoided, 2) AS loss_avoided
        FROM v_analyst_queue
        WHERE split = 'test'
        ORDER BY {prio_expr} DESC, TransactionID ASC
        """,
        conn,
    )
    conn.close()

    wb = openpyxl.Workbook()
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    bold_font = Font(bold=True)

    # Sheet 1: Alert_Queue
    ws_queue = wb.active
    ws_queue.title = "Alert_Queue"
    cols = list(queue_df.columns)
    ws_queue.append(cols)
    for cell in ws_queue[1]:
        cell.fill = header_fill
        cell.font = header_font
    for row in queue_df.itertuples(index=False):
        ws_queue.append(list(row))
    last_row = len(queue_df) + 1
    ws_queue.freeze_panes = "A2"
    ws_queue.auto_filter.ref = f"A1:K{last_row}"

    # Sheet 2: Rule_Pivot (live Excel formulas referencing Alert_Queue)
    ws_pivot = wb.create_sheet("Rule_Pivot")
    ws_pivot.append([
        "Rule ID", "Rule Name", "Total Alerts", "Confirmed Fraud", "False Positives",
        "Precision", "Fraud Amt Caught ($)",
    ])
    for cell in ws_pivot[1]:
        cell.fill = header_fill
        cell.font = header_font

    rules_meta = [
        ("R1", f"R1: Non-W amount >= ${r1_params['min_amt']:.0f} (valid-tuned)"),
        ("R2_RAPID_CARD_BURST", "R2: Rapid card1 burst (valid-tuned)"),
        ("R3_EMAIL_MISMATCH_HIGH_AMT", "R3: Email mismatch high amount (valid-tuned)"),
        ("R4_MODEL_EXPECTED_LOSS", "R4: Set A expected loss >= valid 1% cutoff"),
    ]
    for i, (rule_id, rule_name) in enumerate(rules_meta, start=2):
        ws_pivot.append([
            rule_id,
            rule_name,
            f'=COUNTIF(Alert_Queue!$B$2:$B${last_row}, A{i})',
            f'=COUNTIFS(Alert_Queue!$B$2:$B${last_row}, A{i}, Alert_Queue!$J$2:$J${last_row}, "FRAUD_CONFIRMED")',
            f'=COUNTIFS(Alert_Queue!$B$2:$B${last_row}, A{i}, Alert_Queue!$J$2:$J${last_row}, "FALSE_POSITIVE")',
            f'=IF(C{i}>0, D{i}/C{i}, 0)',
            f'=SUMIF(Alert_Queue!$B$2:$B${last_row}, A{i}, Alert_Queue!$K$2:$K${last_row})',
        ])
        ws_pivot[f"F{i}"].number_format = "0.0%"
        ws_pivot[f"G{i}"].number_format = "$#,##0.00"

    total_row = len(rules_meta) + 2
    ws_pivot.append([
        "TOTAL", "All Active Rules (alert rows, pre-dedup across rules)",
        f"=SUM(C2:C{total_row-1})", f"=SUM(D2:D{total_row-1})", f"=SUM(E2:E{total_row-1})",
        f"=IF(C{total_row}>0, D{total_row}/C{total_row}, 0)", f"=SUM(G2:G{total_row-1})",
    ])
    for col_idx in range(1, 8):
        ws_pivot.cell(total_row, col_idx).font = bold_font
    ws_pivot[f"F{total_row}"].number_format = "0.0%"
    ws_pivot[f"G{total_row}"].number_format = "$#,##0.00"

    # Sheet 3: Review_Cost_Model (live sensitivity across assumed c in 1, 2, 5, 10)
    ws_cost = wb.create_sheet("Review_Cost_Model")
    ws_cost.append([
        "Assumed Review Cost ($ / alert)",
        "Rule ID",
        "Alerts",
        "False Positives",
        "FP Review Cost ($)",
        "Total Review Cost ($)",
        "Fraud Amt Caught ($)",
        "Net Savings ($)",
    ])
    for cell in ws_cost[1]:
        cell.fill = header_fill
        cell.font = header_font

    cost_row = 2
    for review_cost in (1, 2, 5, 10):
        for pivot_row in range(2, total_row):
            ws_cost.append([
                review_cost,
                f"=Rule_Pivot!A{pivot_row}",
                f"=Rule_Pivot!C{pivot_row}",
                f"=Rule_Pivot!E{pivot_row}",
                f"=A{cost_row}*D{cost_row}",
                f"=A{cost_row}*C{cost_row}",
                f"=Rule_Pivot!G{pivot_row}",
                f"=G{cost_row}-F{cost_row}",
            ])
            for col_letter in ("E", "F", "G", "H"):
                ws_cost[f"{col_letter}{cost_row}"].number_format = "$#,##0.00"
            cost_row += 1

    for ws in (ws_queue, ws_pivot, ws_cost):
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col[:50])
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 42)

    wb.save(OUT_XLSX)
    print(f"Wrote {OUT_XLSX} ({len(queue_df)} test-week alert rows across 3 sheets)")
    return OUT_XLSX


if __name__ == "__main__":
    build_workbook()
