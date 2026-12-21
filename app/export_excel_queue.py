"""export_excel_queue.py - Export SQLite fraud rule alert queue to Excel with live formula pivot & review-cost model."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd
from sklearn.linear_model import LogisticRegression

from app import rules_case_review as rcr  # noqa: E402
from src.features import ROOT, causal_features, load  # noqa: E402

OUT_XLSX = ROOT / "results" / "fraud_alert_queue_model.xlsx"


def build_workbook() -> Path:
    tx = pd.read_csv(
        ROOT / "data/train_transaction.csv",
        usecols=["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "addr1", "P_emaildomain", "R_emaildomain", "isFraud"],
    )
    sp = load()[["TransactionID", "split"]]
    df = tx.merge(sp, on="TransactionID", how="inner")
    cf = causal_features(df[["TransactionDT", "TransactionAmt", "card1", "addr1"]])
    df = pd.concat([df, cf], axis=1)
    df["day"] = (df["TransactionDT"] // 86400).astype(int)

    z = np.load(ROOT / "scores/A_base.npz")
    eps = 1e-6
    sv = np.clip(z["valid"].astype(float), eps, 1.0 - eps)
    st = np.clip(z["test"].astype(float), eps, 1.0 - eps)
    yv = df.loc[df["split"] == "valid", "isFraud"].to_numpy()
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(sv / (1.0 - sv)).reshape(-1, 1), yv)
    df["p_fraud"] = np.nan
    df.loc[df["split"] == "valid", "p_fraud"] = platt.predict_proba(np.log(sv / (1.0 - sv)).reshape(-1, 1))[:, 1]
    df.loc[df["split"] == "test", "p_fraud"] = platt.predict_proba(np.log(st / (1.0 - st)).reshape(-1, 1))[:, 1]

    valid_df = df[df["split"] == "valid"].copy()
    r1_p = rcr.choose_r1_threshold(df[df["split"].isin(["train", "valid"])])
    r2_p = rcr.choose_r2_threshold(valid_df)
    r3_p = rcr.choose_r3_threshold(valid_df)
    r4_p = rcr.choose_r4_threshold(valid_df, target_rate=rcr.PRIMARY_QUEUE_CAP)

    conn = rcr.init_db()
    rcr.load_transactions(conn, df[df["split"].isin(["valid", "test"])].copy())
    rcr.register_rule(conn, "R1", 1, "Non-W amount >= 200 (frozen on w4-21)", tuned_on="valid_w4_21", **r1_p)
    rcr.register_rule(conn, "R2_RAPID_CARD_BURST", 1, "Rapid card1 burst (valid-tuned)", **r2_p)
    rcr.register_rule(conn, "R3_EMAIL_MISMATCH_HIGH_AMT", 2, "Email mismatch high amount (valid-tuned)", **r3_p)
    rcr.register_rule(conn, "R4_MODEL_EXPECTED_LOSS", 1, "Set A expected loss >= valid 1% cutoff", **r4_p)
    rcr.run_sql_rules(conn)
    rcr.simulate_oracle_case_review(conn)

    queue_df = pd.read_sql_query(
        """
        SELECT alert_id, rule_id, rule_version, ROUND(priority_score, 4) AS priority_score,
               TransactionID, day, ROUND(TransactionAmt, 2) AS TransactionAmt, ProductCD,
               ROUND(p_fraud, 5) AS p_fraud, disposition, ROUND(loss_avoided, 2) AS loss_avoided
        FROM v_analyst_queue
        WHERE split = 'test'
        """,
        conn,
    )
    conn.close()

    wb = openpyxl.Workbook()
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    bold_font = Font(bold=True)

    # Sheet 1: Alert_Queue
    ws_q = wb.active
    ws_q.title = "Alert_Queue"
    cols = list(queue_df.columns)
    ws_q.append(cols)
    for cell in ws_q[1]:
        cell.fill = header_fill
        cell.font = header_font
    for row in queue_df.itertuples(index=False):
        ws_q.append(list(row))
    last_row = len(queue_df) + 1
    ws_q.freeze_panes = "A2"
    ws_q.auto_filter.ref = f"A1:K{last_row}"

    # Sheet 2: Rule_Pivot (live Excel formulas referencing Alert_Queue)
    ws_p = wb.create_sheet("Rule_Pivot")
    ws_p.append([
        "Rule ID", "Rule Name", "Total Alerts", "Confirmed Fraud", "False Positives",
        "Precision", "Fraud Amt Caught ($)",
    ])
    for cell in ws_p[1]:
        cell.fill = header_fill
        cell.font = header_font

    rules_meta = [
        ("R1", "R1: Non-W amount >= 200 (frozen w4-21)"),
        ("R2_RAPID_CARD_BURST", "R2: Rapid card1 burst (valid-tuned)"),
        ("R3_EMAIL_MISMATCH_HIGH_AMT", "R3: Email mismatch high amount (valid-tuned)"),
        ("R4_MODEL_EXPECTED_LOSS", "R4: Set A expected loss >= valid 1% cutoff"),
    ]
    for i, (rid, rname) in enumerate(rules_meta, start=2):
        ws_p.append([
            rid,
            rname,
            f'=COUNTIF(Alert_Queue!$B$2:$B${last_row}, A{i})',
            f'=COUNTIFS(Alert_Queue!$B$2:$B${last_row}, A{i}, Alert_Queue!$J$2:$J${last_row}, "FRAUD_CONFIRMED")',
            f'=COUNTIFS(Alert_Queue!$B$2:$B${last_row}, A{i}, Alert_Queue!$J$2:$J${last_row}, "FALSE_POSITIVE")',
            f'=IF(C{i}>0, D{i}/C{i}, 0)',
            f'=SUMIF(Alert_Queue!$B$2:$B${last_row}, A{i}, Alert_Queue!$K$2:$K${last_row})',
        ])
        ws_p[f"F{i}"].number_format = "0.0%"
        ws_p[f"G{i}"].number_format = "$#,##0.00"

    tot_r = len(rules_meta) + 2
    ws_p.append([
        "TOTAL", "All Active Rules (alert rows, pre-dedup across rules)",
        f"=SUM(C2:C{tot_r-1})", f"=SUM(D2:D{tot_r-1})", f"=SUM(E2:E{tot_r-1})",
        f"=IF(C{tot_r}>0, D{tot_r}/C{tot_r}, 0)", f"=SUM(G2:G{tot_r-1})",
    ])
    for c_idx in range(1, 8):
        ws_p.cell(tot_r, c_idx).font = bold_font
    ws_p[f"F{tot_r}"].number_format = "0.0%"
    ws_p[f"G{tot_r}"].number_format = "$#,##0.00"

    # Sheet 3: Review_Cost_Model (live sensitivity across assumed c in 1, 2, 5, 10)
    ws_c = wb.create_sheet("Review_Cost_Model")
    ws_c.append(["Assumed Review Cost ($ / alert)", "Rule ID", "Alerts", "False Positives", "FP Review Cost ($)", "Total Review Cost ($)", "Fraud Amt Caught ($)", "Net Savings ($)"])
    for cell in ws_c[1]:
        cell.fill = header_fill
        cell.font = header_font

    r_out = 2
    for c_val in (1, 2, 5, 10):
        for p_row in range(2, tot_r):
            ws_c.append([
                c_val,
                f"=Rule_Pivot!A{p_row}",
                f"=Rule_Pivot!C{p_row}",
                f"=Rule_Pivot!E{p_row}",
                f"=A{r_out}*D{r_out}",
                f"=A{r_out}*C{r_out}",
                f"=Rule_Pivot!G{p_row}",
                f"=G{r_out}-F{r_out}",
            ])
            for col_let in ("E", "F", "G", "H"):
                ws_c[f"{col_let}{r_out}"].number_format = "$#,##0.00"
            r_out += 1

    for ws in (ws_q, ws_p, ws_c):
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col[:50])
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 42)

    wb.save(OUT_XLSX)
    print(f"Wrote {OUT_XLSX} ({len(queue_df)} test-week alert rows across 3 sheets)")
    return OUT_XLSX


if __name__ == "__main__":
    build_workbook()
