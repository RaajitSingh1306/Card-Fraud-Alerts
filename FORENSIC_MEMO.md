# Forensic Memo: Repeat-Entity Fraud Propagation on IEEE-CIS

**To:** Fraud Strategy & Risk Operations  
**Dataset:** IEEE-CIS Fraud Detection (`589,271` transactions with valid entity keys, `199,070` approximate entities via `uid_probe.py`)  

---

## 1. Executive Finding
The strongest signal in the dataset is not an individual transaction attribute — it is **entity-level repeat fraud**:

| Prior entity history (`uid_probe.py`) | Rows | Fraud rate | Lift vs. clean repeat |
|---|---:|---:|---:|
| Entity already has >= 1 prior fraud | 12,220 | **66.04%** | **264x** |
| First observed row of entity | 264,595 | 4.45% | 17.8x |
| Entity has prior rows, all legitimate | 312,456 | **0.25%** | 1.0x |

69.3% of all transactions belong to an entity with at least two observed rows (median size 1.0, heavy right tail). Once an entity is compromised, subsequent transactions linked to that entity fail at **66.04%** — compared to **0.25%** for repeat entities with a clean history.

---

## 2. Why This Is a Policy Rule, Not an ML Feature
Per the competition host's label specification (Kaggle discussion 101203), IEEE-CIS labels are chargeback-based and propagate across linked accounts, cards, emails, and billing addresses, with legitimate status confirmed only after a 120-day window.

- **In ML training:** Using a `prior_fraud` feature on the entity is **banned** (`results/feature_decisions.csv`). In production, chargebacks arrive weeks or months late; training on retrospective `prior_fraud` leaks future chargeback confirmations into scoring time.
- **In Fraud Operations:** Once a fraud case *is* confirmed (by an analyst disposition, customer dispute, or chargeback), the risk team immediately knows the entity is compromised. That confirmation is an **operational blocklist / step-up trigger**, not a retrospective training feature.

---

## 3. What an Operational Rule Would Do
**Proposed Policy (`R_ENTITY_CONFIRMED_FRAUD`):**
1. **Trigger:** Any incoming transaction whose linked entity key (`card1` + billing address / email / device fingerprint) matches an entity with a **confirmed** fraud disposition (`case_reviews.disposition = 'FRAUD_CONFIRMED'` or confirmed chargeback) recorded strictly *before* `TransactionDT`.
2. **Action:** Auto-decline or route to Priority-1 step-up authentication (3DS / SMS OTP) outside the standard 1% manual review queue.
3. **Expected Operational Impact:**
   - **High precision / low customer friction:** In the retrospective upper bound (`uid_probe.py`), flagging prior-fraud entities hits **66.04%** precision across `12,220` transactions (vs. `12.7%` for R1 and `33.1%` for R4), while leaving `312,456` clean-history repeat transactions (`0.25%` fraud rate) untouched.
   - **Real-world caveat (confirmation delay):** Production capture depends on **time-to-confirm**. If fraud is confirmed same-day by analyst case review (via R1–R4) or customer alert, repeat attempts within hours/days are blocked immediately. If confirmation waits 30–120 days for a chargeback, same-week bursts escape.
   - **Key takeaway:** Fast case-review dispositioning on the first flagged transaction multiplies the value of the entire fraud stack by turning one analyst review into an entity-level block on subsequent attempts.
