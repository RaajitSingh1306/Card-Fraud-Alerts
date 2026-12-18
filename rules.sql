-- rules.sql: SQL fraud rules, deduplicated alert queue, simulated oracle case review, and FP-cost schema (SQLite)

CREATE TABLE IF NOT EXISTS transactions (
    TransactionID INTEGER PRIMARY KEY,
    TransactionDT INTEGER NOT NULL,
    day INTEGER NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('train', 'valid', 'test')),
    TransactionAmt REAL NOT NULL,
    ProductCD TEXT NOT NULL,
    card1 INTEGER,
    addr1 REAL,
    P_emaildomain TEXT,
    R_emaildomain TEXT,
    card_n_prior INTEGER DEFAULT 0,
    card_gap_s REAL,
    card_amt_ratio REAL DEFAULT 1.0,
    ca_n_prior INTEGER DEFAULT 0,
    ca_gap_s REAL,
    ca_amt_ratio REAL DEFAULT 1.0,
    p_fraud REAL,
    isFraud INTEGER
);

CREATE TABLE IF NOT EXISTS rule_versions (
    rule_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    description TEXT NOT NULL,
    min_amt REAL NOT NULL DEFAULT 0.0,
    min_prior_cnt INTEGER NOT NULL DEFAULT 0,
    max_gap_s REAL,
    min_expected_loss REAL,
    tuned_on TEXT NOT NULL DEFAULT 'valid_w18_21',
    active INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (rule_id, version)
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
    TransactionID INTEGER NOT NULL,
    rule_id TEXT NOT NULL,
    rule_version INTEGER NOT NULL,
    priority_score REAL NOT NULL,
    created_at_dt INTEGER NOT NULL,
    UNIQUE (TransactionID, rule_id, rule_version),
    FOREIGN KEY (TransactionID) REFERENCES transactions(TransactionID)
);

CREATE TABLE IF NOT EXISTS case_reviews (
    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id INTEGER NOT NULL UNIQUE,
    disposition TEXT NOT NULL CHECK (disposition IN ('FRAUD_CONFIRMED', 'FALSE_POSITIVE', 'ESCALATED')),
    loss_avoided REAL NOT NULL,
    oracle_note TEXT NOT NULL DEFAULT 'simulated oracle review using post-alert isFraud ground truth',
    FOREIGN KEY (alert_id) REFERENCES alerts(alert_id)
);

CREATE VIEW IF NOT EXISTS v_analyst_queue AS
SELECT
    a.alert_id,
    a.rule_id,
    a.rule_version,
    a.priority_score,
    t.TransactionID,
    t.TransactionDT,
    t.day,
    t.split,
    t.TransactionAmt,
    t.ProductCD,
    t.card1,
    t.P_emaildomain,
    t.R_emaildomain,
    t.card_n_prior,
    t.card_gap_s,
    t.p_fraud,
    cr.disposition,
    cr.loss_avoided
FROM alerts a
JOIN transactions t ON t.TransactionID = a.TransactionID
LEFT JOIN case_reviews cr ON cr.alert_id = a.alert_id
ORDER BY a.priority_score DESC, a.alert_id ASC;

CREATE VIEW IF NOT EXISTS v_rule_performance AS
SELECT
    a.rule_id,
    a.rule_version,
    t.split,
    COUNT(*) AS total_alerts,
    SUM(CASE WHEN cr.disposition = 'FRAUD_CONFIRMED' THEN 1 ELSE 0 END) AS confirmed_fraud,
    SUM(CASE WHEN cr.disposition = 'FALSE_POSITIVE' THEN 1 ELSE 0 END) AS false_positives,
    ROUND(
        1.0 * SUM(CASE WHEN cr.disposition = 'FRAUD_CONFIRMED' THEN 1 ELSE 0 END) / NULLIF(COUNT(cr.review_id), 0),
        4
    ) AS precision_rate,
    ROUND(COALESCE(SUM(cr.loss_avoided), 0.0), 2) AS fraud_amt_caught
FROM alerts a
JOIN transactions t ON t.TransactionID = a.TransactionID
LEFT JOIN case_reviews cr ON cr.alert_id = a.alert_id
GROUP BY a.rule_id, a.rule_version, t.split;
