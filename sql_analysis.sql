-- SQL Script for Financial Fraud Detection Analysis
-- This script demonstrates SQL queries for transaction analysis
-- Compatible with SQLite, PostgreSQL, MySQL

-- Note: To use this script, first import the CSV data into a database table named 'transactions'

-- ============================================================================
-- 1. BASIC FRAUD STATISTICS
-- ============================================================================

-- Overall fraud rate
SELECT 
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) AS fraud_transactions,
    ROUND(100.0 * SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS fraud_rate_pct
FROM transactions;

-- ============================================================================
-- 2. FRAUD BY TRANSACTION TYPE
-- ============================================================================

SELECT 
    type AS transaction_type,
    COUNT(*) AS total_count,
    SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS fraud_rate_pct,
    ROUND(AVG(amount), 2) AS avg_amount,
    ROUND(MAX(amount), 2) AS max_amount
FROM transactions
GROUP BY type
ORDER BY fraud_rate_pct DESC;

-- ============================================================================
-- 3. HIGH-VALUE SUSPICIOUS TRANSACTIONS
-- ============================================================================

-- Transactions over $200,000 that are fraudulent
SELECT 
    step AS time_step,
    type,
    amount,
    oldbalanceOrg,
    newbalanceOrig,
    oldbalanceDest,
    newbalanceDest
FROM transactions
WHERE amount > 200000 
    AND isFraud = 1
ORDER BY amount DESC
LIMIT 100;

-- ============================================================================
-- 4. BALANCE INCONSISTENCY DETECTION
-- ============================================================================

-- Detect transactions where balance changes don't match the transaction amount
SELECT 
    type,
    amount,
    oldbalanceOrg,
    newbalanceOrig,
    (newbalanceOrig - oldbalanceOrg) AS actual_balance_change,
    (newbalanceOrig - oldbalanceOrg + amount) AS inconsistency,
    isFraud
FROM transactions
WHERE ABS(newbalanceOrig - oldbalanceOrg + amount) > 0.01
    AND type IN ('TRANSFER', 'CASH_OUT')
LIMIT 1000;

-- ============================================================================
-- 5. ROUND NUMBER ANALYSIS
-- ============================================================================

-- Analyze fraud rate for round number transactions
SELECT 
    CASE 
        WHEN amount % 10000 = 0 THEN 'Round (10k)'
        WHEN amount % 1000 = 0 THEN 'Round (1k)'
        ELSE 'Non-round'
    END AS amount_type,
    COUNT(*) AS total_count,
    SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS fraud_rate_pct
FROM transactions
WHERE type IN ('TRANSFER', 'CASH_OUT')
GROUP BY amount_type
ORDER BY fraud_rate_pct DESC;

-- ============================================================================
-- 6. TIME-BASED FRAUD PATTERNS
-- ============================================================================

-- Fraud patterns by hour of day
SELECT 
    (step % 24) AS hour_of_day,
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS fraud_rate_pct
FROM transactions
GROUP BY hour_of_day
ORDER BY hour_of_day;

-- Fraud patterns by day of month
SELECT 
    (step / 24) % 30 AS day_of_month,
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS fraud_rate_pct
FROM transactions
GROUP BY day_of_month
ORDER BY day_of_month;

-- ============================================================================
-- 7. FULL BALANCE TRANSFERS
-- ============================================================================

-- Identify transactions where entire balance is transferred
SELECT 
    type,
    COUNT(*) AS total_count,
    SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS fraud_rate_pct
FROM transactions
WHERE amount = oldbalanceOrg
    AND amount > 0
    AND type IN ('TRANSFER', 'CASH_OUT')
GROUP BY type;

-- ============================================================================
-- 8. ZERO BALANCE ACCOUNTS
-- ============================================================================

-- Analyze transactions involving accounts with zero initial balance
SELECT 
    'Origin Zero Balance' AS account_type,
    COUNT(*) AS total_count,
    SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS fraud_rate_pct
FROM transactions
WHERE oldbalanceOrg = 0

UNION ALL

SELECT 
    'Destination Zero Balance' AS account_type,
    COUNT(*) AS total_count,
    SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS fraud_rate_pct
FROM transactions
WHERE oldbalanceDest = 0;

-- ============================================================================
-- 9. TOP FRAUD RISK TRANSACTIONS
-- ============================================================================

-- Create a simple risk score and identify top risky transactions
SELECT 
    step,
    type,
    amount,
    oldbalanceOrg,
    newbalanceOrig,
    isFraud,
    (CASE WHEN amount > 200000 THEN 3 ELSE 0 END +
     CASE WHEN amount % 10000 = 0 THEN 1 ELSE 0 END +
     CASE WHEN ABS(newbalanceOrig - oldbalanceOrg + amount) > 0.01 THEN 4 ELSE 0 END +
     CASE WHEN amount = oldbalanceOrg THEN 2 ELSE 0 END) AS risk_score
FROM transactions
WHERE type IN ('TRANSFER', 'CASH_OUT')
ORDER BY risk_score DESC, amount DESC
LIMIT 100;

-- ============================================================================
-- 10. STATISTICAL SUMMARY BY TYPE
-- ============================================================================

-- Comprehensive statistics for each transaction type
SELECT 
    type,
    COUNT(*) AS count,
    ROUND(AVG(amount), 2) AS avg_amount,
    ROUND(MIN(amount), 2) AS min_amount,
    ROUND(MAX(amount), 2) AS max_amount,
    ROUND(AVG(oldbalanceOrg), 2) AS avg_orig_balance,
    SUM(CASE WHEN isFraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN amount ELSE 0 END), 2) AS total_fraud_amount
FROM transactions
GROUP BY type
ORDER BY fraud_count DESC;

-- ============================================================================
-- 11. FLAGGED VS ACTUAL FRAUD
-- ============================================================================

-- Compare system-flagged fraud with actual fraud
SELECT 
    isFlaggedFraud AS system_flagged,
    isFraud AS actual_fraud,
    COUNT(*) AS count
FROM transactions
GROUP BY isFlaggedFraud, isFraud
ORDER BY system_flagged DESC, actual_fraud DESC;

-- ============================================================================
-- 12. EXPORTING SUSPICIOUS TRANSACTIONS FOR INVESTIGATION
-- ============================================================================

-- Export high-risk transactions for manual review
-- Note: Adjust the output format based on your SQL database
SELECT 
    step AS time_step,
    type AS transaction_type,
    amount,
    oldbalanceOrg AS origin_old_balance,
    newbalanceOrig AS origin_new_balance,
    oldbalanceDest AS dest_old_balance,
    newbalanceDest AS dest_new_balance,
    isFraud AS actual_fraud,
    isFlaggedFraud AS system_flagged,
    -- Calculate risk indicators
    CASE WHEN amount > 200000 THEN 1 ELSE 0 END AS high_value,
    CASE WHEN amount % 10000 = 0 THEN 1 ELSE 0 END AS round_amount,
    CASE WHEN ABS(newbalanceOrig - oldbalanceOrg + amount) > 0.01 THEN 1 ELSE 0 END AS balance_inconsistent,
    CASE WHEN amount = oldbalanceOrg THEN 1 ELSE 0 END AS full_transfer
FROM transactions
WHERE type IN ('TRANSFER', 'CASH_OUT')
    AND (
        amount > 200000 
        OR amount % 10000 = 0
        OR ABS(newbalanceOrig - oldbalanceOrg + amount) > 0.01
        OR amount = oldbalanceOrg
    )
ORDER BY amount DESC
LIMIT 10000;

-- ============================================================================
-- END OF SQL ANALYSIS SCRIPT
-- ============================================================================

/*
Usage Instructions:
1. Import the PaySim CSV data into a table named 'transactions'
2. Run individual queries to analyze specific aspects of fraud
3. Modify WHERE clauses and thresholds as needed for your use case
4. Export results for further analysis or reporting

For SQLite:
    sqlite3 fraud_detection.db < sql_analysis.sql

For PostgreSQL:
    psql -d fraud_detection -f sql_analysis.sql

For MySQL:
    mysql -u username -p fraud_detection < sql_analysis.sql
*/
