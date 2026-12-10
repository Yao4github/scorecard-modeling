-- NG A-Card Domain: Mono Open Banking User-Authorized Transactions (Tier-2-Sparse, NG ONLY)
-- Strictly restricts user_mono_account & user_bank_statement_transaction before anchor_time.
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    uma.mono_account_id AS mono_account_id,
    uma.institution_name AS institution_name,
    uma.account_type AS account_type,
    uma.balance_amount AS mono_balance_amount,
    uma.auth_status AS mono_auth_status,
    uma.data_status AS mono_data_status,
    uma.create_time AS mono_auth_time,
    tx.tx_type AS tx_type,
    tx.amount AS tx_amount,
    tx.balance AS tx_balance,
    tx.category AS tx_category,
    tx.narration AS tx_narration,
    tx.tx_time AS tx_time,
    tx.create_time AS tx_create_time
FROM order_apply AS oa
INNER JOIN user_mono_account AS uma
    ON uma.user_id = oa.user_id
    AND uma.tenant_id = oa.tenant_id
    AND uma.create_time < oa.create_time
LEFT JOIN user_bank_statement_transaction AS tx
    ON tx.user_id = oa.user_id
    AND tx.tenant_id = oa.tenant_id
    AND tx.channel_account_id = uma.mono_account_id
    AND tx.create_time < oa.create_time
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.id ASC, tx.tx_time DESC;
