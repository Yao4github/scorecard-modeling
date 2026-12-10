-- UG Reloan B-Card Domain: In-Tenant Prior Order & Repay History
-- Strictly UG tenants, enforcing prev.create_time < oa.create_time and rep.create_time < oa.create_time.
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    prev.id AS hist_order_id,
    prev.loan_amount AS hist_loan_amount,
    prev.repay_count AS hist_repay_count,
    prev.product_period AS hist_product_period,
    prev.create_time AS hist_create_time,
    prev.loan_time AS hist_loan_time,
    rep.repay_amount AS hist_repay_amount,
    rep.create_time AS hist_repay_create_time
FROM order_apply AS oa
INNER JOIN order_apply AS prev
    ON prev.user_id = oa.user_id
    AND prev.tenant_id = oa.tenant_id
    AND prev.create_time < oa.create_time
LEFT JOIN order_repay AS rep
    ON rep.order_id = prev.id
    AND rep.create_time < oa.create_time
WHERE oa.tenant_id IN (85, 89, 90, 91, 92)
  AND (oa.is_usernew = 2 OR COALESCE(oa.repay_count, 0) >= 1)
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.id ASC, prev.create_time DESC;
