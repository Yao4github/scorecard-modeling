-- UG A-Card Domain: Cross-Tenant Natural-Person Co-Debt History (Same NIN or Phone)
-- Strictly restricts hist.create_time < oa.create_time.
SELECT
    oa.id AS order_id,
    oa.id_card AS nin_number,
    oa.create_time AS anchor_time,
    hist.id AS hist_order_id,
    hist.tenant_id AS hist_tenant_id,
    hist.user_id AS hist_user_id,
    hist.loan_amount AS hist_loan_amount,
    hist.repay_count AS hist_repay_count,
    hist.product_id AS hist_product_id,
    hist.product_period AS hist_product_period,
    hist.create_time AS hist_create_time,
    hist.loan_time AS hist_loan_time,
    hist.first_must_refund_time AS hist_first_must_refund_time
FROM order_apply AS oa
INNER JOIN order_apply AS hist
    ON hist.id_card = oa.id_card
    AND hist.tenant_id <> oa.tenant_id
    AND hist.create_time < oa.create_time
WHERE oa.tenant_id IN (85, 89, 90, 91, 92)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.id ASC, hist.create_time DESC;
