-- D5: Pre-Credit Cross-Tenant Natural-Person Co-Debt & Prior Repayments
SELECT
    oa.id AS order_id,
    oa.bvn_no AS bvn_number,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
    hist.id AS hist_order_id,
    hist.tenant_id AS hist_tenant_id,
    hist.user_id AS hist_user_id,
    hist.loan_amount AS hist_loan_amount,
    hist.repay_count AS hist_repay_count,
    hist.product_id AS hist_product_id,
    hist.product_period AS hist_product_period,
    hist.create_time AS hist_create_time,
    hist.loan_time AS hist_loan_time,
    hist.first_must_refund_time AS hist_first_must_refund_time,
    rep.id AS repay_id,
    rep.status AS repay_status,
    rep.repay_amount AS repay_amount,
    rep.create_time AS repay_create_time
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        user_id,
        tenant_id,
        MIN(create_time) AS first_credit_time
    FROM rcp_product_credit
    WHERE tenant_id = 9
    GROUP BY user_id, tenant_id
) AS pc
    ON pc.user_id = oa.user_id
    AND pc.tenant_id = oa.tenant_id
INNER JOIN order_apply AS hist
    ON hist.bvn_no = oa.bvn_no
    AND hist.tenant_id <> oa.tenant_id
    AND hist.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
LEFT JOIN order_repay AS rep
    ON rep.user_id = hist.user_id
    AND rep.order_id = hist.id
    AND rep.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
WHERE oa.tenant_id = 9
  -- 口径对齐：order_apply.is_usernew = 1 表示新客首贷（含首申失败后重申才放款），禁用仅表首申的 order_apply.is_first
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 210 DAY)
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
ORDER BY oa.id ASC, hist.create_time DESC;
