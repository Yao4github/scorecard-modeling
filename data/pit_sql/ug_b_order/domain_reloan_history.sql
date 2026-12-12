-- 域 1：UG 租户 89/90/91 历史借还、履约及未放款申请轨迹（严格 hist.create_time < T_order 且清空未结清并发单未来结清/放款时间）
-- 注：严格剔除 order_apply.coupon_amount / order_apply.reduce_amount / order_apply.loan_type 等覆写禁列
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    hist.id AS hist_order_id,
    hist.product_id AS hist_product_id,
    hist.loan_amount AS hist_loan_amount,
    hist.actual_loan_amount AS hist_actual_loan_amount,
    hist.fee_amount AS hist_fee_amount,
    hist.day_interest_rate AS hist_day_interest_rate,
    hist.product_period AS hist_product_period,
    hist.create_time AS hist_create_time,
    CASE
        WHEN hist.loan_time IS NOT NULL AND hist.loan_time < oa.create_time
        THEN hist.loan_time
        ELSE NULL
    END AS hist_loan_time,
    hist.first_must_refund_time AS hist_first_must_refund_time,
    CASE
        WHEN hist.last_refund_time IS NOT NULL AND hist.last_refund_time < oa.create_time
        THEN hist.last_refund_time
        ELSE NULL
    END AS hist_last_refund_time,
    CASE
        WHEN hist.last_refund_time IS NOT NULL AND hist.last_refund_time < oa.create_time
        THEN hist.settlement_type
        ELSE NULL
    END AS hist_settlement_type
FROM order_apply AS oa
INNER JOIN order_apply AS hist
    ON hist.user_id = oa.user_id
    AND hist.tenant_id = oa.tenant_id
    AND hist.create_time < oa.create_time
    AND hist.id <> oa.id
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC, hist.create_time ASC;
