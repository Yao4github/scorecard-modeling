-- 域 4：跨 UG 租户 (85, 89, 90, 91, 92，排除当前租户) 严格 < T_dpd1 id_card 共债轨迹（清空未结清订单未来字段）
SELECT
    oa.id AS order_id,
    TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) AS anchor_time,
    hist.id AS hist_order_id,
    hist.tenant_id AS hist_tenant_id,
    hist.loan_amount AS hist_loan_amount,
    hist.product_period AS hist_product_period,
    hist.create_time AS hist_create_time,
    CASE
        WHEN hist.loan_time IS NOT NULL
         AND hist.loan_time < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
        THEN hist.loan_time
        ELSE NULL
    END AS hist_loan_time,
    hist.first_must_refund_time AS hist_first_must_refund_time,
    CASE
        WHEN hist.last_refund_time IS NOT NULL
         AND hist.last_refund_time < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
        THEN hist.last_refund_time
        ELSE NULL
    END AS hist_last_refund_time,
    COALESCE(hist.loan_type, 'NORMAL') AS hist_loan_type
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
INNER JOIN order_apply AS hist
    ON hist.id_card = oa.id_card
   AND hist.tenant_id IN (85, 89, 90, 91, 92)
   AND hist.tenant_id <> oa.tenant_id
   AND hist.create_time < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
WHERE oa.create_time >= '2026-04-01 00:00:00'
  AND oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew IN (1, 2)
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) >= '2026-05-01 00:00:00'
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY oa.id ASC, hist.create_time ASC;
