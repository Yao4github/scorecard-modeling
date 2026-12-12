-- 域 3：UG 租户 89/90/91 授信额度与定价演变轨迹（rcp_product_credit 严格 <= T_order）
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    pc.id AS credit_id,
    pc.product_id AS credit_product_id,
    pc.repay_count AS credit_repay_count,
    pc.credit_limit AS credit_limit,
    pc.credit_basic_rate AS credit_basic_rate,
    pc.credit_day_rate AS credit_day_rate,
    pc.status AS credit_status,
    pc.create_time AS credit_create_time
FROM order_apply AS oa
INNER JOIN rcp_product_credit AS pc
    ON pc.user_id = oa.user_id
    AND pc.tenant_id = oa.tenant_id
    AND pc.create_time <= oa.create_time
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC, pc.create_time ASC;
