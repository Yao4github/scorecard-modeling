-- 域 3：UG 授信额度与定价演变轨迹（rcp_product_credit 严格 <= T_settle）
SELECT
    oa.id AS order_id,
    prev.last_refund_time AS anchor_time,
    pc.id AS credit_id,
    pc.product_id AS credit_product_id,
    pc.repay_count AS credit_repay_count,
    pc.credit_limit AS credit_limit,
    pc.credit_basic_rate AS credit_basic_rate,
    pc.credit_day_rate AS credit_day_rate,
    pc.status AS credit_status,
    pc.create_time AS credit_create_time
FROM order_apply AS oa
INNER JOIN order_apply AS prev
    ON prev.id = (
        SELECT p2.id
        FROM order_apply AS p2
        WHERE p2.user_id = oa.user_id
          AND p2.tenant_id = oa.tenant_id
          AND p2.loan_time IS NOT NULL
          AND p2.last_refund_time IS NOT NULL
          AND p2.last_refund_time < oa.create_time
        ORDER BY p2.last_refund_time DESC, p2.id DESC
        LIMIT 1
    )
INNER JOIN rcp_product_credit AS pc
    ON pc.user_id = oa.user_id
    AND pc.tenant_id = oa.tenant_id
    AND pc.create_time <= prev.last_refund_time
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC, pc.create_time ASC;
