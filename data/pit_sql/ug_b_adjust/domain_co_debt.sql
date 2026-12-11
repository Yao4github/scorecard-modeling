-- 域 4：UG 跨租户 NIN (order_apply.id_card) 共债轨迹（严格 <= T_settle）
SELECT
    oa.id AS order_id,
    prev.last_refund_time AS anchor_time,
    hist.id AS hist_order_id,
    hist.tenant_id AS hist_tenant_id,
    hist.loan_amount AS hist_loan_amount,
    hist.repay_count AS hist_repay_count,
    hist.product_id AS hist_product_id,
    hist.product_period AS hist_product_period,
    hist.create_time AS hist_create_time,
    hist.loan_time AS hist_loan_time,
    hist.first_must_refund_time AS hist_first_must_refund_time,
    CASE
        WHEN hist.last_refund_time IS NOT NULL AND hist.last_refund_time <= prev.last_refund_time
        THEN hist.last_refund_time
        ELSE NULL
    END AS hist_last_refund_time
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
INNER JOIN order_apply AS hist
    ON hist.id_card = oa.id_card
    AND hist.tenant_id <> oa.tenant_id
    AND hist.create_time <= prev.last_refund_time
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC, hist.create_time ASC;
