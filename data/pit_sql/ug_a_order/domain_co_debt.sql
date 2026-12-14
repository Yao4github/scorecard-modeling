-- 域 9：严格 < T_order 跨 UG 租户（85/89/90/91/92）同 NIN 共债与结清履约轨迹
SELECT
    oa.id AS order_id,
    oa.id_card AS nin_number,
    oa.create_time AS anchor_time,
    hist.id AS hist_order_id,
    hist.tenant_id AS hist_tenant_id,
    hist.user_id AS hist_user_id,
    hist.loan_amount AS hist_loan_amount,
    hist.product_id AS hist_product_id,
    hist.create_time AS hist_create_time,
    hist.loan_time AS hist_loan_time,
    hist.first_must_refund_time AS hist_first_must_refund_time,
    MAX(
        CASE
            WHEN rep.status = 80
             AND rep.create_time < oa.create_time
            THEN 1 ELSE 0
        END
    ) AS pit_has_settled_repay
FROM order_apply AS oa
INNER JOIN order_apply AS hist
    ON hist.id_card = oa.id_card
   AND hist.tenant_id IN (85, 89, 90, 91, 92)
   AND hist.tenant_id <> oa.tenant_id
   AND COALESCE(hist.loan_type, 'NORMAL') <> 'EXTENSION'
   AND hist.create_time < oa.create_time
LEFT JOIN order_repay AS rep
    ON rep.user_id = hist.user_id
   AND rep.order_id = hist.id
   AND rep.create_time < oa.create_time
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-05-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
GROUP BY
    oa.id,
    oa.id_card,
    oa.create_time,
    hist.id,
    hist.tenant_id,
    hist.user_id,
    hist.loan_amount,
    hist.product_id,
    hist.create_time,
    hist.loan_time,
    hist.first_must_refund_time
ORDER BY oa.id ASC, hist.create_time DESC;
