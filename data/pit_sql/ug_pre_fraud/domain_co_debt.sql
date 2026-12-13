-- UG 首贷前置反欺诈域：严格 PIT 跨 UG 租户(85/89/90/91/92)同 NIN 共债与在逾历史
-- 排除展期子单（COALESCE(hist.loan_type, 'NORMAL') <> 'EXTENSION'），
-- 并按 (order_id, hist_order_id) 聚合输出 pit_has_settled_repay（order_repay.status = 80 且 < anchor_time），
-- 杜绝一对多还款记录导致重复计数，与高速增量抽数 100% 列契约对齐。
SELECT
    oa.id AS order_id,
    oa.id_card AS nin_number,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
    hist.id AS hist_order_id,
    hist.tenant_id AS hist_tenant_id,
    hist.user_id AS hist_user_id,
    hist.loan_amount AS hist_loan_amount,
    hist.product_id AS hist_product_id,
    hist.product_period AS hist_product_period,
    hist.create_time AS hist_create_time,
    hist.loan_time AS hist_loan_time,
    hist.first_must_refund_time AS hist_first_must_refund_time,
    MAX(
        CASE
            WHEN rep.status = 80
             AND rep.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
            THEN 1 ELSE 0
        END
    ) AS pit_has_settled_repay
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        user_id,
        tenant_id,
        MIN(create_time) AS first_credit_time
    FROM rcp_product_credit
    WHERE tenant_id IN (89, 90, 91)
    GROUP BY user_id, tenant_id
) AS pc
    ON pc.user_id = oa.user_id
    AND pc.tenant_id = oa.tenant_id
INNER JOIN order_apply AS hist
    ON hist.id_card = oa.id_card
    AND hist.tenant_id IN (85, 89, 90, 91, 92)
    AND hist.tenant_id <> oa.tenant_id
    AND COALESCE(hist.loan_type, 'NORMAL') <> 'EXTENSION'
    AND hist.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
LEFT JOIN order_repay AS rep
    ON rep.user_id = hist.user_id
    AND rep.order_id = hist.id
    AND rep.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-04-01'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
GROUP BY
    oa.id,
    oa.id_card,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time),
    hist.id,
    hist.tenant_id,
    hist.user_id,
    hist.loan_amount,
    hist.product_id,
    hist.product_period,
    hist.create_time,
    hist.loan_time,
    hist.first_must_refund_time
ORDER BY oa.id ASC, hist.create_time DESC;
