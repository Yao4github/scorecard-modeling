-- UG 租户 89/90/91 首贷前置反欺诈主干表（Spine）
-- 锚定稳态起点 order_apply.create_time >= '2026-04-01'，严格对齐 ug_t89_90_91_a_credit_v2.0.0 客群与成熟 FPD15 口径
-- 锚点时间：LEAST(COALESCE(first_credit_time, order_apply.create_time), order_apply.create_time)
SELECT
    oa.id AS order_id,
    oa.tenant_id AS tenant_id,
    oa.user_id AS user_id,
    oa.id_card AS nin_number,
    oa.user_phone AS user_phone,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
    oa.create_time AS order_create_time,
    oa.first_must_refund_time AS due_date,
    CASE
        WHEN COALESCE(oa.overdue_days, 0) >= 15 THEN 1
        ELSE 0
    END AS label_bad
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
WHERE oa.tenant_id IN (89, 90, 91)
  -- 口径铁律：仅用 order_apply.is_usernew = 1 界定新客首贷，严禁使用 order_apply.is_first
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  -- 稳态起点：避开 2025-12~2026-02 埋点覆盖断崖与 2026-03 授信流程改版切点
  AND oa.create_time >= '2026-04-01'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
