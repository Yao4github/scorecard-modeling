-- UG Production First-Loan A-Card Spine (Tenants 89, 90, 91, 365d, mature FPD15)
-- Anchor aligned strictly to pre-credit granting: LEAST(COALESCE(first_credit_time, oa.create_time), oa.create_time)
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
  -- 口径对齐：order_apply.is_usernew = 1 表示新客首贷（含首申失败后重申才放款），禁用 order_apply.is_first
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  -- 锚定 2026-04-01 稳态起点：剔除 2025-10~2026-03 早期 NetEase/换机/申贷埋点覆盖断崖样本（10%~47%）
  AND oa.create_time >= '2026-04-01'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
