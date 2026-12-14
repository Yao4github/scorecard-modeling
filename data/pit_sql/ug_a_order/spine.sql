-- UG 租户 89/90/91 首贷提单审批卡主干表（Spine，锚点 T_order = order_apply.create_time）
-- 稳态起点：order_apply.create_time >= '2026-05-01 00:00:00'（允许纳入 user_location_record，零 2026-04 断崖）
-- 首贷口径铁律：严格锁定 order_apply.is_usernew = 1 且排除 EXTENSION 展期单，严禁使用 order_apply.is_first
SELECT
    oa.id AS order_id,
    oa.tenant_id AS tenant_id,
    oa.user_id AS user_id,
    oa.order_no AS order_no,
    oa.id_card AS nin_number,
    oa.user_phone AS user_phone,
    oa.create_time AS anchor_time,
    oa.first_must_refund_time AS due_date,
    oa.product_id AS product_id,
    oa.loan_amount AS apply_loan_amount,
    oa.day_interest_rate AS apply_day_interest_rate,
    oa.device_id AS apply_device_id,
    oa.channel_source AS apply_channel_source,
    CASE
        WHEN COALESCE(oa.overdue_days, 0) >= 15 THEN 1
        ELSE 0
    END AS label_bad
FROM order_apply AS oa
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-05-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
