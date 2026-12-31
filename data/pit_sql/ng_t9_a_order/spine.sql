-- NG 租户 9 首贷提单审批卡主样本 Spine（锚点 T_order = order_apply.create_time）
-- 样本口径：order_apply.tenant_id = 9, order_apply.is_usernew = 1, order_apply.is_first = 1, 非展期单, >= 2026-09-21（剔除 CRC 9月上旬覆盖断崖）, DPD>=7 已成熟
SELECT
    oa.id AS order_id,
    oa.tenant_id AS tenant_id,
    oa.user_id AS user_id,
    oa.bvn_no AS bvn_number,
    oa.product_id AS product_id,
    oa.create_time AS anchor_time,
    oa.first_must_refund_time AS due_date,
    oa.loan_amount AS apply_loan_amount,
    oa.actual_loan_amount AS apply_actual_loan_amount,
    oa.fee_amount AS apply_fee_amount,
    oa.day_interest_rate AS apply_day_interest_rate,
    oa.bank_id AS apply_bank_id,
    oa.bank_name AS apply_bank_name,
    oa.is_first AS apply_is_first,
    CASE
        WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1
        ELSE 0
    END AS label_bad
FROM order_apply AS oa
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.is_first = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
