-- Evaluation-only post-loan outcomes for FPD1/FPD7/FPD15 ablation (NEVER enter features)
SELECT
    oa.id AS order_id,
    COALESCE(oa.overdue_days, 0) AS overdue_days,
    CASE WHEN COALESCE(oa.overdue_days, 0) >= 1 THEN 1 ELSE 0 END AS fpd1,
    CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS fpd7,
    CASE WHEN COALESCE(oa.overdue_days, 0) >= 15 THEN 1 ELSE 0 END AS fpd15,
    oa.loan_amount AS loan_amount,
    oa.product_id AS product_id,
    oa.product_period AS product_period,
    oa.last_refund_time AS last_refund_time
FROM order_apply AS oa
WHERE oa.tenant_id = 9
  -- 口径对齐：order_apply.is_usernew = 1 表示新客首贷（含首申失败后重申才放款），禁用仅表首申的 order_apply.is_first
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 210 DAY)
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
