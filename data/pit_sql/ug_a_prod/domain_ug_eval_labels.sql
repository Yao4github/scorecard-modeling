-- UG Production First-Loan Evaluation Labels (Analysis-Only: FPD1/FPD7/FPD15 & product metadata, NEVER enter features)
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
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 365 DAY)
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
