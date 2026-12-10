-- NG Tenant 9 Pre-CRC Anti-Fraud Spine (210d matured FPD15 first-loan orders)
SELECT
    oa.id AS order_id,
    oa.user_id AS user_id,
    oa.bvn_no AS bvn_number,
    oa.create_time AS anchor_time,
    oa.first_must_refund_time AS due_date,
    CASE
        WHEN COALESCE(oa.overdue_days, 0) >= 15 THEN 1
        ELSE 0
    END AS label_bad
FROM order_apply AS oa
WHERE oa.tenant_id = 9
  AND oa.is_first = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 210 DAY)
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
