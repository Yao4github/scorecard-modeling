-- NG 租户 9 首贷提单审批卡评估专用标签表（严禁进入特征矩阵；fpd15/fpd30 按各自成熟窗置 NULL 防右删失误标 0）
SELECT
    oa.id AS order_id,
    COALESCE(oa.overdue_days, 0) AS overdue_days,
    CASE WHEN COALESCE(oa.overdue_days, 0) >= 1 THEN 1 ELSE 0 END AS fpd1,
    CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS fpd7,
    CASE
        WHEN oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
            THEN (CASE WHEN COALESCE(oa.overdue_days, 0) >= 15 THEN 1 ELSE 0 END)
        ELSE NULL
    END AS fpd15,
    CASE
        WHEN oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 30 DAY)
            THEN (CASE WHEN COALESCE(oa.overdue_days, 0) >= 30 THEN 1 ELSE 0 END)
        ELSE NULL
    END AS fpd30,
    oa.loan_amount AS loan_amount,
    oa.first_must_refund_time AS first_must_refund_time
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
