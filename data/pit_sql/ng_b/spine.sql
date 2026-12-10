-- NG Reloan B-Card Spine (Tenants 8, 9, 200, is_new=0 / reloan)
-- Sample anchor & mature DPD >= 7 label definition with BVN natural person key.
SELECT
    oa.id AS order_id,
    oa.tenant_id AS tenant_id,
    oa.user_id AS user_id,
    oa.bvn_no AS bvn_number,
    oa.repay_count AS settled_qty,
    oa.create_time AS anchor_time,
    oa.first_must_refund_time AS due_date,
    CASE
        WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1
        ELSE 0
    END AS label_bad
FROM order_apply AS oa
WHERE oa.tenant_id IN (8, 9, 200)
  AND (oa.is_usernew = 2 OR COALESCE(oa.repay_count, 0) >= 1)
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
