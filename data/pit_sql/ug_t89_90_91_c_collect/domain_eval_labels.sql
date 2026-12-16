-- UG 租户 89/90/91 贷后催收 S1 C 卡评估专用多窗口标签表（Analysis-Only，严禁进入特征矩阵）
SELECT
    oa.id AS order_id,
    oa.tenant_id AS tenant_id,
    oa.is_usernew AS is_usernew,
    COALESCE(oa.overdue_days, 0) AS overdue_days,
    CASE
        WHEN EXISTS (
            SELECT 1 FROM order_repay AS r3
            WHERE r3.order_id = oa.id AND r3.status = 80
              AND COALESCE(r3.trade_time, r3.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 4 DAY))
        )
        OR COALESCE((
            SELECT SUM(r3_s.repay_amount) FROM order_repay AS r3_s
            WHERE r3_s.order_id = oa.id AND r3_s.status IN (77, 80)
              AND COALESCE(r3_s.trade_time, r3_s.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 4 DAY))
        ), 0) >= COALESCE(oa.loan_amount, 1) THEN 0 ELSE 1
    END AS unpaid_3d,
    CASE
        WHEN EXISTS (
            SELECT 1 FROM order_repay AS r7
            WHERE r7.order_id = oa.id AND r7.status = 80
              AND COALESCE(r7.trade_time, r7.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 8 DAY))
        )
        OR COALESCE((
            SELECT SUM(r7_s.repay_amount) FROM order_repay AS r7_s
            WHERE r7_s.order_id = oa.id AND r7_s.status IN (77, 80)
              AND COALESCE(r7_s.trade_time, r7_s.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 8 DAY))
        ), 0) >= COALESCE(oa.loan_amount, 1) THEN 0 ELSE 1
    END AS unpaid_7d,
    CASE
        WHEN TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 15 DAY)) > NOW() THEN NULL
        WHEN EXISTS (
            SELECT 1 FROM order_repay AS r14
            WHERE r14.order_id = oa.id AND r14.status = 80
              AND COALESCE(r14.trade_time, r14.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 15 DAY))
        )
        OR COALESCE((
            SELECT SUM(r14_s.repay_amount) FROM order_repay AS r14_s
            WHERE r14_s.order_id = oa.id AND r14_s.status IN (77, 80)
              AND COALESCE(r14_s.trade_time, r14_s.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 15 DAY))
        ), 0) >= COALESCE(oa.loan_amount, 1) THEN 0 ELSE 1
    END AS unpaid_14d,
    CASE
        WHEN TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 31 DAY)) > NOW() THEN NULL
        WHEN EXISTS (
            SELECT 1 FROM order_repay AS r30
            WHERE r30.order_id = oa.id AND r30.status = 80
              AND COALESCE(r30.trade_time, r30.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 31 DAY))
        )
        OR COALESCE((
            SELECT SUM(r30_s.repay_amount) FROM order_repay AS r30_s
            WHERE r30_s.order_id = oa.id AND r30_s.status IN (77, 80)
              AND COALESCE(r30_s.trade_time, r30_s.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 31 DAY))
        ), 0) >= COALESCE(oa.loan_amount, 1) THEN 0 ELSE 1
    END AS unpaid_30d,
    CASE
        WHEN EXISTS (
            SELECT 1 FROM order_repay AS rp7
            WHERE rp7.order_id = oa.id
              AND rp7.status IN (77, 80)
              AND rp7.repay_amount > 0
              AND COALESCE(rp7.trade_time, rp7.create_time) >= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
              AND COALESCE(rp7.trade_time, rp7.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 8 DAY))
        ) THEN 1 ELSE 0
    END AS any_pay_7d,
    COALESCE((
        SELECT SUM(rp7_amt.repay_amount)
        FROM order_repay AS rp7_amt
        WHERE rp7_amt.order_id = oa.id
          AND rp7_amt.status IN (77, 80)
          AND COALESCE(rp7_amt.trade_time, rp7_amt.create_time) >= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
          AND COALESCE(rp7_amt.trade_time, rp7_amt.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 8 DAY))
    ), 0) / GREATEST(COALESCE(oa.loan_amount, 1), 1) AS paid_ratio_7d
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
WHERE oa.create_time >= '2026-04-01 00:00:00'
  AND oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew IN (1, 2)
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) >= '2026-05-01 00:00:00'
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
  AND (
      oa.last_refund_time IS NULL
      OR oa.last_refund_time >= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
  )
  AND NOT EXISTS (
      SELECT 1 FROM order_repay AS rep0
      WHERE rep0.order_id = oa.id AND rep0.status = 80
        AND COALESCE(rep0.trade_time, rep0.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
  )
ORDER BY oa.id ASC;
