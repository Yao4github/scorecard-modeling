-- NG 租户 9 贷后催收 S1 分案 C 卡主样本 Spine（锚点 T_dpd1 = DPD 1 自然日零点）
-- 样本口径：order_apply.tenant_id = 9, is_usernew IN (1, 2), 非展期单, bvn_no 非空,
--           T_dpd1 >= 2026-04-01 且 < CURDATE() - 7 DAY, 截至 T_dpd1 未全额结清；
-- 主标签 label_bad = unpaid_7d（T_dpd1 后 7 天内未全额结清 order_repay.status = 80 为 1，已结清为 0）。
SELECT
    oa.id AS order_id,
    oa.tenant_id AS tenant_id,
    oa.user_id AS user_id,
    oa.bvn_no AS bvn_number,
    oa.is_usernew AS is_usernew,
    oa.product_id AS product_id,
    oa.product_period AS product_period,
    oa.loan_amount AS loan_amount,
    oa.actual_loan_amount AS actual_loan_amount,
    oa.fee_amount AS fee_amount,
    oa.beheading_fee AS beheading_fee,
    oa.day_interest_rate AS day_interest_rate,
    oa.bank_id AS bank_id,
    oa.bank_name AS bank_name,
    oa.create_time AS order_create_time,
    oa.loan_time AS loan_time,
    oa.first_must_refund_time AS due_date,
    TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) AS anchor_time,
    CASE
        WHEN EXISTS (
            SELECT 1
            FROM order_repay AS rep7
            WHERE rep7.order_id = oa.id
              AND rep7.status = 80
              AND COALESCE(rep7.trade_time, rep7.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 8 DAY))
        )
        THEN 0
        ELSE 1
    END AS label_bad
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
WHERE oa.create_time >= '2026-03-01 00:00:00'
  AND oa.tenant_id = 9
  AND oa.is_usernew IN (1, 2)
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) >= '2026-04-01 00:00:00'
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
  AND (
      oa.last_refund_time IS NULL
      OR oa.last_refund_time >= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
  )
  AND NOT EXISTS (
      SELECT 1
      FROM order_repay AS rep0
      WHERE rep0.order_id = oa.id
        AND rep0.status = 80
        AND COALESCE(rep0.trade_time, rep0.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
  )
ORDER BY TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) ASC, oa.id ASC;
