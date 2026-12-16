-- 域 2：当笔入催前还款尝试与部分还款流水（order_repay 严格 < T_dpd1）
SELECT
    oa.id AS order_id,
    TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) AS anchor_time,
    rep.id AS repay_id,
    rep.repay_amount AS repay_amount,
    rep.repay_total_amount AS repay_total_amount,
    rep.coupon_amount AS repay_coupon_amount,
    rep.pay_type AS repay_pay_type,
    rep.third_channel AS repay_third_channel,
    rep.status AS repay_status,
    rep.trade_time AS repay_trade_time,
    rep.create_time AS repay_create_time
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
INNER JOIN order_repay AS rep
    ON rep.order_id = oa.id
   AND COALESCE(rep.trade_time, rep.create_time) < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
WHERE oa.create_time >= '2026-03-01 00:00:00'
  AND oa.tenant_id = 9
  AND oa.is_usernew IN (1, 2)
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) >= '2026-04-01 00:00:00'
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY oa.id ASC, rep.create_time ASC;
