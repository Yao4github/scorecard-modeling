-- 域 2：UG 还款流水与支付尝试行为（order_repay 严格 <= T_settle）
SELECT
    oa.id AS order_id,
    prev.last_refund_time AS anchor_time,
    rep.id AS repay_id,
    rep.order_id AS repay_order_id,
    rep.repay_amount AS repay_amount,
    rep.repay_total_amount AS repay_total_amount,
    rep.coupon_amount AS repay_coupon_amount,
    rep.reduce_amount AS repay_reduce_amount,
    rep.extension_id AS repay_extension_id,
    rep.withhold_id AS repay_withhold_id,
    rep.pay_type AS repay_pay_type,
    rep.third_channel AS repay_third_channel,
    rep.wallet_network AS repay_wallet_network,
    rep.status AS repay_status,
    rep.trade_time AS repay_trade_time,
    rep.create_time AS repay_create_time
FROM order_apply AS oa
INNER JOIN order_apply AS prev
    ON prev.id = (
        SELECT p2.id
        FROM order_apply AS p2
        WHERE p2.user_id = oa.user_id
          AND p2.tenant_id = oa.tenant_id
          AND p2.loan_time IS NOT NULL
          AND p2.last_refund_time IS NOT NULL
          AND p2.last_refund_time < oa.create_time
        ORDER BY p2.last_refund_time DESC, p2.id DESC
        LIMIT 1
    )
INNER JOIN order_repay AS rep
    ON rep.user_id = oa.user_id
    AND rep.tenant_id = oa.tenant_id
    AND rep.create_time <= prev.last_refund_time
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC, rep.create_time ASC;
