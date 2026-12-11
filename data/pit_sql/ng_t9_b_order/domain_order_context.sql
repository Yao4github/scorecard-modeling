-- 域 4：当笔与前序结清订单提单环境快照（order_extra 严格 <= T_order）
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    oe.ip_address AS order_ip_address,
    oe.wifi_address AS order_wifi_address,
    oe.app_name AS order_app_name,
    oe.app_package AS order_app_package,
    prev_oe.ip_address AS prev_ip_address,
    prev_oe.wifi_address AS prev_wifi_address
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
LEFT JOIN order_extra AS oe
    ON oe.order_id = oa.id
    AND oe.create_time <= oa.create_time
LEFT JOIN order_extra AS prev_oe
    ON prev_oe.order_id = prev.id
    AND prev_oe.create_time <= oa.create_time
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC;
