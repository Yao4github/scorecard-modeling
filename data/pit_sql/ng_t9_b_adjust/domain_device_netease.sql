-- 域 4：网易设备风控快照 + 换机日志 + App 重装日志（严格 <= T_settle）
SELECT
    oa.id AS order_id,
    prev.last_refund_time AS anchor_time,
    nd.id AS nd_id,
    nd.create_time AS nd_create_time,
    nd.risk_level AS nd_risk_level,
    nd.boot_count AS nd_boot_count,
    nd.charge_state AS nd_charge_state,
    nd.mac_random AS nd_mac_random,
    nd.screen_bright AS nd_screen_bright,
    nd.check_adb AS nd_check_adb,
    nd.up_time AS nd_up_time,
    nd.lock_time AS nd_lock_time,
    nd.is_fake_cam AS nd_is_fake_cam,
    nd.has_sim AS nd_has_sim,
    nd.is_share_screen AS nd_is_share_screen,
    nd.network_type AS nd_network_type,
    nd.battery_level AS nd_battery_level,
    nd.device_type AS nd_device_type,
    COALESCE(dev_hist.device_swap_cnt, 0) AS device_swap_cnt,
    dev_hist.last_device_swap_time AS last_device_swap_time,
    COALESCE(app_hist.app_reinstall_cnt, 0) AS app_reinstall_cnt,
    COALESCE(app_hist.distinct_swap_device_cnt, 0) AS distinct_swap_device_cnt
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
LEFT JOIN netease_device_risk_check_result AS nd
    ON nd.id = (
        SELECT nd2.id
        FROM netease_device_risk_check_result AS nd2
        WHERE nd2.user_id = oa.user_id
          AND nd2.create_time <= prev.last_refund_time
        ORDER BY nd2.create_time DESC, nd2.id DESC
        LIMIT 1
    )
LEFT JOIN (
    SELECT
        oa_i.id AS order_id,
        COUNT(udu.id) AS device_swap_cnt,
        MAX(udu.create_time) AS last_device_swap_time
    FROM order_apply AS oa_i
    INNER JOIN order_apply AS prev_i
        ON prev_i.id = (
            SELECT p3.id
            FROM order_apply AS p3
            WHERE p3.user_id = oa_i.user_id
              AND p3.tenant_id = oa_i.tenant_id
              AND p3.loan_time IS NOT NULL
              AND p3.last_refund_time IS NOT NULL
              AND p3.last_refund_time < oa_i.create_time
            ORDER BY p3.last_refund_time DESC, p3.id DESC
            LIMIT 1
        )
    INNER JOIN user_device_update_log AS udu
        ON udu.user_id = oa_i.user_id
        AND udu.tenant_id = oa_i.tenant_id
        AND udu.create_time <= prev_i.last_refund_time
    WHERE oa_i.tenant_id = 9
    GROUP BY oa_i.id
) AS dev_hist
    ON dev_hist.order_id = oa.id
LEFT JOIN (
    SELECT
        oa_i2.id AS order_id,
        COUNT(uai.id) AS app_reinstall_cnt,
        COUNT(DISTINCT uai.device_id) AS distinct_swap_device_cnt
    FROM order_apply AS oa_i2
    INNER JOIN order_apply AS prev_i2
        ON prev_i2.id = (
            SELECT p4.id
            FROM order_apply AS p4
            WHERE p4.user_id = oa_i2.user_id
              AND p4.tenant_id = oa_i2.tenant_id
              AND p4.loan_time IS NOT NULL
              AND p4.last_refund_time IS NOT NULL
              AND p4.last_refund_time < oa_i2.create_time
            ORDER BY p4.last_refund_time DESC, p4.id DESC
            LIMIT 1
        )
    INNER JOIN user_app_instance_id_update_log AS uai
        ON uai.user_id = oa_i2.user_id
        AND uai.tenant_id = oa_i2.tenant_id
        AND uai.create_time <= prev_i2.last_refund_time
    WHERE oa_i2.tenant_id = 9
    GROUP BY oa_i2.id
) AS app_hist
    ON app_hist.order_id = oa.id
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC;
