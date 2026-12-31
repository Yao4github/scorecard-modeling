-- 域 4：网易设备风控快照 + 换机日志 + App 重装日志（1:1 聚合，严格 <= T_order）
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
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
    nd.mem_total AS nd_mem_total,
    nd.sd_total AS nd_sd_total,
    COALESCE(dev_hist.dev_update_cnt, 0) AS dev_update_cnt,
    COALESCE(dev_hist.dev_update_7d_cnt, 0) AS dev_update_7d_cnt,
    dev_hist.last_device_swap_time AS last_device_swap_time,
    COALESCE(app_hist.app_inst_update_cnt, 0) AS app_inst_update_cnt,
    COALESCE(app_hist.app_inst_7d_cnt, 0) AS app_inst_7d_cnt,
    COALESCE(app_hist.distinct_swap_device_cnt, 0) AS distinct_swap_device_cnt,
    app_hist.last_app_inst_time AS last_app_inst_time
FROM order_apply AS oa
LEFT JOIN netease_device_risk_check_result AS nd
    ON nd.id = (
        SELECT nd2.id
        FROM netease_device_risk_check_result AS nd2
        WHERE nd2.user_id = oa.user_id
          AND nd2.create_time <= oa.create_time
        ORDER BY nd2.create_time DESC, nd2.id DESC
        LIMIT 1
    )
LEFT JOIN (
    SELECT
        oa_i.id AS order_id,
        COUNT(udu.id) AS dev_update_cnt,
        SUM(CASE WHEN udu.create_time >= DATE_SUB(oa_i.create_time, INTERVAL 7 DAY) THEN 1 ELSE 0 END) AS dev_update_7d_cnt,
        MAX(udu.create_time) AS last_device_swap_time
    FROM order_apply AS oa_i
    INNER JOIN user_device_update_log AS udu
        ON udu.user_id = oa_i.user_id
       AND udu.tenant_id = oa_i.tenant_id
       AND udu.create_time <= oa_i.create_time
    WHERE oa_i.tenant_id = 9
      AND oa_i.is_usernew = 1
      AND oa_i.is_first = 1
      AND oa_i.loan_time IS NOT NULL
      AND oa_i.create_time >= '2026-09-21 00:00:00'
    GROUP BY oa_i.id
) AS dev_hist
    ON dev_hist.order_id = oa.id
LEFT JOIN (
    SELECT
        oa_i2.id AS order_id,
        COUNT(uai.id) AS app_inst_update_cnt,
        SUM(CASE WHEN uai.create_time >= DATE_SUB(oa_i2.create_time, INTERVAL 7 DAY) THEN 1 ELSE 0 END) AS app_inst_7d_cnt,
        COUNT(DISTINCT uai.device_id) AS distinct_swap_device_cnt,
        MAX(uai.create_time) AS last_app_inst_time
    FROM order_apply AS oa_i2
    INNER JOIN user_app_instance_id_update_log AS uai
        ON uai.user_id = oa_i2.user_id
       AND uai.tenant_id = oa_i2.tenant_id
       AND uai.create_time <= oa_i2.create_time
    WHERE oa_i2.tenant_id = 9
      AND oa_i2.is_usernew = 1
      AND oa_i2.is_first = 1
      AND oa_i2.loan_time IS NOT NULL
      AND oa_i2.create_time >= '2026-09-21 00:00:00'
    GROUP BY oa_i2.id
) AS app_hist
    ON app_hist.order_id = oa.id
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.is_first = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY oa.id ASC;
