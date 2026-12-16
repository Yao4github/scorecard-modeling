-- 域 6：UG 网易设备指纹 + 跨 id_card 风险图谱 + 放款后至 T_dpd1 换机重装与安全活体行为（严格 <= T_dpd1）
SELECT
    oa.id AS order_id,
    TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) AS anchor_time,
    nd.id AS nd_id,
    nd.device_id AS nd_device_id,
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
    nd.phone_brand AS nd_phone_brand,
    nd.battery_level AS nd_battery_level,
    nd.mem_total AS nd_mem_total,
    nd.sd_total AS nd_sd_total,
    COALESCE(dev_hist.total_device_swap_cnt, 0) AS total_device_swap_cnt,
    COALESCE(dev_hist.post_loan_device_swap_cnt, 0) AS post_loan_device_swap_cnt,
    dev_hist.last_device_swap_time AS last_device_swap_time,
    COALESCE(app_hist.total_app_reinstall_cnt, 0) AS total_app_reinstall_cnt,
    COALESCE(app_hist.post_loan_app_reinstall_cnt, 0) AS post_loan_app_reinstall_cnt,
    COALESCE(app_hist.distinct_swap_device_cnt, 0) AS distinct_swap_device_cnt,
    COALESCE(live_hist.liveness_attempt_cnt, 0) AS liveness_attempt_cnt,
    COALESCE(live_hist.liveness_succ_cnt, 0) AS liveness_succ_cnt,
    oe.order_device_type AS order_device_type,
    oe.loan_use AS order_loan_use
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
LEFT JOIN netease_device_risk_check_result AS nd
    ON nd.id = (
        SELECT nd2.id
        FROM netease_device_risk_check_result AS nd2
        WHERE nd2.user_id = oa.user_id
          AND nd2.create_time <= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
        ORDER BY nd2.create_time DESC, nd2.id DESC
        LIMIT 1
    )
LEFT JOIN order_extra AS oe
    ON oe.order_id = oa.id
   AND oe.create_time <= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
LEFT JOIN (
    SELECT
        oa_i.id AS order_id,
        COUNT(udu.id) AS total_device_swap_cnt,
        SUM(CASE WHEN udu.create_time >= oa_i.loan_time THEN 1 ELSE 0 END) AS post_loan_device_swap_cnt,
        MAX(udu.create_time) AS last_device_swap_time
    FROM order_apply AS oa_i
    INNER JOIN user_device_update_log AS udu
        ON udu.user_id = oa_i.user_id
       AND udu.tenant_id = oa_i.tenant_id
       AND udu.create_time <= TIMESTAMP(DATE_ADD(DATE(oa_i.first_must_refund_time), INTERVAL 1 DAY))
    WHERE oa_i.tenant_id IN (89, 90, 91)
    GROUP BY oa_i.id
) AS dev_hist
    ON dev_hist.order_id = oa.id
LEFT JOIN (
    SELECT
        oa_i2.id AS order_id,
        COUNT(uai.id) AS total_app_reinstall_cnt,
        SUM(CASE WHEN uai.create_time >= oa_i2.loan_time THEN 1 ELSE 0 END) AS post_loan_app_reinstall_cnt,
        COUNT(DISTINCT uai.device_id) AS distinct_swap_device_cnt
    FROM order_apply AS oa_i2
    INNER JOIN user_app_instance_id_update_log AS uai
        ON uai.user_id = oa_i2.user_id
       AND uai.tenant_id = oa_i2.tenant_id
       AND uai.create_time <= TIMESTAMP(DATE_ADD(DATE(oa_i2.first_must_refund_time), INTERVAL 1 DAY))
    WHERE oa_i2.tenant_id IN (89, 90, 91)
    GROUP BY oa_i2.id
) AS app_hist
    ON app_hist.order_id = oa.id
LEFT JOIN (
    SELECT
        oa_i3.id AS order_id,
        COUNT(ull.id) AS liveness_attempt_cnt,
        SUM(CASE WHEN ull.liveness_success_time IS NOT NULL AND ull.liveness_success_time <= TIMESTAMP(DATE_ADD(DATE(oa_i3.first_must_refund_time), INTERVAL 1 DAY)) THEN 1 ELSE 0 END) AS liveness_succ_cnt
    FROM order_apply AS oa_i3
    INNER JOIN user_liveness_log AS ull
        ON ull.user_id = oa_i3.user_id
       AND ull.create_time <= TIMESTAMP(DATE_ADD(DATE(oa_i3.first_must_refund_time), INTERVAL 1 DAY))
    WHERE oa_i3.tenant_id IN (89, 90, 91)
    GROUP BY oa_i3.id
) AS live_hist
    ON live_hist.order_id = oa.id
WHERE oa.create_time >= '2026-04-01 00:00:00'
  AND oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew IN (1, 2)
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) >= '2026-05-01 00:00:00'
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY oa.id ASC;
