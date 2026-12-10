-- D1: Pre-Credit NetEase Device Environment (PIT < LEAST(first_credit_time, oa.create_time), user_phone_device purged)
SELECT
    oa.id AS order_id,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
    nd.id AS nd_id,
    nd.create_time AS nd_create_time,
    nd.device_id AS nd_device_id,
    nd.pc_id AS nd_pc_id,
    nd.emulator_did AS nd_emulator_did,
    nd.risk_level AS nd_risk_level,
    nd.hit_infos AS nd_hit_infos,
    nd.sdk_ip AS nd_sdk_ip,
    nd.screen_info AS nd_screen_info,
    nd.app_version AS nd_app_version,
    nd.boot_count AS nd_boot_count,
    nd.charge_state AS nd_charge_state,
    nd.mac_random AS nd_mac_random,
    nd.screen_bright AS nd_screen_bright,
    nd.check_adb AS nd_check_adb,
    nd.up_time AS nd_up_time,
    nd.os_version AS nd_os_version,
    nd.lock_time AS nd_lock_time,
    nd.is_fake_cam AS nd_is_fake_cam,
    nd.phone_brand AS nd_phone_brand,
    nd.first_setup_time AS nd_first_setup_time,
    nd.has_sim AS nd_has_sim,
    nd.model AS nd_model,
    nd.is_share_screen AS nd_is_share_screen,
    nd.network_type AS nd_network_type,
    nd.battery_level AS nd_battery_level,
    nd.device_type AS nd_device_type,
    nd.sd_total AS nd_sd_total,
    nd.mem_total AS nd_mem_total,
    nd.language AS nd_language,
    nd.user_region AS nd_user_region
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        user_id,
        tenant_id,
        MIN(create_time) AS first_credit_time
    FROM rcp_product_credit
    WHERE tenant_id = 9
    GROUP BY user_id, tenant_id
) AS pc
    ON pc.user_id = oa.user_id
    AND pc.tenant_id = oa.tenant_id
LEFT JOIN netease_device_risk_check_result AS nd
    ON nd.id = (
        SELECT nd2.id
        FROM netease_device_risk_check_result AS nd2
        WHERE nd2.user_id = oa.user_id
          AND nd2.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
        ORDER BY nd2.create_time DESC, nd2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id = 9
  -- 口径对齐：order_apply.is_usernew = 1 表示新客首贷（含首申失败后重申才放款），禁用仅表首申的 order_apply.is_first
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 210 DAY)
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
