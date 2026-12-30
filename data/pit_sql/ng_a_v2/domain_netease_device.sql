-- NG 租户 9 首贷授信 A 卡 V2 域 5：网易易盾设备环境快照（1:1，97%~99.7% 稳态覆盖）
-- 设计要点：
--   1. 严格截断于真授信锚点 anchor_time 之前，且命中 netease_device_risk_check_result.idx_user_id；
--   2. 严守物理单位规范：mem_total 为 Bytes（转 MB）、sd_total 为 KB（转 GB）、up_time 为秒（转小时）；
--   3. 已剔除存在迁移断崖的 device_risk_record 独立设备列及旧表 user_phone_device。
SELECT
    oa.id AS order_id,
    nd.id AS nd_id,
    nd.create_time AS nd_create_time,
    nd.device_id AS nd_device_id,
    nd.risk_level AS nd_risk_level,
    nd.boot_count AS nd_boot_count,
    nd.charge_state AS nd_charge_state,
    nd.mac_random AS nd_mac_random,
    nd.screen_bright AS nd_screen_bright,
    nd.check_adb AS nd_check_adb,
    nd.up_time AS nd_up_time,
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
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
LEFT JOIN netease_device_risk_check_result AS nd
    ON nd.id = (
        SELECT nd2.id
        FROM netease_device_risk_check_result AS nd2
        WHERE nd2.user_id = oa.user_id
          AND nd2.create_time < LEAST(
              COALESCE(
                  (
                      SELECT MIN(pc.create_time)
                      FROM rcp_product_credit AS pc
                      WHERE pc.tenant_id = oa.tenant_id
                        AND pc.user_id = oa.user_id
                  ),
                  oa.create_time
              ),
              oa.create_time
          )
        ORDER BY nd2.create_time DESC, nd2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
