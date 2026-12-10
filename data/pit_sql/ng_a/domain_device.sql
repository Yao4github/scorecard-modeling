-- NG First-Loan A-Card Domain: Device Environment & Pre-Order Anti-Fraud (Tier-2)
-- Strictly restricts device_risk_* to steps REGISTER / KYC and create_time < order_apply.create_time.
SELECT
    oa.id AS order_id,
    dr.id AS device_record_id,
    dr.step AS device_step,
    dr.user_uniq_id AS user_uniq_id,
    dr.user_uniq_hardw AS user_uniq_hardw,
    dr.user_uniq_accno AS user_uniq_accno,
    dr.is_rooted AS is_rooted,
    dr.is_emulator AS is_emulator,
    dr.is_hooked AS is_hooked,
    dr.is_virtual_app AS is_virtual_app,
    dr.is_vpn_active AS is_vpn_active,
    dr.http_proxy AS http_proxy,
    dr.is_mock_settings_on AS is_mock_settings_on,
    dr.is_usb_setting_on AS is_usb_setting_on,
    dr.is_debugger_attached AS is_debugger_attached,
    dr.is_ro_debuggable AS is_ro_debuggable,
    dr.is_bootloader_unlocked AS is_bootloader_unlocked,
    dr.is_screen_captured AS is_screen_captured,
    dr.is_keyguard_secure AS is_keyguard_secure,
    dr.keystore_security_level AS keystore_security_level,
    dr.verified_boot_state AS verified_boot_state,
    dr.brand AS brand,
    dr.device AS device,
    dr.os AS os,
    dr.first_use_estimate_time AS first_use_estimate_time,
    dr.h3_index AS h3_index,
    dr.create_time AS device_create_time,
    dd.app_list_json AS app_list_json,
    dd.mock_permission_app_list_json AS mock_permission_app_list_json,
    dd.wifi_info_json AS wifi_info_json,
    dd.cell_tower_json AS cell_tower_json,
    dd.hook_flags_json AS hook_flags_json,
    dd.gesture_summary_json AS gesture_summary_json,
    dd.missing_key_sensors_json AS missing_key_sensors_json,
    dd.enabled_accessibility_services_json AS enabled_accessibility_services_json,
    daf.total_app_cnt AS total_app_cnt,
    daf.user_install_app_cnt AS user_install_app_cnt,
    daf.loan_app_cnt AS loan_app_cnt,
    daf.loan_app_7d_cnt AS loan_app_7d_cnt,
    daf.loan_app_30d_cnt AS loan_app_30d_cnt,
    daf.internal_matrix_app_cnt AS internal_matrix_app_cnt,
    daf.tier1_fin_app_cnt AS tier1_fin_app_cnt,
    daf.gambling_app_cnt AS gambling_app_cnt,
    daf.clone_app_cnt AS clone_app_cnt,
    daf.mock_gps_app_cnt AS mock_gps_app_cnt,
    daf.remote_ctrl_app_cnt AS remote_ctrl_app_cnt,
    daf.black_reject_app_cnt AS black_reject_app_cnt,
    upd.phone_model AS legacy_phone_model,
    upd.is_rooted AS legacy_is_rooted,
    upd.is_simulator AS legacy_is_simulator,
    upd.sim_card_status AS legacy_sim_card_status,
    upd.sensor_count AS legacy_sensor_count
FROM order_apply AS oa
LEFT JOIN device_risk_record AS dr
    ON dr.id = (
        SELECT dr2.id
        FROM device_risk_record AS dr2
        WHERE dr2.user_id = oa.user_id
          AND dr2.create_time < oa.create_time
          AND dr2.step IN ('REGISTER', 'KYC')
        ORDER BY dr2.create_time DESC, dr2.id DESC
        LIMIT 1
    )
LEFT JOIN device_risk_detail AS dd
    ON dd.record_id = dr.id
    AND dd.create_time < oa.create_time
LEFT JOIN device_app_feature AS daf
    ON daf.record_id = dr.id
    AND daf.create_time < oa.create_time
LEFT JOIN user_phone_device AS upd
    ON upd.id = (
        SELECT upd2.id
        FROM user_phone_device AS upd2
        WHERE upd2.user_id = oa.user_id
          AND upd2.create_time < oa.create_time
        ORDER BY upd2.create_time DESC, upd2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
