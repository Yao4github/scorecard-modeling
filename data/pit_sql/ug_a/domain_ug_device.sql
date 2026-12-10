-- UG A-Card Domain: Pre-Order REGISTER/KYC Device Risk & App Features
SELECT
    oa.id AS order_id,
    dr.id AS device_record_id,
    dr.step AS device_step,
    dr.is_rooted AS is_rooted,
    dr.is_emulator AS is_emulator,
    dr.is_hooked AS is_hooked,
    dr.is_virtual_app AS is_virtual_app,
    dr.is_vpn_active AS is_vpn_active,
    dr.h3_index AS h3_index,
    dr.create_time AS device_create_time,
    dd.app_list_json AS app_list_json,
    dd.gesture_summary_json AS gesture_summary_json,
    daf.total_app_cnt AS total_app_cnt,
    daf.loan_app_cnt AS loan_app_cnt,
    daf.loan_app_7d_cnt AS loan_app_7d_cnt,
    daf.loan_app_30d_cnt AS loan_app_30d_cnt,
    daf.gambling_app_cnt AS gambling_app_cnt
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
WHERE oa.tenant_id IN (85, 89, 90, 91, 92)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
