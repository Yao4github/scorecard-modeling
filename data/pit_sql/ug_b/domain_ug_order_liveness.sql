-- UG Reloan Order-Approval Domain: Order Liveness, Face Compare & Order Device
-- Strictly permitted under anchor_type=order_approval (ug_order_b), zero NG/Mono/BVN references.
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    oa.liveness_score AS order_liveness_score,
    ull.liveness_start_time AS liveness_start_time,
    ull.liveness_success_time AS liveness_success_time,
    ull.liveness_fail_time AS liveness_fail_time,
    ull.liveness_cancel_time AS liveness_cancel_time,
    ull.launch_order_apply_time AS launch_order_apply_time,
    fcr.matched AS face_compare_matched,
    fcr.score AS face_compare_score,
    oe.app_package AS order_app_package,
    oe.app_name AS order_app_name,
    dr.is_rooted AS order_dev_is_rooted,
    dr.is_emulator AS order_dev_is_emulator,
    dr.is_vpn_active AS order_dev_is_vpn,
    dr.create_time AS order_dev_create_time
FROM order_apply AS oa
LEFT JOIN user_liveness_log AS ull
    ON ull.id = (
        SELECT ull2.id
        FROM user_liveness_log AS ull2
        WHERE ull2.user_id = oa.user_id
          AND ull2.create_time <= oa.create_time
        ORDER BY ull2.create_time DESC, ull2.id DESC
        LIMIT 1
    )
LEFT JOIN face_compare_record AS fcr
    ON fcr.id = (
        SELECT fcr2.id
        FROM face_compare_record AS fcr2
        WHERE fcr2.user_id = oa.user_id
          AND fcr2.create_time <= oa.create_time
        ORDER BY fcr2.create_time DESC, fcr2.id DESC
        LIMIT 1
    )
LEFT JOIN order_extra AS oe
    ON oe.order_id = oa.id
    AND oe.create_time <= oa.create_time
LEFT JOIN device_risk_record AS dr
    ON dr.id = (
        SELECT dr2.id
        FROM device_risk_record AS dr2
        WHERE dr2.user_id = oa.user_id
          AND dr2.create_time <= oa.create_time
          AND dr2.step = 'ORDER_SUCCESS'
        ORDER BY dr2.create_time DESC, dr2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id IN (85, 89, 90, 91, 92)
  AND (oa.is_usernew = 2 OR COALESCE(oa.repay_count, 0) >= 1)
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
