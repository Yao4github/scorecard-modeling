-- NG A-Card Domain: Device Change & Reinstall History Logs (Tier-2)
-- Captures user_device_update_log & user_app_instance_id_update_log before anchor_time.
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    COALESCE(dev_hist.device_swap_cnt, 0) AS device_swap_cnt,
    dev_hist.last_device_swap_time AS last_device_swap_time,
    COALESCE(app_hist.app_reinstall_cnt, 0) AS app_reinstall_cnt,
    COALESCE(app_hist.distinct_swap_device_cnt, 0) AS distinct_swap_device_cnt,
    nd.risk_level AS netease_risk_level,
    nd.boot_count AS netease_boot_count,
    nd.check_adb AS netease_check_adb,
    nd.is_fake_cam AS netease_is_fake_cam,
    nd.create_time AS netease_create_time
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        oa_inner.id AS order_id,
        COUNT(udu.id) AS device_swap_cnt,
        MAX(udu.create_time) AS last_device_swap_time
    FROM order_apply AS oa_inner
    INNER JOIN user_device_update_log AS udu
        ON udu.user_id = oa_inner.user_id
        AND udu.tenant_id = oa_inner.tenant_id
        AND udu.create_time < oa_inner.create_time
    WHERE oa_inner.tenant_id = 9
    GROUP BY oa_inner.id
) AS dev_hist
    ON dev_hist.order_id = oa.id
LEFT JOIN (
    SELECT
        oa_inner2.id AS order_id,
        COUNT(uai.id) AS app_reinstall_cnt,
        COUNT(DISTINCT uai.device_id) AS distinct_swap_device_cnt
    FROM order_apply AS oa_inner2
    INNER JOIN user_app_instance_id_update_log AS uai
        ON uai.user_id = oa_inner2.user_id
        AND uai.tenant_id = oa_inner2.tenant_id
        AND uai.create_time < oa_inner2.create_time
    WHERE oa_inner2.tenant_id = 9
    GROUP BY oa_inner2.id
) AS app_hist
    ON app_hist.order_id = oa.id
LEFT JOIN netease_device_risk_check_result AS nd
    ON nd.id = (
        SELECT nd2.id
        FROM netease_device_risk_check_result AS nd2
        WHERE nd2.user_id = oa.user_id
          AND nd2.create_time < oa.create_time
        ORDER BY nd2.create_time DESC, nd2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
