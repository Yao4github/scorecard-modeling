-- D2: Pre-Credit Device Swap & App Instance Reinstall History Logs
SELECT
    oa.id AS order_id,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
    COALESCE(dev_hist.device_swap_cnt, 0) AS device_swap_cnt,
    dev_hist.last_device_swap_time AS last_device_swap_time,
    COALESCE(app_hist.app_reinstall_cnt, 0) AS app_reinstall_cnt,
    COALESCE(app_hist.distinct_swap_device_cnt, 0) AS distinct_swap_device_cnt,
    ue.reg_device AS reg_device,
    ue.reg_device_token AS reg_device_token,
    ue.reg_wifi_address AS reg_wifi_address,
    ue.reg_ip_address AS reg_ip_address,
    ue.gaid AS ue_gaid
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
LEFT JOIN (
    SELECT
        oa_i.id AS order_id,
        COUNT(udu.id) AS device_swap_cnt,
        MAX(udu.create_time) AS last_device_swap_time
    FROM order_apply AS oa_i
    LEFT JOIN (
        SELECT
            user_id,
            tenant_id,
            MIN(create_time) AS first_credit_time
        FROM rcp_product_credit
        WHERE tenant_id = 9
        GROUP BY user_id, tenant_id
    ) AS pc_i
        ON pc_i.user_id = oa_i.user_id
        AND pc_i.tenant_id = oa_i.tenant_id
    INNER JOIN user_device_update_log AS udu
        ON udu.user_id = oa_i.user_id
        AND udu.tenant_id = oa_i.tenant_id
        AND udu.create_time < LEAST(COALESCE(pc_i.first_credit_time, oa_i.create_time), oa_i.create_time)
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
    LEFT JOIN (
        SELECT
            user_id,
            tenant_id,
            MIN(create_time) AS first_credit_time
        FROM rcp_product_credit
        WHERE tenant_id = 9
        GROUP BY user_id, tenant_id
    ) AS pc_i2
        ON pc_i2.user_id = oa_i2.user_id
        AND pc_i2.tenant_id = oa_i2.tenant_id
    INNER JOIN user_app_instance_id_update_log AS uai
        ON uai.user_id = oa_i2.user_id
        AND uai.tenant_id = oa_i2.tenant_id
        AND uai.create_time < LEAST(COALESCE(pc_i2.first_credit_time, oa_i2.create_time), oa_i2.create_time)
    WHERE oa_i2.tenant_id = 9
    GROUP BY oa_i2.id
) AS app_hist
    ON app_hist.order_id = oa.id
LEFT JOIN user_extra AS ue
    ON ue.user_id = oa.user_id
    AND ue.tenant_id = oa.tenant_id
WHERE oa.tenant_id = 9
  -- 口径对齐：order_apply.is_usernew = 1 表示新客首贷（含首申失败后重申才放款），禁用仅表首申的 order_apply.is_first
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 210 DAY)
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
