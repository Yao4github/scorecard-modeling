-- 域 6：截至 T_order 换机（含授信后换机）、重装（count >= 2 口径）与不可变注册快照
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    COALESCE(dev_hist.device_swap_cnt, 0) AS device_swap_cnt,
    COALESCE(dev_hist.device_swap_7d_cnt, 0) AS device_swap_7d_cnt,
    COALESCE(dev_hist.device_swap_after_credit_cnt, 0) AS device_swap_after_credit_cnt,
    dev_hist.last_device_swap_time AS last_device_swap_time,
    COALESCE(dev_hist.distinct_swap_new_device_cnt, 0) AS distinct_swap_new_device_cnt,
    COALESCE(app_hist.app_reinstall_cnt, 0) AS app_reinstall_cnt,
    COALESCE(app_hist.distinct_reinstall_device_cnt, 0) AS distinct_reinstall_device_cnt,
    ue.reg_device AS reg_device,
    ue.reg_device_token AS reg_device_token,
    ue.reg_wifi_address AS reg_wifi_address,
    ue.reg_ip_address AS reg_ip_address,
    ue.gaid AS ue_gaid
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        oa_i.id AS order_id,
        COUNT(udu.id) AS device_swap_cnt,
        SUM(CASE WHEN udu.create_time >= DATE_SUB(oa_i.create_time, INTERVAL 7 DAY) THEN 1 ELSE 0 END) AS device_swap_7d_cnt,
        SUM(CASE WHEN pc_first.create_time IS NOT NULL AND udu.create_time > pc_first.create_time THEN 1 ELSE 0 END) AS device_swap_after_credit_cnt,
        MAX(udu.create_time) AS last_device_swap_time,
        COUNT(DISTINCT udu.new_device_id) AS distinct_swap_new_device_cnt
    FROM order_apply AS oa_i
    LEFT JOIN rcp_product_credit AS pc_first
        ON pc_first.id = (
            SELECT pc2.id
            FROM rcp_product_credit AS pc2
            WHERE pc2.user_id = oa_i.user_id
              AND pc2.tenant_id = oa_i.tenant_id
              AND pc2.create_time <= oa_i.create_time
            ORDER BY pc2.create_time ASC, pc2.id ASC
            LIMIT 1
        )
    INNER JOIN user_device_update_log AS udu
        ON udu.user_id = oa_i.user_id
       AND udu.tenant_id = oa_i.tenant_id
       AND udu.create_time <= oa_i.create_time
    WHERE oa_i.tenant_id IN (89, 90, 91)
      AND oa_i.is_usernew = 1
      AND oa_i.loan_time IS NOT NULL
      AND COALESCE(oa_i.loan_type, 'NORMAL') <> 'EXTENSION'
      AND oa_i.create_time >= '2026-05-01 00:00:00'
    GROUP BY oa_i.id
) AS dev_hist
    ON dev_hist.order_id = oa.id
LEFT JOIN (
    SELECT
        oa_i2.id AS order_id,
        COUNT(uai.id) AS app_reinstall_cnt,
        COUNT(DISTINCT uai.device_id) AS distinct_reinstall_device_cnt
    FROM order_apply AS oa_i2
    INNER JOIN user_app_instance_id_update_log AS uai
        ON uai.user_id = oa_i2.user_id
       AND uai.tenant_id = oa_i2.tenant_id
       AND uai.create_time <= oa_i2.create_time
    WHERE oa_i2.tenant_id IN (89, 90, 91)
      AND oa_i2.is_usernew = 1
      AND oa_i2.loan_time IS NOT NULL
      AND COALESCE(oa_i2.loan_type, 'NORMAL') <> 'EXTENSION'
      AND oa_i2.create_time >= '2026-05-01 00:00:00'
    GROUP BY oa_i2.id
) AS app_hist
    ON app_hist.order_id = oa.id
LEFT JOIN user_extra AS ue
    ON ue.user_id = oa.user_id
   AND ue.tenant_id = oa.tenant_id
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-05-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
