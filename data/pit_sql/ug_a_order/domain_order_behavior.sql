-- 域 1：授信额度快照、当笔提单环境与同租户历史未放款/被拒申请轨迹（严格 <= / < T_order）
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    pc.id AS credit_id,
    pc.credit_limit AS credit_limit,
    pc.credit_basic_rate AS credit_basic_rate,
    pc.credit_day_rate AS credit_day_rate,
    pc.status AS credit_status,
    pc.create_time AS credit_create_time,
    COALESCE(pc_hist.credit_record_cnt, 0) AS credit_record_cnt,
    oe.ip_address AS order_ip_address,
    oe.wifi_address AS order_wifi_address,
    oe.app_name AS order_app_name,
    oe.app_package AS order_app_package,
    COALESCE(pa_hist.prior_in_tenant_apply_cnt, 0) AS prior_in_tenant_apply_cnt,
    COALESCE(pa_hist.prior_in_tenant_apply_30d_cnt, 0) AS prior_in_tenant_apply_30d_cnt,
    pa_hist.last_prior_apply_time AS last_prior_apply_time
FROM order_apply AS oa
LEFT JOIN rcp_product_credit AS pc
    ON pc.id = (
        SELECT pc2.id
        FROM rcp_product_credit AS pc2
        WHERE pc2.user_id = oa.user_id
          AND pc2.tenant_id = oa.tenant_id
          AND pc2.create_time <= oa.create_time
        ORDER BY pc2.create_time DESC, pc2.id DESC
        LIMIT 1
    )
LEFT JOIN (
    SELECT
        oa_i.id AS order_id,
        COUNT(pc3.id) AS credit_record_cnt
    FROM order_apply AS oa_i
    INNER JOIN rcp_product_credit AS pc3
        ON pc3.user_id = oa_i.user_id
       AND pc3.tenant_id = oa_i.tenant_id
       AND pc3.create_time <= oa_i.create_time
    WHERE oa_i.tenant_id IN (89, 90, 91)
      AND oa_i.is_usernew = 1
      AND oa_i.loan_time IS NOT NULL
      AND COALESCE(oa_i.loan_type, 'NORMAL') <> 'EXTENSION'
      AND oa_i.create_time >= '2026-05-01 00:00:00'
    GROUP BY oa_i.id
) AS pc_hist
    ON pc_hist.order_id = oa.id
LEFT JOIN order_extra AS oe
    ON oe.order_id = oa.id
   AND oe.create_time <= oa.create_time
LEFT JOIN (
    SELECT
        oa_j.id AS order_id,
        COUNT(pa.id) AS prior_in_tenant_apply_cnt,
        SUM(CASE WHEN pa.create_time >= DATE_SUB(oa_j.create_time, INTERVAL 30 DAY) THEN 1 ELSE 0 END) AS prior_in_tenant_apply_30d_cnt,
        MAX(pa.create_time) AS last_prior_apply_time
    FROM order_apply AS oa_j
    INNER JOIN order_apply AS pa
        ON pa.user_id = oa_j.user_id
       AND pa.tenant_id = oa_j.tenant_id
       AND pa.create_time < oa_j.create_time
       AND pa.id <> oa_j.id
    WHERE oa_j.tenant_id IN (89, 90, 91)
      AND oa_j.is_usernew = 1
      AND oa_j.loan_time IS NOT NULL
      AND COALESCE(oa_j.loan_type, 'NORMAL') <> 'EXTENSION'
      AND oa_j.create_time >= '2026-05-01 00:00:00'
    GROUP BY oa_j.id
) AS pa_hist
    ON pa_hist.order_id = oa.id
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-05-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
