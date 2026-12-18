-- 域 6：跨租户 BVN 共债轨迹（服务端 1:1 聚合，严格 < T_order 且零未来状态泄漏）
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    COALESCE(cd_agg.cd_apply_cnt, 0) AS cd_apply_cnt,
    COALESCE(cd_agg.cd_apply_30d_cnt, 0) AS cd_apply_30d_cnt,
    COALESCE(cd_agg.cd_loan_cnt, 0) AS cd_loan_cnt,
    COALESCE(cd_agg.cd_active_cnt, 0) AS cd_active_cnt,
    COALESCE(cd_agg.cd_overdue_at_anchor_cnt, 0) AS cd_overdue_at_anchor_cnt,
    COALESCE(cd_agg.cd_settled_cnt, 0) AS cd_settled_cnt,
    COALESCE(cd_agg.cd_distinct_tenants, 0) AS cd_distinct_tenants,
    cd_agg.cd_max_overdue_days AS cd_max_overdue_days,
    cd_agg.cd_last_apply_time AS cd_last_apply_time
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        oa_i.id AS order_id,
        COUNT(cd.id) AS cd_apply_cnt,
        SUM(CASE WHEN cd.create_time >= DATE_SUB(oa_i.create_time, INTERVAL 30 DAY) THEN 1 ELSE 0 END) AS cd_apply_30d_cnt,
        SUM(CASE WHEN cd.loan_time IS NOT NULL AND cd.loan_time < oa_i.create_time THEN 1 ELSE 0 END) AS cd_loan_cnt,
        SUM(CASE WHEN cd.loan_time IS NOT NULL AND cd.loan_time < oa_i.create_time
                  AND (cd.last_refund_time IS NULL OR cd.last_refund_time >= oa_i.create_time)
                 THEN 1 ELSE 0 END) AS cd_active_cnt,
        SUM(CASE WHEN cd.loan_time IS NOT NULL AND cd.loan_time < oa_i.create_time
                  AND (cd.last_refund_time IS NULL OR cd.last_refund_time >= oa_i.create_time)
                  AND cd.first_must_refund_time IS NOT NULL
                  AND cd.first_must_refund_time < oa_i.create_time
                 THEN 1 ELSE 0 END) AS cd_overdue_at_anchor_cnt,
        SUM(CASE WHEN cd.loan_time IS NOT NULL AND cd.loan_time < oa_i.create_time
                  AND cd.last_refund_time IS NOT NULL AND cd.last_refund_time < oa_i.create_time
                 THEN 1 ELSE 0 END) AS cd_settled_cnt,
        COUNT(DISTINCT cd.tenant_id) AS cd_distinct_tenants,
        MAX(CASE WHEN cd.loan_time IS NOT NULL AND cd.loan_time < oa_i.create_time
                  AND cd.first_must_refund_time IS NOT NULL
                  AND cd.first_must_refund_time < oa_i.create_time
                 THEN GREATEST(
                     0,
                     TIMESTAMPDIFF(
                         DAY,
                         cd.first_must_refund_time,
                         COALESCE(
                             CASE WHEN cd.last_refund_time IS NOT NULL AND cd.last_refund_time < oa_i.create_time THEN cd.last_refund_time ELSE NULL END,
                             oa_i.create_time
                         )
                     )
                 )
                 ELSE NULL END) AS cd_max_overdue_days,
        MAX(cd.create_time) AS cd_last_apply_time
    FROM order_apply AS oa_i
    INNER JOIN order_apply AS cd
        ON cd.bvn_no = oa_i.bvn_no
       AND cd.tenant_id <> oa_i.tenant_id
       AND cd.create_time < oa_i.create_time
       AND COALESCE(cd.loan_type, 'NORMAL') <> 'EXTENSION'
    WHERE oa_i.tenant_id = 9
      AND oa_i.is_usernew = 1
      AND oa_i.is_first = 1
      AND oa_i.loan_time IS NOT NULL
      AND oa_i.create_time >= '2026-09-01 00:00:00'
    GROUP BY oa_i.id
) AS cd_agg
    ON cd_agg.order_id = oa.id
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.is_first = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC;
