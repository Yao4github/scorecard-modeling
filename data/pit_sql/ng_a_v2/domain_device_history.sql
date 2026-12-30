-- NG 租户 9 首贷授信 A 卡 V2 域 6：换机与 App 实例变更历史聚合（1:1，99.3%~100% 稳态覆盖）
-- 设计要点：
--   1. 采用按 user_id / (user_id, tenant_id) 索引点查的聚合标量子查询，避免对 order_apply 重复扫描；
--   2. 严格截断于真授信锚点 anchor_time 之前，统计全量与近 7 天换机/重装频次及最近时间戳。
SELECT
    oa.id AS order_id,
    COALESCE(
        (
            SELECT COUNT(udu.id)
            FROM user_device_update_log AS udu
            WHERE udu.user_id = oa.user_id
              AND udu.tenant_id = oa.tenant_id
              AND udu.create_time < LEAST(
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
        ),
        0
    ) AS dev_update_cnt,
    COALESCE(
        (
            SELECT COUNT(udu7.id)
            FROM user_device_update_log AS udu7
            WHERE udu7.user_id = oa.user_id
              AND udu7.tenant_id = oa.tenant_id
              AND udu7.create_time < LEAST(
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
              AND udu7.create_time >= DATE_SUB(
                  LEAST(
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
                  ),
                  INTERVAL 7 DAY
              )
        ),
        0
    ) AS dev_update_7d_cnt,
    (
        SELECT MAX(udu_m.create_time)
        FROM user_device_update_log AS udu_m
        WHERE udu_m.user_id = oa.user_id
          AND udu_m.tenant_id = oa.tenant_id
          AND udu_m.create_time < LEAST(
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
    ) AS last_device_swap_time,
    COALESCE(
        (
            SELECT COUNT(uai.id)
            FROM user_app_instance_id_update_log AS uai
            WHERE uai.user_id = oa.user_id
              AND uai.tenant_id = oa.tenant_id
              AND uai.create_time < LEAST(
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
        ),
        0
    ) AS app_inst_update_cnt,
    COALESCE(
        (
            SELECT COUNT(uai7.id)
            FROM user_app_instance_id_update_log AS uai7
            WHERE uai7.user_id = oa.user_id
              AND uai7.tenant_id = oa.tenant_id
              AND uai7.create_time < LEAST(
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
              AND uai7.create_time >= DATE_SUB(
                  LEAST(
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
                  ),
                  INTERVAL 7 DAY
              )
        ),
        0
    ) AS app_inst_7d_cnt,
    COALESCE(
        (
            SELECT COUNT(DISTINCT uai_d.device_id)
            FROM user_app_instance_id_update_log AS uai_d
            WHERE uai_d.user_id = oa.user_id
              AND uai_d.tenant_id = oa.tenant_id
              AND uai_d.create_time < LEAST(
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
        ),
        0
    ) AS distinct_swap_device_cnt,
    (
        SELECT MAX(uai_m.create_time)
        FROM user_app_instance_id_update_log AS uai_m
        WHERE uai_m.user_id = oa.user_id
          AND uai_m.tenant_id = oa.tenant_id
          AND uai_m.create_time < LEAST(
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
    ) AS last_app_inst_time
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
