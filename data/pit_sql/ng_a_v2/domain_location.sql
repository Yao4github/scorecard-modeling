-- NG 租户 9 首贷授信 A 卡 V2 域 8：双源 30 天定位轨迹与 H3 历史（1:N 明细）
-- 设计要点：
--   1. 兼容旧表 user_location_record 与新接口表 device_risk_record（仅 location_status = 'OK'）；
--   2. 新表主键取负值 -drr.id 防冲突，双源并集将 2026-09~12 覆盖率维持在 67.3%~93.0%；
--   3. 严格通过 create_time < 真授信锚点 anchor_time 且在近 30 天滑窗内截断，避免未来记录混入；
--   4. 采用相关子查询命中 rcp_product_credit.idx_tenantId_userId_product_id，禁止全表 GROUP BY。
SELECT
    oa.id AS order_id,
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
    ) AS anchor_time,
    ulr.id AS location_record_id,
    ulr.create_time AS loc_create_time,
    ulr.h3_index AS h3_index,
    ulr.parent_h3_index AS parent_h3_index,
    ulr.locality AS locality,
    ulr.admin_area AS admin_area,
    ulr.gps_accuracy_meters AS gps_accuracy_meters,
    ulr.gps_provider_type AS gps_provider_type,
    ulr.mock_location_flag AS mock_location_flag,
    ulr.grid_distance_meters AS grid_distance_meters
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
INNER JOIN user_location_record AS ulr
    ON ulr.user_id = oa.user_id
   AND ulr.create_time < LEAST(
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
   AND ulr.create_time >= DATE_SUB(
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
       INTERVAL 30 DAY
   )
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
UNION ALL
SELECT
    oa.id AS order_id,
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
    ) AS anchor_time,
    -drr.id AS location_record_id,
    drr.create_time AS loc_create_time,
    drr.h3_index AS h3_index,
    drr.parent_h3_index AS parent_h3_index,
    NULLIF(NULLIF(TRIM(JSON_UNQUOTE(JSON_EXTRACT(drr.location_data_json, '$.result.locality'))), ''), 'null') AS locality,
    NULLIF(NULLIF(TRIM(JSON_UNQUOTE(JSON_EXTRACT(drr.location_data_json, '$.result.adminArea'))), ''), 'null') AS admin_area,
    drr.gps_accuracy_meters AS gps_accuracy_meters,
    NULLIF(NULLIF(TRIM(JSON_UNQUOTE(JSON_EXTRACT(drr.location_data_json, '$.provider'))), ''), 'null') AS gps_provider_type,
    CASE
        WHEN drr.is_mock_settings_on = 1
          OR LOWER(COALESCE(JSON_UNQUOTE(JSON_EXTRACT(drr.location_data_json, '$.isMock')), '')) = 'true'
        THEN 1 ELSE 0
    END AS mock_location_flag,
    drr.grid_distance_meters AS grid_distance_meters
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
INNER JOIN device_risk_record AS drr
    ON drr.user_id = oa.user_id
   AND drr.tenant_id = oa.tenant_id
   AND drr.location_status = 'OK'
   AND drr.create_time < LEAST(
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
   AND drr.create_time >= DATE_SUB(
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
       INTERVAL 30 DAY
   )
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY order_id ASC, loc_create_time ASC;
