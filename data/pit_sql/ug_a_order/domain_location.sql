-- 域 8：T_order 前 30 天定位与 H3 轨迹（双源兼容：user_location_record + device_risk_record，2026-05+ 稳态覆盖 71.8%~79.5%）
-- 预防性兼容 UG 后续切至 POST /device/uploadDeviceRiskData 新表，仅保留 device_risk_record.location_status = 'OK'。
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    ulr.id AS location_record_id,
    ulr.create_time AS loc_create_time,
    ulr.country_name AS country_name,
    ulr.h3_index AS h3_index,
    ulr.parent_h3_index AS parent_h3_index,
    ulr.locality AS locality,
    ulr.admin_area AS admin_area,
    ulr.gps_accuracy_meters AS gps_accuracy_meters,
    ulr.gps_provider_type AS gps_provider_type,
    ulr.mock_location_flag AS mock_location_flag,
    ulr.grid_distance_meters AS grid_distance_meters
FROM order_apply AS oa
INNER JOIN user_location_record AS ulr
    ON ulr.user_id = oa.user_id
   AND ulr.create_time <= oa.create_time
   AND ulr.create_time >= DATE_SUB(oa.create_time, INTERVAL 30 DAY)
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-05-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
UNION ALL
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    -drr.id AS location_record_id,
    drr.create_time AS loc_create_time,
    NULLIF(NULLIF(TRIM(JSON_UNQUOTE(JSON_EXTRACT(drr.location_data_json, '$.result.countryName'))), ''), 'null') AS country_name,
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
FROM order_apply AS oa
INNER JOIN device_risk_record AS drr
    ON drr.user_id = oa.user_id
   AND drr.tenant_id = oa.tenant_id
   AND drr.location_status = 'OK'
   AND drr.create_time <= oa.create_time
   AND drr.create_time >= DATE_SUB(oa.create_time, INTERVAL 30 DAY)
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-05-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY order_id ASC, loc_create_time ASC;
