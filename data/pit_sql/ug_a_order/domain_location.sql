-- 域 8：T_order 前 30 天 user_location_record 定位与 H3 轨迹（2026-05+ 稳态覆盖 71.8%~79.5%）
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
ORDER BY oa.id ASC, ulr.create_time ASC;
