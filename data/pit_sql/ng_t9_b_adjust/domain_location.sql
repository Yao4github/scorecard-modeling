-- 域 5：近 90 天 GPS 与 H3 空间轨迹（user_location_record 严格 <= T_settle）
SELECT
    oa.id AS order_id,
    prev.last_refund_time AS anchor_time,
    ulr.create_time AS loc_create_time,
    ulr.h3_index AS h3_index,
    ulr.parent_h3_index AS parent_h3_index,
    ulr.admin_area AS admin_area,
    ulr.gps_accuracy_meters AS gps_accuracy_meters,
    ulr.mock_location_flag AS mock_location_flag,
    ulr.grid_distance_meters AS grid_distance_meters
FROM order_apply AS oa
INNER JOIN order_apply AS prev
    ON prev.id = (
        SELECT p2.id
        FROM order_apply AS p2
        WHERE p2.user_id = oa.user_id
          AND p2.tenant_id = oa.tenant_id
          AND p2.loan_time IS NOT NULL
          AND p2.last_refund_time IS NOT NULL
          AND p2.last_refund_time < oa.create_time
        ORDER BY p2.last_refund_time DESC, p2.id DESC
        LIMIT 1
    )
INNER JOIN user_location_record AS ulr
    ON ulr.user_id = oa.user_id
    AND ulr.create_time <= prev.last_refund_time
    AND ulr.create_time >= DATE_SUB(prev.last_refund_time, INTERVAL 90 DAY)
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC, ulr.create_time ASC;
