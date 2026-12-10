-- D6: Pre-Credit 30d Location Trajectory & H3 History
SELECT
    oa.id AS order_id,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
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
INNER JOIN user_location_record AS ulr
    ON ulr.user_id = oa.user_id
    AND ulr.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
    AND ulr.create_time >= DATE_SUB(LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time), INTERVAL 30 DAY)
WHERE oa.tenant_id = 9
  -- 口径对齐：order_apply.is_usernew = 1 表示新客首贷（含首申失败后重申才放款），禁用仅表首申的 order_apply.is_first
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 210 DAY)
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
ORDER BY oa.id ASC, ulr.create_time ASC;
