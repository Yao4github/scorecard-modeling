-- 域 6：提单前活体流水与人脸比对记录（user_liveness_log + face_compare_record，严格 <= T_order）
-- 注：严格禁用机审回填覆写的 order_apply.liveness_score / order_apply.fr_similarity 与 ORDER_SUCCESS
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    ull.id AS liveness_log_id,
    ull.create_time AS liveness_create_time,
    ull.liveness_start_time AS liveness_start_time,
    ull.liveness_success_time AS liveness_success_time,
    ull.liveness_fail_time AS liveness_fail_time,
    ull.liveness_cancel_time AS liveness_cancel_time,
    ull.launch_order_apply_time AS launch_order_apply_time,
    fcr.id AS face_compare_id,
    fcr.create_time AS face_compare_create_time,
    fcr.matched AS face_compare_matched,
    fcr.score AS face_compare_score
FROM order_apply AS oa
LEFT JOIN user_liveness_log AS ull
    ON ull.id = (
        SELECT ull2.id
        FROM user_liveness_log AS ull2
        WHERE ull2.user_id = oa.user_id
          AND ull2.create_time <= oa.create_time
        ORDER BY ull2.create_time DESC, ull2.id DESC
        LIMIT 1
    )
LEFT JOIN face_compare_record AS fcr
    ON fcr.id = (
        SELECT fcr2.id
        FROM face_compare_record AS fcr2
        WHERE fcr2.user_id = oa.user_id
          AND fcr2.create_time <= oa.create_time
        ORDER BY fcr2.create_time DESC, fcr2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC;
