-- 域 2：活体检测交互日志（字段级 PIT 截断）与收款银行绑定特征（1:1 聚合，严格 <= T_order）
-- 注意：严禁读取 user_liveness_log.receive_order_apply_time / order_apply_end_time / update_time，
--      所有活体子时间戳均显式以 <= oa.create_time 截断。
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    COALESCE(ull_agg.liveness_attempt_cnt, 0) AS liveness_attempt_cnt,
    COALESCE(ull_agg.liveness_fail_cnt, 0) AS liveness_fail_cnt,
    COALESCE(ull_agg.liveness_cancel_cnt, 0) AS liveness_cancel_cnt,
    COALESCE(ull_agg.liveness_succ_cnt, 0) AS liveness_succ_cnt,
    ull_agg.first_liveness_start_time AS first_liveness_start_time,
    ull_agg.latest_liveness_start_time AS latest_liveness_start_time,
    ull_agg.latest_liveness_succ_time AS latest_liveness_succ_time,
    ull_agg.latest_launch_apply_time AS latest_launch_apply_time,
    ull_last.latest_succ_dur_sec AS latest_succ_dur_sec,
    COALESCE(bank_agg.bank_bind_cnt, 0) AS bank_bind_cnt,
    COALESCE(bank_agg.bank_distinct_cnt, 0) AS bank_distinct_cnt,
    COALESCE(bank_agg.bank_fail_cnt, 0) AS bank_fail_cnt,
    bank_agg.first_bank_bind_time AS first_bank_bind_time,
    bank_agg.latest_bank_bind_time AS latest_bank_bind_time,
    bank_last.latest_bank_source AS latest_bank_source,
    bank_last.latest_withhold_status AS latest_withhold_status
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        oa_i.id AS order_id,
        COUNT(ull.id) AS liveness_attempt_cnt,
        SUM(CASE WHEN ull.liveness_fail_time IS NOT NULL AND ull.liveness_fail_time <= oa_i.create_time THEN 1 ELSE 0 END) AS liveness_fail_cnt,
        SUM(CASE WHEN ull.liveness_cancel_time IS NOT NULL AND ull.liveness_cancel_time <= oa_i.create_time THEN 1 ELSE 0 END) AS liveness_cancel_cnt,
        SUM(CASE WHEN ull.liveness_success_time IS NOT NULL AND ull.liveness_success_time <= oa_i.create_time THEN 1 ELSE 0 END) AS liveness_succ_cnt,
        MIN(CASE WHEN ull.liveness_start_time IS NOT NULL AND ull.liveness_start_time <= oa_i.create_time THEN ull.liveness_start_time ELSE NULL END) AS first_liveness_start_time,
        MAX(CASE WHEN ull.liveness_start_time IS NOT NULL AND ull.liveness_start_time <= oa_i.create_time THEN ull.liveness_start_time ELSE NULL END) AS latest_liveness_start_time,
        MAX(CASE WHEN ull.liveness_success_time IS NOT NULL AND ull.liveness_success_time <= oa_i.create_time THEN ull.liveness_success_time ELSE NULL END) AS latest_liveness_succ_time,
        MAX(CASE WHEN ull.launch_order_apply_time IS NOT NULL AND ull.launch_order_apply_time <= oa_i.create_time THEN ull.launch_order_apply_time ELSE NULL END) AS latest_launch_apply_time
    FROM order_apply AS oa_i
    INNER JOIN user_liveness_log AS ull
        ON ull.user_id = oa_i.user_id
       AND ull.create_time <= oa_i.create_time
    WHERE oa_i.tenant_id = 9
      AND oa_i.is_usernew = 1
      AND oa_i.is_first = 1
      AND oa_i.loan_time IS NOT NULL
      AND oa_i.create_time >= '2026-09-01 00:00:00'
    GROUP BY oa_i.id
) AS ull_agg
    ON ull_agg.order_id = oa.id
LEFT JOIN (
    SELECT
        ranked.order_id,
        ranked.latest_succ_dur_sec
    FROM (
        SELECT
            oa_k.id AS order_id,
            TIMESTAMPDIFF(SECOND, ull2.liveness_start_time, ull2.liveness_success_time) AS latest_succ_dur_sec,
            ROW_NUMBER() OVER (PARTITION BY oa_k.id ORDER BY ull2.liveness_success_time DESC, ull2.id DESC) AS rn
        FROM order_apply AS oa_k
        INNER JOIN user_liveness_log AS ull2
            ON ull2.user_id = oa_k.user_id
           AND ull2.create_time <= oa_k.create_time
           AND ull2.liveness_start_time IS NOT NULL
           AND ull2.liveness_start_time <= oa_k.create_time
           AND ull2.liveness_success_time IS NOT NULL
           AND ull2.liveness_success_time <= oa_k.create_time
        WHERE oa_k.tenant_id = 9
          AND oa_k.is_usernew = 1
          AND oa_k.is_first = 1
          AND oa_k.loan_time IS NOT NULL
          AND oa_k.create_time >= '2026-09-01 00:00:00'
    ) AS ranked
    WHERE ranked.rn = 1
) AS ull_last
    ON ull_last.order_id = oa.id
LEFT JOIN (
    SELECT
        oa_b.id AS order_id,
        COUNT(ubi.id) AS bank_bind_cnt,
        COUNT(DISTINCT ubi.bank_account) AS bank_distinct_cnt,
        SUM(CASE WHEN ubi.fail_msg IS NOT NULL AND ubi.fail_msg <> '' THEN 1 ELSE 0 END) AS bank_fail_cnt,
        MIN(ubi.create_time) AS first_bank_bind_time,
        MAX(ubi.create_time) AS latest_bank_bind_time
    FROM order_apply AS oa_b
    INNER JOIN user_bank_info AS ubi
        ON ubi.user_id = oa_b.user_id
       AND ubi.tenant_id = oa_b.tenant_id
       AND ubi.create_time <= oa_b.create_time
    WHERE oa_b.tenant_id = 9
      AND oa_b.is_usernew = 1
      AND oa_b.is_first = 1
      AND oa_b.loan_time IS NOT NULL
      AND oa_b.create_time >= '2026-09-01 00:00:00'
    GROUP BY oa_b.id
) AS bank_agg
    ON bank_agg.order_id = oa.id
LEFT JOIN (
    SELECT
        ranked_b.order_id,
        ranked_b.latest_bank_source,
        ranked_b.latest_withhold_status
    FROM (
        SELECT
            oa_b2.id AS order_id,
            ubi2.source AS latest_bank_source,
            ubi2.withhold_status AS latest_withhold_status,
            ROW_NUMBER() OVER (PARTITION BY oa_b2.id ORDER BY ubi2.create_time DESC, ubi2.id DESC) AS rn
        FROM order_apply AS oa_b2
        INNER JOIN user_bank_info AS ubi2
            ON ubi2.user_id = oa_b2.user_id
           AND ubi2.tenant_id = oa_b2.tenant_id
           AND ubi2.create_time <= oa_b2.create_time
        WHERE oa_b2.tenant_id = 9
          AND oa_b2.is_usernew = 1
          AND oa_b2.is_first = 1
          AND oa_b2.loan_time IS NOT NULL
          AND oa_b2.create_time >= '2026-09-01 00:00:00'
    ) AS ranked_b
    WHERE ranked_b.rn = 1
) AS bank_last
    ON bank_last.order_id = oa.id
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
