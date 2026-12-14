-- 域 2：活体行为（字段级 PIT）、收款手机钱包（100% <= T_order）与紧急联系人（100% <= T_order）
-- 严禁读取 user_liveness_log.launch_order_apply_time / receive_order_apply_time / order_apply_end_time / update_time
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
    ull_last.latest_succ_dur_sec AS latest_succ_dur_sec,
    COALESCE(w_agg.wallet_cnt, 0) AS wallet_cnt,
    w_agg.first_wallet_bind_time AS first_wallet_bind_time,
    w_agg.latest_wallet_bind_time AS latest_wallet_bind_time,
    w_last.account_no AS wallet_account_no,
    w_last.network AS wallet_network,
    w_last.name AS wallet_holder_name,
    w_last.state AS wallet_state,
    COALESCE(ec_agg.ec_cnt, 0) AS ec_cnt,
    COALESCE(ec_agg.ec_distinct_phone_cnt, 0) AS ec_distinct_phone_cnt,
    COALESCE(ec_agg.ec_has_family_cnt, 0) AS ec_has_family_cnt,
    ec_agg.first_ec_create_time AS first_ec_create_time,
    ec_agg.latest_ec_create_time AS latest_ec_create_time
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        oa_l.id AS order_id,
        COUNT(ull.id) AS liveness_attempt_cnt,
        SUM(CASE WHEN ull.liveness_fail_time IS NOT NULL AND ull.liveness_fail_time <= oa_l.create_time THEN 1 ELSE 0 END) AS liveness_fail_cnt,
        SUM(CASE WHEN ull.liveness_cancel_time IS NOT NULL AND ull.liveness_cancel_time <= oa_l.create_time THEN 1 ELSE 0 END) AS liveness_cancel_cnt,
        SUM(CASE WHEN ull.liveness_success_time IS NOT NULL AND ull.liveness_success_time <= oa_l.create_time THEN 1 ELSE 0 END) AS liveness_succ_cnt,
        MIN(CASE WHEN ull.liveness_start_time IS NOT NULL AND ull.liveness_start_time <= oa_l.create_time THEN ull.liveness_start_time ELSE NULL END) AS first_liveness_start_time,
        MAX(CASE WHEN ull.liveness_start_time IS NOT NULL AND ull.liveness_start_time <= oa_l.create_time THEN ull.liveness_start_time ELSE NULL END) AS latest_liveness_start_time,
        MAX(CASE WHEN ull.liveness_success_time IS NOT NULL AND ull.liveness_success_time <= oa_l.create_time THEN ull.liveness_success_time ELSE NULL END) AS latest_liveness_succ_time
    FROM order_apply AS oa_l
    INNER JOIN user_liveness_log AS ull
        ON ull.user_id = oa_l.user_id
       AND ull.create_time <= oa_l.create_time
    WHERE oa_l.tenant_id IN (89, 90, 91)
      AND oa_l.is_usernew = 1
      AND oa_l.loan_time IS NOT NULL
      AND COALESCE(oa_l.loan_type, 'NORMAL') <> 'EXTENSION'
      AND oa_l.create_time >= '2026-05-01 00:00:00'
    GROUP BY oa_l.id
) AS ull_agg
    ON ull_agg.order_id = oa.id
LEFT JOIN (
    SELECT
        ranked.order_id,
        ranked.latest_succ_dur_sec
    FROM (
        SELECT
            oa_l2.id AS order_id,
            TIMESTAMPDIFF(SECOND, ull2.liveness_start_time, ull2.liveness_success_time) AS latest_succ_dur_sec,
            ROW_NUMBER() OVER (PARTITION BY oa_l2.id ORDER BY ull2.liveness_success_time DESC, ull2.id DESC) AS rn
        FROM order_apply AS oa_l2
        INNER JOIN user_liveness_log AS ull2
            ON ull2.user_id = oa_l2.user_id
           AND ull2.create_time <= oa_l2.create_time
           AND ull2.liveness_start_time IS NOT NULL
           AND ull2.liveness_start_time <= oa_l2.create_time
           AND ull2.liveness_success_time IS NOT NULL
           AND ull2.liveness_success_time <= oa_l2.create_time
        WHERE oa_l2.tenant_id IN (89, 90, 91)
          AND oa_l2.is_usernew = 1
          AND oa_l2.loan_time IS NOT NULL
          AND COALESCE(oa_l2.loan_type, 'NORMAL') <> 'EXTENSION'
          AND oa_l2.create_time >= '2026-05-01 00:00:00'
    ) AS ranked
    WHERE ranked.rn = 1
) AS ull_last
    ON ull_last.order_id = oa.id
LEFT JOIN (
    SELECT
        oa_w.id AS order_id,
        COUNT(uwa.id) AS wallet_cnt,
        MIN(uwa.create_time) AS first_wallet_bind_time,
        MAX(uwa.create_time) AS latest_wallet_bind_time
    FROM order_apply AS oa_w
    INNER JOIN user_wallet_account AS uwa
        ON uwa.user_id = oa_w.user_id
       AND uwa.tenant_id = oa_w.tenant_id
       AND uwa.create_time <= oa_w.create_time
    WHERE oa_w.tenant_id IN (89, 90, 91)
      AND oa_w.is_usernew = 1
      AND oa_w.loan_time IS NOT NULL
      AND COALESCE(oa_w.loan_type, 'NORMAL') <> 'EXTENSION'
      AND oa_w.create_time >= '2026-05-01 00:00:00'
    GROUP BY oa_w.id
) AS w_agg
    ON w_agg.order_id = oa.id
LEFT JOIN user_wallet_account AS w_last
    ON w_last.id = (
        SELECT uwa2.id
        FROM user_wallet_account AS uwa2
        WHERE uwa2.user_id = oa.user_id
          AND uwa2.tenant_id = oa.tenant_id
          AND uwa2.create_time <= oa.create_time
        ORDER BY uwa2.is_default DESC, uwa2.create_time DESC, uwa2.id DESC
        LIMIT 1
    )
LEFT JOIN (
    SELECT
        oa_e.id AS order_id,
        COUNT(ec.id) AS ec_cnt,
        COUNT(DISTINCT RIGHT(ec.phone, 9)) AS ec_distinct_phone_cnt,
        SUM(CASE WHEN ec.relationship IN (1, 2, 3, 4) THEN 1 ELSE 0 END) AS ec_has_family_cnt,
        MIN(ec.create_time) AS first_ec_create_time,
        MAX(ec.create_time) AS latest_ec_create_time
    FROM order_apply AS oa_e
    INNER JOIN user_emergent_contact_info AS ec
        ON ec.user_id = oa_e.user_id
       AND ec.create_time <= oa_e.create_time
    WHERE oa_e.tenant_id IN (89, 90, 91)
      AND oa_e.is_usernew = 1
      AND oa_e.loan_time IS NOT NULL
      AND COALESCE(oa_e.loan_type, 'NORMAL') <> 'EXTENSION'
      AND oa_e.create_time >= '2026-05-01 00:00:00'
    GROUP BY oa_e.id
) AS ec_agg
    ON ec_agg.order_id = oa.id
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-05-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
