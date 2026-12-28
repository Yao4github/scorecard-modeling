-- NG First-Loan A-Card Analysis-Only Slices & Post-Loan Attribution Frame
-- NOTE: This query is strictly for Cohort Slicing & Post-Loan Attribution (`slices` domain).
-- Columns like `post_loan_rating` and `in_loan_rating` MUST NEVER enter model training matrices.
SELECT
    oa.id AS order_id,
    oa.is_first AS is_first,
    oa.is_usernew AS is_usernew,
    oa.product_id AS product_id,
    oa.product_period AS product_period,
    oa.repay_count AS repay_count,
    COALESCE(oe.app_package, ue.app_package_name, ue.reg_app_from) AS app_package,
    TIMESTAMPDIFF(DAY, ui.create_time, oa.create_time) AS reg_mob_days,
    COALESCE(ubi.live_province_name, ubi.company_province_name) AS admin_area,
    TIMESTAMPDIFF(YEAR, ui.birthday, oa.create_time) AS age,
    COALESCE(crc.credit_rating, CAST(ue.credit_level AS CHAR)) AS pre_loan_rating,
    CAST(ue.vip_level AS CHAR) AS in_loan_rating,
    (
        SELECT COUNT(*)
        FROM order_apply AS hist
        WHERE hist.user_id = oa.user_id
          AND hist.id <> oa.id
          AND hist.loan_time IS NOT NULL
          AND hist.loan_time < oa.create_time
          AND (hist.last_refund_time IS NULL OR hist.last_refund_time >= oa.create_time)
    ) AS active_loan_cnt,
    (
        SELECT COALESCE(SUM(hist.loan_amount), 0)
        FROM order_apply AS hist
        WHERE hist.user_id = oa.user_id
          AND hist.id <> oa.id
          AND hist.loan_time IS NOT NULL
          AND hist.loan_time < oa.create_time
          AND (hist.last_refund_time IS NULL OR hist.last_refund_time >= oa.create_time)
    ) AS active_loan_amt,
    CASE
        WHEN cr_last.collection_status IN (4, 6, 7, 8) THEN 'SEVERE_BAD'
        WHEN cr_last.collection_status IN (1, 2, 9) THEN 'COOPERATIVE'
        WHEN oa.overdue_days >= 7 THEN 'MILD_BAD'
        ELSE 'GOOD'
    END AS post_loan_rating
FROM order_apply AS oa
LEFT JOIN user_info AS ui
    ON ui.id = oa.user_id
LEFT JOIN order_extra AS oe
    ON oe.order_id = oa.id
LEFT JOIN user_extra AS ue
    ON ue.user_id = oa.user_id
LEFT JOIN user_base_info AS ubi
    ON ubi.user_id = oa.user_id
-- 使用相关子查询仅取提单前最新一条快照，避免多版本 report_id 快照造成 order_id 行翻倍
LEFT JOIN rcp_crc_risk_control_features AS crc
    ON crc.id = (
        SELECT f2.id
        FROM rcp_crc_risk_control_features AS f2
        WHERE f2.bvn_number = oa.bvn_no
          AND f2.created_at < oa.create_time
        ORDER BY f2.created_at DESC, f2.id DESC
        LIMIT 1
    )
LEFT JOIN collection_record AS cr_last
    ON cr_last.id = (
        SELECT cr2.id
        FROM collection_record AS cr2
        WHERE cr2.order_id = oa.id
        ORDER BY cr2.create_time DESC, cr2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
