-- 域 3：NG CRC 征信特征与报告核心评分（1:1，严格 < T_order）
-- 注：order_apply.bvn_no 与 rcp_crc_* 同为 utf8mb4_general_ci，禁止加 COLLATE 破坏索引。
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    crc_rep.credit_score AS crc_rep_credit_score,
    crc_rep.application_viability_score AS crc_rep_viability_score,
    crc_rep.search_confidence_score AS crc_rep_search_conf_score,
    crc_rep.create_time AS crc_rep_create_time,
    crc_feat.days_since_birth AS days_since_birth,
    crc_feat.credit_score AS credit_score,
    crc_feat.application_viability_score AS application_viability_score,
    crc_feat.search_confidence_score AS search_confidence_score,
    crc_feat.ease_id_score AS crc_ease_id_score,
    crc_feat.no_legal_action_accounts AS no_legal_action_accounts,
    crc_feat.total_closed_accounts AS total_closed_accounts,
    crc_feat.active_accounts AS active_accounts,
    crc_feat.facilities AS facilities,
    crc_feat.performing_facilities AS performing_facilities,
    crc_feat.non_performing_facilities AS non_performing_facilities,
    crc_feat.performing_facilities_ratio AS performing_facilities_ratio,
    crc_feat.single_institution_concentration AS single_institution_concentration,
    crc_feat.max_of_days_in_arrears_cal AS max_of_days_in_arrears_cal,
    crc_feat.sum_of_days_in_arrears_cal AS sum_of_days_in_arrears_cal,
    crc_feat.secured_accounts AS secured_accounts,
    crc_feat.security_coverage_rate AS security_coverage_rate,
    crc_feat.performing_asset_count AS performing_asset_count,
    crc_feat.sub_standard_asset_count AS sub_standard_asset_count,
    crc_feat.total_asset_count AS total_asset_count,
    crc_feat.total_address_changes AS total_address_changes,
    crc_feat.total_addresses AS total_addresses,
    crc_feat.avg_current_balance AS avg_current_balance,
    crc_feat.avg_credit_limit AS avg_credit_limit,
    crc_feat.total_credit_limit AS total_credit_limit,
    crc_feat.total_amount_overdue AS total_amount_overdue,
    crc_feat.total_outstanding_balance AS total_outstanding_balance,
    crc_feat.credit_usage_rate AS credit_usage_rate,
    crc_feat.overdue_amount_ratio AS overdue_amount_ratio,
    crc_feat.total_written_off AS total_written_off,
    crc_feat.one_month_recent_inquiries AS one_month_recent_inquiries,
    crc_feat.six_month_recent_inquiries AS six_month_recent_inquiries,
    crc_feat.total_inquiries AS total_inquiries,
    crc_feat.days_since_latest_inquiry AS days_since_latest_inquiry,
    crc_feat.micro_inquiries_ratio AS micro_inquiries_ratio,
    crc_feat.bank_inquiries_ratio AS bank_inquiries_ratio,
    crc_feat.micro_accounts AS micro_accounts,
    crc_feat.bank_accounts AS bank_accounts,
    crc_feat.mobile_contact_changes AS mobile_contact_changes,
    crc_feat.days_since_last_mobile_contact_change AS days_since_last_mobile_contact_change
FROM order_apply AS oa
-- 使用相关子查询仅取提单前最新一条快照，避免多版本 report_id 快照造成 order_id 行翻倍
LEFT JOIN rcp_crc_risk_control_features AS crc_feat
    ON crc_feat.id = (
        SELECT f2.id
        FROM rcp_crc_risk_control_features AS f2
        WHERE f2.bvn_number = oa.bvn_no
          AND f2.created_at < oa.create_time
        ORDER BY f2.created_at DESC, f2.id DESC
        LIMIT 1
    )
LEFT JOIN rcp_crc_report AS crc_rep
    ON crc_rep.id = (
        SELECT r2.id
        FROM rcp_crc_report AS r2
        WHERE r2.bvn_number = oa.bvn_no
          AND r2.create_time < oa.create_time
        ORDER BY r2.create_time DESC, r2.id DESC
        LIMIT 1
    )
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
