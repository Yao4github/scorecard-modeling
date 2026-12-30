-- NG 租户 9 首贷授信 A 卡 V2 域 1：CRC 征信宽表与报告元数据（1:1 快照）
-- 设计要点：
--   1. 生产实测 rcp_crc_risk_control_features.created_at 为 UTC+0（比 NG 业务时间慢 1h），
--      rcp_crc_report.create_time 写于授信记录之后约 6 秒且早于 order_apply.create_time；
--   2. 统一按 <= order_apply.create_time 截取最新 1 条宽表快照，再通过 rcp_crc_risk_control_features.report_id
--      精确 1:1 关联 rcp_crc_report（禁止引用 rcp_crc_report.report_status）；
--   3. 重点保留额度/余额规模类列，宽表旧查询列仅保留供 EDA 对比断崖，不作为 V2 核心特征。
SELECT
    oa.id AS order_id,
    ui.birthday AS user_birthday,
    ui.gender AS user_gender,
    ui.create_time AS user_reg_time,
    crc_feat.report_id AS crc_report_id,
    crc_rep.create_time AS crc_report_create_time,
    crc_rep.gender AS crc_rep_gender,
    crc_feat.gender AS crc_gender,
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
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
LEFT JOIN user_info AS ui
    ON ui.id = oa.user_id
   AND ui.create_time <= oa.create_time
-- 相关子查询仅取提单前最新一条 CRC 宽表快照，防止多版本 report_id 引起 order_id 行翻倍
LEFT JOIN rcp_crc_risk_control_features AS crc_feat
    ON crc_feat.id = (
        SELECT f2.id
        FROM rcp_crc_risk_control_features AS f2
        WHERE f2.bvn_number = oa.bvn_no
          AND f2.created_at <= oa.create_time
        ORDER BY f2.created_at DESC, f2.id DESC
        LIMIT 1
    )
-- 按 report_id 主键 1:1 关联对应 CRC 报告（严格排除已删除记录与提单后报告）
LEFT JOIN rcp_crc_report AS crc_rep
    ON crc_rep.id = crc_feat.report_id
   AND crc_rep.create_time <= oa.create_time
   AND (crc_rep.del_flag IS NULL OR crc_rep.del_flag IN ('0', ''))
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
