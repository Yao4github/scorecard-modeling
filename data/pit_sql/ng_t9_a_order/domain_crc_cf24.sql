-- NG 租户 9（E4moni）首贷提单审批 A 卡 V2 域 8：CRC 24 个月授信账户明细（1:N 明细，走 idx_report_id 索引）
-- 设计要点：
--   1. rcp_crc_credit_facility_history24 已在生产库追加二级索引 idx_report_id / idx_bvn_report_id，按 report_id 点查；
--   2. 仅提取计算 cf24_rep90d_ovd_inst_cnt（近 90 天内有上报且当前在逾的外部去重机构数）所需的 4 个业务列，
--      不拉取空壳 month* 字段与明文 bvn_number / account_number；
--   3. 严格执行 PIT 时间截断（< oa.create_time）与逻辑删除过滤（del_flag IS NULL OR IN ('0', '')）。
SELECT
    oa.id AS order_id,
    crc_rep.id AS crc_report_id,
    crc_rep.create_time AS crc_report_create_time,
    cf.amount_overdue_cal AS amount_overdue_cal,
    cf.num_of_days_in_arrears_cal AS num_of_days_in_arrears_cal,
    cf.date_reported AS date_reported,
    cf.institution_name AS institution_name
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
INNER JOIN rcp_crc_risk_control_features AS crc_feat
    ON crc_feat.id = (
        SELECT f2.id
        FROM rcp_crc_risk_control_features AS f2
        WHERE f2.bvn_number = oa.bvn_no
          AND f2.created_at < oa.create_time
        ORDER BY f2.created_at DESC, f2.id DESC
        LIMIT 1
    )
INNER JOIN rcp_crc_report AS crc_rep
    ON crc_rep.id = crc_feat.report_id
   AND crc_rep.create_time < oa.create_time
   AND (crc_rep.del_flag IS NULL OR crc_rep.del_flag IN ('0', ''))
INNER JOIN rcp_crc_credit_facility_history24 AS cf
    ON cf.report_id = crc_rep.id
   AND cf.create_time < oa.create_time
   AND (cf.del_flag IS NULL OR cf.del_flag IN ('0', ''))
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.is_first = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY oa.id ASC, cf.id ASC;
