-- NG 租户 9 首贷授信 A 卡 V2 域 2：CRC 征信查询明细（1:N 明细，走 idx_report_id）
-- 设计要点：
--   1. 通过最新一条 rcp_crc_risk_control_features.report_id 严格对齐当前报告；
--   2. 替代 11 月出现断崖的宽表旧查询列，供特征工程直接计算近 1/3/6 月查询次数、
--      距最近一次查询天数及 `has_inquiry_record` 显式缺失标记（修复无查询默认填 0 混同高危）。
SELECT
    oa.id AS order_id,
    crc_rep.create_time AS crc_report_create_time,
    inq.inquiry_date AS inquiry_date,
    inq.institution_type AS institution_type,
    inq.facility_type AS facility_type
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
INNER JOIN rcp_crc_risk_control_features AS crc_feat
    ON crc_feat.id = (
        SELECT f2.id
        FROM rcp_crc_risk_control_features AS f2
        WHERE f2.bvn_number = oa.bvn_no
          AND f2.created_at <= oa.create_time
        ORDER BY f2.created_at DESC, f2.id DESC
        LIMIT 1
    )
INNER JOIN rcp_crc_report AS crc_rep
    ON crc_rep.id = crc_feat.report_id
   AND crc_rep.create_time <= oa.create_time
   AND (crc_rep.del_flag IS NULL OR crc_rep.del_flag IN ('0', ''))
INNER JOIN rcp_crc_inquiry_history_details AS inq
    ON inq.report_id = crc_feat.report_id
   AND (inq.del_flag IS NULL OR inq.del_flag IN ('0', ''))
   AND inq.create_time <= oa.create_time
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.id ASC;
