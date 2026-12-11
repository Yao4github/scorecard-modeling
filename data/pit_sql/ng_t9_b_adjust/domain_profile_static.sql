-- 域 6b：静态基础档案、注册不可变属性、归因、BVN 雷达与历史 CRC 元信息（严格 <= T_settle）
SELECT
    oa.id AS order_id,
    prev.last_refund_time AS anchor_time,
    ui.birthday AS kyc_birthday,
    ui.gender AS kyc_gender,
    ui.monthly_income AS ui_monthly_income,
    ui.monthly_expenses AS ui_monthly_expenses,
    ui.employment_type AS ui_employment_type,
    ui.years_of_employment AS ui_years_of_employment,
    ui.industry AS ui_industry,
    ui.register_channel AS register_channel,
    ui.create_time AS user_reg_time,
    ue.reg_app_from AS reg_app_from,
    ue.af_channel AS af_channel,
    ue.af_status AS af_status,
    ue.marketing_type AS marketing_type,
    uia.utm_source AS utm_source,
    uia.utm_medium AS utm_medium,
    uia.gad_source AS gad_source,
    CASE WHEN uia.gclid IS NOT NULL AND uia.gclid <> '' THEN 1 ELSE 0 END AS has_gclid,
    uia.quality_score AS uia_quality_score,
    uia.is_fraud_suspected AS uia_is_fraud_suspected,
    uia.decision_seconds AS uia_decision_seconds,
    rbi.dob AS bvn_dob,
    rbi.sex AS bvn_sex,
    crc.report_status AS crc_report_status,
    crc.credit_score AS crc_credit_score,
    crc.create_time AS crc_create_time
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
LEFT JOIN user_info AS ui
    ON ui.id = oa.user_id
    AND ui.tenant_id = oa.tenant_id
LEFT JOIN user_extra AS ue
    ON ue.user_id = oa.user_id
    AND ue.tenant_id = oa.tenant_id
LEFT JOIN user_install_attribution AS uia
    ON uia.id = (
        SELECT uia2.id
        FROM user_install_attribution AS uia2
        WHERE uia2.user_id = oa.user_id
          AND uia2.tenant_id = oa.tenant_id
          AND uia2.create_time <= prev.last_refund_time
        ORDER BY uia2.create_time DESC, uia2.id DESC
        LIMIT 1
    )
LEFT JOIN radar_bvn_info_v2 AS rbi
    ON rbi.id = (
        SELECT rbi2.id
        FROM radar_bvn_info_v2 AS rbi2
        WHERE rbi2.bvn = oa.bvn_no
          AND rbi2.create_time <= prev.last_refund_time
        ORDER BY rbi2.create_time DESC, rbi2.id DESC
        LIMIT 1
    )
LEFT JOIN rcp_crc_report AS crc
    ON crc.id = (
        SELECT c2.id
        FROM rcp_crc_report AS c2
        WHERE c2.bvn_number = oa.bvn_no COLLATE utf8mb4_0900_ai_ci
          AND c2.create_time <= prev.last_refund_time
        ORDER BY c2.create_time DESC, c2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC;
