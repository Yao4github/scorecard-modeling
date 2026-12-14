-- 域 7：静态 KYC 基础画像（含姓名用于三要素交叉验证）、user_loan_info 与安装归因漏斗（<= T_order）
-- 严格禁入 user_info.score / user_info.is_scored / user_extra.credit_score / user_info.employment_type 等覆写列
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    ui.first_name AS kyc_first_name,
    ui.middle_name AS kyc_middle_name,
    ui.sur_name AS kyc_sur_name,
    ui.birthday AS kyc_birthday,
    ui.gender AS kyc_gender,
    ui.phone AS kyc_phone,
    ui.email AS kyc_email,
    ui.loan_amount AS ui_loan_amount,
    ui.monthly_income AS ui_monthly_income,
    ui.create_time AS user_reg_time,
    ui.register_channel AS register_channel,
    ui.reg_channel AS reg_channel,
    ui.terminal AS register_terminal,
    ui.inviter_user_id AS inviter_user_id,
    uli.loan_amount AS uli_loan_amount,
    uli.monthly_income AS uli_monthly_income,
    uli.monthly_expenses AS uli_monthly_expenses,
    uli.employment_type AS uli_employment_type,
    uli.years_of_employment AS uli_years_of_employment,
    uli.industry AS uli_industry,
    uia.gad_source AS gad_source,
    uia.utm_source AS utm_source,
    uia.utm_medium AS utm_medium,
    uia.click_timestamp AS click_timestamp,
    uia.install_timestamp AS install_timestamp,
    uia.decision_seconds AS decision_seconds,
    uia.quality_score AS quality_score,
    uia.is_fraud_suspected AS is_fraud_suspected,
    CASE WHEN uia.gclid IS NOT NULL AND uia.gclid <> '' THEN 1 ELSE 0 END AS has_gclid,
    CASE WHEN uia.gbraid IS NOT NULL AND uia.gbraid <> '' THEN 1 ELSE 0 END AS has_gbraid,
    ue.reg_app_from AS reg_app_from,
    ue.app_name AS reg_app_name,
    ue.af_channel AS af_channel,
    ue.af_status AS af_status,
    CASE WHEN ue.appsflyer_id IS NOT NULL AND ue.appsflyer_id <> '' THEN 1 ELSE 0 END AS has_appsflyer_id
FROM order_apply AS oa
LEFT JOIN user_info AS ui
    ON ui.id = oa.user_id
   AND ui.tenant_id = oa.tenant_id
LEFT JOIN user_loan_info AS uli
    ON uli.id = (
        SELECT uli2.id
        FROM user_loan_info AS uli2
        WHERE uli2.user_id = oa.user_id
          AND uli2.tenant_id = oa.tenant_id
          AND uli2.create_time <= oa.create_time
        ORDER BY uli2.create_time DESC, uli2.id DESC
        LIMIT 1
    )
LEFT JOIN user_install_attribution AS uia
    ON uia.id = (
        SELECT uia2.id
        FROM user_install_attribution AS uia2
        WHERE uia2.user_id = oa.user_id
          AND uia2.tenant_id = oa.tenant_id
          AND uia2.create_time <= oa.create_time
        ORDER BY uia2.create_time DESC, uia2.id DESC
        LIMIT 1
    )
LEFT JOIN user_extra AS ue
    ON ue.user_id = oa.user_id
   AND ue.tenant_id = oa.tenant_id
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-05-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
