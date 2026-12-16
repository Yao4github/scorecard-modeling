-- 域 7：UG 授信额度、静态用户画像、不可变扩展与安装归因（严格 <= T_dpd1，零 NG 表）
SELECT
    oa.id AS order_id,
    TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) AS anchor_time,
    pc.credit_limit AS credit_limit,
    pc.credit_basic_rate AS credit_basic_rate,
    pc.credit_day_rate AS credit_day_rate,
    pc.create_time AS credit_create_time,
    (
        SELECT COUNT(*)
        FROM rcp_product_credit AS pc_cnt
        WHERE pc_cnt.user_id = oa.user_id
          AND pc_cnt.tenant_id = oa.tenant_id
          AND pc_cnt.create_time <= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
    ) AS credit_cnt,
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
    uia.click_timestamp AS attr_click_timestamp,
    uia.install_timestamp AS attr_install_timestamp,
    uia.quality_score AS uia_quality_score,
    uia.is_fraud_suspected AS uia_is_fraud_suspected
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
LEFT JOIN rcp_product_credit AS pc
    ON pc.id = (
        SELECT pc2.id
        FROM rcp_product_credit AS pc2
        WHERE pc2.user_id = oa.user_id
          AND pc2.tenant_id = oa.tenant_id
          AND pc2.create_time <= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
        ORDER BY pc2.create_time DESC, pc2.id DESC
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
          AND uia2.create_time <= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
        ORDER BY uia2.create_time DESC, uia2.id DESC
        LIMIT 1
    )
WHERE oa.create_time >= '2026-04-01 00:00:00'
  AND oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew IN (1, 2)
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) >= '2026-05-01 00:00:00'
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY oa.id ASC;
