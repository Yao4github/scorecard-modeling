-- 域 6：授信额度、代扣绑卡、静态用户画像、安装归因与 BVN 雷达（严格 <= T_dpd1）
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
    (
        SELECT COUNT(*)
        FROM user_bank_info AS ub_cnt
        WHERE ub_cnt.user_id = oa.user_id
          AND ub_cnt.tenant_id = oa.tenant_id
          AND ub_cnt.create_time <= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
    ) AS bank_bind_cnt,
    (
        SELECT COALESCE(MAX(CASE WHEN ub_w.withhold_status = 1 THEN 1 ELSE 0 END), 0)
        FROM user_bank_info AS ub_w
        WHERE ub_w.user_id = oa.user_id
          AND ub_w.tenant_id = oa.tenant_id
          AND ub_w.create_time <= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
    ) AS bank_withhold_enabled,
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
    uia.click_timestamp AS attr_click_timestamp,
    uia.install_timestamp AS attr_install_timestamp,
    uia.quality_score AS uia_quality_score,
    uia.is_fraud_suspected AS uia_is_fraud_suspected,
    rbi.dob AS bvn_dob,
    rbi.sex AS bvn_sex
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
LEFT JOIN radar_bvn_info_v2 AS rbi
    ON rbi.id = (
        SELECT rbi2.id
        FROM radar_bvn_info_v2 AS rbi2
        WHERE rbi2.bvn = oa.bvn_no
          AND rbi2.create_time <= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
        ORDER BY rbi2.create_time DESC, rbi2.id DESC
        LIMIT 1
    )
WHERE oa.create_time >= '2026-03-01 00:00:00'
  AND oa.tenant_id = 9
  AND oa.is_usernew IN (1, 2)
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) >= '2026-04-01 00:00:00'
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY oa.id ASC;
