-- 域 5：UG 静态用户档案与注册不可变属性（严格禁用就地覆写字段）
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
    ue.marketing_type AS marketing_type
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
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC;
