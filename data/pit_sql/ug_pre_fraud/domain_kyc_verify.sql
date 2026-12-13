-- UG 首贷前置反欺诈域：授信前洁净基础画像与申贷申报
-- 防泄漏红线：严禁读取 user_info.employment_type/monthly_expenses/industry/years_of_employment（复贷原地回填泄漏），
-- 仅从严格 PIT (< anchor_time) 的 user_loan_info 读取申报职业/收入/支出。
SELECT
    oa.id AS order_id,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
    ui.first_name AS kyc_first_name,
    ui.middle_name AS kyc_middle_name,
    ui.sur_name AS kyc_sur_name,
    ui.birthday AS kyc_birthday,
    ui.gender AS kyc_gender,
    ui.phone AS kyc_phone,
    ui.email AS kyc_email,
    ui.loan_amount AS ui_loan_amount,
    ui.monthly_income AS ui_monthly_income,
    uli.loan_amount AS uli_loan_amount,
    uli.monthly_income AS uli_monthly_income,
    uli.monthly_expenses AS uli_monthly_expenses,
    uli.employment_type AS uli_employment_type,
    uli.years_of_employment AS uli_years_of_employment,
    uli.industry AS uli_industry
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        user_id,
        tenant_id,
        MIN(create_time) AS first_credit_time
    FROM rcp_product_credit
    WHERE tenant_id IN (89, 90, 91)
    GROUP BY user_id, tenant_id
) AS pc
    ON pc.user_id = oa.user_id
    AND pc.tenant_id = oa.tenant_id
LEFT JOIN user_info AS ui
    ON ui.id = oa.user_id
    AND ui.tenant_id = oa.tenant_id
LEFT JOIN user_loan_info AS uli
    ON uli.id = (
        SELECT uli2.id
        FROM user_loan_info AS uli2
        WHERE uli2.user_id = oa.user_id
          AND uli2.tenant_id = oa.tenant_id
          AND uli2.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
        ORDER BY uli2.create_time DESC, uli2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-04-01'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
