-- D4: Pre-Credit KYC Submission, BVN Cross-Verification & Probe History
SELECT
    oa.id AS order_id,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
    ui.first_name AS kyc_first_name,
    ui.middle_name AS kyc_middle_name,
    ui.sur_name AS kyc_sur_name,
    ui.third_party_first_name AS tp_first_name,
    ui.third_party_middle_name AS tp_middle_name,
    ui.third_party_sur_name AS tp_sur_name,
    ui.birthday AS kyc_birthday,
    ui.gender AS kyc_gender,
    ui.third_party_gender AS tp_gender,
    ui.phone AS kyc_phone,
    ui.bvn_phone AS kyc_bvn_phone,
    ui.email AS kyc_email,
    ui.loan_amount AS ui_loan_amount,
    ui.monthly_income AS ui_monthly_income,
    ui.monthly_expenses AS ui_monthly_expenses,
    ui.employment_type AS ui_employment_type,
    ui.years_of_employment AS ui_years_of_employment,
    ui.industry AS ui_industry,
    uli.loan_amount AS uli_loan_amount,
    uli.monthly_income AS uli_monthly_income,
    uli.income AS uli_income_legacy,
    uli.monthly_expenses AS uli_monthly_expenses,
    uli.employment_type AS uli_employment_type,
    uli.years_of_employment AS uli_years_of_employment,
    uli.industry AS uli_industry,
    rbi.first_name AS bvn_first_name,
    rbi.last_name AS bvn_last_name,
    rbi.dob AS bvn_dob,
    rbi.sex AS bvn_sex,
    -- 兼容 EASE_ID（双写 radar_bvn_info_v2.mobile 与 radar_bvn_info_v2.phone_number）与 YOU_VERIFY（仅写 radar_bvn_info_v2.mobile）双渠道
    COALESCE(NULLIF(rbi.mobile, ''), rbi.phone_number) AS bvn_radar_phone,
    rbi.phone_number2 AS bvn_radar_phone2,
    rbi.email AS bvn_radar_email,
    rbi.create_time AS bvn_info_create_time,
    COALESCE(bvn_mod.attempt_cnt, 0) AS bvn_modify_attempt_cnt,
    COALESCE(bvn_mod.max_modify_seq, 0) AS bvn_modify_max_seq,
    COALESCE(bvn_mod.distinct_bvn_cnt, 0) AS bvn_modify_distinct_bvn_cnt
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        user_id,
        tenant_id,
        MIN(create_time) AS first_credit_time
    FROM rcp_product_credit
    WHERE tenant_id = 9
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
LEFT JOIN radar_bvn_info_v2 AS rbi
    ON rbi.id = (
        SELECT rbi2.id
        FROM radar_bvn_info_v2 AS rbi2
        WHERE rbi2.bvn = oa.bvn_no
          AND rbi2.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
        ORDER BY rbi2.create_time DESC, rbi2.id DESC
        LIMIT 1
    )
LEFT JOIN (
    SELECT
        oa_b.id AS order_id,
        COUNT(ubm.id) AS attempt_cnt,
        MAX(ubm.modify_seq) AS max_modify_seq,
        COUNT(DISTINCT ubm.bvn_no) AS distinct_bvn_cnt
    FROM order_apply AS oa_b
    LEFT JOIN (
        SELECT
            user_id,
            tenant_id,
            MIN(create_time) AS first_credit_time
        FROM rcp_product_credit
        WHERE tenant_id = 9
        GROUP BY user_id, tenant_id
    ) AS pc_b
        ON pc_b.user_id = oa_b.user_id
        AND pc_b.tenant_id = oa_b.tenant_id
    INNER JOIN user_bvn_modify_info AS ubm
        ON ubm.user_id = oa_b.user_id
        AND ubm.tenant_id = oa_b.tenant_id
        AND ubm.create_time < LEAST(COALESCE(pc_b.first_credit_time, oa_b.create_time), oa_b.create_time)
    WHERE oa_b.tenant_id = 9
    GROUP BY oa_b.id
) AS bvn_mod
    ON bvn_mod.order_id = oa.id
WHERE oa.tenant_id = 9
  -- 口径对齐：order_apply.is_usernew = 1 表示新客首贷（含首申失败后重申才放款），禁用仅表首申的 order_apply.is_first
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 210 DAY)
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
