-- NG First-Loan A-Card Domain: FirstCentral Credit Bureau (Tier-2)
SELECT
    oa.id AS order_id,
    fcr.id AS fcr_report_id,
    fcr.dependants AS fcr_dependants,
    fcr.marital_status AS fcr_marital_status,
    fcr.property_owned_type AS fcr_property_owned_type,
    fcr.create_time AS fcr_create_time,
    fcas.total_monthly_instalment AS fcr_total_monthly_instalment,
    fcas.total_outstanding_debt AS fcr_total_outstanding_debt,
    fcas.total_account_arrear AS fcr_total_account_arrear,
    fcas.amount_arrear AS fcr_amount_arrear,
    fcas.total_accounts AS fcr_total_accounts,
    fcas.total_account_in_good_condition AS fcr_total_account_in_good_condition,
    fcas.total_account_in_bad_condition AS fcr_total_account_in_bad_condition,
    fcas.total_number_of_judgement AS fcr_total_number_of_judgement,
    fcas.total_judgement_amount AS fcr_total_judgement_amount,
    fcas.total_number_of_dishonoured AS fcr_total_number_of_dishonoured,
    fcas.rating AS fcr_rating,
    fgc.guarantors_secured AS fcr_guarantors_secured,
    fgc.accounts AS fcr_guarantor_accounts
FROM order_apply AS oa
LEFT JOIN rcp_fcr_credit_report AS fcr
    ON fcr.id = (
        SELECT f2.id
        FROM rcp_fcr_credit_report AS f2
        WHERE f2.bvn_number = oa.bvn_no
          AND f2.create_time < oa.create_time
        ORDER BY f2.create_time DESC, f2.id DESC
        LIMIT 1
    )
LEFT JOIN rcp_fcr_credit_account_summary AS fcas
    ON fcas.report_id = fcr.id
    AND fcas.create_time < oa.create_time
LEFT JOIN rcp_fcr_guarantor_count AS fgc
    ON fgc.report_id = fcr.id
    AND fgc.create_time < oa.create_time
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
