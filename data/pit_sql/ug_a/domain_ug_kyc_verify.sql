-- UG A-Card Domain: NIN KYC & MoMo Wallet KYC Cross-Verification
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    ui.first_name AS kyc_first_name,
    ui.sur_name AS kyc_sur_name,
    ui.birthday AS kyc_birthday,
    ui.gender AS kyc_gender,
    ui.phone AS kyc_phone,
    ui.nin_review_status AS nin_review_status,
    rk.surname AS nin_surname,
    rk.given_name AS nin_given_name,
    rk.date_of_birth AS nin_dob,
    rk.phonenumber AS nin_phone,
    rk.phone_status AS nin_phone_status,
    rk.nin_status AS nin_status,
    rk.matching_status AS nin_matching_status,
    rk.card_status AS nin_card_status,
    uwk.first_name AS momo_first_name,
    uwk.last_name AS momo_last_name,
    uwk.birthday AS momo_birthday,
    uwk.gender AS momo_gender,
    uwk.blacklist_status AS momo_blacklist_status,
    uwk.account_status AS momo_account_status
FROM order_apply AS oa
LEFT JOIN user_info AS ui
    ON ui.id = oa.user_id
    AND ui.tenant_id = oa.tenant_id
LEFT JOIN risk_all_result_kyc AS rk
    ON rk.id = (
        SELECT rk2.id
        FROM risk_all_result_kyc AS rk2
        WHERE rk2.nin = oa.id_card
          AND FROM_UNIXTIME(CAST(rk2.timestamp AS UNSIGNED) / 1000) < oa.create_time
        ORDER BY rk2.id DESC
        LIMIT 1
    )
LEFT JOIN user_wallet_acgetmsisdnkycinfo AS uwk
    ON uwk.id = (
        SELECT uwk2.id
        FROM user_wallet_acgetmsisdnkycinfo AS uwk2
        WHERE uwk2.user_id = oa.user_id
          AND uwk2.tenant_id = oa.tenant_id
          AND uwk2.create_time < oa.create_time
        ORDER BY uwk2.create_time DESC, uwk2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id IN (85, 89, 90, 91, 92)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
