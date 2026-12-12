-- NG A-Card Domain: KYC Submission & 3rd-Party Cross-Verification (Tier-2)
-- Strictly enforces create_time < order_apply.create_time on auxiliary KYC tables.
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    ui.first_name AS kyc_first_name,
    ui.sur_name AS kyc_sur_name,
    ui.birthday AS kyc_birthday,
    ui.gender AS kyc_gender,
    ui.bvn_phone AS kyc_bvn_phone,
    ui.phone AS kyc_phone,
    ui.email AS kyc_email,
    ui.nin_review_status AS nin_review_status,
    ui.work_review_status AS work_review_status,
    ui.edu_review_status AS edu_review_status,
    ui.selfie_status AS selfie_status,
    ui.pic_status AS pic_status,
    rbi.first_name AS bvn_first_name,
    rbi.last_name AS bvn_last_name,
    rbi.dob AS bvn_dob,
    rbi.sex AS bvn_sex,
    -- 兼容 EASE_ID（双写 radar_bvn_info_v2.mobile 与 radar_bvn_info_v2.phone_number）与 YOU_VERIFY（仅写 radar_bvn_info_v2.mobile）双渠道
    COALESCE(NULLIF(rbi.mobile, ''), rbi.phone_number) AS bvn_radar_phone,
    rbi.phone_number2 AS bvn_radar_phone2,
    rbi.email AS bvn_radar_email,
    rbi.create_time AS bvn_info_create_time,
    ubc.status AS bvn_bank_check_status,
    ubc.bank_code AS bvn_bank_code,
    ubc.bvn_check_time AS bvn_check_time,
    ubm.modify_seq AS bvn_modify_seq,
    ubm.result_resp_code AS bvn_modify_resp_code,
    COALESCE(ec_agg.emergent_cnt, 0) AS emergent_contact_cnt,
    COALESCE(ec_agg.emergent_distinct_phone_cnt, 0) AS emergent_distinct_phone_cnt
FROM order_apply AS oa
LEFT JOIN user_info AS ui
    ON ui.id = oa.user_id
    AND ui.tenant_id = oa.tenant_id
LEFT JOIN radar_bvn_info_v2 AS rbi
    ON rbi.id = (
        SELECT rbi2.id
        FROM radar_bvn_info_v2 AS rbi2
        WHERE rbi2.bvn = oa.bvn_no
          AND rbi2.create_time < oa.create_time
        ORDER BY rbi2.create_time DESC, rbi2.id DESC
        LIMIT 1
    )
LEFT JOIN user_bvn_bank_check AS ubc
    ON ubc.id = (
        SELECT ubc2.id
        FROM user_bvn_bank_check AS ubc2
        WHERE ubc2.user_id = oa.user_id
          AND ubc2.tenant_id = oa.tenant_id
          AND ubc2.create_time < oa.create_time
        ORDER BY ubc2.create_time DESC, ubc2.id DESC
        LIMIT 1
    )
LEFT JOIN user_bvn_modify_info AS ubm
    ON ubm.id = (
        SELECT ubm2.id
        FROM user_bvn_modify_info AS ubm2
        WHERE ubm2.user_id = oa.user_id
          AND ubm2.tenant_id = oa.tenant_id
          AND ubm2.create_time < oa.create_time
        ORDER BY ubm2.modify_seq DESC, ubm2.id DESC
        LIMIT 1
    )
LEFT JOIN (
    SELECT
        oa_ec.id AS order_id,
        COUNT(*) AS emergent_cnt,
        COUNT(DISTINCT ec.phone) AS emergent_distinct_phone_cnt
    FROM order_apply AS oa_ec
    INNER JOIN user_emergent_contact_info AS ec
        ON ec.user_id = oa_ec.user_id
        AND ec.tenant_id = oa_ec.tenant_id
        AND ec.create_time < oa_ec.create_time
    WHERE oa_ec.tenant_id = 9
    GROUP BY oa_ec.id
) AS ec_agg
    ON ec_agg.order_id = oa.id
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
