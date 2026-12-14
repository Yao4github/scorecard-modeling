-- 域 3：静态 MoMo KYC 身份三要素交叉验证与盲区切片域（严格 < DATE(T_order)）
-- 业务约束：严禁抽取任何 MoMo/GSM 连续流水金额、笔数或外部评分列；
-- 仅用于：① has_momo_pit 盲区切片；② 手机号(kyc_msisdn)、证件号(kyc_id_num)、姓名/性别/生日三要素实名交叉验证。
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    CASE
        WHEN rdp_m.id IS NOT NULL AND rdp_n.id IS NOT NULL THEN 'both'
        WHEN rdp_m.id IS NOT NULL THEN 'msisdn'
        WHEN rdp_n.id IS NOT NULL THEN 'nin'
        ELSE 'none'
    END AS wallet_match_source,
    COALESCE(rdp_m.date_key, rdp_n.date_key) AS momo_date_key,
    (rdp_m.id IS NOT NULL) AS momo_hit_by_msisdn,
    (rdp_n.id IS NOT NULL) AS momo_hit_by_nin,
    rdp_m.kyc_id_num AS momo_msisdn_kyc_id_num,
    rdp_n.kyc_msisdn AS momo_nin_kyc_msisdn,
    COALESCE(rdp_m.kyc_first_name, rdp_n.kyc_first_name) AS momo_kyc_first_name,
    COALESCE(rdp_m.kyc_last_name, rdp_n.kyc_last_name) AS momo_kyc_last_name,
    COALESCE(rdp_m.kyc_gender, rdp_n.kyc_gender) AS momo_kyc_gender,
    COALESCE(rdp_m.kyc_dob, rdp_n.kyc_dob) AS momo_kyc_dob
FROM order_apply AS oa
LEFT JOIN radar_dt_phill_customer_202411 AS rdp_m
    ON rdp_m.id = (
        SELECT r1.id
        FROM radar_dt_phill_customer_202411 AS r1
        WHERE r1.kyc_msisdn = CONCAT('256', RIGHT(oa.user_phone, 9))
          AND r1.date_key < DATE(oa.create_time)
        ORDER BY r1.date_key DESC, r1.id DESC
        LIMIT 1
    )
LEFT JOIN radar_dt_phill_customer_202411 AS rdp_n
    ON rdp_n.id = (
        SELECT r2.id
        FROM radar_dt_phill_customer_202411 AS r2
        WHERE r2.kyc_id_num = oa.id_card
          AND r2.date_key < DATE(oa.create_time)
        ORDER BY r2.date_key DESC, r2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-05-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
