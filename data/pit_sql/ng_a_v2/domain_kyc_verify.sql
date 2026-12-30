-- NG 租户 9 首贷授信 A 卡 V2 域 4：KYC 提交与 BVN 交叉核验（1:1 快照）
-- 设计要点：
--   1. user_info 仅取静态基础字段，严禁引用 *_status 与 modify_count 等可被贷后覆写字段；
--   2. radar_bvn_info_v2 与 user_bvn_modify_info 均严格截断于真授信锚点 anchor_time 之前；
--   3. 兼容 EASE_ID 与 YOU_VERIFY 双渠道手机号字段（COALESCE(NULLIF(rbi.mobile, ''), rbi.phone_number)）；
--   4. 剔除授信前覆盖率仅 0.0%~0.3% 的 user_emergent_contact_info。
SELECT
    oa.id AS order_id,
    ui.first_name AS kyc_first_name,
    ui.sur_name AS kyc_sur_name,
    ui.birthday AS kyc_birthday,
    ui.gender AS kyc_gender,
    ui.bvn_phone AS kyc_bvn_phone,
    ui.phone AS kyc_phone,
    ui.email AS kyc_email,
    ui.create_time AS user_reg_time,
    rbi.first_name AS bvn_first_name,
    rbi.last_name AS bvn_last_name,
    rbi.dob AS bvn_dob,
    rbi.sex AS bvn_sex,
    COALESCE(NULLIF(rbi.mobile, ''), rbi.phone_number) AS bvn_radar_phone,
    rbi.phone_number2 AS bvn_radar_phone2,
    rbi.email AS bvn_radar_email,
    rbi.create_time AS bvn_info_create_time,
    ubm.modify_seq AS bvn_modify_seq,
    ubm.result_resp_code AS bvn_modify_resp_code
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
LEFT JOIN user_info AS ui
    ON ui.id = oa.user_id
   AND ui.tenant_id = oa.tenant_id
LEFT JOIN radar_bvn_info_v2 AS rbi
    ON rbi.id = (
        SELECT rbi2.id
        FROM radar_bvn_info_v2 AS rbi2
        WHERE rbi2.bvn = oa.bvn_no
          AND rbi2.create_time < LEAST(
              COALESCE(
                  (
                      SELECT MIN(pc.create_time)
                      FROM rcp_product_credit AS pc
                      WHERE pc.tenant_id = oa.tenant_id
                        AND pc.user_id = oa.user_id
                  ),
                  oa.create_time
              ),
              oa.create_time
          )
        ORDER BY rbi2.create_time DESC, rbi2.id DESC
        LIMIT 1
    )
LEFT JOIN user_bvn_modify_info AS ubm
    ON ubm.id = (
        SELECT ubm2.id
        FROM user_bvn_modify_info AS ubm2
        WHERE ubm2.user_id = oa.user_id
          AND ubm2.tenant_id = oa.tenant_id
          AND ubm2.create_time < LEAST(
              COALESCE(
                  (
                      SELECT MIN(pc.create_time)
                      FROM rcp_product_credit AS pc
                      WHERE pc.tenant_id = oa.tenant_id
                        AND pc.user_id = oa.user_id
                  ),
                  oa.create_time
              ),
              oa.create_time
          )
        ORDER BY ubm2.modify_seq DESC, ubm2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
