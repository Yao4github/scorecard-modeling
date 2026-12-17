-- UG 首贷前置反欺诈域：严格 PIT radar_dt_phill_customer_202411 命中状态与极端实名/停机核验（Analysis-Only / 盲区切片）
-- 显式输出 wallet_match_source（msisdn / nin / none）与高速抽数 100% 对齐；
-- 严禁读取授信后落库的 user_wallet_account 与已停更的 user_wallet_acgetmsisdnkycinfo。
SELECT
    oa.id AS order_id,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
    CASE
        WHEN rdp.id IS NULL THEN 'none'
        WHEN rdp.kyc_msisdn = CONCAT('256', RIGHT(oa.user_phone, 9)) THEN 'msisdn'
        ELSE 'nin'
    END AS wallet_match_source,
    rdp.date_key AS wallet_date_key,
    rdp.kyc_first_name AS wallet_kyc_first_name,
    rdp.kyc_last_name AS wallet_kyc_last_name,
    rdp.gsm_times_blocked_po_qty_3m AS gsm_times_blocked_po_qty_3m,
    rdp.gsm_active_days_qty_3m AS gsm_active_days_qty_3m,
    rdp.gsm_nrd AS gsm_nrd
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
-- 通过 COALESCE 短路双单列索引子查询替代多列 OR，避免 2,770 万行巨表全表扫描
LEFT JOIN radar_dt_phill_customer_202411 AS rdp
    ON rdp.id = COALESCE(
        (
            SELECT rdp_m.id
            FROM radar_dt_phill_customer_202411 AS rdp_m
            WHERE rdp_m.kyc_msisdn = CONCAT('256', RIGHT(oa.user_phone, 9))
              AND rdp_m.date_key < DATE(LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time))
            ORDER BY rdp_m.date_key DESC, rdp_m.id DESC
            LIMIT 1
        ),
        (
            SELECT rdp_n.id
            FROM radar_dt_phill_customer_202411 AS rdp_n
            WHERE rdp_n.kyc_id_num = oa.id_card
              AND rdp_n.date_key < DATE(LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time))
            ORDER BY rdp_n.date_key DESC, rdp_n.id DESC
            LIMIT 1
        )
    )
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-04-01'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
