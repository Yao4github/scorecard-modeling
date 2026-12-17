-- UG Domain: Mobile Wallet & GSM Panel (radar_dt_phill_customer_202411 + user_wallet_account)
-- Strictly Uganda-only; supports kyc_msisdn primary match and kyc_id_num (NIN) fallback with date_key < DATE(anchor_time).
SELECT
    oa.id AS order_id,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
    rdp.date_key AS wallet_date_key,
    rdp.kyc_first_name AS wallet_kyc_first_name,
    rdp.kyc_last_name AS wallet_kyc_last_name,
    rdp.mom_deposit_amt_1m AS mom_deposit_amt_1m,
    rdp.mom_deposit_amt_3m AS mom_deposit_amt_3m,
    rdp.mom_deposit_amt_6m AS mom_deposit_amt_6m,
    rdp.mom_deposit_qty_1m AS mom_deposit_qty_1m,
    rdp.mom_deposit_qty_3m AS mom_deposit_qty_3m,
    rdp.mom_deposit_qty_6m AS mom_deposit_qty_6m,
    rdp.mom_deposit_max_amt_1m AS mom_deposit_max_amt_1m,
    rdp.mom_deposit_max_amt_3m AS mom_deposit_max_amt_3m,
    rdp.mom_deposit_max_amt_6m AS mom_deposit_max_amt_6m,
    rdp.mom_withdrawal_amt_1m AS mom_withdrawal_amt_1m,
    rdp.mom_withdrawal_amt_3m AS mom_withdrawal_amt_3m,
    rdp.mom_withdrawal_amt_6m AS mom_withdrawal_amt_6m,
    rdp.mom_withdrawal_qty_1m AS mom_withdrawal_qty_1m,
    rdp.mom_withdrawal_qty_3m AS mom_withdrawal_qty_3m,
    rdp.mom_withdrawal_qty_6m AS mom_withdrawal_qty_6m,
    rdp.mom_withdrawal_max_amt_6m AS mom_withdrawal_max_amt_6m,
    rdp.mom_p2p_send_amt_1m AS mom_p2p_send_amt_1m,
    rdp.mom_p2p_send_amt_3m AS mom_p2p_send_amt_3m,
    rdp.mom_p2p_send_amt_6m AS mom_p2p_send_amt_6m,
    rdp.mom_p2p_send_max_amt_3m AS mom_p2p_send_max_amt_3m,
    rdp.mom_p2p_send_max_amt_6m AS mom_p2p_send_max_amt_6m,
    rdp.mom_p2p_received_amt_1m AS mom_p2p_received_amt_1m,
    rdp.mom_p2p_received_amt_3m AS mom_p2p_received_amt_3m,
    rdp.mom_p2p_received_amt_6m AS mom_p2p_received_amt_6m,
    rdp.mom_p2p_received_max_amt_3m AS mom_p2p_received_max_amt_3m,
    rdp.mom_p2p_received_max_amt_6m AS mom_p2p_received_max_amt_6m,
    rdp.mom_bill_payment_amt_1m AS mom_bill_payment_amt_1m,
    rdp.mom_bill_payment_amt_3m AS mom_bill_payment_amt_3m,
    rdp.mom_bill_payment_amt_6m AS mom_bill_payment_amt_6m,
    rdp.mom_bill_payment_max_amt_6m AS mom_bill_payment_max_amt_6m,
    rdp.mom_bank_pull_amt_1m AS mom_bank_pull_amt_1m,
    rdp.mom_bank_pull_amt_3m AS mom_bank_pull_amt_3m,
    rdp.mom_bank_pull_amt_6m AS mom_bank_pull_amt_6m,
    rdp.mom_bank_pull_max_amt_3m AS mom_bank_pull_max_amt_3m,
    rdp.mom_bank_pull_max_amt_6m AS mom_bank_pull_max_amt_6m,
    rdp.gsm_nta_amt_1m AS gsm_nta_amt_1m,
    rdp.gsm_nta_amt_3m AS gsm_nta_amt_3m,
    rdp.gsm_nta_amt_6m AS gsm_nta_amt_6m,
    rdp.gsm_active_days_qty_1m AS gsm_active_days_qty_1m,
    rdp.gsm_active_days_qty_3m AS gsm_active_days_qty_3m,
    rdp.gsm_active_days_qty_6m AS gsm_active_days_qty_6m,
    rdp.gsm_times_blocked_po_qty_1m AS gsm_times_blocked_po_qty_1m,
    rdp.gsm_times_blocked_po_qty_3m AS gsm_times_blocked_po_qty_3m,
    rdp.gsm_times_blocked_po_qty_6m AS gsm_times_blocked_po_qty_6m,
    rdp.gsm_avg_topup_amt_1m AS gsm_avg_topup_amt_1m,
    rdp.gsm_avg_topup_amt_3m AS gsm_avg_topup_amt_3m,
    rdp.gsm_avg_topup_amt_6m AS gsm_avg_topup_amt_6m,
    rdp.gsm_avg_bund_size_1m AS gsm_avg_bund_size_1m,
    rdp.gsm_avg_bund_size_3m AS gsm_avg_bund_size_3m,
    rdp.gsm_avg_bund_size_6m AS gsm_avg_bund_size_6m,
    rdp.gsm_nrd AS gsm_nrd,
    uwa.network AS wallet_network,
    uwa.create_time AS wallet_bind_time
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
LEFT JOIN user_wallet_account AS uwa
    ON uwa.id = (
        SELECT uwa2.id
        FROM user_wallet_account AS uwa2
        WHERE uwa2.user_id = oa.user_id
          AND uwa2.tenant_id = oa.tenant_id
          AND uwa2.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
        ORDER BY uwa2.create_time DESC, uwa2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 365 DAY)
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
