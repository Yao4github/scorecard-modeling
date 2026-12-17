-- 域 9：UG 移动钱包与 GSM 面板（radar_dt_phill_customer_202411 + user_wallet_account，严格 <= T_order）
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    rdp.date_key AS wallet_date_key,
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
    rdp.mom_p2p_send_qty_1m AS mom_p2p_send_qty_1m,
    rdp.mom_p2p_send_qty_3m AS mom_p2p_send_qty_3m,
    rdp.mom_p2p_send_qty_6m AS mom_p2p_send_qty_6m,
    rdp.mom_p2p_send_max_amt_3m AS mom_p2p_send_max_amt_3m,
    rdp.mom_p2p_send_max_amt_6m AS mom_p2p_send_max_amt_6m,
    rdp.mom_p2p_received_amt_1m AS mom_p2p_received_amt_1m,
    rdp.mom_p2p_received_amt_3m AS mom_p2p_received_amt_3m,
    rdp.mom_p2p_received_amt_6m AS mom_p2p_received_amt_6m,
    rdp.mom_p2p_received_qty_1m AS mom_p2p_received_qty_1m,
    rdp.mom_p2p_received_qty_3m AS mom_p2p_received_qty_3m,
    rdp.mom_p2p_received_qty_6m AS mom_p2p_received_qty_6m,
    rdp.mom_p2p_received_max_amt_3m AS mom_p2p_received_max_amt_3m,
    rdp.mom_p2p_received_max_amt_6m AS mom_p2p_received_max_amt_6m,
    rdp.mom_bill_payment_amt_1m AS mom_bill_payment_amt_1m,
    rdp.mom_bill_payment_amt_3m AS mom_bill_payment_amt_3m,
    rdp.mom_bill_payment_amt_6m AS mom_bill_payment_amt_6m,
    rdp.mom_bill_payment_qty_1m AS mom_bill_payment_qty_1m,
    rdp.mom_bill_payment_qty_3m AS mom_bill_payment_qty_3m,
    rdp.mom_bill_payment_qty_6m AS mom_bill_payment_qty_6m,
    rdp.mom_bill_payment_max_amt_6m AS mom_bill_payment_max_amt_6m,
    rdp.mom_bank_pull_amt_1m AS mom_bank_pull_amt_1m,
    rdp.mom_bank_pull_amt_3m AS mom_bank_pull_amt_3m,
    rdp.mom_bank_pull_amt_6m AS mom_bank_pull_amt_6m,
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
    rdp.atc_loans_qty_1m AS atc_loans_qty_1m,
    rdp.atc_loans_qty_3m AS atc_loans_qty_3m,
    rdp.atc_loans_qty_6m AS atc_loans_qty_6m,
    rdp.atc_loans_amt_tot AS atc_loans_amt_tot,
    rdp.atc_loans_overdue AS atc_loans_overdue,
    rdp.atc_loans_last_overdue AS atc_loans_last_overdue,
    uwa.network AS wallet_network,
    uwa.account_no AS wallet_account_no,
    uwa.create_time AS wallet_bind_time
FROM order_apply AS oa
-- 通过 COALESCE 短路双单列索引子查询替代多列 OR，避免 2,770 万行巨表全表扫描
LEFT JOIN radar_dt_phill_customer_202411 AS rdp
    ON rdp.id = COALESCE(
        (
            SELECT rdp_m.id
            FROM radar_dt_phill_customer_202411 AS rdp_m
            WHERE rdp_m.kyc_msisdn = CONCAT('256', RIGHT(oa.user_phone, 9))
              AND rdp_m.date_key < DATE(oa.create_time)
            ORDER BY rdp_m.date_key DESC, rdp_m.id DESC
            LIMIT 1
        ),
        (
            SELECT rdp_n.id
            FROM radar_dt_phill_customer_202411 AS rdp_n
            WHERE rdp_n.kyc_id_num = oa.id_card
              AND rdp_n.date_key < DATE(oa.create_time)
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
          AND uwa2.create_time <= oa.create_time
        ORDER BY uwa2.create_time DESC, uwa2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.id ASC;
