-- UG A-Card Domain: Mobile Wallet & GSM Panel (radar_dt_phill_customer + user_wallet_account)
-- Strictly Uganda-only; enforces rdp.date_key < DATE(oa.create_time).
SELECT
    oa.id AS order_id,
    oa.create_time AS anchor_time,
    rdp.date_key AS wallet_date_key,
    rdp.mom_deposit_amt_1m AS mom_deposit_amt_1m,
    rdp.mom_deposit_amt_3m AS mom_deposit_amt_3m,
    rdp.mom_deposit_amt_6m AS mom_deposit_amt_6m,
    rdp.mom_deposit_max_amt_1m AS mom_deposit_max_amt_1m,
    rdp.mom_deposit_max_amt_3m AS mom_deposit_max_amt_3m,
    rdp.mom_withdrawal_amt_1m AS mom_withdrawal_amt_1m,
    rdp.mom_withdrawal_amt_3m AS mom_withdrawal_amt_3m,
    rdp.mom_withdrawal_amt_6m AS mom_withdrawal_amt_6m,
    rdp.mom_p2p_send_amt_1m AS mom_p2p_send_amt_1m,
    rdp.mom_p2p_send_amt_3m AS mom_p2p_send_amt_3m,
    rdp.mom_p2p_received_amt_1m AS mom_p2p_received_amt_1m,
    rdp.mom_p2p_received_amt_3m AS mom_p2p_received_amt_3m,
    rdp.mom_bill_payment_amt_1m AS mom_bill_payment_amt_1m,
    rdp.mom_bill_payment_amt_3m AS mom_bill_payment_amt_3m,
    rdp.mom_bank_pull_amt_1m AS mom_bank_pull_amt_1m,
    rdp.gsm_nta_amt_1m AS gsm_nta_amt_1m,
    rdp.gsm_nta_amt_3m AS gsm_nta_amt_3m,
    rdp.gsm_active_days_qty_1m AS gsm_active_days_qty_1m,
    rdp.gsm_active_days_qty_3m AS gsm_active_days_qty_3m,
    rdp.gsm_times_blocked_po_qty_1m AS gsm_times_blocked_po_qty_1m,
    rdp.gsm_times_blocked_po_qty_3m AS gsm_times_blocked_po_qty_3m,
    uwa.network AS wallet_network,
    uwa.create_time AS wallet_bind_time
FROM order_apply AS oa
-- 禁止在索引列 radar_dt_phill_customer.kyc_msisdn 上套用 RIGHT() 函数，改用等值前缀拼接命中索引
LEFT JOIN radar_dt_phill_customer AS rdp
    ON rdp.id = (
        SELECT rdp2.id
        FROM radar_dt_phill_customer AS rdp2
        WHERE rdp2.kyc_msisdn = CONCAT('256', RIGHT(oa.user_phone, 9))
          AND rdp2.date_key < DATE(oa.create_time)
        ORDER BY rdp2.date_key DESC, rdp2.id DESC
        LIMIT 1
    )
LEFT JOIN user_wallet_account AS uwa
    ON uwa.id = (
        SELECT uwa2.id
        FROM user_wallet_account AS uwa2
        WHERE uwa2.user_id = oa.user_id
          AND uwa2.tenant_id = oa.tenant_id
          AND uwa2.create_time < oa.create_time
        ORDER BY uwa2.create_time DESC, uwa2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id IN (85, 89, 90, 91, 92)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
