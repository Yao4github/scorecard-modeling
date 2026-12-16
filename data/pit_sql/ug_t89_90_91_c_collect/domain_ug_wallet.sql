-- 域 5：UG 移动钱包与 GSM 面板（radar_dt_phill_customer_202411 严格 date_key < DATE(T_dpd1) + user_wallet_account <= T_dpd1）
SELECT
    oa.id AS order_id,
    TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) AS anchor_time,
    rdp.date_key AS wallet_date_key,
    rdp.mom_deposit_amt_1m AS mom_deposit_amt_1m,
    rdp.mom_deposit_amt_3m AS mom_deposit_amt_3m,
    rdp.mom_deposit_amt_6m AS mom_deposit_amt_6m,
    rdp.mom_withdrawal_amt_3m AS mom_withdrawal_amt_3m,
    rdp.mom_withdrawal_amt_6m AS mom_withdrawal_amt_6m,
    rdp.mom_p2p_send_amt_3m AS mom_p2p_send_amt_3m,
    rdp.mom_p2p_send_amt_6m AS mom_p2p_send_amt_6m,
    rdp.mom_p2p_received_amt_3m AS mom_p2p_received_amt_3m,
    rdp.mom_p2p_received_amt_6m AS mom_p2p_received_amt_6m,
    rdp.mom_bill_payment_amt_3m AS mom_bill_payment_amt_3m,
    rdp.gsm_nta_amt_3m AS gsm_nta_amt_3m,
    rdp.gsm_nta_amt_6m AS gsm_nta_amt_6m,
    rdp.gsm_active_days_qty_3m AS gsm_active_days_qty_3m,
    rdp.gsm_active_days_qty_6m AS gsm_active_days_qty_6m,
    rdp.gsm_avg_topup_amt_3m AS gsm_avg_topup_amt_3m,
    rdp.gsm_nrd AS gsm_nrd,
    rdp.atc_loans_qty_3m AS atc_loans_qty_3m,
    rdp.atc_loans_overdue AS atc_loans_overdue,
    (
        SELECT COUNT(*)
        FROM user_wallet_account AS uwa_cnt
        WHERE uwa_cnt.user_id = oa.user_id
          AND uwa_cnt.tenant_id = oa.tenant_id
          AND uwa_cnt.create_time <= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
    ) AS wallet_bind_cnt,
    uwa.network AS wallet_network,
    uwa.state AS wallet_state,
    uwa.create_time AS wallet_bind_time
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
LEFT JOIN radar_dt_phill_customer_202411 AS rdp
    ON rdp.id = (
        SELECT rdp2.id
        FROM radar_dt_phill_customer_202411 AS rdp2
        WHERE rdp2.kyc_id_num = oa.id_card
          AND rdp2.date_key < DATE(TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)))
        ORDER BY rdp2.date_key DESC, rdp2.id DESC
        LIMIT 1
    )
LEFT JOIN user_wallet_account AS uwa
    ON uwa.id = (
        SELECT uwa2.id
        FROM user_wallet_account AS uwa2
        WHERE uwa2.user_id = oa.user_id
          AND uwa2.tenant_id = oa.tenant_id
          AND uwa2.create_time <= TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
        ORDER BY uwa2.is_default DESC, uwa2.create_time DESC, uwa2.id DESC
        LIMIT 1
    )
WHERE oa.create_time >= '2026-04-01 00:00:00'
  AND oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew IN (1, 2)
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) >= '2026-05-01 00:00:00'
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY oa.id ASC;
