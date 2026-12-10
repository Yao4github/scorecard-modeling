-- 目的：测算 NG 租户 9（E4moni）首贷已放款且到期满 60 天样本的真实实放本金、催回率与单笔净现金流损益
-- 口径说明（严格对齐 XYCLoan 后端 OrderApply.java / OrderStatusEnum.java / RefundDataMapper.xml）：
--   1. 有效放款新客首贷订单：order_apply.tenant_id = 9 AND order_apply.is_usernew = 1
--      AND order_apply.status IN (62, 77, 80) AND order_apply.loan_time IS NOT NULL；
--      注意：不使用 order_apply.is_first = 1（仅代表历史首次申请单，首申失败/拒贷后重申放款时为 0），
--      统一对齐 XYCLoan OrderServiceImpl / RefundDataMapper / NgnRiskScoreRerunJob 新客首贷口径；
--   2. 实放本金（Cash Out）：COALESCE(order_apply.actual_loan_amount, 0)；
--   3. 实收现金（Cash In）：COALESCE(order_apply.refund_amount, 0) + COALESCE(order_apply.extension_amount, 0)；
--   4. 自然人去重：按 order_apply.bvn_no 保留最早首笔订单，剔除空 BVN 与 test 测试单；
--   5. 催回成熟窗：order_apply.first_must_refund_time 距今至少满 60 天，兼顾 FPD15+ 后续 45 天催回表现。
WITH ranked_first_loans AS (
    SELECT
        oa.id AS order_id,
        oa.bvn_no,
        oa.status,
        COALESCE(oa.overdue_days, 0) AS overdue_days,
        COALESCE(oa.loan_amount, 0) AS contract_loan_amount,
        COALESCE(oa.actual_loan_amount, 0) AS actual_loan_amount,
        COALESCE(oa.refund_amount, 0) + COALESCE(oa.extension_amount, 0) AS cash_in,
        ROW_NUMBER() OVER (
            PARTITION BY oa.bvn_no
            ORDER BY oa.loan_time ASC, oa.id ASC
        ) AS rn
    FROM order_apply AS oa
    WHERE oa.tenant_id = 9
      AND oa.is_usernew = 1
      AND oa.status IN (62, 77, 80)
      AND oa.loan_time IS NOT NULL
      AND oa.first_must_refund_time IS NOT NULL
      AND oa.bvn_no IS NOT NULL
      AND oa.bvn_no <> ''
      AND COALESCE(oa.first_name, '') NOT LIKE '%test%'
      AND oa.loan_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 240 DAY)
      AND DATE_ADD(oa.first_must_refund_time, INTERVAL 60 DAY) < CURRENT_DATE()
),
matured_first_loans AS (
    SELECT
        order_id,
        CASE WHEN overdue_days >= 15 THEN 1 ELSE 0 END AS fpd15_flag,
        status,
        contract_loan_amount,
        actual_loan_amount,
        cash_in,
        cash_in - actual_loan_amount AS net_cash
    FROM ranked_first_loans
    WHERE rn = 1
)
SELECT /*+ MAX_EXECUTION_TIME(25000) */
    fpd15_flag,
    COUNT(*) AS orders_cnt,
    ROUND(AVG(contract_loan_amount), 2) AS avg_contract_loan_amount,
    ROUND(AVG(actual_loan_amount), 2) AS avg_actual_loan_amount,
    ROUND(AVG(cash_in), 2) AS avg_cash_in,
    ROUND(SUM(cash_in) / NULLIF(SUM(actual_loan_amount), 0), 4) AS actual_principal_recovery_rate,
    ROUND(SUM(cash_in) / NULLIF(SUM(contract_loan_amount), 0), 4) AS contract_principal_recovery_rate,
    ROUND(AVG(CASE WHEN status = 80 THEN 1.0 ELSE 0.0 END), 4) AS settled_rate,
    ROUND(AVG(net_cash), 2) AS avg_first_loan_net_cash
FROM matured_first_loans
GROUP BY fpd15_flag
ORDER BY fpd15_flag ASC;
