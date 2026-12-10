-- 目的：测算 NG 租户 9（E4moni）首贷自然人在 90 天 / 180 天观察窗内的真实复借转化率与累计净现金流 LTV
-- 口径说明（严格对齐 XYCLoan 后端 OrderApply.java / OrderStatusEnum.java / RefundDataMapper.xml）：
--   1. 首贷自然人锚点：按 order_apply.bvn_no 保留最早首笔有效放款新客单（order_apply.is_usernew = 1 且
--      order_apply.status IN (62, 77, 80)），不使用仅表示首申的 order_apply.is_first，并剔除空 BVN 与 test 测试单；
--   2. 双成熟观察窗（UNION ALL）：
--      - 90d_matured：首贷放款日落于 [CURRENT_DATE - 270d, CURRENT_DATE - 90d)，观察首贷后 90 天内复借；
--      - 180d_matured：首贷放款日落于 [CURRENT_DATE - 360d, CURRENT_DATE - 180d)，观察首贷后 180 天内复借；
--   3. 防未到期在途单污染：复借实放本金与净现金流仅累计到期满 15 天以上的已成熟复借单
--      （DATE_ADD(order_apply.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()），未成熟复借单独计数；
--   4. 现金流口径：Cash In = COALESCE(order_apply.refund_amount, 0) + COALESCE(order_apply.extension_amount, 0)，
--      Cash Out = COALESCE(order_apply.actual_loan_amount, 0)。
WITH ranked_first_loans AS (
    SELECT
        oa.id AS first_order_id,
        oa.bvn_no,
        oa.loan_time AS first_loan_time,
        CASE WHEN COALESCE(oa.overdue_days, 0) >= 15 THEN 1 ELSE 0 END AS first_fpd15_flag,
        COALESCE(oa.actual_loan_amount, 0) AS first_actual_loan,
        (COALESCE(oa.refund_amount, 0) + COALESCE(oa.extension_amount, 0))
            - COALESCE(oa.actual_loan_amount, 0) AS first_net_cash,
        ROW_NUMBER() OVER (
            PARTITION BY oa.bvn_no
            ORDER BY oa.loan_time ASC, oa.id ASC
        ) AS rn
    FROM order_apply AS oa
    WHERE oa.tenant_id = 9
      AND oa.is_usernew = 1
      AND oa.status IN (62, 77, 80)
      AND oa.loan_time IS NOT NULL
      AND oa.bvn_no IS NOT NULL
      AND oa.bvn_no <> ''
      AND COALESCE(oa.first_name, '') NOT LIKE '%test%'
      AND oa.loan_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 360 DAY)
),
clean_first_loans AS (
    SELECT
        first_order_id,
        bvn_no,
        first_loan_time,
        first_fpd15_flag,
        first_actual_loan,
        first_net_cash
    FROM ranked_first_loans
    WHERE rn = 1
),
cohort_windows AS (
    SELECT
        '90d_matured' AS cohort_window,
        90 AS obs_days,
        fl.*
    FROM clean_first_loans AS fl
    WHERE fl.first_loan_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 270 DAY)
      AND fl.first_loan_time < DATE_SUB(CURRENT_DATE(), INTERVAL 90 DAY)

    UNION ALL

    SELECT
        '180d_matured' AS cohort_window,
        180 AS obs_days,
        fl.*
    FROM clean_first_loans AS fl
    WHERE fl.first_loan_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 360 DAY)
      AND fl.first_loan_time < DATE_SUB(CURRENT_DATE(), INTERVAL 180 DAY)
),
per_user_ltv AS (
    SELECT
        cw.cohort_window,
        cw.first_fpd15_flag,
        cw.bvn_no,
        cw.first_actual_loan,
        cw.first_net_cash,
        COUNT(oa2.id) AS total_reloan_cnt,
        SUM(
            CASE
                WHEN oa2.id IS NOT NULL
                 AND oa2.first_must_refund_time IS NOT NULL
                 AND DATE_ADD(oa2.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
                THEN 1 ELSE 0
            END
        ) AS matured_reloan_cnt,
        SUM(
            CASE
                WHEN oa2.id IS NOT NULL
                 AND (
                     oa2.first_must_refund_time IS NULL
                     OR DATE_ADD(oa2.first_must_refund_time, INTERVAL 15 DAY) >= CURRENT_DATE()
                 )
                THEN 1 ELSE 0
            END
        ) AS unmatured_reloan_cnt,
        SUM(
            CASE
                WHEN oa2.id IS NOT NULL
                 AND oa2.first_must_refund_time IS NOT NULL
                 AND DATE_ADD(oa2.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
                THEN COALESCE(oa2.actual_loan_amount, 0) ELSE 0
            END
        ) AS reloan_actual_principal,
        SUM(
            CASE
                WHEN oa2.id IS NOT NULL
                 AND oa2.first_must_refund_time IS NOT NULL
                 AND DATE_ADD(oa2.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
                THEN COALESCE(oa2.refund_amount, 0) + COALESCE(oa2.extension_amount, 0) ELSE 0
            END
        ) AS reloan_cash_in,
        SUM(
            CASE
                WHEN oa2.id IS NOT NULL
                 AND oa2.first_must_refund_time IS NOT NULL
                 AND DATE_ADD(oa2.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
                THEN (COALESCE(oa2.refund_amount, 0) + COALESCE(oa2.extension_amount, 0))
                     - COALESCE(oa2.actual_loan_amount, 0)
                ELSE 0
            END
        ) AS reloan_net_cash
    FROM cohort_windows AS cw
    LEFT JOIN order_apply AS oa2
        ON oa2.bvn_no = cw.bvn_no
       AND oa2.tenant_id = 9
       AND oa2.id <> cw.first_order_id
       AND oa2.status IN (62, 77, 80)
       AND oa2.loan_time IS NOT NULL
       AND COALESCE(oa2.first_name, '') NOT LIKE '%test%'
       AND oa2.loan_time > cw.first_loan_time
       AND oa2.loan_time <= DATE_ADD(cw.first_loan_time, INTERVAL cw.obs_days DAY)
    GROUP BY
        cw.cohort_window,
        cw.first_fpd15_flag,
        cw.bvn_no,
        cw.first_actual_loan,
        cw.first_net_cash
)
SELECT /*+ MAX_EXECUTION_TIME(25000) */
    cohort_window,
    first_fpd15_flag,
    COUNT(*) AS users_cnt,
    ROUND(AVG(CASE WHEN total_reloan_cnt > 0 THEN 1.0 ELSE 0.0 END), 4) AS reloan_user_rate,
    ROUND(AVG(matured_reloan_cnt), 4) AS avg_matured_reloan_cnt,
    ROUND(AVG(unmatured_reloan_cnt), 4) AS avg_unmatured_reloan_cnt,
    ROUND(AVG(first_actual_loan), 2) AS avg_first_actual_loan,
    ROUND(AVG(first_net_cash), 2) AS avg_first_net_cash,
    ROUND(AVG(reloan_actual_principal), 2) AS avg_reloan_actual_principal,
    ROUND(AVG(reloan_net_cash), 2) AS avg_reloan_net_cash,
    ROUND(AVG(first_net_cash + reloan_net_cash), 2) AS avg_total_ltv_net_cash,
    ROUND(SUM(reloan_cash_in) / NULLIF(SUM(reloan_actual_principal), 0), 4) AS reloan_cash_roi
FROM per_user_ltv
GROUP BY cohort_window, first_fpd15_flag
ORDER BY cohort_window ASC, first_fpd15_flag ASC;
