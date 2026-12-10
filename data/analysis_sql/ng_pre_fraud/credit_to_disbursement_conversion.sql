-- 目的：测算 NG 租户 9（E4moni）首次授信 → 付费 CRC 征信查询 → 首贷放款的真实漏斗转化率
-- 口径说明：
--   1. 基数队列：近 105 天至 15 天前在 user_info.tenant_id = 9 注册，且在 rcp_product_credit.tenant_id = 9
--      触发过首次授信的用户（预留 15 天放款转化窗口，剔除 test 测试用户及无 BVN 用户）；
--   2. CRC 查询判定：近 120 天内 rcp_crc_report.bvn_number 存在至少 1 条查询记录；
--   3. 首贷放款判定：order_apply.tenant_id = 9 AND order_apply.is_usernew = 1
--      AND order_apply.status IN (62, 77, 80) AND order_apply.loan_time IS NOT NULL
--      （不用仅代表首申的 order_apply.is_first，避免首申失败、二申放款用户被漏算）；
--   4. 业务用途：用 150 / crc_to_disbursement_rate 计算 Pre-CRC 每拦截 1 个最终放款客的等效省费红利。
WITH credited_users AS (
    SELECT
        ui.id AS user_id,
        ui.bvn_no,
        MIN(pc.create_time) AS first_credit_time
    FROM user_info AS ui
    INNER JOIN rcp_product_credit AS pc
        ON pc.user_id = ui.id
       AND pc.tenant_id = 9
    WHERE ui.tenant_id = 9
      AND ui.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 105 DAY)
      AND ui.create_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
      AND ui.bvn_no IS NOT NULL
      AND ui.bvn_no <> ''
      AND COALESCE(ui.first_name, '') NOT LIKE '%test%'
    GROUP BY ui.id, ui.bvn_no
),
funnel_flags AS (
    SELECT
        cu.user_id,
        CASE
            WHEN EXISTS (
                SELECT 1
                FROM rcp_crc_report AS crc
                -- 将 user_info.bvn_no 显式对齐至 rcp_crc_report.bvn_number 的 utf8mb4_0900_ai_ci，避免混用排序规则报错并保留 idx_bvn_number 索引
                WHERE crc.bvn_number = cu.bvn_no COLLATE utf8mb4_0900_ai_ci
                  AND crc.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 120 DAY)
            ) THEN 1 ELSE 0
        END AS has_crc_query,
        CASE
            WHEN EXISTS (
                SELECT 1
                FROM order_apply AS oa
                WHERE oa.user_id = cu.user_id
                  AND oa.tenant_id = 9
                  AND oa.is_usernew = 1
                  AND oa.status IN (62, 77, 80)
                  AND oa.loan_time IS NOT NULL
            ) THEN 1 ELSE 0
        END AS has_disbursed
    FROM credited_users AS cu
)
SELECT /*+ MAX_EXECUTION_TIME(25000) */
    COUNT(*) AS credited_users_cnt,
    SUM(has_crc_query) AS crc_queried_users_cnt,
    SUM(has_disbursed) AS disbursed_users_cnt,
    ROUND(SUM(has_disbursed) / NULLIF(COUNT(*), 0), 4) AS credit_to_disbursement_rate,
    ROUND(SUM(CASE WHEN has_crc_query = 1 AND has_disbursed = 1 THEN 1 ELSE 0 END) / NULLIF(SUM(has_crc_query), 0), 4) AS crc_to_disbursement_rate
FROM funnel_flags;
