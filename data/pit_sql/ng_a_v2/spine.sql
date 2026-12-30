-- NG 租户 9 首贷授信 A 卡 V2 主样本 Spine（稳态起点 2026-09-21，排除展期单，FPD7 主标签）
-- 口径说明：
--   1. 使用 FORCE INDEX (idx_create_time_tennatid) 避免优化器误选低基数 idx_tenantid 扫全表；
--   2. 真授信锚点 anchor_time = LEAST(COALESCE(首次 rcp_product_credit.create_time, order_apply.create_time), order_apply.create_time)；
--   3. 严格排除 order_apply.loan_type = 'EXTENSION' 展期子单，避免同人重复计入；
--   4. 成熟条件严格按 DATE_ADD(order_apply.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()。
SELECT
    oa.id AS order_id,
    oa.user_id AS user_id,
    oa.bvn_no AS bvn_number,
    oa.create_time AS oa_create_time,
    -- 使用相关子查询命中 rcp_product_credit.idx_tenantId_userId_product_id，避免全表 GROUP BY
    LEAST(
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
    ) AS anchor_time,
    oa.first_must_refund_time AS due_date,
    CASE
        WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1
        ELSE 0
    END AS label_bad
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
