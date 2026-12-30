-- NG 租户 9 首贷授信 A 卡 V2 域 7：跨租户自然人 BVN 共债历史（1:N 明细，走 idx_bvn）
-- 设计要点：
--   1. 按 order_apply.bvn_no 关联其他租户（hist.tenant_id <> oa.tenant_id）历史订单；
--   2. 严格截断 hist.create_time < 真授信锚点 anchor_time，杜绝同人未来共债泄漏。
SELECT
    oa.id AS order_id,
    oa.bvn_no AS bvn_number,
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
    hist.id AS hist_order_id,
    hist.tenant_id AS hist_tenant_id,
    hist.user_id AS hist_user_id,
    hist.loan_amount AS hist_loan_amount,
    hist.repay_count AS hist_repay_count,
    hist.product_id AS hist_product_id,
    hist.create_time AS hist_create_time,
    hist.loan_time AS hist_loan_time,
    hist.first_must_refund_time AS hist_first_must_refund_time
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
INNER JOIN order_apply AS hist
    ON hist.bvn_no = oa.bvn_no
   AND hist.tenant_id <> oa.tenant_id
   AND hist.create_time < LEAST(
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
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.id ASC, hist.create_time DESC;
