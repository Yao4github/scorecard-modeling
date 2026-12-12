-- UG 租户 89/90/91 复贷提单准入 B 卡主样本 Spine（锚点 T_order = order_apply.create_time）
-- 样本范围：order_apply.tenant_id IN (89, 90, 91), order_apply.is_usernew = 2, >= 2025-12-01, DPD>=15 已成熟
-- 注：仅携带当笔提单不可变参数，严禁 coupon_amount / reduce_amount / loan_type / liveness_score / fr_similarity 等覆写列
SELECT
    oa.id AS order_id,
    oa.tenant_id AS tenant_id,
    oa.user_id AS user_id,
    oa.id_card AS nin_number,
    oa.user_phone AS user_phone,
    oa.product_id AS product_id,
    oa.repay_count AS settled_qty,
    oa.create_time AS anchor_time,
    oa.first_must_refund_time AS due_date,
    oa.loan_amount AS apply_loan_amount,
    oa.actual_loan_amount AS apply_actual_loan_amount,
    oa.fee_amount AS apply_fee_amount,
    oa.product_period AS apply_product_period,
    oa.day_interest_rate AS apply_day_interest_rate,
    oa.bank_id AS apply_bank_id,
    oa.bank_account AS apply_bank_account,
    oa.bank_name AS apply_bank_name,
    oa.device_id AS apply_device_id,
    oa.channel_source AS apply_channel_source,
    prev.id AS prev_order_id,
    prev.last_refund_time AS prev_settle_time,
    prev.bank_id AS prev_bank_id,
    prev.bank_account AS prev_bank_account,
    CASE
        WHEN COALESCE(oa.overdue_days, 0) >= 15 THEN 1
        ELSE 0
    END AS label_bad
FROM order_apply AS oa
INNER JOIN order_apply AS prev
    ON prev.id = (
        SELECT p2.id
        FROM order_apply AS p2
        WHERE p2.user_id = oa.user_id
          AND p2.tenant_id = oa.tenant_id
          AND p2.loan_time IS NOT NULL
          AND p2.last_refund_time IS NOT NULL
          AND p2.last_refund_time < oa.create_time
        ORDER BY p2.last_refund_time DESC, p2.id DESC
        LIMIT 1
    )
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 2
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2025-12-01 00:00:00'
  AND oa.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)
ORDER BY oa.create_time ASC, oa.id ASC;
