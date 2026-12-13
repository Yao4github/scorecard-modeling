-- UG 首贷前置反欺诈域：授信前 NetEase 设备图谱（Tier-1，命中 idx_device_id）
-- 严格 PIT：仅统计 other.create_time < anchor_time 的历史同 device_id 关联账号，
-- 并关联 user_info.id_card、历史他单 order_apply（排除 EXTENSION）与 order_repay(status=80)
-- 完整输出 other_nin_number / other_has_funded / other_has_settled / other_has_overdue，
-- 确保原生 PIT SQL 与高速增量抽数 100% 列契约一致。
SELECT
    oa.id AS order_id,
    oa.user_id AS user_id,
    oa.id_card AS nin_number,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
    nd_self.device_id AS nd_device_id,
    nd_other.user_id AS other_user_id,
    MIN(nd_other.create_time) AS other_nd_create_time,
    MAX(other_ui.tenant_id) AS other_tenant_id,
    MAX(other_ui.id_card) AS other_nin_number,
    MAX(
        CASE
            WHEN other_oa.loan_time IS NOT NULL
             AND other_oa.loan_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
            THEN 1 ELSE 0
        END
    ) AS other_has_funded,
    MAX(
        CASE
            WHEN other_oa.loan_time IS NOT NULL
             AND other_oa.loan_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
             AND other_rep.status = 80
             AND other_rep.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
            THEN 1 ELSE 0
        END
    ) AS other_has_settled,
    MAX(
        CASE
            WHEN other_oa.loan_time IS NOT NULL
             AND other_oa.loan_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
             AND other_oa.first_must_refund_time IS NOT NULL
             AND other_oa.first_must_refund_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
             AND NOT EXISTS (
                 SELECT 1
                 FROM order_repay AS r_chk
                 WHERE r_chk.order_id = other_oa.id
                   AND r_chk.status = 80
                   AND r_chk.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
             )
            THEN 1 ELSE 0
        END
    ) AS other_has_overdue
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
INNER JOIN netease_device_risk_check_result AS nd_self
    ON nd_self.id = (
        SELECT nd2.id
        FROM netease_device_risk_check_result AS nd2
        WHERE nd2.user_id = oa.user_id
          AND nd2.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
        ORDER BY nd2.create_time DESC, nd2.id DESC
        LIMIT 1
    )
    AND nd_self.device_id IS NOT NULL
    AND nd_self.device_id <> ''
INNER JOIN netease_device_risk_check_result AS nd_other
    ON nd_other.device_id = nd_self.device_id
    AND nd_other.user_id <> oa.user_id
    AND nd_other.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
LEFT JOIN user_info AS other_ui
    ON other_ui.id = nd_other.user_id
LEFT JOIN order_apply AS other_oa
    ON other_oa.user_id = nd_other.user_id
    AND COALESCE(other_oa.loan_type, 'NORMAL') <> 'EXTENSION'
    AND other_oa.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
LEFT JOIN order_repay AS other_rep
    ON other_rep.order_id = other_oa.id
    AND other_rep.status = 80
    AND other_rep.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
WHERE oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND oa.create_time >= '2026-04-01'
  AND oa.first_must_refund_time < DATE_SUB(CURRENT_DATE(), INTERVAL 15 DAY)
GROUP BY
    oa.id,
    oa.user_id,
    oa.id_card,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time),
    nd_self.device_id,
    nd_other.user_id
ORDER BY oa.id ASC, other_nd_create_time DESC;
