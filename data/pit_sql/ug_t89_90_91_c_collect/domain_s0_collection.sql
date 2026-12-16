-- 域 1：UG 当笔 S0 阶段催收接触与派单日志（严格 < T_dpd1，按 order_id 命中索引，禁用终态金额列）
SELECT
    oa.id AS order_id,
    TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) AS anchor_time,
    cr.id AS rec_id,
    cr.collect_form AS collect_form,
    cr.collection_status AS collection_status,
    cr.contact_duration AS contact_duration,
    cr.contact_relation AS contact_relation,
    cr.promise AS promise,
    cr.promise_time AS promise_time,
    cr.promise_amount AS promise_amount,
    cr.contact_time AS contact_time,
    cr.create_time AS rec_create_time,
    cd.collection_type AS dispatch_collection_type,
    cd.create_time AS dispatch_create_time
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
LEFT JOIN collection_record AS cr
    ON cr.order_id = oa.id
   AND cr.create_time < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
LEFT JOIN collection_dispatch AS cd
    ON cd.order_id = oa.id
   AND cd.create_time < TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY))
WHERE oa.create_time >= '2026-04-01 00:00:00'
  AND oa.tenant_id IN (89, 90, 91)
  AND oa.is_usernew IN (1, 2)
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.id_card IS NOT NULL
  AND oa.id_card <> ''
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) >= '2026-05-01 00:00:00'
  AND TIMESTAMP(DATE_ADD(DATE(oa.first_must_refund_time), INTERVAL 1 DAY)) < DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY oa.id ASC, cr.create_time ASC;
