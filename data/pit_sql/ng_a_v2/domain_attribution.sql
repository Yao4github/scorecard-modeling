-- NG 租户 9 首贷授信 A 卡 V2 域 3：安装归因与静态注册属性（1:1 快照）
-- 设计要点：
--   1. user_install_attribution 严格截断于真授信锚点 anchor_time 之前；
--   2. user_extra 仅取不可变静态注册列（reg_app_from / app_name / appsflyer_id 非空标记），
--      严禁引用 user_extra.last_login_* 可变覆盖列。
SELECT
    oa.id AS order_id,
    uia.gad_source AS gad_source,
    uia.utm_source AS utm_source,
    uia.utm_medium AS utm_medium,
    uia.utm_term AS utm_term,
    uia.click_timestamp AS click_timestamp,
    uia.install_timestamp AS install_timestamp,
    uia.install_version AS install_version,
    uia.decision_seconds AS decision_seconds,
    uia.quality_score AS quality_score,
    uia.is_fraud_suspected AS is_fraud_suspected,
    CASE WHEN uia.gclid IS NOT NULL AND uia.gclid <> '' THEN 1 ELSE 0 END AS has_gclid,
    CASE WHEN uia.gbraid IS NOT NULL AND uia.gbraid <> '' THEN 1 ELSE 0 END AS has_gbraid,
    ue.reg_app_from AS reg_app_from,
    ue.app_name AS reg_app_name,
    CASE WHEN ue.appsflyer_id IS NOT NULL AND ue.appsflyer_id <> '' THEN 1 ELSE 0 END AS has_appsflyer_id
FROM order_apply AS oa FORCE INDEX (idx_create_time_tennatid)
LEFT JOIN user_install_attribution AS uia
    ON uia.id = (
        SELECT uia2.id
        FROM user_install_attribution AS uia2
        WHERE uia2.user_id = oa.user_id
          AND uia2.tenant_id = oa.tenant_id
          AND uia2.create_time < LEAST(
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
        ORDER BY uia2.create_time DESC, uia2.id DESC
        LIMIT 1
    )
LEFT JOIN user_extra AS ue
    ON ue.user_id = oa.user_id
   AND ue.tenant_id = oa.tenant_id
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND COALESCE(oa.loan_type, 'NORMAL') <> 'EXTENSION'
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= '2026-09-21 00:00:00'
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
