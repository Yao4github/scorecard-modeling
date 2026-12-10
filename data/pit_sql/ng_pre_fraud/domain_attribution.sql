-- D3: Pre-Credit App Install Attribution, Ad Channel & Registration Funnel
SELECT
    oa.id AS order_id,
    LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time) AS anchor_time,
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
    ue.app_version AS ue_app_version,
    ue.af_channel AS af_channel,
    ue.af_status AS af_status,
    ue.marketing_type AS marketing_type,
    ue.app_tag AS app_tag,
    CASE WHEN ue.appsflyer_id IS NOT NULL AND ue.appsflyer_id <> '' THEN 1 ELSE 0 END AS has_appsflyer_id,
    ui.create_time AS user_reg_time,
    ui.register_channel AS register_channel,
    ui.reg_channel AS reg_channel,
    ui.terminal AS register_terminal,
    ui.register_version AS register_version,
    ui.is_hf AS is_hf,
    ui.source AS user_source,
    ui.inviter_user_id AS inviter_user_id
FROM order_apply AS oa
LEFT JOIN (
    SELECT
        user_id,
        tenant_id,
        MIN(create_time) AS first_credit_time
    FROM rcp_product_credit
    WHERE tenant_id = 9
    GROUP BY user_id, tenant_id
) AS pc
    ON pc.user_id = oa.user_id
    AND pc.tenant_id = oa.tenant_id
LEFT JOIN user_install_attribution AS uia
    ON uia.id = (
        SELECT uia2.id
        FROM user_install_attribution AS uia2
        WHERE uia2.user_id = oa.user_id
          AND uia2.tenant_id = oa.tenant_id
          AND uia2.create_time < LEAST(COALESCE(pc.first_credit_time, oa.create_time), oa.create_time)
        ORDER BY uia2.create_time DESC, uia2.id DESC
        LIMIT 1
    )
LEFT JOIN user_extra AS ue
    ON ue.user_id = oa.user_id
    AND ue.tenant_id = oa.tenant_id
LEFT JOIN user_info AS ui
    ON ui.id = oa.user_id
    AND ui.tenant_id = oa.tenant_id
WHERE oa.tenant_id = 9
  -- 口径对齐：order_apply.is_usernew = 1 表示新客首贷（含首申失败后重申才放款），禁用仅表首申的 order_apply.is_first
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND oa.create_time >= DATE_SUB(CURRENT_DATE(), INTERVAL 210 DAY)
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
