-- NG A-Card Domain: App Download / Install Attribution & Ad Channel (Tier-2)
-- Strictly restricts user_install_attribution.create_time < order_apply.create_time.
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
    TIMESTAMPDIFF(SECOND, FROM_UNIXTIME(uia.install_timestamp), oa.create_time) AS install_to_apply_sec,
    ue.reg_app_from AS reg_app_from,
    ue.app_name AS reg_app_name,
    CASE WHEN ue.appsflyer_id IS NOT NULL AND ue.appsflyer_id <> '' THEN 1 ELSE 0 END AS has_appsflyer_id
FROM order_apply AS oa
LEFT JOIN user_install_attribution AS uia
    ON uia.id = (
        SELECT uia2.id
        FROM user_install_attribution AS uia2
        WHERE uia2.user_id = oa.user_id
          AND uia2.tenant_id = oa.tenant_id
          AND uia2.create_time < oa.create_time
        ORDER BY uia2.create_time DESC, uia2.id DESC
        LIMIT 1
    )
LEFT JOIN user_extra AS ue
    ON ue.user_id = oa.user_id
    AND ue.tenant_id = oa.tenant_id
WHERE oa.tenant_id = 9
  AND oa.is_usernew = 1
  AND oa.loan_time IS NOT NULL
  AND oa.bvn_no IS NOT NULL
  AND oa.bvn_no <> ''
  AND DATE_ADD(oa.first_must_refund_time, INTERVAL 7 DAY) < CURRENT_DATE()
ORDER BY oa.create_time ASC, oa.id ASC;
