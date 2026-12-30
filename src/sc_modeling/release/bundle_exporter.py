"""Export homologous production artifacts (transforms, SQL contract, DDL, canary patch, lineage) for scorecard-ng."""

from __future__ import annotations

import importlib.util
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sc_modeling.config import CardProfile
from sc_modeling.gates.parity_gate import load_online_predictor_module

# Canonical `<table_name>.<column_name>` contract mapping per domain & country
_DOMAIN_LINEAGE_MAP: dict[str, dict[str, Any]] = {
    "crc": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 8,
        "countries": {"NG"},
        "tables": ["rcp_crc_risk_control_features", "rcp_crc_report"],
        "canonical_columns": [
            "rcp_crc_risk_control_features.credit_usage_rate",
            "rcp_crc_risk_control_features.max_of_days_in_arrears_cal",
            "rcp_crc_risk_control_features.one_month_recent_inquiries",
            "rcp_crc_risk_control_features.six_month_recent_inquiries",
            "rcp_crc_risk_control_features.total_amount_overdue",
            "rcp_crc_risk_control_features.total_credit_limit",
            "rcp_crc_risk_control_features.performing_facilities_ratio",
        ],
        "online_sql": (
            "SELECT rcf.credit_usage_rate, rcf.max_of_days_in_arrears_cal, "
            "rcf.one_month_recent_inquiries, rcf.six_month_recent_inquiries, "
            "rcf.total_amount_overdue, rcf.total_credit_limit, rcf.performing_facilities_ratio "
            "FROM rcp_crc_risk_control_features AS rcf "
            "WHERE rcf.bvn_number = :bvn_number AND rcf.created_at < :anchor_time "
            "ORDER BY rcf.created_at DESC LIMIT 1"
        ),
    },
    # NG 征信查询明细轻量索引点查域：替代 11 月存在覆盖断崖的宽表旧查询列，仅走 rcp_crc_inquiry_history_details.idx_report_id
    "crc_inq": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 8,
        "countries": {"NG"},
        "tables": ["rcp_crc_report", "rcp_crc_inquiry_history_details"],
        "canonical_columns": [
            "rcp_crc_report.id",
            "rcp_crc_report.bvn_number",
            "rcp_crc_inquiry_history_details.report_id",
            "rcp_crc_inquiry_history_details.inquiry_date",
            "rcp_crc_inquiry_history_details.create_time",
        ],
        "online_sql": (
            "SELECT rep.id AS report_id, inq.inquiry_date, inq.create_time "
            "FROM ("
            "SELECT r.id FROM rcp_crc_report AS r "
            "WHERE r.bvn_number = :bvn_number AND r.create_time < :anchor_time "
            "ORDER BY r.create_time DESC, r.id DESC LIMIT 1"
            ") AS rep "
            "INNER JOIN rcp_crc_inquiry_history_details AS inq "
            "ON inq.report_id = rep.id AND inq.create_time < :anchor_time"
        ),
    },
    # NG 征信 24 个月授信账户明细点查域：基于新追加 idx_report_id 索引剥离陈年坏账噪声
    "crc_cf24": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 8,
        "countries": {"NG"},
        "tables": ["rcp_crc_report", "rcp_crc_credit_facility_history24"],
        "canonical_columns": [
            "rcp_crc_report.id",
            "rcp_crc_report.bvn_number",
            "rcp_crc_credit_facility_history24.report_id",
            "rcp_crc_credit_facility_history24.date_reported",
            "rcp_crc_credit_facility_history24.amount_overdue_cal",
            "rcp_crc_credit_facility_history24.num_of_days_in_arrears_cal",
            "rcp_crc_credit_facility_history24.institution_name",
        ],
        "online_sql": (
            "SELECT rep.id AS report_id, cf.date_reported, cf.amount_overdue_cal, "
            "cf.num_of_days_in_arrears_cal, cf.institution_name "
            "FROM ("
            "SELECT r.id FROM rcp_crc_report AS r "
            "WHERE r.bvn_number = :bvn_number AND r.create_time < :anchor_time "
            "ORDER BY r.create_time DESC, r.id DESC LIMIT 1"
            ") AS rep "
            "INNER JOIN rcp_crc_credit_facility_history24 AS cf "
            "ON cf.report_id = rep.id AND cf.create_time < :anchor_time "
            "AND (cf.del_flag IS NULL OR cf.del_flag IN ('0', ''))"
        ),
    },
    "attribution": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 5,
        "countries": {"NG", "UG"},
        "tables": ["user_install_attribution", "user_extra"],
        "canonical_columns": [
            "user_install_attribution.gad_source",
            "user_install_attribution.click_timestamp",
            "user_install_attribution.install_timestamp",
            "user_install_attribution.decision_seconds",
            "user_install_attribution.quality_score",
            "user_install_attribution.is_fraud_suspected",
            "user_install_attribution.gclid",
            "user_extra.reg_app_from",
            "user_extra.appsflyer_id",
        ],
        "online_sql": (
            "SELECT uia.gad_source, uia.click_timestamp, uia.install_timestamp, "
            "uia.decision_seconds, uia.quality_score, uia.is_fraud_suspected, uia.gclid, "
            "ue.appsflyer_id FROM user_install_attribution AS uia "
            "LEFT JOIN user_extra AS ue ON ue.user_id = uia.user_id AND ue.tenant_id = uia.tenant_id "
            "WHERE uia.user_id = :user_id AND uia.tenant_id = :tenant_id "
            "AND uia.create_time < :anchor_time ORDER BY uia.create_time DESC LIMIT 1"
        ),
    },
    "device": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 8,
        "countries": {"NG", "UG"},
        "tables": ["device_risk_record", "device_risk_detail", "device_app_feature"],
        "canonical_columns": [
            "device_risk_record.step",
            "device_risk_record.is_rooted",
            "device_risk_record.is_emulator",
            "device_risk_record.h3_index",
            "device_app_feature.loan_app_cnt",
            "device_app_feature.loan_app_7d_cnt",
        ],
        "online_sql": (
            "SELECT dr.step, dr.is_rooted, dr.is_emulator, dr.h3_index, "
            "daf.loan_app_cnt, daf.loan_app_7d_cnt FROM device_risk_record AS dr "
            "LEFT JOIN device_app_feature AS daf ON daf.record_id = dr.id "
            "WHERE dr.user_id = :user_id AND dr.step IN ('REGISTER', 'KYC') "
            "AND dr.create_time < :anchor_time ORDER BY dr.create_time DESC LIMIT 1"
        ),
    },
    "kyc_verify_ng": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 10,
        "countries": {"NG"},
        "tables": ["user_info", "radar_bvn_info_v2", "user_bvn_bank_check", "user_bvn_modify_info", "user_emergent_contact_info"],
        "canonical_columns": [
            "user_info.first_name",
            "user_info.sur_name",
            "user_info.birthday",
            "user_info.bvn_phone",
            "radar_bvn_info_v2.first_name",
            "radar_bvn_info_v2.last_name",
            "radar_bvn_info_v2.dob",
            # 兼容 YOU_VERIFY（仅写 radar_bvn_info_v2.mobile）与 EASE_ID（双写 mobile/phone_number）双渠道
            "radar_bvn_info_v2.mobile",
            "radar_bvn_info_v2.phone_number",
            "user_bvn_bank_check.status",
            "user_bvn_modify_info.modify_seq",
            "user_emergent_contact_info.phone",
        ],
        # 线上点查优先取 radar_bvn_info_v2.mobile，空串或 NULL 时回退 radar_bvn_info_v2.phone_number
        "online_sql": (
            "SELECT ui.first_name, ui.sur_name, ui.birthday, ui.bvn_phone, "
            "rbi.first_name AS bvn_first_name, rbi.last_name AS bvn_last_name, "
            "rbi.dob AS bvn_dob, COALESCE(NULLIF(rbi.mobile, ''), rbi.phone_number) AS bvn_radar_phone, "
            "ubc.status AS bvn_bank_check_status, "
            "ubm.modify_seq AS bvn_modify_seq FROM user_info AS ui "
            "LEFT JOIN radar_bvn_info_v2 AS rbi ON rbi.bvn = ui.bvn_no AND rbi.create_time < :anchor_time "
            "LEFT JOIN user_bvn_bank_check AS ubc ON ubc.user_id = ui.id AND ubc.create_time < :anchor_time "
            "LEFT JOIN user_bvn_modify_info AS ubm ON ubm.user_id = ui.id AND ubm.create_time < :anchor_time "
            "WHERE ui.id = :user_id AND ui.tenant_id = :tenant_id LIMIT 1"
        ),
    },
    "kyc_verify_ug": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 10,
        "countries": {"UG"},
        "tables": ["user_info", "risk_all_result_kyc", "user_wallet_acgetmsisdnkycinfo"],
        "canonical_columns": [
            "user_info.first_name",
            "user_info.sur_name",
            "user_info.birthday",
            "user_info.phone",
            "risk_all_result_kyc.given_name",
            "risk_all_result_kyc.surname",
            "risk_all_result_kyc.date_of_birth",
            "risk_all_result_kyc.phonenumber",
            "user_wallet_acgetmsisdnkycinfo.first_name",
            "user_wallet_acgetmsisdnkycinfo.last_name",
            "user_wallet_acgetmsisdnkycinfo.blacklist_status",
        ],
        "online_sql": (
            "SELECT ui.first_name, ui.sur_name, ui.birthday, ui.phone, "
            "rk.given_name, rk.surname, rk.date_of_birth, rk.phonenumber, "
            "uwk.first_name AS momo_first_name, uwk.last_name AS momo_last_name, uwk.blacklist_status "
            "FROM user_info AS ui "
            "LEFT JOIN risk_all_result_kyc AS rk ON rk.nin = ui.id_card "
            "LEFT JOIN user_wallet_acgetmsisdnkycinfo AS uwk ON uwk.user_id = ui.id AND uwk.create_time < :anchor_time "
            "WHERE ui.id = :user_id AND ui.tenant_id = :tenant_id LIMIT 1"
        ),
    },
    "co_debt_ng": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 6,
        "countries": {"NG"},
        "tables": ["order_apply"],
        "canonical_columns": [
            "order_apply.bvn_no",
            "order_apply.tenant_id",
            "order_apply.loan_amount",
            "order_apply.create_time",
            "order_apply.first_must_refund_time",
        ],
        "online_sql": (
            "SELECT hist.tenant_id, hist.loan_amount, hist.create_time, hist.first_must_refund_time "
            "FROM order_apply AS hist WHERE hist.bvn_no = :bvn_number "
            "AND hist.tenant_id <> :tenant_id AND hist.create_time < :anchor_time"
        ),
    },
    "co_debt_ug": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 6,
        "countries": {"UG"},
        "tables": ["order_apply"],
        "canonical_columns": [
            "order_apply.id_card",
            "order_apply.tenant_id",
            "order_apply.loan_amount",
            "order_apply.create_time",
            "order_apply.first_must_refund_time",
        ],
        "online_sql": (
            "SELECT hist.tenant_id, hist.loan_amount, hist.create_time, hist.first_must_refund_time "
            "FROM order_apply AS hist WHERE hist.id_card = :nin_number "
            "AND hist.tenant_id <> :tenant_id AND hist.create_time < :anchor_time"
        ),
    },
    "device_history": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 6,
        "countries": {"NG", "UG"},
        "tables": ["user_device_update_log", "user_app_instance_id_update_log", "netease_device_risk_check_result"],
        "canonical_columns": [
            "user_device_update_log.new_device_id",
            "user_device_update_log.create_time",
            "user_app_instance_id_update_log.new_app_instance_id",
            "netease_device_risk_check_result.risk_level",
            "netease_device_risk_check_result.boot_count",
        ],
        "online_sql": (
            "SELECT udu.new_device_id, udu.create_time FROM user_device_update_log AS udu "
            "WHERE udu.user_id = :user_id AND udu.tenant_id = :tenant_id "
            "AND udu.create_time < :anchor_time ORDER BY udu.create_time DESC"
        ),
    },
    "reloan_history": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 8,
        "countries": {"NG", "UG"},
        "tables": ["order_apply", "order_repay"],
        "canonical_columns": [
            "order_apply.loan_amount",
            "order_apply.repay_count",
            "order_apply.create_time",
            "order_repay.repay_amount",
            "order_repay.create_time",
        ],
        "online_sql": (
            "SELECT prev.id AS hist_order_id, prev.loan_amount AS hist_loan_amount, "
            "prev.create_time AS hist_create_time, rep.repay_amount AS hist_repay_amount, "
            "rep.create_time AS hist_repay_create_time FROM order_apply AS prev "
            "LEFT JOIN order_repay AS rep ON rep.order_id = prev.id AND rep.create_time < :anchor_time "
            "WHERE prev.user_id = :user_id AND prev.tenant_id = :tenant_id AND prev.create_time < :anchor_time"
        ),
    },
    "order_liveness": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 6,
        "countries": {"NG", "UG"},
        "tables": ["order_apply", "user_liveness_log", "face_compare_record", "order_extra", "device_risk_record"],
        "canonical_columns": [
            "order_apply.liveness_score",
            "user_liveness_log.liveness_start_time",
            "user_liveness_log.liveness_success_time",
            "face_compare_record.matched",
            "face_compare_record.score",
            "device_risk_record.step",
        ],
        "online_sql": (
            "SELECT oa.liveness_score, ull.liveness_start_time, ull.liveness_success_time, "
            "fcr.matched AS face_compare_matched, fcr.score AS face_compare_score "
            "FROM order_apply AS oa "
            "LEFT JOIN user_liveness_log AS ull ON ull.user_id = oa.user_id AND ull.create_time <= :anchor_time "
            "LEFT JOIN face_compare_record AS fcr ON fcr.user_id = oa.user_id AND fcr.create_time <= :anchor_time "
            "WHERE oa.id = :order_id LIMIT 1"
        ),
    },
    "ug_wallet": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 8,
        "countries": {"UG"},
        "tables": ["radar_dt_phill_customer_202411", "radar_dt_phill_customer", "user_wallet_account"],
        "canonical_columns": [
            "radar_dt_phill_customer_202411.kyc_msisdn",
            "radar_dt_phill_customer_202411.kyc_id_num",
            "radar_dt_phill_customer_202411.mom_deposit_amt_6m",
            "radar_dt_phill_customer_202411.mom_withdrawal_amt_6m",
            "radar_dt_phill_customer_202411.mom_p2p_send_amt_6m",
            "radar_dt_phill_customer_202411.mom_p2p_received_amt_6m",
            "radar_dt_phill_customer_202411.mom_bill_payment_amt_6m",
            "radar_dt_phill_customer_202411.gsm_nta_amt_3m",
            "radar_dt_phill_customer_202411.gsm_active_days_qty_6m",
            "radar_dt_phill_customer_202411.gsm_nrd",
        ],
        # 使用 COALESCE 双单列索引点查替代跨列 OR 与 RIGHT(kyc_msisdn, 9)，避免大表全表扫描
        "online_sql": (
            "SELECT rdp.* FROM radar_dt_phill_customer_202411 AS rdp "
            "WHERE rdp.id = COALESCE("
            "(SELECT r1.id FROM radar_dt_phill_customer_202411 AS r1 "
            "WHERE r1.kyc_msisdn = CONCAT('256', RIGHT(:user_phone, 9)) "
            "ORDER BY r1.date_key DESC, r1.id DESC LIMIT 1), "
            "(SELECT r2.id FROM radar_dt_phill_customer_202411 AS r2 "
            "WHERE r2.kyc_id_num = :nin_number "
            "ORDER BY r2.date_key DESC, r2.id DESC LIMIT 1)"
            ") LIMIT 1"
        ),
    },
    "netease_device": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 8,
        "countries": {"NG", "UG"},
        "tables": ["netease_device_risk_check_result"],
        "canonical_columns": [
            "netease_device_risk_check_result.mem_total",
            "netease_device_risk_check_result.sd_total",
            "netease_device_risk_check_result.screen_bright",
            "netease_device_risk_check_result.screen_info",
            "netease_device_risk_check_result.os_version",
            "netease_device_risk_check_result.up_time",
            "netease_device_risk_check_result.boot_count",
            "netease_device_risk_check_result.network_type",
        ],
        "online_sql": (
            "SELECT nd.mem_total, nd.sd_total, nd.screen_bright, nd.screen_info, "
            "nd.os_version, nd.up_time, nd.boot_count, nd.network_type, nd.create_time "
            "FROM netease_device_risk_check_result AS nd "
            "WHERE nd.user_id = :user_id AND nd.create_time < :anchor_time "
            "ORDER BY nd.create_time DESC, nd.id DESC LIMIT 1"
        ),
    },
    "location": {
        "tier": "tier_a_point_lookup",
        "latency_budget_ms": 8,
        "countries": {"NG", "UG"},
        "tables": ["user_location_record"],
        "canonical_columns": [
            "user_location_record.h3_index",
            "user_location_record.locality",
            "user_location_record.admin_area",
            "user_location_record.create_time",
        ],
        "online_sql": (
            "SELECT COUNT(DISTINCT ulr.h3_index) AS d7_loc_distinct_h3_cnt, "
            "COUNT(DISTINCT ulr.locality) AS d7_loc_distinct_city_cnt "
            "FROM user_location_record AS ulr "
            "WHERE ulr.user_id = :user_id "
            "AND ulr.create_time >= DATE_SUB(:anchor_time, INTERVAL 30 DAY) "
            "AND ulr.create_time < :anchor_time"
        ),
    },
    "mono": {
        "tier": "tier_b_preaggregated_snapshot",
        "latency_budget_ms": 5,
        "countries": {"NG"},
        "tables": ["user_mono_account", "user_bank_statement_transaction", "user_mono_feature_snapshot"],
        "canonical_columns": [
            "user_mono_account.mono_account_id",
            "user_mono_account.balance_amount",
            "user_mono_account.create_time",
            "user_bank_statement_transaction.tx_type",
            "user_bank_statement_transaction.amount",
            "user_bank_statement_transaction.balance",
            "user_bank_statement_transaction.narration",
            "user_bank_statement_transaction.tx_time",
            "user_mono_feature_snapshot.mono_net_cashflow_30d",
        ],
        "online_sql": (
            "SELECT snap.* FROM user_mono_feature_snapshot AS snap "
            "WHERE snap.tenant_id = :tenant_id AND snap.user_id = :user_id "
            "AND snap.snapshot_time < :anchor_time ORDER BY snap.snapshot_time DESC LIMIT 1"
        ),
    },
}

_MONO_SNAPSHOT_DDL = """-- Idempotent Tier-B Async Snapshot Table for NG Mono Open Banking Features
-- Strictly restricted to NG tenants (country = 'NG'); updated asynchronously upon Mono sync callback.
CREATE TABLE IF NOT EXISTS user_mono_feature_snapshot (
    id BIGINT NOT NULL AUTO_INCREMENT COMMENT 'Primary key',
    tenant_id BIGINT NOT NULL COMMENT 'NG Tenant ID',
    user_id BIGINT NOT NULL COMMENT 'User ID',
    bvn_no VARCHAR(32) NOT NULL COMMENT 'Natural person BVN',
    mono_account_id VARCHAR(64) NOT NULL COMMENT 'Mono linked account ID',
    mono_has_authorized TINYINT(1) NOT NULL DEFAULT 1 COMMENT 'Authorization hit flag',
    mono_balance_log DOUBLE NULL COMMENT 'log1p(balance_amount)',
    mono_tx_count_30d INT NULL COMMENT '30d transaction count',
    mono_inflow_30d_sum DECIMAL(18, 2) NULL COMMENT '30d credit sum',
    mono_outflow_30d_sum DECIMAL(18, 2) NULL COMMENT '30d debit sum',
    mono_net_cashflow_30d DECIMAL(18, 2) NULL COMMENT '30d inflow minus outflow',
    mono_credit_debit_ratio_30d DOUBLE NULL COMMENT '30d credit / (debit + 1)',
    mono_min_balance_30d DECIMAL(18, 2) NULL COMMENT '30d minimum statement balance',
    mono_salary_inflow_hit TINYINT(1) NULL COMMENT 'Salary payroll narration hit',
    mono_risk_outflow_cnt_30d INT NULL COMMENT 'Bet/loan repayment narration count',
    mono_auth_lag_hours DOUBLE NULL COMMENT 'Hours from Mono auth to anchor',
    snapshot_time DATETIME NOT NULL COMMENT 'Point-in-Time feature computation timestamp',
    create_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    update_time DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY idx_mono_snap_user_time (tenant_id, user_id, snapshot_time),
    KEY idx_mono_snap_bvn (bvn_no, snapshot_time)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='NG Mono pre-aggregated risk features';
"""


def _resolve_domain_key(domain: str, country: str) -> str:
    if domain in ("kyc_verify", "co_debt"):
        return f"{domain}_{country.lower()}"
    return domain


def _infer_feature_domain(
    feature_names: list[str],
    feature_domain: dict[str, str] | None,
    profile: CardProfile,
) -> dict[str, str]:
    """Ensure every exported feature maps to a valid domain for the profile's country."""
    if feature_domain:
        return dict(feature_domain)

    inferred: dict[str, str] = {}
    for feat in feature_names:
        if profile.country == "NG" and feat.startswith("mono_"):
            inferred[feat] = "mono"
        elif feat.startswith("d1_"):
            inferred[feat] = "netease_device"
        elif feat.startswith("d2_"):
            inferred[feat] = "device_history"
        elif feat.startswith("d3_") or feat.startswith("woe_cat_utm_"):
            inferred[feat] = "attribution"
        elif feat.startswith("d4_"):
            inferred[feat] = "kyc_verify"
        elif feat.startswith("d5_"):
            inferred[feat] = "co_debt"
        elif profile.country == "UG" and (
            feat.startswith(("ug_mom_", "ug_gsm_", "ug_wallet_", "d6_", "woe_cat_wallet_"))
        ):
            inferred[feat] = "ug_wallet"
        elif feat.startswith("d7_"):
            inferred[feat] = "location"
        elif feat.startswith(("ng_cd_", "ug_cd_")):
            inferred[feat] = "co_debt"
        elif feat.startswith(("ng_b_", "ug_b_", "hist_", "prev_")):
            # 历史复借累计与上一笔结清履约特征统一归口 reloan_history 域
            inferred[feat] = "reloan_history"
        elif feat.startswith(("user_reg_", "ui_")):
            # 用户注册账龄与静态基础档案特征按国家归口 kyc_verify_ng / kyc_verify_ug 域
            inferred[feat] = "kyc_verify_ng" if profile.country == "NG" else "kyc_verify_ug"
        elif feat.startswith(("ord_live_", "ug_ord_live_")):
            inferred[feat] = "order_liveness"
        elif feat.startswith(("kyc_ng_", "kyc_ug_")):
            inferred[feat] = "kyc_verify"
        elif feat.startswith(("ng_dhist_", "ug_dhist_")):
            inferred[feat] = "device_history"
        elif feat.startswith(("attr_", "ug_attr_")):
            inferred[feat] = "attribution"
        elif feat.startswith(("nd_", "woe_cat_nd_")):
            # 网易易盾设备原生及折内 WoE 类别特征归口 netease_device 域
            inferred[feat] = "netease_device"
        elif feat.startswith("cd_"):
            # 跨租户自然人共债特征归口 co_debt 域（随后按国家映射 co_debt_ng / co_debt_ug）
            inferred[feat] = "co_debt"
        elif feat.startswith("dh_"):
            # 设备与实例变更历史特征归口 device_history 域
            inferred[feat] = "device_history"
        elif profile.country == "NG" and feat.startswith("crc_inq_"):
            # NG 征信查询明细特征归口 crc_inq 域（走 idx_report_id 点查）
            inferred[feat] = "crc_inq"
        elif profile.country == "NG" and feat.startswith("cf24_"):
            # NG 征信 24 个月授信明细增量特征归口 crc_cf24 域（走 idx_report_id 点查）
            inferred[feat] = "crc_cf24"
        elif profile.country == "NG":
            inferred[feat] = "crc"
        else:
            inferred[feat] = "device"
    return inferred


def build_online_sql_contract(
    profile: CardProfile,
    feature_names: list[str],
    feature_domain: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Generate two-tier (point-lookup vs pre-aggregated snapshot) online SQL contract."""
    resolved_domains = _infer_feature_domain(feature_names, feature_domain, profile)
    active_domains = list(dict.fromkeys(resolved_domains.values()))

    tier_a: list[dict[str, Any]] = []
    tier_b: list[dict[str, Any]] = []

    for dom in active_domains:
        key = _resolve_domain_key(dom, profile.country)
        spec = _DOMAIN_LINEAGE_MAP.get(key)
        if not spec:
            continue
        if profile.country not in spec["countries"]:
            raise PermissionError(
                f"COUNTRY_ISOLATION_VIOLATION: Domain `{dom}` disallowed for `{profile.country}`."
            )
        dom_feats = [f for f in feature_names if resolved_domains.get(f) == dom]
        entry = {
            "domain": dom,
            "tier": spec["tier"],
            "latency_budget_ms": spec["latency_budget_ms"],
            "tables": list(spec["tables"]),
            "canonical_columns": list(spec["canonical_columns"]),
            "features": dom_feats,
            "online_sql": spec["online_sql"],
        }
        if spec["tier"] == "tier_b_preaggregated_snapshot":
            tier_b.append(entry)
        else:
            tier_a.append(entry)

    needs_mono_ddl = profile.country == "NG" and any(e["domain"] == "mono" for e in tier_b)
    return {
        "card_id": profile.card_id,
        "country": profile.country,
        "anchor_type": profile.anchor_type,
        "tenant_ids": profile.tenant_ids,
        "natural_person_key": profile.natural_person_col,
        "tier_a_point_lookup": tier_a,
        "tier_b_preaggregated_snapshot": tier_b,
        "needs_mono_snapshot_ddl": needs_mono_ddl,
        "mono_snapshot_ddl": _MONO_SNAPSHOT_DDL if needs_mono_ddl else None,
    }


def generate_online_transforms_code(
    profile: CardProfile,
    version: str,
    feature_names: list[str],
    feature_domain: dict[str, str] | None = None,
    woe_maps: dict[str, dict[str, float]] | None = None,
) -> str:
    """Emit zero-dependency pure-Python homologous transforms module for `scorecard-ng`."""
    resolved = _infer_feature_domain(feature_names, feature_domain, profile)
    features_repr = json.dumps(list(feature_names), ensure_ascii=False, indent=4)
    domains_repr = json.dumps(resolved, ensure_ascii=False, indent=4)
    clean_woe_maps = dict(woe_maps or {})
    woe_repr = json.dumps(clean_woe_maps, ensure_ascii=False, indent=4)

    lines = [
        f'"""Homologous pure-Python online feature transforms for {profile.card_id} ({version}).',
        "",
        f"Country: {profile.country} | Anchor: {profile.anchor_type} | Polarity: {profile.candidate_target_polarity}",
        'Auto-generated by scorecard-modeling; zero external modeling framework dependencies."""',
        "",
        "from __future__ import annotations",
        "",
        "import math",
        "from typing import Any",
        "",
        f'CARD_ID = "{profile.card_id}"',
        f'MODEL_VERSION = "{version}"',
        f'COUNTRY = "{profile.country}"',
        f'ANCHOR_TYPE = "{profile.anchor_type}"',
        f"FEATURES: list[str] = {features_repr}",
        f"FEATURE_DOMAINS: dict[str, str] = {domains_repr}",
    ]
    if clean_woe_maps:
        lines.append(f"WOE_MAPS: dict[str, dict[str, float]] = {woe_repr}")
    lines.extend(
        [
            "",
            "",
            "def _to_float_or_nan(val: Any) -> float:",
            "    if val is None:",
            '        return float("nan")',
            "    if isinstance(val, bool):",
            "        return 1.0 if val else 0.0",
            "    if isinstance(val, (int, float)):",
            "        fval = float(val)",
            '        return float("nan") if math.isnan(fval) else fval',
            "    s = str(val).strip()",
            '    if not s or s.lower() in ("nan", "none", "null"):',
            '        return float("nan")',
            "    try:",
            "        return float(s)",
            "    except ValueError:",
            '        return float("nan")',
            "",
        ]
    )

    if clean_woe_maps:
        lines.extend(
            [
                "",
                "def _norm_cat_value(val: Any) -> str:",
                '    """将线上原始类别值归一化为与离线 LoopFoldWoEEncoder 完全一致的查表键。"""',
                "    if val is None:",
                '        return "__MISSING__"',
                "    if isinstance(val, float) and math.isnan(val):",
                '        return "__MISSING__"',
                "    s = str(val).strip()",
                '    if not s or s.lower() in ("nan", "none", "null"):',
                '        return "__MISSING__"',
                "    return s",
                "",
                "",
                "def encode_woe_value(raw_col: str, val: Any) -> float:",
                '    """使用冻结 WoE 字典将离散类别值编码为连续 WoE 数值，未知低频类别回退 __RARE__。"""',
                "    mapping = WOE_MAPS.get(raw_col)",
                "    if not mapping:",
                "        return _to_float_or_nan(val)",
                "    key = _norm_cat_value(val)",
                '    if key == "__MISSING__":',
                '        return float(mapping.get("__MISSING__", 0.0))',
                '    return float(mapping.get(key, mapping.get("__RARE__", 0.0)))',
                "",
                "",
                "def prepare_feature_vector(feature_map: dict[str, Any]) -> list[float]:",
                '    """提取按 FEATURES 顺序排列的浮点特征向量；支持直接传入 woe_cat_* 数值或原始类别键自动编码。"""',
                "    vec: list[float] = []",
                "    for col in FEATURES:",
                "        if col in feature_map:",
                "            raw_val = feature_map.get(col)",
                '            if col.startswith("woe_") and col[4:] in WOE_MAPS and not isinstance(raw_val, (int, float)):',
                "                vec.append(encode_woe_value(col[4:], raw_val))",
                "            else:",
                "                vec.append(_to_float_or_nan(raw_val))",
                "            continue",
                '        if col.startswith("woe_") and col[4:] in WOE_MAPS:',
                "            raw_col = col[4:]",
                '            alt_col = raw_col[4:] if raw_col.startswith("cat_") else raw_col',
                "            if raw_col in feature_map:",
                "                vec.append(encode_woe_value(raw_col, feature_map.get(raw_col)))",
                "            elif alt_col in feature_map:",
                "                vec.append(encode_woe_value(raw_col, feature_map.get(alt_col)))",
                "            else:",
                "                vec.append(encode_woe_value(raw_col, None))",
                "        else:",
                '            vec.append(float("nan"))',
                "    return vec",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "def prepare_feature_vector(feature_map: dict[str, Any]) -> list[float]:",
                '    """Extract ordered float vector matching model_meta.json FEATURES for PurePythonTreePredictor."""',
                "    return [_to_float_or_nan(feature_map.get(col)) for col in FEATURES]",
                "",
            ]
        )

    if profile.country == "UG":
        lines.extend(
            [
                "",
                "def compute_ug_wallet_online(row: dict[str, Any]) -> dict[str, float]:",
                '    """Compute Uganda mobile wallet velocities matching ug_wallet_panel primitive."""',
                '    dep_1m = _to_float_or_nan(row.get("mom_deposit_amt_1m"))',
                '    dep_3m = _to_float_or_nan(row.get("mom_deposit_amt_3m"))',
                '    dep_6m = _to_float_or_nan(row.get("mom_deposit_amt_6m"))',
                '    wdr_3m = _to_float_or_nan(row.get("mom_withdrawal_amt_3m"))',
                '    p2p_send_3m = _to_float_or_nan(row.get("mom_p2p_send_amt_3m"))',
                '    p2p_recv_3m = _to_float_or_nan(row.get("mom_p2p_received_amt_3m"))',
                '    bill_3m = _to_float_or_nan(row.get("mom_bill_payment_amt_3m"))',
                '    act_1m = _to_float_or_nan(row.get("gsm_active_days_qty_1m"))',
                '    act_3m = _to_float_or_nan(row.get("gsm_active_days_qty_3m"))',
                '    nta_3m = _to_float_or_nan(row.get("gsm_nta_amt_3m"))',
                '    blk_3m = _to_float_or_nan(row.get("gsm_times_blocked_po_qty_3m"))',
                "    return {",
                '        "ug_mom_deposit_velocity_1m_3m": dep_1m / ((dep_3m / 3.0) + 1.0),',
                '        "ug_mom_deposit_trend_3m_6m": dep_3m / ((dep_6m / 2.0) + 1.0),',
                '        "ug_mom_withdrawal_deposit_ratio_3m": wdr_3m / (dep_3m + 1.0),',
                '        "ug_mom_net_inflow_3m": dep_3m - wdr_3m,',
                '        "ug_mom_p2p_net_ratio_3m": (p2p_recv_3m - p2p_send_3m) / (p2p_recv_3m + p2p_send_3m + 1.0),',
                '        "ug_mom_bill_payment_share_3m": bill_3m / (wdr_3m + 1.0),',
                '        "ug_gsm_active_ratio_1m": min(1.0, max(0.0, act_1m / 30.0)) if not math.isnan(act_1m) else float("nan"),',
                '        "ug_gsm_blocked_po_3m": blk_3m,',
                '        "ug_gsm_nta_per_active_day_3m": nta_3m / (act_3m + 1.0),',
                '        "ug_wallet_has_record": 0.0 if (math.isnan(dep_3m) and math.isnan(act_3m)) else 1.0,',
                "    }",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "def compute_mono_snapshot_online(snapshot_row: dict[str, Any] | None) -> dict[str, float]:",
                '    """Map Tier-B user_mono_feature_snapshot row into scoring dict (NG ONLY)."""',
                "    if not snapshot_row:",
                '        return {"mono_has_authorized": 0.0}',
                "    out: dict[str, float] = {",
                '        "mono_has_authorized": _to_float_or_nan(snapshot_row.get("mono_has_authorized", 1.0)),',
                "    }",
                "    for col in FEATURES:",
                '        if col.startswith("mono_") and col != "mono_has_authorized":',
                "            out[col] = _to_float_or_nan(snapshot_row.get(col))",
                "    return out",
                "",
            ]
        )

    return "\n".join(lines)


def build_canary_routing_patch(
    profile: CardProfile,
    version: str,
    canary_ratio: int = 20,
) -> dict[str, Any]:
    """Build deterministic canary routing patch compatible with scorecard-ng hash router."""
    if not (0 <= canary_ratio <= 100):
        raise ValueError(f"canary_ratio must be in [0, 100], got {canary_ratio}")

    champion_ver = str(profile.raw["champion"]["version"])
    scene = profile.routing_scene
    salt = f"{profile.card_id}_salt_2026"
    routing_key = (
        "user_id"
        if profile.is_new == 0
        else ("bvn_no" if profile.country == "NG" else "id_card")
    )

    stage_1_shadow = [{"model": champion_ver, "ratio": 100, "shadow_challenger": version}]
    stage_2_canary = [
        {"model": champion_ver, "ratio": 100 - canary_ratio},
        {"model": version, "ratio": canary_ratio},
    ]
    stage_3_full = [{"model": version, "ratio": 100}]

    if profile.is_new == 0:
        routing_config: dict[str, Any] = {
            "salt": salt,
            "tier_buckets": {
                "tier_1": stage_2_canary,
                "tier_2_3": stage_2_canary,
                "tier_4_plus": stage_2_canary,
            },
        }
    else:
        routing_config = {
            "salt": salt,
            "buckets": stage_2_canary,
        }

    # Verify hash bucket determinism using scorecard-ng's exact calculate_hash_bucket & select_model_from_buckets
    online_mod = load_online_predictor_module(profile.predictor_path)
    calc_bucket = online_mod.calculate_hash_bucket
    pick_model = online_mod.select_model_from_buckets

    challenger_hits = 0
    total_probe = 1000
    tier_arg = "tier_2_3" if profile.is_new == 0 else ""
    for i in range(total_probe):
        key = f"probe_entity_{i:05d}"
        b = calc_bucket(key, salt, tier=tier_arg)
        chosen = pick_model(b, stage_2_canary, champion_ver)
        if chosen == version:
            challenger_hits += 1

    observed_ratio = round(challenger_hits / total_probe * 100.0, 2)
    return {
        "card_id": profile.card_id,
        "country": profile.country,
        "anchor_type": profile.anchor_type,
        "tenant_ids": profile.tenant_ids,
        "is_new": profile.is_new,
        "routing_scene": scene,
        "routing_key": routing_key,
        "champion_version": champion_ver,
        "challenger_version": version,
        "canary_ratio_target_pct": canary_ratio,
        "rollout_stages": {
            "stage_1_shadow": stage_1_shadow,
            "stage_2_canary": stage_2_canary,
            "stage_3_full_100pct": stage_3_full,
        },
        "traffic_experiment_config_patch": {scene: routing_config},
        "hash_distribution_verification": {
            "probe_sample_count": total_probe,
            "observed_challenger_pct": observed_ratio,
            "deterministic_bucket_ok": abs(observed_ratio - canary_ratio) <= 5.0 or canary_ratio in (0, 100),
        },
    }


def generate_lineage_delta_markdown(
    profile: CardProfile,
    version: str,
    feature_names: list[str],
    feature_domain: dict[str, str] | None = None,
) -> str:
    """Generate `<table_name>.<column_name>` lineage Markdown patch for specs/lineage/feature-data-dictionary.md."""
    resolved = _infer_feature_domain(feature_names, feature_domain, profile)
    active_domains = list(dict.fromkeys(resolved.values()))
    consumer = f"scorecard-ng ({version}, {profile.card_id})"

    lines = [
        f"## `{profile.card_id}` (`{version}`) 特征血缘增量清单",
        "",
        f"> 生成时间：`{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}` | 国家：`{profile.country}` | 评分锚点：`{profile.anchor_type}` | 严格使用 `<表名>.<字段名>`。",
        "",
        "| 领域 | 标准库表字段（`<表名>.<字段名>`） | 衍生特征（节选） | 取数层级 | 消费端 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for dom in active_domains:
        key = _resolve_domain_key(dom, profile.country)
        spec = _DOMAIN_LINEAGE_MAP.get(key)
        if not spec:
            continue
        cols_str = " / ".join(f"`{c}`" for c in spec["canonical_columns"][:5])
        dom_feats = [f"`{f}`" for f in feature_names if resolved.get(f) == dom]
        feats_str = ", ".join(dom_feats[:5]) + (" ..." if len(dom_feats) > 5 else "")
        lines.append(f"| **{dom}** | {cols_str} | {feats_str} | `{spec['tier']}` | `{consumer}` |")
    return "\n".join(lines) + "\n"


def _verify_generated_transforms_parity(
    transforms_path: Path,
    meta_path: Path,
    golden_records: list[dict[str, Any]],
    profile: CardProfile,
) -> dict[str, Any]:
    """Dynamically import emitted online_transforms.py and verify vector parity against PurePythonTreePredictor."""
    mod_name = f"_sc_online_transforms_{profile.card_id}"
    spec = importlib.util.spec_from_file_location(mod_name, str(transforms_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load generated online_transforms module: {transforms_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert list(mod.FEATURES) == list(meta["features"])

    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])
    polarity = str(meta.get("target_polarity", profile.candidate_target_polarity))

    max_diff = 0.0
    for rec in golden_records:
        vec = mod.prepare_feature_vector(rec)
        p_raw, _, _ = pure_tree.predict_proba(vec)
        p_bad = float(1.0 - p_raw) if polarity == "good_is_1" else float(p_raw)
        expected = float(rec["__expected_p_bad__"])
        max_diff = max(max_diff, abs(p_bad - expected))

    return {
        "passed": max_diff < 1e-6,
        "sample_count": len(golden_records),
        "max_prob_diff": max_diff,
        "features_count": len(mod.FEATURES),
    }


def export_production_bundle(
    release_dir: Path,
    profile: CardProfile,
    meta_path: Path,
    version: str,
    golden_records: list[dict[str, Any]],
    feature_names: list[str],
    feature_domain: dict[str, str] | None = None,
    canary_ratio: int = 20,
    publish_dir: Path | None = None,
    rulebook_oot: dict[str, Any] | None = None,
    rule_parity_golden: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """写出同源在线变换、SQL 契约、可选 NG Mono DDL、灰度补丁、血缘增量及可选 OOT 规则书产物。"""
    release_dir.mkdir(parents=True, exist_ok=True)
    resolved = _infer_feature_domain(feature_names, feature_domain, profile)
    meta_payload = json.loads(Path(meta_path).read_text(encoding="utf-8")) if Path(meta_path).exists() else {}
    woe_maps = meta_payload.get("woe_maps") if isinstance(meta_payload, dict) else None

    sql_contract = build_online_sql_contract(profile, feature_names, resolved)
    transforms_src = generate_online_transforms_code(
        profile,
        version,
        feature_names,
        resolved,
        woe_maps=woe_maps,
    )
    canary_patch = build_canary_routing_patch(profile, version, canary_ratio=canary_ratio)
    lineage_md = generate_lineage_delta_markdown(profile, version, feature_names, resolved)

    transforms_path = release_dir / "online_transforms.py"
    transforms_path.write_text(transforms_src, encoding="utf-8")

    sql_json_path = release_dir / "online_sql_contract.json"
    sql_json_path.write_text(json.dumps(sql_contract, ensure_ascii=False, indent=2), encoding="utf-8")

    sql_md_lines = [
        f"# `{profile.card_id}` (`{version}`) 线上取数 SQL 契约",
        "",
        f"- 国家：`{profile.country}` | 锚点：`{profile.anchor_type}` | 自然人键：`{profile.natural_person_col}`",
        "",
        "## Tier-A 轻量索引点查（线上实时 < 15ms）",
        "",
    ]
    for entry in sql_contract["tier_a_point_lookup"]:
        sql_md_lines.append(f"### `{entry['domain']}` (`<= {entry['latency_budget_ms']}ms`)")
        sql_md_lines.append("```sql")
        sql_md_lines.append(entry["online_sql"])
        sql_md_lines.append("```")
        sql_md_lines.append("")
    if sql_contract["tier_b_preaggregated_snapshot"]:
        sql_md_lines.append("## Tier-B 异步预聚合快照（回调写入，线上单行点查）")
        sql_md_lines.append("")
        for entry in sql_contract["tier_b_preaggregated_snapshot"]:
            sql_md_lines.append(f"### `{entry['domain']}` (`<= {entry['latency_budget_ms']}ms`)")
            sql_md_lines.append("```sql")
            sql_md_lines.append(entry["online_sql"])
            sql_md_lines.append("```")
            sql_md_lines.append("")

    sql_md_path = release_dir / "online_sql_contract.md"
    sql_md_path.write_text("\n".join(sql_md_lines), encoding="utf-8")

    canary_path = release_dir / "canary_routing_patch.json"
    canary_path.write_text(json.dumps(canary_patch, ensure_ascii=False, indent=2), encoding="utf-8")

    lineage_path = release_dir / "lineage_delta.md"
    lineage_path.write_text(lineage_md, encoding="utf-8")

    ddl_path: Path | None = None
    if sql_contract["needs_mono_snapshot_ddl"] and sql_contract["mono_snapshot_ddl"]:
        ddl_dir = release_dir / "ddl"
        ddl_dir.mkdir(parents=True, exist_ok=True)
        ddl_path = ddl_dir / "user_mono_feature_snapshot.sql"
        ddl_path.write_text(sql_contract["mono_snapshot_ddl"], encoding="utf-8")

    out_meta_path = release_dir / "model_meta.json"
    target_meta = out_meta_path if out_meta_path.exists() else meta_path
    transforms_parity = _verify_generated_transforms_parity(
        transforms_path=transforms_path,
        meta_path=target_meta,
        golden_records=golden_records,
        profile=profile,
    )

    artifacts: dict[str, str | None] = {
        "online_transforms": str(transforms_path),
        "online_sql_contract_json": str(sql_json_path),
        "online_sql_contract_md": str(sql_md_path),
        "canary_routing_patch": str(canary_path),
        "lineage_delta": str(lineage_path),
        "mono_snapshot_ddl": str(ddl_path) if ddl_path else None,
    }

    # 可选导出声明式 OOT 规则书与规则 Parity 金标准样本（不传时 100% 保持原产物结构）
    rulebook_oot_path: Path | None = None
    rule_parity_golden_path: Path | None = None
    if rulebook_oot is not None:
        rb_payload = rulebook_oot.to_dict() if hasattr(rulebook_oot, "to_dict") else rulebook_oot
        rulebook_oot_path = release_dir / "rulebook_oot.json"
        rulebook_oot_path.write_text(
            json.dumps(rb_payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        artifacts["rulebook_oot"] = str(rulebook_oot_path)

    if rule_parity_golden is not None:
        rule_parity_golden_path = release_dir / "rule_parity_golden.json"
        rule_parity_golden_path.write_text(
            json.dumps(rule_parity_golden, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        artifacts["rule_parity_golden"] = str(rule_parity_golden_path)

    if publish_dir is not None:
        publish_dir.mkdir(parents=True, exist_ok=True)
        for src in (
            transforms_path,
            sql_json_path,
            sql_md_path,
            canary_path,
            lineage_path,
        ):
            shutil.copy2(src, publish_dir / src.name)
        if rulebook_oot_path is not None:
            shutil.copy2(rulebook_oot_path, publish_dir / rulebook_oot_path.name)
        if rule_parity_golden_path is not None:
            shutil.copy2(rule_parity_golden_path, publish_dir / rule_parity_golden_path.name)
        if ddl_path is not None:
            pub_ddl_dir = publish_dir / "ddl"
            pub_ddl_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ddl_path, pub_ddl_dir / ddl_path.name)

    result: dict[str, Any] = {
        "bundle_artifacts": artifacts,
        "online_transforms_parity": transforms_parity,
        "canary_verification": canary_patch["hash_distribution_verification"],
    }
    if rulebook_oot_path is not None:
        result["rulebook_oot_path"] = str(rulebook_oot_path)
    if rule_parity_golden_path is not None:
        result["rule_parity_golden_path"] = str(rule_parity_golden_path)
    return result
