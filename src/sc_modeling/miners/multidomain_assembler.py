"""Unified multi-domain dataset assembler with lineage & Tier metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from features.ng_a_transforms import (
    CANDIDATE_FEATURE_FUNCS,
    FEATURE_CN_NAMES,
    NG_A_BASELINE_20_FEATURES,
    apply_ng_a_features,
)
from sc_modeling.miners.device_json_miner import mine_device_json_features
from sc_modeling.miners.fcr_miner import mine_fcr_features
from sc_modeling.miners.fold_encoders import FoldWoEEncoder
from sc_modeling.miners.location_miner import mine_location_features
from sc_modeling.miners.pit_graph_miner import mine_pit_graph_features

DEVICE_CAT_COLS = ["brand", "os", "keystore_security_level"]

MULTIDOMAIN_FEATURE_METADATA: dict[str, dict[str, Any]] = {
    "feat_inquiry_velocity_1m_to_6m": {
        "name_cn": "近1月查询占近6月比",
        "family": "crc_ext",
        "tier": "Tier-1",
        "lineage": [
            "rcp_crc_risk_control_features.one_month_recent_inquiries",
            "rcp_crc_risk_control_features.six_month_recent_inquiries",
        ],
    },
    "feat_credit_utilization_pressure": {
        "name_cn": "总余额占总授信压力比",
        "family": "crc_ext",
        "tier": "Tier-1",
        "lineage": [
            "rcp_crc_risk_control_features.total_outstanding_balance",
            "rcp_crc_risk_control_features.total_credit_limit",
        ],
    },
    "feat_overdue_amount_to_limit_ratio": {
        "name_cn": "逾期金额占总授信比",
        "family": "crc_ext",
        "tier": "Tier-1",
        "lineage": [
            "rcp_crc_risk_control_features.total_amount_overdue",
            "rcp_crc_risk_control_features.total_credit_limit",
        ],
    },
    "dev_loan_app_cnt": {
        "name_cn": "现金贷App安装数",
        "family": "device_app",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.app_list_json", "device_app_dict.category_l2"],
    },
    "dev_loan_app_7d_cnt": {
        "name_cn": "近7天新装现金贷App数",
        "family": "device_app",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.app_list_json", "device_app_dict.category_l2"],
    },
    "dev_gambling_app_cnt": {
        "name_cn": "博彩App安装数",
        "family": "device_app",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.app_list_json", "device_app_dict.category_l1"],
    },
    "dev_risk_tool_app_cnt": {
        "name_cn": "黑产工具App安装数",
        "family": "device_app",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.app_list_json", "device_app_dict.category_l1"],
    },
    "dev_sideload_ratio": {
        "name_cn": "非商店侧载App占比",
        "family": "device_app",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.app_list_json"],
    },
    "dev_phone_age_days": {
        "name_cn": "设备预估使用天数",
        "family": "device_app",
        "tier": "Tier-2",
        "lineage": ["device_risk_record.first_use_estimate_time", "order_apply.create_time"],
    },
    "dev_gesture_paste_ratio": {
        "name_cn": "手势输入粘贴占比",
        "family": "device_gesture",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.gesture_summary_json"],
    },
    "dev_gesture_virtual_or_unverified_cnt": {
        "name_cn": "虚拟或未验签触控次数",
        "family": "device_gesture",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.gesture_summary_json"],
    },
    "dev_gesture_tap_dur_cv": {
        "name_cn": "点击时长离散系数",
        "family": "device_gesture",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.gesture_summary_json"],
    },
    "dev_gesture_obscured_flag": {
        "name_cn": "悬浮窗遮挡标记",
        "family": "device_gesture",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.gesture_summary_json"],
    },
    "dev_gesture_curvature_avg": {
        "name_cn": "滑动轨迹曲率均值",
        "family": "device_gesture",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.gesture_summary_json"],
    },
    "dev_wifi_scan_cnt": {
        "name_cn": "周边WiFi扫描数",
        "family": "device_env",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.wifi_info_json"],
    },
    "dev_hook_flag_cnt": {
        "name_cn": "Hook特征命中数",
        "family": "device_env",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.hook_flags_json"],
    },
    "dev_missing_sensor_cnt": {
        "name_cn": "缺失关键传感器数",
        "family": "device_env",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.missing_key_sensors_json"],
    },
    "dev_accessibility_cnt": {
        "name_cn": "启用无障碍服务数",
        "family": "device_env",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.enabled_accessibility_services_json"],
    },
    "dev_mock_perm_app_cnt": {
        "name_cn": "模拟定位权限App数",
        "family": "device_env",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.mock_permission_app_list_json"],
    },
    "dev_env_risk_composite_cnt": {
        "name_cn": "设备环境高危信号叠加数",
        "family": "device_env",
        "tier": "Tier-2",
        "lineage": [
            "device_risk_record.is_rooted",
            "device_risk_record.is_emulator",
            "device_risk_record.is_hooked",
            "device_risk_record.is_virtual_app",
            "device_risk_record.is_vpn_active",
            "device_risk_record.is_mock_settings_on",
        ],
    },
    "dev_same_uniq_id_user_cnt_30d": {
        "name_cn": "近30天同设备指纹关联用户数",
        "family": "device_graph",
        "tier": "Tier-2",
        "lineage": ["device_risk_record.user_uniq_id", "order_apply.user_id"],
    },
    "dev_same_wifi_bssid_user_cnt_30d": {
        "name_cn": "近30天同WiFi关联用户数",
        "family": "device_graph",
        "tier": "Tier-2",
        "lineage": ["device_risk_detail.wifi_info_json", "order_apply.user_id"],
    },
    "loc_same_h3_user_cnt_30d": {
        "name_cn": "近30天同H3网格关联用户数",
        "family": "device_graph",
        "tier": "Tier-2",
        "lineage": ["device_risk_record.h3_index", "order_apply.user_id"],
    },
    "fcr_hit_flag": {
        "name_cn": "FCR征信命中标记",
        "family": "fcr",
        "tier": "Tier-2",
        "lineage": ["rcp_fcr_credit_report.id"],
    },
    "fcr_arrear_account_ratio": {
        "name_cn": "FCR逾期账户占比",
        "family": "fcr",
        "tier": "Tier-2",
        "lineage": [
            "rcp_fcr_credit_account_summary.total_account_arrear",
            "rcp_fcr_credit_account_summary.total_accounts",
        ],
    },
    "fcr_arrear_amount_to_debt_ratio": {
        "name_cn": "FCR逾期金额占总债务比",
        "family": "fcr",
        "tier": "Tier-2",
        "lineage": [
            "rcp_fcr_credit_account_summary.amount_arrear",
            "rcp_fcr_credit_account_summary.total_outstanding_debt",
        ],
    },
    "fcr_bad_to_total_account_ratio": {
        "name_cn": "FCR不良账户占比",
        "family": "fcr",
        "tier": "Tier-2",
        "lineage": [
            "rcp_fcr_credit_account_summary.total_account_in_bad_condition",
            "rcp_fcr_credit_account_summary.total_accounts",
        ],
    },
    "fcr_judgement_or_dishonoured_cnt": {
        "name_cn": "FCR判决或拒付次数",
        "family": "fcr",
        "tier": "Tier-2",
        "lineage": [
            "rcp_fcr_credit_account_summary.total_number_of_judgement",
            "rcp_fcr_credit_account_summary.total_number_of_dishonoured",
        ],
    },
    "fcr_guarantor_coverage_ratio": {
        "name_cn": "FCR担保覆盖账户比",
        "family": "fcr",
        "tier": "Tier-2",
        "lineage": [
            "rcp_fcr_guarantor_count.guarantors_secured",
            "rcp_fcr_credit_account_summary.total_accounts",
        ],
    },
    "loc_record_cnt_30d": {
        "name_cn": "近30天定位记录次数",
        "family": "location",
        "tier": "Tier-2",
        "lineage": ["user_location_record.id"],
    },
    "loc_distinct_h3_cnt_30d": {
        "name_cn": "近30天定位H3网格数",
        "family": "location",
        "tier": "Tier-2",
        "lineage": ["user_location_record.h3_index"],
    },
    "loc_distinct_city_cnt_30d": {
        "name_cn": "近30天定位城市变化数",
        "family": "location",
        "tier": "Tier-2",
        "lineage": ["user_location_record.locality"],
    },
    "loc_mock_flag_ratio": {
        "name_cn": "定位模拟伪造比例",
        "family": "location",
        "tier": "Tier-2",
        "lineage": ["user_location_record.mock_location_flag"],
    },
    "loc_avg_accuracy_meters": {
        "name_cn": "定位平均精度(米)",
        "family": "location",
        "tier": "Tier-2",
        "lineage": ["user_location_record.gps_accuracy_meters"],
    },
    "loc_max_grid_distance_meters": {
        "name_cn": "定位最大网格偏移(米)",
        "family": "location",
        "tier": "Tier-2",
        "lineage": ["user_location_record.grid_distance_meters"],
    },
    "dev_brand_woe": {
        "name_cn": "设备品牌WoE编码",
        "family": "device_cat_woe",
        "tier": "Tier-2",
        "lineage": ["device_risk_record.brand"],
    },
    "dev_os_woe": {
        "name_cn": "系统版本WoE编码",
        "family": "device_cat_woe",
        "tier": "Tier-2",
        "lineage": ["device_risk_record.os"],
    },
    "dev_keystore_security_level_woe": {
        "name_cn": "密钥库安全级别WoE编码",
        "family": "device_cat_woe",
        "tier": "Tier-2",
        "lineage": ["device_risk_record.keystore_security_level"],
    },
    "noise_random_col": {
        "name_cn": "随机噪声测试列",
        "family": "noise_probe",
        "tier": "Tier-2",
        "lineage": ["synthetic.noise_random_col"],
    },
}

for _base_f in NG_A_BASELINE_20_FEATURES:
    if _base_f not in MULTIDOMAIN_FEATURE_METADATA:
        MULTIDOMAIN_FEATURE_METADATA[_base_f] = {
            "name_cn": FEATURE_CN_NAMES.get(_base_f, _base_f),
            "family": "baseline_20",
            "tier": "Tier-1",
            "lineage": ["rcp_crc_risk_control_features"],
        }


@dataclass
class MultiDomainBundle:
    """Loaded star-schema DataFrames and pre-computed stateless mined feature pool."""

    spine_df: pd.DataFrame
    stateless_features_df: pd.DataFrame
    graph_inputs_df: pd.DataFrame
    cat_inputs_df: pd.DataFrame
    available_domains: list[str]


def load_multidomain_bundle(
    dataset_dir: Path,
    domains: list[str] | None = None,
) -> MultiDomainBundle:
    """Load `spine.parquet` + domain files and run stateless miners (JSON/FCR/Location/CRC)."""
    spine = pd.read_parquet(dataset_dir / "spine.parquet")
    spine = spine.sort_values("anchor_time", kind="mergesort").reset_index(drop=True)
    target_domains = set(domains or ["crc", "device", "fcr", "location"])
    available: list[str] = []

    stateless_parts: list[pd.DataFrame] = []
    graph_inputs = spine[["order_id", "user_id", "anchor_time"]].copy()
    cat_inputs = pd.DataFrame(index=spine.index)

    # 1. CRC domain (always provides baseline 20 + crc_ext)
    crc_path = dataset_dir / "domain_crc.parquet"
    if crc_path.exists():
        available.append("crc")
        crc_raw = spine[["order_id"]].merge(pd.read_parquet(crc_path), on="order_id", how="left")
        crc_feats = apply_ng_a_features(crc_raw, candidate_names=list(CANDIDATE_FEATURE_FUNCS.keys()))
        stateless_parts.append(crc_feats)
    else:
        raise FileNotFoundError(f"domain_crc.parquet missing in {dataset_dir}")

    # 2. Device domain
    dev_path = dataset_dir / "domain_device.parquet"
    if "device" in target_domains and dev_path.exists():
        available.append("device")
        dev_raw = spine[["order_id"]].merge(pd.read_parquet(dev_path), on="order_id", how="left")
        dict_path = dataset_dir / "device_app_dict.parquet"
        dict_df = pd.read_parquet(dict_path) if dict_path.exists() else None
        dev_mined = mine_device_json_features(dev_raw, spine["anchor_time"], app_dict_df=dict_df)
        if "noise_random_col" in dev_raw.columns:
            dev_mined["noise_random_col"] = pd.to_numeric(dev_raw["noise_random_col"], errors="coerce")

        # Keep graph keys for PIT graph miner
        for gk in ("user_uniq_id", "h3_index"):
            if gk in dev_raw.columns:
                graph_inputs[gk] = dev_raw[gk]
        graph_inputs["dev_wifi_bssid"] = dev_mined["dev_wifi_bssid"]

        # Keep categorical columns for FoldWoEEncoder
        for cc in DEVICE_CAT_COLS:
            if cc in dev_raw.columns:
                cat_inputs[cc] = dev_raw[cc]

        stateless_parts.append(dev_mined.drop(columns=["dev_wifi_bssid"], errors="ignore"))

    # 3. FCR domain
    fcr_path = dataset_dir / "domain_fcr.parquet"
    if "fcr" in target_domains and fcr_path.exists():
        available.append("fcr")
        fcr_raw = spine[["order_id"]].merge(pd.read_parquet(fcr_path), on="order_id", how="left")
        stateless_parts.append(mine_fcr_features(fcr_raw))

    # 4. Location domain (1-to-N)
    loc_path = dataset_dir / "domain_location.parquet"
    if "location" in target_domains and loc_path.exists():
        available.append("location")
        loc_raw = pd.read_parquet(loc_path)
        stateless_parts.append(mine_location_features(spine["order_id"], loc_raw))

    stateless_df = pd.concat(stateless_parts, axis=1)
    return MultiDomainBundle(
        spine_df=spine,
        stateless_features_df=stateless_df,
        graph_inputs_df=graph_inputs,
        cat_inputs_df=cat_inputs,
        available_domains=available,
    )


def build_fold_feature_matrices(
    bundle: MultiDomainBundle,
    train_idx: pd.Index,
    val_idx: pd.Index,
    feature_cols: list[str],
    window_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly leak-free train/val feature matrices including PIT graph & Fold WoE features."""
    x_tr = bundle.stateless_features_df.loc[train_idx].copy()
    x_va = bundle.stateless_features_df.loc[val_idx].copy()

    need_graph = any(c in feature_cols for c in (
        f"dev_same_uniq_id_user_cnt_{window_days}d",
        f"dev_same_wifi_bssid_user_cnt_{window_days}d",
        f"loc_same_h3_user_cnt_{window_days}d",
    ))
    if need_graph:
        g_tr, g_va = mine_pit_graph_features(
            bundle.graph_inputs_df.loc[train_idx],
            bundle.graph_inputs_df.loc[val_idx],
            window_days=window_days,
        )
        x_tr = pd.concat([x_tr, g_tr], axis=1)
        assert g_va is not None
        x_va = pd.concat([x_va, g_va], axis=1)

    need_woe = any(c.endswith("_woe") for c in feature_cols)
    if need_woe and len(bundle.cat_inputs_df.columns) > 0:
        enc = FoldWoEEncoder(cols=[c for c in DEVICE_CAT_COLS if c in bundle.cat_inputs_df.columns])
        y_tr = bundle.spine_df.loc[train_idx, "label_bad"].to_numpy()
        w_tr = enc.fit_transform(bundle.cat_inputs_df.loc[train_idx], y_tr)
        w_va = enc.transform(bundle.cat_inputs_df.loc[val_idx])
        x_tr = pd.concat([x_tr, w_tr], axis=1)
        x_va = pd.concat([x_va, w_va], axis=1)

    return x_tr[feature_cols], x_va[feature_cols]
