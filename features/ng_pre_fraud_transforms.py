"""NG Tenant 9 (E4moni) First-Loan Pre-CRC Anti-Fraud V1 feature transforms.

Strict Anti-Leakage & PIT Rules:
1. All raw source columns are explicitly allowlisted from immutable pre-credit records
   strictly `< min(first_credit_time, order_apply.create_time)`.
2. FORBIDDEN tables/columns are never read even if present in cached Parquets:
   - NO `user_phone_device.*` (`upd_*` — in-place UPDATE overwritten by future reloans)
   - NO `user_extra.last_login_*`
   - NO `user_info.modify_count`, `selfie_status`, `pic_status`, `*_review_status`
   - NO `rcp_crc_*`, `rcp_fcr_*`, `user_mono_*`, `user_liveness_log`, `face_compare_record`
3. Every stateless feature in `build_ng_pre_fraud_feature_frame` is computed strictly per-order
   (zero cross-row aggregation/scaling), guaranteeing bitwise invariance in Gate 2 sentinel tests.
4. All categorical frequency collapsing (`min_count`) and smoothed WoE mappings are fitted
   strictly inside each training fold via `PreFraudFoldWoEEncoder`.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd


# Raw column allowlists per domain (explicit safeguard against reading tainted columns from cache)
D1_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "nd_id",
    "nd_create_time",
    "nd_risk_level",
    "nd_hit_infos",
    "nd_sdk_ip",
    "nd_screen_info",
    "nd_boot_count",
    "nd_charge_state",
    "nd_screen_bright",
    "nd_check_adb",
    "nd_up_time",
    "nd_os_version",
    "nd_lock_time",
    "nd_phone_brand",
    "nd_model",
    "nd_network_type",
    "nd_battery_level",
    "nd_sd_total",
    "nd_mem_total",
)

D2_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "device_swap_cnt",
    "app_reinstall_cnt",
    "last_device_swap_time",
)

D3_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "click_timestamp",
    "install_timestamp",
    "decision_seconds",
    "gad_source",
    "user_reg_time",
)

D4_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "kyc_first_name",
    "kyc_middle_name",
    "kyc_sur_name",
    "tp_first_name",
    "tp_middle_name",
    "tp_sur_name",
    "kyc_birthday",
    "kyc_gender",
    "kyc_phone",
    "kyc_bvn_phone",
    "kyc_email",
    "ui_loan_amount",
    "ui_monthly_income",
    "uli_loan_amount",
    "uli_monthly_income",
    "bvn_first_name",
    "bvn_middle_name",
    "bvn_last_name",
    "bvn_dob",
    "bvn_sex",
    "bvn_radar_phone",
    "bvn_radar_phone2",
    "bvn_info_create_time",
    "bvn_modify_attempt_cnt",
    "bvn_modify_distinct_bvn_cnt",
)

D5_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "anchor_time",
    "hist_order_id",
    "hist_tenant_id",
    "hist_create_time",
    "hist_loan_time",
    "hist_first_must_refund_time",
    "pit_has_settled_repay",
    "repay_status",
)

D6_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "loc_create_time",
    "locality",
    "admin_area",
    "gps_accuracy_meters",
)


WOE_CAT_COLS: list[str] = [
    "cat_admin_area",
    "cat_telco_prefix",
    "cat_nd_phone_brand",
    "cat_nd_model",
    "cat_nd_network_type",
    "cat_nd_os_major",
    "cat_email_domain",
    "cat_nd_sdk_ip24",
]


FEATURE_CN_NAMES: dict[str, str] = {
    # Round 0 Base Clean Pool - D4
    "d4_is_male": "是否男性(KYC)",
    "d4_age_bvn": "年龄(BVN出生日期)",
    "d4_age_kyc": "年龄(KYC填写)",
    "d4_req_loan_amount": "申请借款金额",
    "d4_monthly_income": "申报月收入",
    "d4_loan_to_income_ratio": "申贷金额/月收入比",
    "d4_income_is_round_100k": "月收入是否10万整数倍",
    "d4_name_jacc_rbi": "KYC与BVN姓名Jaccard相似度",
    "d4_email_name_overlap": "邮箱前缀是否包含本人姓名",
    "d4_email_digit_ratio": "邮箱前缀数字占比",
    "d4_phone_reg_eq_bvnphone": "注册手机与BVN手机一致",
    "d4_phone_reg_eq_radar": "注册手机命中Radar BVN手机",
    "d4_bvn_modify_attempt_cnt": "贷前BVN修改尝试次数",
    "d4_bvn_modify_distinct_bvn_cnt": "贷前尝试不同BVN个数",
    # Round 0 Base Clean Pool - D1_nd
    "d1_has_netease": "是否有NetEase设备指纹",
    "d1_nd_risk_level": "NetEase设备风险等级",
    "d1_nd_boot_count": "设备启动次数",
    "d1_nd_charge_state": "设备充电状态",
    "d1_nd_screen_bright": "屏幕亮度",
    "d1_nd_check_adb": "是否开启ADB调试",
    "d1_nd_battery_level": "设备电池电量",
    "d1_nd_up_time_hours": "设备本次开机时长(小时)",
    "d1_nd_lock_time_hours": "设备锁屏累计时长(小时)",
    "d1_nd_lock_to_up_ratio": "锁屏时长/开机时长比",
    "d1_nd_mem_total_mb": "设备总内存(MB)",
    "d1_nd_sd_total_mb": "设备总存储(MB)",
    "d1_nd_os_major": "Android系统主版本号",
    "d1_nd_is_wifi": "是否Wi-Fi网络环境",
    "d1_nd_hit_root": "NetEase命中ROOT标记",
    "d1_nd_hit_dev_mode": "NetEase命中开发者模式",
    "d1_nd_hit_old_dev": "NetEase命中老旧设备",
    # Round 0 Base Clean Pool - D2 / D3 / D5 / D6
    "d2_device_swap_cnt": "贷前换机记录次数",
    "d2_app_reinstall_cnt": "贷前重装App次数",
    "d2_secs_since_last_swap": "距上次换机秒数",
    "d3_credit_hour": "授信小时(0-23)",
    "d3_is_night_0_5": "是否凌晨0-5点授信",
    "d3_credit_dow": "授信星期几(0-6)",
    "d3_reg_to_credit_sec": "注册至授信耗时(秒)",
    "d3_click_to_install_sec": "广告点击至安装耗时(秒)",
    "d3_has_uia": "是否有安装归因记录",
    "d3_gad_source": "Google广告来源代码",
    "d5_co_prior_order_cnt": "他租户历史申贷总单数",
    "d5_co_settled_cnt": "他租户历史已结清放款数",
    "d5_co_overdue_at_anchor_cnt": "他租户锚点时点在逾单数",
    "d5_co_tenant_200_cnt": "Tenant200历史申贷单数",
    "d6_has_pre_credit_loc": "贷前是否有GPS定位轨迹",
    "d6_loc_distinct_city_cnt": "贷前定位覆盖城市数",
    # Round A: Fold-safe WoE encoded categoricals
    "woe_cat_admin_area": "所属州(AdminArea)WoE",
    "woe_cat_telco_prefix": "手机号前3位运营商号段WoE",
    "woe_cat_nd_phone_brand": "手机品牌WoE",
    "woe_cat_nd_model": "手机型号WoE",
    "woe_cat_nd_network_type": "网络接入类型WoE",
    "woe_cat_nd_os_major": "Android系统版本WoE",
    "woe_cat_email_domain": "邮箱域名WoE",
    "woe_cat_nd_sdk_ip24": "SDK IP /24网段WoE",
    # Round B: NetEase deep parsing & ratios
    "d1_nd_screen_area_mp": "屏幕分辨率面积(百万像素)",
    "d1_nd_screen_aspect": "屏幕高宽比",
    "d1_nd_mem_to_sd_ratio": "内存/存储容量比",
    "d1_nd_boot_per_up_hour": "单位开机小时启动频次",
    "d1_nd_log_up_time_h": "开机时长对数log1p(h)",
    "d1_nd_log_nd_to_credit_sec": "NetEase上报至授信间隔对数",
    "d1_nd_hit_cnt": "NetEase风险项命中个数",
    "d1_nd_risk_flag_sum": "设备风险标志累加和",
    "d1_nd_reg_to_nd_log_sec": "注册至NetEase上报间隔对数",
    # Round C: KYC / Demographics / Financial interactions
    "d4_age_diff_abs": "KYC与BVN年龄差绝对值",
    "d4_is_young_male": "26岁以下年轻男性标志",
    "d4_male_x_small_loan": "男性且小额申贷(<=15k)标志",
    "d4_log_req_loan": "申贷金额对数log1p",
    "d4_log_income": "申报月收入对数log1p",
    "d4_email_local_len": "邮箱前缀长度",
    "d4_name_jacc_tp": "KYC与三方姓名Jaccard相似度",
    "d4_gender_mismatch_bvn": "KYC与BVN性别不一致",
    "d4_bvn_radar_age_log_days": "Radar BVN档案建档天数对数",
    # Round D: D2/D3/D5/D6 refinements
    "d2_log_secs_since_last_swap": "距上次换机秒数对数",
    "d3_log_reg_to_credit_sec": "注册至授信耗时对数",
    "d3_is_rush_credit_10m": "10分钟内极速注册并授信标志",
    "d3_credit_hour_sin": "授信小时正弦编码",
    "d3_credit_hour_cos": "授信小时余弦编码",
    "d5_co_funded_cnt": "他租户历史放款总单数",
    "d5_co_days_since_last_app": "距最近他租户申请天数",
    "d5_co_urgent_unsettled_3d": "近3天他租户未结清申请标志",
    "d5_co_settled_ratio": "他租户放款结清率",
    "d6_loc_city_zero_flag": "有定位轨迹但城市解析为空",
    "d6_gps_acc_mean": "贷前GPS平均定位精度(米)",
    "d6_loc_record_cnt": "贷前GPS定位记录条数",
}


FEATURE_LINEAGE: dict[str, str] = {
    "d4_is_male": "user_info.gender",
    "d4_age_bvn": "radar_bvn_info_v2.dob, order_apply.create_time",
    "d4_age_kyc": "user_info.birthday, order_apply.create_time",
    "d4_req_loan_amount": "user_loan_info.loan_amount, user_info.loan_amount",
    "d4_monthly_income": "user_loan_info.monthly_income, user_info.monthly_income",
    "d4_loan_to_income_ratio": "user_loan_info.loan_amount, user_loan_info.monthly_income",
    "d4_income_is_round_100k": "user_loan_info.monthly_income, user_info.monthly_income",
    "d4_name_jacc_rbi": "user_info.first_name, user_info.middle_name, user_info.sur_name, radar_bvn_info_v2.first_name, radar_bvn_info_v2.last_name",
    "d4_email_name_overlap": "user_info.email, user_info.first_name, radar_bvn_info_v2.first_name",
    "d4_email_digit_ratio": "user_info.email",
    "d4_phone_reg_eq_bvnphone": "user_info.phone, user_info.bvn_phone",
    "d4_phone_reg_eq_radar": "user_info.phone, radar_bvn_info_v2.phone_number, radar_bvn_info_v2.phone_number2",
    "d4_bvn_modify_attempt_cnt": "user_bvn_modify_info.id",
    "d4_bvn_modify_distinct_bvn_cnt": "user_bvn_modify_info.bvn_no",
    "d1_has_netease": "netease_device_risk_check_result.id",
    "d1_nd_risk_level": "netease_device_risk_check_result.risk_level",
    "d1_nd_boot_count": "netease_device_risk_check_result.boot_count",
    "d1_nd_charge_state": "netease_device_risk_check_result.charge_state",
    "d1_nd_screen_bright": "netease_device_risk_check_result.screen_bright",
    "d1_nd_check_adb": "netease_device_risk_check_result.check_adb",
    "d1_nd_battery_level": "netease_device_risk_check_result.battery_level",
    "d1_nd_up_time_hours": "netease_device_risk_check_result.up_time",
    "d1_nd_lock_time_hours": "netease_device_risk_check_result.lock_time",
    "d1_nd_lock_to_up_ratio": "netease_device_risk_check_result.lock_time, netease_device_risk_check_result.up_time",
    "d1_nd_mem_total_mb": "netease_device_risk_check_result.mem_total",
    "d1_nd_sd_total_mb": "netease_device_risk_check_result.sd_total",
    "d1_nd_os_major": "netease_device_risk_check_result.os_version",
    "d1_nd_is_wifi": "netease_device_risk_check_result.network_type",
    "d1_nd_hit_root": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_dev_mode": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_old_dev": "netease_device_risk_check_result.hit_infos",
    "d2_device_swap_cnt": "user_device_update_log.id",
    "d2_app_reinstall_cnt": "user_app_instance_id_update_log.id",
    "d2_secs_since_last_swap": "user_device_update_log.create_time, order_apply.create_time",
    "d3_credit_hour": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_is_night_0_5": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_credit_dow": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_reg_to_credit_sec": "user_info.create_time, rcp_product_credit.create_time",
    "d3_click_to_install_sec": "user_install_attribution.click_timestamp, user_install_attribution.install_timestamp",
    "d3_has_uia": "user_install_attribution.decision_seconds",
    "d3_gad_source": "user_install_attribution.gad_source",
    "d5_co_prior_order_cnt": "order_apply.bvn_no, order_apply.tenant_id, order_apply.create_time",
    "d5_co_settled_cnt": "order_apply.bvn_no, order_repay.status, order_repay.create_time",
    "d5_co_overdue_at_anchor_cnt": "order_apply.bvn_no, order_apply.first_must_refund_time, order_repay.status",
    "d5_co_tenant_200_cnt": "order_apply.bvn_no, order_apply.tenant_id",
    "d6_has_pre_credit_loc": "user_location_record.id",
    "d6_loc_distinct_city_cnt": "user_location_record.locality",
    "woe_cat_admin_area": "user_location_record.admin_area",
    "woe_cat_telco_prefix": "user_info.phone",
    "woe_cat_nd_phone_brand": "netease_device_risk_check_result.phone_brand",
    "woe_cat_nd_model": "netease_device_risk_check_result.model",
    "woe_cat_nd_network_type": "netease_device_risk_check_result.network_type",
    "woe_cat_nd_os_major": "netease_device_risk_check_result.os_version",
    "woe_cat_email_domain": "user_info.email",
    "woe_cat_nd_sdk_ip24": "netease_device_risk_check_result.sdk_ip",
    "d1_nd_screen_area_mp": "netease_device_risk_check_result.screen_info",
    "d1_nd_screen_aspect": "netease_device_risk_check_result.screen_info",
    "d1_nd_mem_to_sd_ratio": "netease_device_risk_check_result.mem_total, netease_device_risk_check_result.sd_total",
    "d1_nd_boot_per_up_hour": "netease_device_risk_check_result.boot_count, netease_device_risk_check_result.up_time",
    "d1_nd_log_up_time_h": "netease_device_risk_check_result.up_time",
    "d1_nd_log_nd_to_credit_sec": "netease_device_risk_check_result.create_time, rcp_product_credit.create_time",
    "d1_nd_hit_cnt": "netease_device_risk_check_result.hit_infos",
    "d1_nd_risk_flag_sum": "netease_device_risk_check_result.hit_infos, netease_device_risk_check_result.check_adb",
    "d1_nd_reg_to_nd_log_sec": "user_info.create_time, netease_device_risk_check_result.create_time",
    "d4_age_diff_abs": "user_info.birthday, radar_bvn_info_v2.dob",
    "d4_is_young_male": "user_info.gender, radar_bvn_info_v2.dob",
    "d4_male_x_small_loan": "user_info.gender, user_loan_info.loan_amount, user_info.loan_amount",
    "d4_log_req_loan": "user_loan_info.loan_amount, user_info.loan_amount",
    "d4_log_income": "user_loan_info.monthly_income, user_info.monthly_income",
    "d4_email_local_len": "user_info.email",
    "d4_name_jacc_tp": "user_info.first_name, user_info.sur_name, user_info.third_party_first_name, user_info.third_party_sur_name",
    "d4_gender_mismatch_bvn": "user_info.gender, radar_bvn_info_v2.sex",
    "d4_bvn_radar_age_log_days": "radar_bvn_info_v2.create_time, order_apply.create_time",
    "d2_log_secs_since_last_swap": "user_device_update_log.create_time, order_apply.create_time",
    "d3_log_reg_to_credit_sec": "user_info.create_time, rcp_product_credit.create_time",
    "d3_is_rush_credit_10m": "user_info.create_time, rcp_product_credit.create_time",
    "d3_credit_hour_sin": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_credit_hour_cos": "rcp_product_credit.create_time, order_apply.create_time",
    "d5_co_funded_cnt": "order_apply.bvn_no, order_apply.loan_time",
    "d5_co_days_since_last_app": "order_apply.bvn_no, order_apply.create_time",
    "d5_co_urgent_unsettled_3d": "order_apply.bvn_no, order_apply.create_time, order_repay.status",
    "d5_co_settled_ratio": "order_apply.bvn_no, order_apply.loan_time, order_repay.status",
    "d6_loc_city_zero_flag": "user_location_record.id, user_location_record.locality",
    "d6_gps_acc_mean": "user_location_record.gps_accuracy_meters",
    "d6_loc_record_cnt": "user_location_record.id",
}


def _select_allowlist(df: pd.DataFrame, allowlist: tuple[str, ...]) -> pd.DataFrame:
    cols = [c for c in allowlist if c in df.columns]
    return df[cols].copy()


def _parse_storage_mb(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().upper().replace(",", "")
    if not s or s in ("NULL", "NONE", "NAN", "-1"):
        return np.nan
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(TB|GB|MB|KB|B|G|M|K)?$", s)
    if not m:
        return np.nan
    num = float(m.group(1))
    unit = m.group(2) or ""
    if unit == "TB":
        return num * 1024.0 * 1024.0
    if unit in ("GB", "G"):
        return num * 1024.0
    if unit in ("MB", "M"):
        return num
    if unit in ("KB", "K"):
        return num / 1024.0
    if unit == "B" or (unit == "" and num > 1_000_000):
        return num / (1024.0 * 1024.0)
    return num


def _parse_screen(val: Any) -> tuple[float, float]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan, np.nan
    s = str(val).strip().lower()
    m = re.search(r"(\d+)\s*[x*×,]\s*(\d+)", s)
    if not m:
        return np.nan, np.nan
    a, b = float(m.group(1)), float(m.group(2))
    if a <= 0 or b <= 0:
        return np.nan, np.nan
    w, h = min(a, b), max(a, b)
    return (w * h) / 1_000_000.0, h / w


def _parse_android_major_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "__MISSING__"
    m = re.search(r"(\d+)", str(val).strip())
    if not m:
        return "__MISSING__"
    v = int(m.group(1))
    return str(v) if 4 <= v <= 20 else "__MISSING__"


def _parse_android_major_num(val: Any) -> float:
    s = _parse_android_major_str(val)
    return np.nan if s == "__MISSING__" else float(s)


def _parse_hit_infos_cnt(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).strip()
    if not s or s.lower() in ("null", "none", "nan"):
        return 0.0
    try:
        parsed = json.loads(s)
        if isinstance(parsed, (list, dict)):
            return float(len(parsed))
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    parts = [p for p in re.split(r"[,;|]", s) if p.strip()]
    return float(len(parts))


def _norm_tokens(parts: list[Any]) -> set[str]:
    joined = " ".join(str(p or "").lower().strip() for p in parts)
    return {t for t in re.split(r"[^a-z0-9]+", joined) if len(t) >= 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return np.nan
    return float(len(a & b) / len(a | b))


def _norm_phone_last9(val: Any) -> str:
    d = re.sub(r"\D+", "", str(val or ""))
    return d[-9:] if len(d) >= 9 else ""


def _extract_telco_prefix(val: Any) -> str:
    d = re.sub(r"\D+", "", str(val or ""))
    if len(d) >= 10:
        return d[-10:-7]
    return "__MISSING__"


def _extract_ip24(val: Any) -> str:
    s = str(val or "").strip()
    parts = s.split(".")
    if len(parts) == 4 and all(p.isdigit() for p in parts[:3]):
        return f"{parts[0]}.{parts[1]}.{parts[2]}"
    return "__MISSING__"


def _clean_cat(val: Any, upper: bool = True) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "__MISSING__"
    s = str(val).strip()
    if not s or s.lower() in ("null", "none", "nan", "unknown"):
        return "__MISSING__"
    return s.upper() if upper else s.lower()


def _parse_age_years(dob_val: Any, anc_ts: Any) -> float:
    if dob_val is None or pd.isna(dob_val) or pd.isna(anc_ts):
        return np.nan
    s = str(dob_val).strip()
    if not s or s.lower() in ("null", "none", "nan"):
        return np.nan
    dt = pd.NaT
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%d/%m/%Y", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = pd.to_datetime(s, format=fmt)
            break
        except (ValueError, TypeError):
            continue
    if pd.isna(dt):
        dt = pd.to_datetime(s, errors="coerce", format="mixed")
    if pd.isna(dt):
        return np.nan
    age = (pd.to_datetime(anc_ts) - dt).total_seconds() / (365.25 * 86400.0)
    return float(age) if 14.0 <= age <= 90.0 else np.nan


def _normalize_gender(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in ("1", "1.0", "m", "male"):
        return "M"
    if s in ("2", "2.0", "f", "female"):
        return "F"
    return ""


def _ts_to_sec(series: pd.Series) -> np.ndarray:
    """将时间序列向量化转为秒级 Unix 时间戳数组（兼容 datetime64[s/ms/us/ns] 与带时区时间），缺失位置为 NaN。"""
    if len(series) == 0:
        return np.empty(0, dtype=np.float64)
    # Step 1: 统一解析为时间序列，并在存在时区时归一到 UTC naive，避免 Epoch 相减报 tz-mismatch
    ts = pd.to_datetime(series, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    # Step 2: 采用分辨率无关的 total_seconds()，彻底规避 Pandas 2.0 Parquet datetime64[us] 下 // 1e9 的千秒偏移 Bug
    epoch = pd.Timestamp("1970-01-01")
    return (ts - epoch).dt.total_seconds().to_numpy(dtype=np.float64, copy=True)


class PreFraudFoldWoEEncoder:
    """Fold-safe smoothed WoE encoder with in-fold rare-category collapsing and JSON export."""

    def __init__(
        self,
        cols: list[str],
        smoothing: float = 25.0,
        min_count: int = 20,
        col_params: dict[str, tuple[float, int]] | None = None,
    ) -> None:
        self.cols = list(cols)
        self.default_smoothing = float(smoothing)
        self.default_min_count = int(min_count)
        self.col_params = dict(col_params or {})
        self._woe_maps: dict[str, dict[str, float]] = {}

    @staticmethod
    def _norm_series(s: pd.Series) -> pd.Series:
        out = s.fillna("__MISSING__").astype(str).str.strip()
        return out.replace({"": "__MISSING__", "nan": "__MISSING__", "None": "__MISSING__", "none": "__MISSING__"})

    def fit(self, df: pd.DataFrame, y: np.ndarray | pd.Series) -> PreFraudFoldWoEEncoder:
        y_arr = np.asarray(y, dtype=np.float64)
        total_bad = float(np.sum(y_arr == 1.0))
        total_good = float(np.sum(y_arr == 0.0))
        if total_bad <= 0.0 or total_good <= 0.0:
            self._woe_maps = {c: {} for c in self.cols}
            return self

        self._woe_maps = {}
        for col in self.cols:
            if col not in df.columns:
                self._woe_maps[col] = {}
                continue
            smoothing, min_cnt = self.col_params.get(col, (self.default_smoothing, self.default_min_count))
            vals = self._norm_series(df[col])
            vc = vals.value_counts()
            frequent = set(vc[vc >= min_cnt].index)
            # Keep __MISSING__ distinct if present; collapse infrequent tokens into __RARE__
            collapsed = vals.where(vals.isin(frequent) | (vals == "__MISSING__"), "__RARE__")

            tmp = pd.DataFrame({"k": collapsed, "y": y_arr})
            grp = tmp.groupby("k", observed=False)["y"].agg(
                cnt="size",
                bad=lambda s: float(np.sum(s == 1.0)),
                good=lambda s: float(np.sum(s == 0.0)),
            )
            col_map: dict[str, float] = {}
            for k, row in grp.iterrows():
                bad_dist = (row["bad"] + 0.5) / (total_bad + 1.0)
                good_dist = (row["good"] + 0.5) / (total_good + 1.0)
                raw_woe = float(np.log(bad_dist / good_dist))
                weight = float(row["cnt"]) / (float(row["cnt"]) + float(smoothing))
                col_map[str(k)] = round(weight * raw_woe, 6)
            self._woe_maps[col] = col_map
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in self.cols:
            feat_name = f"woe_{col}"
            if col not in df.columns:
                out[feat_name] = 0.0
                continue
            mapping = self._woe_maps.get(col, {})
            rare_fallback = float(mapping.get("__RARE__", 0.0))
            vals = self._norm_series(df[col])
            mapped = vals.map(lambda k: mapping.get(k, rare_fallback if k != "__MISSING__" else mapping.get("__MISSING__", 0.0)))
            out[feat_name] = mapped.astype("float64")
        return out

    def fit_transform(self, df: pd.DataFrame, y: np.ndarray | pd.Series) -> pd.DataFrame:
        return self.fit(df, y).transform(df)

    def export_maps(self) -> dict[str, dict[str, float]]:
        return {k: dict(v) for k, v in self._woe_maps.items()}


def build_ng_pre_fraud_feature_frame(
    base: pd.DataFrame,
    d1: pd.DataFrame,
    d2: pd.DataFrame,
    d3: pd.DataFrame,
    d4: pd.DataFrame,
    d5: pd.DataFrame,
    d6: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, list[str]], list[str]]:
    """Build strictly stateless, per-order Pre-CRC anti-fraud candidate features + raw cat_* columns.

    Returns:
        feat_df: DataFrame indexed aligned with `base` containing float64 numeric features + `cat_*` strings.
        round_groups: Dictionary mapping hypothesis round keys (`Round0_Base`, `RoundB1`, ..., `RoundD3`)
            to lists of numeric feature names.
        woe_cat_cols: Ordered list of raw categorical column names (`cat_*`) for fold-safe WoE encoding.
    """
    base_keys = base[["order_id", "anchor_time"]].copy()

    d1_clean = _select_allowlist(d1, D1_ALLOWLIST)
    d2_clean = _select_allowlist(d2, D2_ALLOWLIST)
    d3_clean = _select_allowlist(d3, D3_ALLOWLIST)
    d4_clean = _select_allowlist(d4, D4_ALLOWLIST)
    d5_clean = _select_allowlist(d5, D5_ALLOWLIST)
    d6_clean = _select_allowlist(d6, D6_ALLOWLIST)

    m1 = base_keys.merge(d1_clean, on="order_id", how="left")
    m2 = base_keys.merge(d2_clean, on="order_id", how="left")
    m3 = base_keys.merge(d3_clean, on="order_id", how="left")
    m4 = base_keys.merge(d4_clean, on="order_id", how="left")

    cols: dict[str, Any] = {}
    round_groups: dict[str, list[str]] = {
        "Round0_Base": [],
        "RoundB1_NetEase_Hardware": [],
        "RoundB2_NetEase_Density": [],
        "RoundB3_NetEase_Risk": [],
        "RoundC1_Kyc_DemoInter": [],
        "RoundC2_Kyc_Finance": [],
        "RoundC3_Kyc_CrossVerify": [],
        "RoundD1_Funnel_Swap": [],
        "RoundD2_CoDebt_Refined": [],
        "RoundD3_Location_Refined": [],
    }

    def add_num(grp: str, name: str, arr: Any) -> None:
        s = pd.to_numeric(pd.Series(arr, index=base.index), errors="coerce").astype("float64")
        s = s.replace([np.inf, -np.inf], np.nan)
        cols[name] = s
        round_groups[grp].append(name)

    def add_cat(name: str, arr: Any) -> None:
        cols[name] = pd.Series(arr, index=base.index, dtype="object")

    anc_ts = pd.to_datetime(base["anchor_time"], errors="coerce")
    anc_s = _ts_to_sec(anc_ts)

    # ==================== Round 0 Base: D4 Immutable KYC & Financial ====================
    is_male_vals = [
        1.0 if _normalize_gender(x) == "M" else (0.0 if _normalize_gender(x) == "F" else np.nan)
        for x in m4["kyc_gender"]
    ]
    age_bvn_vals = [_parse_age_years(d, a) for d, a in zip(m4["bvn_dob"], anc_ts)]
    age_kyc_vals = [_parse_age_years(d, a) for d, a in zip(m4["kyc_birthday"], anc_ts)]
    add_num("Round0_Base", "d4_is_male", is_male_vals)
    add_num("Round0_Base", "d4_age_bvn", age_bvn_vals)
    add_num("Round0_Base", "d4_age_kyc", age_kyc_vals)

    loan_amt = pd.to_numeric(m4["uli_loan_amount"], errors="coerce").fillna(
        pd.to_numeric(m4["ui_loan_amount"], errors="coerce")
    )
    inc_amt = pd.to_numeric(m4["uli_monthly_income"], errors="coerce").fillna(
        pd.to_numeric(m4["ui_monthly_income"], errors="coerce")
    )
    lti = (loan_amt / inc_amt.replace(0, np.nan)).clip(lower=0.0, upper=10.0)
    add_num("Round0_Base", "d4_req_loan_amount", loan_amt)
    add_num("Round0_Base", "d4_monthly_income", inc_amt)
    add_num("Round0_Base", "d4_loan_to_income_ratio", lti)
    add_num(
        "Round0_Base",
        "d4_income_is_round_100k",
        np.where(inc_amt > 0, ((inc_amt % 100000) == 0).astype(float), np.nan),
    )
    add_num("Round0_Base", "d4_bvn_modify_attempt_cnt", m4["bvn_modify_attempt_cnt"])
    add_num("Round0_Base", "d4_bvn_modify_distinct_bvn_cnt", m4["bvn_modify_distinct_bvn_cnt"])

    jacc_rbi: list[float] = []
    jacc_tp: list[float] = []
    email_name_ov: list[float] = []
    email_digit: list[float] = []
    email_local_len: list[float] = []
    email_domains: list[str] = []
    p_reg_bvn: list[float] = []
    p_reg_rad: list[float] = []
    gender_mismatch_bvn: list[float] = []

    has_bvn_middle = "bvn_middle_name" in m4.columns
    for i in range(len(base)):
        r = m4.iloc[i]
        kt = _norm_tokens([r.get("kyc_first_name"), r.get("kyc_middle_name"), r.get("kyc_sur_name")])
        tt = _norm_tokens([r.get("tp_first_name"), r.get("tp_middle_name"), r.get("tp_sur_name")])
        rt = _norm_tokens([r.get("bvn_first_name"), r.get("bvn_middle_name") if has_bvn_middle else "", r.get("bvn_last_name")])
        jacc_rbi.append(_jaccard(kt, rt))
        jacc_tp.append(_jaccard(kt, tt))

        kg = _normalize_gender(r.get("kyc_gender"))
        bg = _normalize_gender(r.get("bvn_sex"))
        if kg and bg:
            gender_mismatch_bvn.append(1.0 if kg != bg else 0.0)
        else:
            gender_mismatch_bvn.append(np.nan)

        em = str(r.get("kyc_email") or "").strip().lower()
        if "@" in em:
            loc, dom = em.split("@", 1)
            email_local_len.append(float(len(loc)))
            email_digit.append(sum(ch.isdigit() for ch in loc) / max(len(loc), 1))
            email_name_ov.append(1.0 if any(t in loc for t in (kt | rt) if len(t) >= 3) else 0.0)
            email_domains.append(dom.strip() if dom.strip() else "__MISSING__")
        else:
            email_local_len.append(np.nan)
            email_digit.append(np.nan)
            email_name_ov.append(np.nan)
            email_domains.append("__MISSING__")

        pr = _norm_phone_last9(r.get("kyc_phone"))
        pb = _norm_phone_last9(r.get("kyc_bvn_phone"))
        rset = {x for x in (_norm_phone_last9(r.get("bvn_radar_phone")), _norm_phone_last9(r.get("bvn_radar_phone2"))) if x}
        p_reg_bvn.append(1.0 if (pr and pb and pr == pb) else (0.0 if (pr and pb) else np.nan))
        p_reg_rad.append(1.0 if (pr and rset and pr in rset) else (0.0 if (pr and rset) else np.nan))

    add_num("Round0_Base", "d4_name_jacc_rbi", jacc_rbi)
    add_num("Round0_Base", "d4_email_name_overlap", email_name_ov)
    add_num("Round0_Base", "d4_email_digit_ratio", email_digit)
    add_num("Round0_Base", "d4_phone_reg_eq_bvnphone", p_reg_bvn)
    add_num("Round0_Base", "d4_phone_reg_eq_radar", p_reg_rad)

    # ==================== Round 0 Base: D1 Immutable NetEase ====================
    has_nd = m1["nd_id"].notna().astype(float)
    add_num("Round0_Base", "d1_has_netease", has_nd)
    add_num("Round0_Base", "d1_nd_risk_level", m1["nd_risk_level"])
    nd_boot = pd.to_numeric(m1["nd_boot_count"], errors="coerce")
    add_num("Round0_Base", "d1_nd_boot_count", nd_boot)
    add_num("Round0_Base", "d1_nd_charge_state", m1["nd_charge_state"])
    add_num("Round0_Base", "d1_nd_screen_bright", m1["nd_screen_bright"])
    nd_adb = pd.to_numeric(m1["nd_check_adb"], errors="coerce")
    add_num("Round0_Base", "d1_nd_check_adb", nd_adb)
    add_num("Round0_Base", "d1_nd_battery_level", m1["nd_battery_level"])

    nd_up = pd.to_numeric(m1["nd_up_time"], errors="coerce")
    nd_lk = pd.to_numeric(m1["nd_lock_time"], errors="coerce")
    # 生产库实测 netease_device_risk_check_result.up_time 与 lock_time 原始单位均为秒（非毫秒）
    # up_time: p50=115,920s(约32.2h), max=26,091,987s(约302d)；lock_time: p50=39,867s(约11.1h)
    nd_up_h = nd_up / 3600.0
    nd_lk_h = nd_lk / 3600.0
    add_num("Round0_Base", "d1_nd_up_time_hours", nd_up_h)
    add_num("Round0_Base", "d1_nd_lock_time_hours", nd_lk_h)
    add_num("Round0_Base", "d1_nd_lock_to_up_ratio", nd_lk / nd_up.replace(0, np.nan))

    mem_mb = m1["nd_mem_total"].map(_parse_storage_mb)
    sd_mb = m1["nd_sd_total"].map(_parse_storage_mb)
    add_num("Round0_Base", "d1_nd_mem_total_mb", mem_mb)
    add_num("Round0_Base", "d1_nd_sd_total_mb", sd_mb)
    add_num("Round0_Base", "d1_nd_os_major", m1["nd_os_version"].map(_parse_android_major_num))

    nd_net_num = pd.to_numeric(m1["nd_network_type"], errors="coerce")
    add_num("Round0_Base", "d1_nd_is_wifi", np.where(has_nd == 1.0, (nd_net_num == 1).astype(float), np.nan))

    hit_str = m1["nd_hit_infos"].fillna("").astype(str)
    hit_root = np.where(has_nd == 1.0, hit_str.str.contains("ROOT|Root", regex=True).astype(float), np.nan)
    hit_dev = np.where(has_nd == 1.0, hit_str.str.contains("开发者模式", regex=False).astype(float), np.nan)
    hit_old = np.where(has_nd == 1.0, hit_str.str.contains("老旧设备", regex=False).astype(float), np.nan)
    add_num("Round0_Base", "d1_nd_hit_root", hit_root)
    add_num("Round0_Base", "d1_nd_hit_dev_mode", hit_dev)
    add_num("Round0_Base", "d1_nd_hit_old_dev", hit_old)

    # ==================== Round 0 Base: D2 History Logs ====================
    add_num("Round0_Base", "d2_device_swap_cnt", m2["device_swap_cnt"])
    add_num("Round0_Base", "d2_app_reinstall_cnt", m2["app_reinstall_cnt"])
    swap_s = _ts_to_sec(m2["last_device_swap_time"])
    swap_gap = np.where(np.isfinite(swap_s) & (anc_s >= swap_s), anc_s - swap_s, np.nan)
    add_num("Round0_Base", "d2_secs_since_last_swap", swap_gap)

    # ==================== Round 0 Base: D3 Attribution & Timing ====================
    credit_hour = anc_ts.dt.hour.to_numpy(dtype=np.float64)
    add_num("Round0_Base", "d3_credit_hour", credit_hour)
    add_num("Round0_Base", "d3_is_night_0_5", ((credit_hour >= 0) & (credit_hour <= 5)).astype(float))
    add_num("Round0_Base", "d3_credit_dow", anc_ts.dt.dayofweek.to_numpy(dtype=np.float64))

    reg_s = _ts_to_sec(m3["user_reg_time"])
    reg_to_credit_sec = np.where(np.isfinite(reg_s) & (reg_s > 0) & (anc_s >= reg_s), anc_s - reg_s, np.nan)
    add_num("Round0_Base", "d3_reg_to_credit_sec", reg_to_credit_sec)

    click_s = pd.to_numeric(m3["click_timestamp"], errors="coerce")
    inst_s = pd.to_numeric(m3["install_timestamp"], errors="coerce")
    add_num(
        "Round0_Base",
        "d3_click_to_install_sec",
        np.where((click_s > 1e9) & (inst_s >= click_s), inst_s - click_s, np.nan),
    )
    add_num("Round0_Base", "d3_has_uia", m3["decision_seconds"].notna().astype(float))
    add_num("Round0_Base", "d3_gad_source", m3["gad_source"])

    # ==================== Round 0 Base & D2: Cross-Tenant Co-Debt ====================
    d5_feats: dict[int, dict[str, float]] = {}
    if len(d5_clean):
        order_id_set = set(base["order_id"].tolist())
        d5_w = d5_clean[d5_clean["order_id"].isin(order_id_set)].copy()
        d5_w["anchor_time"] = pd.to_datetime(d5_w["anchor_time"], errors="coerce")
        d5_w["hist_create_time"] = pd.to_datetime(d5_w["hist_create_time"], errors="coerce")
        d5_w["hist_loan_time"] = pd.to_datetime(d5_w["hist_loan_time"], errors="coerce")
        d5_w["hist_due"] = pd.to_datetime(d5_w["hist_first_must_refund_time"], errors="coerce")
        d5_w = d5_w[d5_w["hist_create_time"] < d5_w["anchor_time"]]
        if "pit_has_settled_repay" not in d5_w.columns:
            if "repay_status" in d5_w.columns:
                d5_w["pit_has_settled_repay"] = (
                    pd.to_numeric(d5_w["repay_status"], errors="coerce").fillna(0).astype(int) == 80
                ).astype(int)
            else:
                d5_w["pit_has_settled_repay"] = 0
            if "hist_order_id" in d5_w.columns and len(d5_w):
                d5_w = (
                    d5_w.sort_values("hist_create_time", kind="mergesort")
                    .groupby(["order_id", "hist_order_id"], as_index=False, sort=False)
                    .agg(
                        anchor_time=("anchor_time", "first"),
                        hist_tenant_id=("hist_tenant_id", "first"),
                        hist_create_time=("hist_create_time", "first"),
                        hist_loan_time=("hist_loan_time", "first"),
                        hist_first_must_refund_time=("hist_first_must_refund_time", "first"),
                        pit_has_settled_repay=("pit_has_settled_repay", "max"),
                    )
                )

        for oid, grp in d5_w.groupby("order_id", sort=False):
            funded = grp[grp["hist_loan_time"].notna()]
            settled = funded[funded["pit_has_settled_repay"] == 1]
            unsettled = funded[funded["pit_has_settled_repay"] == 0]
            od_anc = unsettled[unsettled["hist_due"].notna() & (unsettled["hist_due"] < unsettled["anchor_time"])]
            days_last = float((grp["anchor_time"] - grp["hist_create_time"]).dt.total_seconds().min() / 86400.0)
            urgent_3d = 1.0 if (days_last <= 3.0 and len(settled) == 0) else 0.0
            d5_feats[int(oid)] = {
                "d5_co_prior_order_cnt": float(len(grp)),
                "d5_co_settled_cnt": float(len(settled)),
                "d5_co_overdue_at_anchor_cnt": float(len(od_anc)),
                "d5_co_tenant_200_cnt": float((grp["hist_tenant_id"] == 200).sum()),
                "d5_co_funded_cnt": float(len(funded)),
                "d5_co_days_since_last_app": days_last,
                "d5_co_urgent_unsettled_3d": urgent_3d,
                "d5_co_settled_ratio": float(len(settled) / (len(funded) + 1.0)),
            }

    for cn in ("d5_co_prior_order_cnt", "d5_co_settled_cnt", "d5_co_overdue_at_anchor_cnt", "d5_co_tenant_200_cnt"):
        add_num("Round0_Base", cn, [d5_feats.get(int(oid), {}).get(cn, 0.0) for oid in base["order_id"]])

    # ==================== Round 0 Base & D3: Pre-Credit Location ====================
    d6_agg_map: dict[int, dict[str, Any]] = {}
    if len(d6_clean):
        order_id_set = set(base["order_id"].tolist())
        d6_w = d6_clean[d6_clean["order_id"].isin(order_id_set)].copy()
        if len(d6_w):
            d6_w["loc_create_time"] = pd.to_datetime(d6_w["loc_create_time"], errors="coerce")
            d6_w = d6_w.sort_values(["order_id", "loc_create_time"], kind="mergesort")
            agg6 = d6_w.groupby("order_id", as_index=True).agg(
                loc_cnt=("order_id", "size"),
                city_cnt=("locality", "nunique"),
                admin_area=("admin_area", "last"),
                gps_acc_mean=("gps_accuracy_meters", "mean"),
            )
            d6_agg_map = agg6.to_dict(orient="index")

    has_loc_arr = [1.0 if int(oid) in d6_agg_map else 0.0 for oid in base["order_id"]]
    city_cnt_arr = [float(d6_agg_map[int(oid)]["city_cnt"]) if int(oid) in d6_agg_map else np.nan for oid in base["order_id"]]
    gps_acc_arr = [
        float(d6_agg_map[int(oid)]["gps_acc_mean"]) if (int(oid) in d6_agg_map and pd.notna(d6_agg_map[int(oid)]["gps_acc_mean"])) else np.nan
        for oid in base["order_id"]
    ]
    admin_area_arr = [_clean_cat(d6_agg_map[int(oid)]["admin_area"], upper=True) if int(oid) in d6_agg_map else "__MISSING__" for oid in base["order_id"]]

    add_num("Round0_Base", "d6_has_pre_credit_loc", has_loc_arr)
    add_num("Round0_Base", "d6_loc_distinct_city_cnt", city_cnt_arr)

    # ==================== Round A: Raw Categorical Strings for Fold-Safe WoE ====================
    add_cat("cat_admin_area", admin_area_arr)
    add_cat("cat_telco_prefix", m4["kyc_phone"].map(_extract_telco_prefix))
    add_cat("cat_nd_phone_brand", m1["nd_phone_brand"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_nd_model", m1["nd_model"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat(
        "cat_nd_network_type",
        [str(int(v)) if pd.notna(v) else "__MISSING__" for v in nd_net_num],
    )
    add_cat("cat_nd_os_major", m1["nd_os_version"].map(_parse_android_major_str))
    add_cat("cat_email_domain", email_domains)
    add_cat("cat_nd_sdk_ip24", m1["nd_sdk_ip"].map(_extract_ip24))

    # ==================== Round B: NetEase Deep Parsing & Ratios ====================
    scr_parsed = [_parse_screen(x) for x in m1["nd_screen_info"]]
    add_num("RoundB1_NetEase_Hardware", "d1_nd_screen_area_mp", [x[0] for x in scr_parsed])
    add_num("RoundB1_NetEase_Hardware", "d1_nd_screen_aspect", [x[1] for x in scr_parsed])
    add_num("RoundB1_NetEase_Hardware", "d1_nd_mem_to_sd_ratio", mem_mb / sd_mb.replace(0, np.nan))

    add_num(
        "RoundB2_NetEase_Density",
        "d1_nd_boot_per_up_hour",
        nd_boot / (nd_up_h.clip(lower=0.0) + 1.0),
    )
    add_num(
        "RoundB2_NetEase_Density",
        "d1_nd_log_up_time_h",
        np.log1p(np.clip(nd_up_h, 0.0, None)),
    )
    nd_s = _ts_to_sec(m1["nd_create_time"])
    nd_to_credit = np.where(np.isfinite(nd_s) & (anc_s >= nd_s), anc_s - nd_s, np.nan)
    add_num("RoundB2_NetEase_Density", "d1_nd_log_nd_to_credit_sec", np.log1p(np.clip(nd_to_credit, 0.0, None)))

    hit_cnt = np.where(has_nd == 1.0, m1["nd_hit_infos"].map(_parse_hit_infos_cnt), np.nan)
    adb_flag = np.where(has_nd == 1.0, (nd_adb == 1).astype(float), np.nan)
    risk_sum = np.where(has_nd == 1.0, np.nan_to_num(hit_root, nan=0.0) + np.nan_to_num(hit_dev, nan=0.0) + np.nan_to_num(hit_old, nan=0.0) + np.nan_to_num(adb_flag, nan=0.0), np.nan)
    reg_to_nd = np.where(np.isfinite(nd_s) & np.isfinite(reg_s) & (nd_s >= reg_s), nd_s - reg_s, np.nan)
    add_num("RoundB3_NetEase_Risk", "d1_nd_hit_cnt", hit_cnt)
    add_num("RoundB3_NetEase_Risk", "d1_nd_risk_flag_sum", risk_sum)
    add_num("RoundB3_NetEase_Risk", "d1_nd_reg_to_nd_log_sec", np.log1p(np.clip(reg_to_nd, 0.0, None)))

    # ==================== Round C: KYC / Demographics / Financial ====================
    age_bvn_arr = np.asarray(age_bvn_vals, dtype=np.float64)
    age_kyc_arr = np.asarray(age_kyc_vals, dtype=np.float64)
    is_male_arr = np.asarray(is_male_vals, dtype=np.float64)
    loan_arr = loan_amt.to_numpy(dtype=np.float64)

    add_num("RoundC1_Kyc_DemoInter", "d4_age_diff_abs", np.abs(age_kyc_arr - age_bvn_arr))
    add_num(
        "RoundC1_Kyc_DemoInter",
        "d4_is_young_male",
        np.where(np.isfinite(is_male_arr) & np.isfinite(age_bvn_arr), ((is_male_arr == 1.0) & (age_bvn_arr < 26.0)).astype(float), np.nan),
    )
    add_num(
        "RoundC1_Kyc_DemoInter",
        "d4_male_x_small_loan",
        np.where(np.isfinite(is_male_arr) & np.isfinite(loan_arr), ((is_male_arr == 1.0) & (loan_arr <= 15000.0)).astype(float), np.nan),
    )

    add_num("RoundC2_Kyc_Finance", "d4_log_req_loan", np.log1p(np.clip(loan_amt, 0.0, None)))
    add_num("RoundC2_Kyc_Finance", "d4_log_income", np.log1p(np.clip(inc_amt, 0.0, None)))
    add_num("RoundC2_Kyc_Finance", "d4_email_local_len", email_local_len)

    add_num("RoundC3_Kyc_CrossVerify", "d4_name_jacc_tp", jacc_tp)
    add_num("RoundC3_Kyc_CrossVerify", "d4_gender_mismatch_bvn", gender_mismatch_bvn)
    if "bvn_info_create_time" in m4.columns:
        rbi_s = _ts_to_sec(m4["bvn_info_create_time"])
        rbi_age_d = np.where(np.isfinite(rbi_s) & (anc_s >= rbi_s), (anc_s - rbi_s) / 86400.0, np.nan)
    else:
        rbi_age_d = np.full(len(base), np.nan, dtype=np.float64)
    add_num("RoundC3_Kyc_CrossVerify", "d4_bvn_radar_age_log_days", np.log1p(np.clip(rbi_age_d, 0.0, None)))

    # ==================== Round D: Behavioral, Co-Debt & Location Refinements ====================
    add_num("RoundD1_Funnel_Swap", "d2_log_secs_since_last_swap", np.log1p(np.clip(swap_gap, 0.0, None)))
    add_num("RoundD1_Funnel_Swap", "d3_log_reg_to_credit_sec", np.log1p(np.clip(reg_to_credit_sec, 0.0, None)))
    add_num(
        "RoundD1_Funnel_Swap",
        "d3_is_rush_credit_10m",
        np.where(np.isfinite(reg_to_credit_sec), (reg_to_credit_sec < 600.0).astype(float), np.nan),
    )
    add_num("RoundD1_Funnel_Swap", "d3_credit_hour_sin", np.sin(2.0 * np.pi * credit_hour / 24.0))
    add_num("RoundD1_Funnel_Swap", "d3_credit_hour_cos", np.cos(2.0 * np.pi * credit_hour / 24.0))

    add_num("RoundD2_CoDebt_Refined", "d5_co_funded_cnt", [d5_feats.get(int(oid), {}).get("d5_co_funded_cnt", 0.0) for oid in base["order_id"]])
    add_num(
        "RoundD2_CoDebt_Refined",
        "d5_co_days_since_last_app",
        [d5_feats.get(int(oid), {}).get("d5_co_days_since_last_app", np.nan) for oid in base["order_id"]],
    )
    add_num(
        "RoundD2_CoDebt_Refined",
        "d5_co_urgent_unsettled_3d",
        [d5_feats.get(int(oid), {}).get("d5_co_urgent_unsettled_3d", 0.0) for oid in base["order_id"]],
    )
    add_num(
        "RoundD2_CoDebt_Refined",
        "d5_co_settled_ratio",
        [d5_feats.get(int(oid), {}).get("d5_co_settled_ratio", 0.0) for oid in base["order_id"]],
    )

    city_zero = [
        1.0 if (has_loc == 1.0 and c_cnt == 0.0) else 0.0
        for has_loc, c_cnt in zip(has_loc_arr, city_cnt_arr)
    ]
    add_num("RoundD3_Location_Refined", "d6_loc_city_zero_flag", city_zero)
    add_num("RoundD3_Location_Refined", "d6_gps_acc_mean", gps_acc_arr)
    add_num("RoundD3_Location_Refined", "d6_loc_record_cnt", [float(d6_agg_map[int(oid)]["loc_cnt"]) if int(oid) in d6_agg_map else 0.0 for oid in base["order_id"]])

    feat_df = pd.DataFrame(cols, index=base.index)
    return feat_df, round_groups, list(WOE_CAT_COLS)
