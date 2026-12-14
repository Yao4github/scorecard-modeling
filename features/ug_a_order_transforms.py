"""UG 租户 89/90/91（Yeloan）首贷提单审批 A 卡（`ug_a_order`）无状态 PIT 特征变换模块。

职责边界与防泄漏红线：
1. 归属 `scorecard-modeling` 特征工程层，服务 `ug_t89_90_91_a_order_v1.0.0`（anchor=`order_approval`，
   `T_order = order_apply.create_time`，country=`UG`，currency=`UGX`，target=`FPD15+`）。
2. 所有原始列均经各域显式白名单 `*_ALLOWLIST` 裁切后才进入计算，物理隔离以下禁表/禁列：
   - 严禁任何 NG 表与字段（`rcp_crc_*`、`rcp_fcr_*`、`user_mono_*`、`radar_bvn_*`、`bvn_no`）；
   - 严禁任何上游评分回灌列（`user_info.score`、`user_info.is_scored`、`user_extra.credit_score`、`user_extra.risk_score`）；
   - 严禁提单后/全空/停产表（`face_compare_record`、`user_wallet_acgetmsisdnkycinfo`、`device_risk_record`、`device_risk_detail`、`device_app_feature`）；
   - 严禁读入 `user_liveness_log.launch_order_apply_time / receive_order_apply_time / order_apply_end_time / update_time`；
   - 严禁将 `radar_dt_phill_customer_202411` 的任何 MoMo/GSM 连续流水金额或交易笔数送入特征变换，仅用于
     `d6m_has_momo_pit` 盲区切片标志与手机号/NIN/姓名（附性别/生日）三要素交叉核验。
3. 时间分辨率与无状态铁律：
   - 全量时间差一律使用 `(ts1 - ts2).dt.total_seconds()`，严禁 `astype("int64") // 1_000_000_000`；
   - 每个特征严格逐单（per-order）无状态计算，保证 Gate 2 数值+类别双扰动哨兵 `max_diff == 0.0`；
   - 物理单位统一对齐线上 ETL：`mem_total` 原生 Bytes -> MB， `sd_total` 原生 KB -> GB，
     NetEase `up_time / lock_time` 原生秒 -> 小时，缺失设备指纹时图谱特征严格 Fail-Closed 置 `NaN`。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ==================== 各域显式白名单（防误读冗余列或未来列） ====================

SPINE_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "tenant_id",
    "user_id",
    "nin_number",
    "user_phone",
    "anchor_time",
    "product_id",
    "apply_loan_amount",
    "apply_day_interest_rate",
    "apply_device_id",
    "apply_channel_source",
)

D1_ORDER_BEHAVIOR_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "credit_id",
    "credit_limit",
    "credit_basic_rate",
    "credit_day_rate",
    "credit_status",
    "credit_create_time",
    "credit_record_cnt",
    "order_ip_address",
    "order_wifi_address",
    "order_app_name",
    "order_app_package",
    "prior_in_tenant_apply_cnt",
    "prior_in_tenant_apply_30d_cnt",
    "last_prior_apply_time",
)

D2_LWC_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "liveness_attempt_cnt",
    "liveness_fail_cnt",
    "liveness_cancel_cnt",
    "liveness_succ_cnt",
    "first_liveness_start_time",
    "latest_liveness_start_time",
    "latest_liveness_succ_time",
    "latest_succ_dur_sec",
    "wallet_cnt",
    "first_wallet_bind_time",
    "latest_wallet_bind_time",
    "wallet_account_no",
    "wallet_network",
    "wallet_holder_name",
    "wallet_state",
    "ec_cnt",
    "ec_distinct_phone_cnt",
    "ec_has_family_cnt",
    "first_ec_create_time",
    "latest_ec_create_time",
)

# 静态 MoMo 三要素交叉核验白名单（零连续流水金额/交易笔数列）
D3_MOMO_XV_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "wallet_match_source",
    "momo_date_key",
    "momo_hit_by_msisdn",
    "momo_hit_by_nin",
    "momo_msisdn_kyc_id_num",
    "momo_nin_kyc_msisdn",
    "momo_kyc_first_name",
    "momo_kyc_last_name",
    "momo_kyc_gender",
    "momo_kyc_dob",
)

D4_NETEASE_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "nd_id",
    "nd_create_time",
    "nd_device_id",
    "nd_risk_level",
    "nd_hit_infos",
    "nd_screen_info",
    "nd_app_version",
    "nd_boot_count",
    "nd_charge_state",
    "nd_mac_random",
    "nd_screen_bright",
    "nd_check_adb",
    "nd_up_time",
    "nd_os_version",
    "nd_lock_time",
    "nd_is_fake_cam",
    "nd_phone_brand",
    "nd_has_sim",
    "nd_model",
    "nd_is_share_screen",
    "nd_network_type",
    "nd_battery_level",
    "nd_sd_total",
    "nd_mem_total",
)

D5_DEVICE_GRAPH_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "user_id",
    "nin_number",
    "anchor_time",
    "nd_device_id",
    "other_user_id",
    "other_nd_create_time",
    "other_tenant_id",
    "other_nin_number",
    "other_has_funded",
    "other_has_settled",
    "other_has_overdue",
)

D6_DEVICE_HISTORY_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "device_swap_cnt",
    "device_swap_7d_cnt",
    "device_swap_after_credit_cnt",
    "last_device_swap_time",
    "distinct_swap_new_device_cnt",
    "app_reinstall_cnt",
    "distinct_reinstall_device_cnt",
    "reg_device",
    "reg_wifi_address",
    "reg_ip_address",
    "ue_gaid",
)

D7_KYC_ATTR_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "kyc_first_name",
    "kyc_middle_name",
    "kyc_sur_name",
    "kyc_birthday",
    "kyc_gender",
    "kyc_phone",
    "kyc_email",
    "ui_loan_amount",
    "ui_monthly_income",
    "user_reg_time",
    "register_channel",
    "reg_channel",
    "register_terminal",
    "inviter_user_id",
    "uli_loan_amount",
    "uli_monthly_income",
    "uli_monthly_expenses",
    "uli_employment_type",
    "uli_years_of_employment",
    "uli_industry",
    "gad_source",
    "utm_source",
    "utm_medium",
    "click_timestamp",
    "install_timestamp",
    "decision_seconds",
    "quality_score",
    "is_fraud_suspected",
    "has_gclid",
    "has_gbraid",
    "reg_app_from",
    "reg_app_name",
    "af_channel",
    "af_status",
    "has_appsflyer_id",
)

D8_LOCATION_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "loc_create_time",
    "h3_index",
    "locality",
    "admin_area",
    "gps_accuracy_meters",
    "mock_location_flag",
    "grid_distance_meters",
)

D9_CODEBT_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "anchor_time",
    "hist_order_id",
    "hist_tenant_id",
    "hist_loan_amount",
    "hist_create_time",
    "hist_loan_time",
    "hist_first_must_refund_time",
    "pit_has_settled_repay",
)

WOE_CAT_COLS: list[str] = [
    "cat_wallet_network",
    "cat_order_app_name",
    "cat_telco_prefix",
    "cat_nd_phone_brand",
    "cat_nd_model",
    "cat_nd_network_type",
    "cat_nd_os_major",
    "cat_email_domain",
    "cat_utm_source",
    "cat_reg_app_from",
    "cat_uli_employment_type",
    "cat_uli_industry",
    "cat_admin_area",
]

# ==================== 中文名称与严格点号血缘字典 ====================

FEATURE_CN_NAMES: dict[str, str] = {
    # D1 提单行为与授信转化增量
    "credit_to_order_min": "授信至提单间隔(分钟)",
    "log_credit_to_order_min": "授信至提单间隔对数",
    "credit_to_order_hours": "授信至提单间隔(小时)",
    "credit_limit": "最新有效授信额度(UGX)",
    "credit_basic_rate": "授信基础费率",
    "credit_day_rate": "授信日利率",
    "credit_record_cnt": "截至提单授信记录次数",
    "apply_loan_amount": "当笔申请借款本金(UGX)",
    "apply_day_interest_rate": "当笔申请日利率",
    "apply_to_credit_limit_ratio": "申请本金/授信额度比",
    "order_hour": "当笔提单小时(0-23)",
    "order_is_night": "是否凌晨提单(0-5点)",
    "order_is_afternoon": "是否午后提单(12-17点)",
    "order_dow": "当笔提单星期几(0-6)",
    "order_hour_sin": "提单小时正弦编码",
    "order_hour_cos": "提单小时余弦编码",
    "prior_in_tenant_apply_cnt": "同租户提单前历史申请次数",
    "prior_in_tenant_apply_30d_cnt": "同租户近30天提单前申请次数",
    "hours_since_last_prior_apply": "距同租户上次申请间隔(小时)",
    "order_ip_eq_reg_ip": "提单IP是否与注册IP一致",
    "order_wifi_eq_reg_wifi": "提单WiFi是否与注册WiFi一致",
    "order_dev_eq_reg_dev": "提单设备是否与注册设备一致",
    # D2 活体、钱包与联系人
    "liveness_attempt_cnt": "提单前活体检测总次数",
    "liveness_fail_cnt": "提单前活体检测失败次数",
    "liveness_cancel_cnt": "提单前活体检测取消次数",
    "liveness_fail_or_cancel_cnt": "提单前活体失败或取消总次数",
    "liveness_succ_cnt": "提单前活体检测成功次数",
    "liveness_fail_rate": "提单前活体失败取消率",
    "liveness_succ_dur_sec": "最近一次活体成功耗时(秒)",
    "liveness_succ_to_order_sec": "最近活体成功至提单间隔(秒)",
    "liveness_first_to_order_min": "首次活体启动至提单耗时(分钟)",
    "wallet_cnt": "提单前绑定收款钱包数",
    "wallet_bind_to_order_hours": "首次绑钱包至提单间隔(小时)",
    "log_wallet_bind_to_order_min": "首次绑钱包至提单间隔对数",
    "latest_wallet_to_order_hours": "最近绑钱包至提单间隔(小时)",
    "wallet_is_mtn": "收款钱包是否MTN",
    "wallet_is_airtel": "收款钱包是否Airtel",
    "wallet_phone_eq_user_phone": "收款钱包账号与注册手机末9位一致",
    "wallet_name_kyc_jacc": "收款钱包持有人与KYC姓名Jaccard相似度",
    "wallet_name_kyc_exact_hit": "收款钱包与KYC姓名存在词元精确命中",
    "ec_cnt": "提单前填写紧急联系人数量",
    "ec_distinct_phone_cnt": "紧急联系人去重手机号数",
    "ec_has_family_cnt": "直系亲属紧急联系人数量",
    "ec_family_ratio": "直系亲属紧急联系人占比",
    "ec_to_order_hours": "最近提交联系人至提单间隔(小时)",
    # D3 静态 MoMo 实名三要素交叉验证与盲区切片（零流水金额/笔数）
    "d6m_has_momo_pit": "是否命中PhilDT钱包档案(切片标志)",
    "xv_momo_hit_both_phone_nin": "手机号与NIN双通道均命中MoMo档案",
    "xv_momo_phone_nin_consistent": "MoMo手机号反查NIN与申请NIN一致",
    "xv_momo_nin_phone_consistent": "MoMo_NIN反查手机号与注册手机一致",
    "xv_momo_identity_conflict": "MoMo与申请手机号或NIN存在交叉冲突",
    "xv_momo_name_kyc_jacc": "MoMo姓名与KYC姓名Jaccard相似度",
    "xv_momo_name_wallet_jacc": "MoMo姓名与收款钱包姓名Jaccard相似度",
    "xv_momo_name_mismatch": "MoMo姓名与KYC姓名完全不匹配",
    "xv_momo_gender_match": "MoMo性别与KYC性别一致",
    "xv_momo_dob_match": "MoMo出生日期与KYC出生日期一致",
    "xv_three_factor_score": "手机-NIN-姓名三要素交叉一致综合分",
    # D4 NetEase 设备环境
    "d1_has_netease": "提单前是否有NetEase设备指纹",
    "d1_nd_missing": "提单前缺失NetEase设备指纹",
    "d1_nd_risk_level": "NetEase设备风险等级",
    "d1_nd_boot_count": "设备启动次数",
    "d1_nd_charge_state": "设备充电状态",
    "d1_nd_screen_bright": "屏幕亮度",
    "d1_nd_check_adb": "是否开启ADB调试",
    "d1_nd_battery_level": "设备电池电量",
    "d1_nd_up_time_hours": "设备本次开机时长(小时)",
    "d1_nd_lock_time_hours": "设备锁屏累计时长(小时)",
    "d1_nd_lock_to_up_ratio": "锁屏时长/开机时长比",
    "d1_nd_log_up_time_h": "开机时长对数log1p(h)",
    "d1_nd_boot_per_up_hour": "单位开机小时启动频次",
    "d1_nd_mem_total_mb": "设备总内存(MB)",
    "d1_nd_sd_total_gb": "设备总存储(GB)",
    "d1_nd_mem_to_sd_ratio": "内存/存储容量比",
    "d1_nd_screen_area_mp": "屏幕分辨率面积(百万像素)",
    "d1_nd_screen_aspect": "屏幕高宽比",
    "d1_nd_os_major": "Android系统主版本号",
    "d1_nd_hit_vpn": "NetEase命中开启VPN",
    "d1_nd_hit_no_sim": "NetEase命中未插入SIM卡",
    "d1_nd_hit_dev_mode": "NetEase命中开发者模式",
    "d1_nd_hit_fake_tool": "NetEase命中改机工具",
    "d1_nd_hit_root": "NetEase命中ROOT标记",
    "d1_nd_hit_old_dev": "NetEase命中老旧设备",
    "d1_nd_hit_wifi_proxy": "NetEase命中WiFi代理",
    "d1_nd_hit_cnt": "NetEase风险命中条目总数",
    "d1_nd_high_risk_tag_sum": "NetEase高危对抗标签合计数",
    "d1_nd_is_mkopa_brand": "是否M-KOPA合约锁机品牌",
    "d1_nd_snapshot_age_hours": "NetEase上报至提单间隔(小时)",
    "d1_nd_log_nd_to_order_sec": "NetEase上报至提单间隔对数",
    # D5 Tier-1 设备传染图谱
    "d1g_nd_dev_prior_diff_nin_cnt": "同设备历史关联不同自然人数",
    "d1g_nd_dev_prior_diff_nin_90d_cnt": "近90天同设备关联不同自然人数",
    "d1g_nd_dev_prior_diff_nin_30d_cnt": "近30天同设备关联不同自然人数",
    "d1g_nd_dev_prior_diff_nin_7d_cnt": "近7天同设备关联不同自然人数",
    "d1g_nd_dev_prior_same_nin_user_cnt": "同设备关联同自然人跨租户账号数",
    "d1g_nd_dev_prior_all_user_cnt": "同设备提单前关联总账号数",
    "d1g_nd_dev_prior_diff_nin_funded_cnt": "同设备关联不同自然人放款人数",
    "d1g_nd_dev_prior_diff_nin_settled_cnt": "同设备关联不同自然人结清人数",
    "d1g_nd_dev_prior_diff_nin_overdue_cnt": "同设备关联不同自然人在逾人数",
    "d1g_nd_dev_prior_diff_nin_unsettled_cnt": "同设备关联不同自然人未结清人数",
    "d1g_nd_dev_prior_diff_nin_overdue_ratio": "同设备关联不同自然人在逾占比",
    "d1g_nd_dev_has_multi_nin_flag": "是否多人共享设备标志",
    "d1g_nd_dev_hours_since_last_diff_nin": "距上次不同自然人使用同设备小时数",
    "d1g_nd_dev_log_hours_since_last_diff_nin": "距上次不同自然人使用同设备对数",
    # D6 换机与重装历史
    "d2_device_swap_cnt": "设备变更总次数",
    "d2_extra_swap_cnt": "超额换机次数(swap_cnt-1)",
    "d2_is_real_swap": "是否真实多次换机(>=2)",
    "d2_device_swap_7d_cnt": "近7天设备变更次数",
    "d2_device_swap_after_credit_cnt": "授信后至提单前换机次数",
    "d2_app_reinstall_cnt": "App实例重装总次数",
    "d2_extra_reinstall_cnt": "超额重装次数(reinstall-1)",
    "d2_is_real_reinstall": "是否真实重装(>=2)",
    "d2_distinct_swap_device_cnt": "换机涉及独立设备ID数",
    "d2_distinct_reinstall_device_cnt": "重装涉及独立设备ID数",
    "d2_secs_since_last_swap": "距最近一次换机秒数",
    "d2_log_secs_since_last_swap": "距最近一次换机秒数对数",
    "d2_has_valid_gaid": "是否有有效非零GAID",
    # D7 注册画像与归因
    "d3_reg_to_order_hours": "注册至提单间隔(小时)",
    "d3_log_reg_to_order_sec": "注册至提单耗时对数",
    "d3_reg_to_credit_hours": "注册至首次授信间隔(小时)",
    "d3_click_to_install_sec": "点击至安装耗时(秒)",
    "d3_install_to_order_hours": "安装至提单间隔(小时)",
    "d3_gad_source": "Google Ads gad_source标识",
    "d3_has_gclid": "是否携带Google点击GCLID",
    "d3_is_google_play_utm": "UTM来源是否为google-play",
    "d3_has_inviter": "是否有邀请人",
    "d3_has_appsflyer_id": "是否有AppsFlyer归因ID",
    "d4_is_male": "是否男性(KYC)",
    "d4_age_kyc": "年龄(KYC填写)",
    "d4_is_young_male": "26岁以下年轻男性标志",
    "d4_req_loan_amount": "KYC申请借款金额(UGX)",
    "d4_monthly_income": "申报月收入(UGX)",
    "d4_monthly_expenses": "申报月支出(UGX)",
    "d4_loan_to_income_ratio": "KYC申贷金额/月收入比",
    "d4_expense_to_income_ratio": "申报月支出/月收入比",
    "d4_apply_to_income_ratio": "当笔提单金额/月收入比",
    "d4_years_of_employment": "申报工作年限",
    "d4_is_airtel_prefix": "注册手机号是否Airtel号段",
    "d4_is_mtn_prefix": "注册手机号是否MTN号段",
    "d4_email_missing": "邮箱是否缺失",
    "d4_email_local_len": "邮箱前缀长度",
    "d4_email_digit_ratio": "邮箱前缀数字占比",
    "d4_email_name_overlap": "邮箱前缀是否包含本人姓名",
    "d4_email_is_non_gmail": "是否非Gmail邮箱",
    "d4_name_token_cnt": "KYC姓名词元数",
    # D8 GPS 定位轨迹
    "d7_has_location": "提单前30天是否有GPS定位",
    "d7_loc_record_cnt": "提单前30天GPS定位记录条数",
    "d7_loc_distinct_city_cnt": "提单前定位覆盖城市数",
    "d7_loc_distinct_h3_cnt": "提单前定位覆盖H3网格数",
    "d7_loc_city_zero_flag": "有定位轨迹但城市解析为空",
    "d7_gps_acc_mean": "提单前GPS平均定位精度(米)",
    "d7_mock_loc_cnt": "提单前疑似模拟定位次数",
    "d7_grid_dist_mean": "提单前GPS定位网格距离均值(米)",
    # D9 跨 UG 租户共债
    "d5_co_prior_order_cnt": "他租户同NIN历史申贷单数",
    "d5_co_distinct_tenant_cnt": "他租户历史申贷涉及租户数",
    "d5_co_funded_cnt": "他租户同NIN历史放款单数",
    "d5_co_apply_unfunded_cnt": "他租户同NIN申贷未放款数",
    "d5_co_settled_cnt": "他租户历史已结清放款数",
    "d5_co_unsettled_funded_cnt": "他租户提单时刻未结清在贷数",
    "d5_co_overdue_at_anchor_cnt": "他租户提单时刻在逾未还单数",
    "d5_co_settled_ratio": "他租户放款结清率",
    "d5_co_prior_7d_cnt": "近7天他租户同NIN申贷数",
    "d5_co_prior_30d_cnt": "近30天他租户同NIN申贷数",
    "d5_co_days_since_last_app": "距最近他租户申请天数",
    "d5_co_urgent_unsettled_3d": "近3天他租户未结清申请标志",
    "d5_co_total_funded_amt": "他租户历史放款总额(UGX)",
    "d5_co_max_funded_amt": "他租户历史单笔最高放款额(UGX)",
    # WoE 离散类别特征
    "woe_cat_wallet_network": "收款钱包运营商WoE",
    "woe_cat_order_app_name": "提单App名称WoE",
    "woe_cat_telco_prefix": "注册手机号段WoE",
    "woe_cat_nd_phone_brand": "手机品牌WoE",
    "woe_cat_nd_model": "手机型号WoE",
    "woe_cat_nd_network_type": "网络接入类型WoE",
    "woe_cat_nd_os_major": "Android主版本号WoE",
    "woe_cat_email_domain": "邮箱域名WoE",
    "woe_cat_utm_source": "安装归因UTM来源WoE",
    "woe_cat_reg_app_from": "注册App渠道来源WoE",
    "woe_cat_uli_employment_type": "申报就业类型WoE",
    "woe_cat_uli_industry": "申报所属行业WoE",
    "woe_cat_admin_area": "定位行政区(AdminArea)WoE",
}

FEATURE_LINEAGE: dict[str, str] = {
    "credit_to_order_min": "rcp_product_credit.create_time, order_apply.create_time",
    "log_credit_to_order_min": "rcp_product_credit.create_time, order_apply.create_time",
    "credit_to_order_hours": "rcp_product_credit.create_time, order_apply.create_time",
    "credit_limit": "rcp_product_credit.credit_limit",
    "credit_basic_rate": "rcp_product_credit.credit_basic_rate",
    "credit_day_rate": "rcp_product_credit.credit_day_rate",
    "credit_record_cnt": "rcp_product_credit.id",
    "apply_loan_amount": "order_apply.loan_amount",
    "apply_day_interest_rate": "order_apply.day_interest_rate",
    "apply_to_credit_limit_ratio": "order_apply.loan_amount, rcp_product_credit.credit_limit",
    "order_hour": "order_apply.create_time",
    "order_is_night": "order_apply.create_time",
    "order_is_afternoon": "order_apply.create_time",
    "order_dow": "order_apply.create_time",
    "order_hour_sin": "order_apply.create_time",
    "order_hour_cos": "order_apply.create_time",
    "prior_in_tenant_apply_cnt": "order_apply.id, order_apply.create_time",
    "prior_in_tenant_apply_30d_cnt": "order_apply.id, order_apply.create_time",
    "hours_since_last_prior_apply": "order_apply.create_time",
    "order_ip_eq_reg_ip": "order_extra.ip_address, user_extra.reg_ip_address",
    "order_wifi_eq_reg_wifi": "order_extra.wifi_address, user_extra.reg_wifi_address",
    "order_dev_eq_reg_dev": "order_apply.device_id, user_extra.reg_device",
    "liveness_attempt_cnt": "user_liveness_log.id",
    "liveness_fail_cnt": "user_liveness_log.liveness_fail_time",
    "liveness_cancel_cnt": "user_liveness_log.liveness_cancel_time",
    "liveness_fail_or_cancel_cnt": "user_liveness_log.liveness_fail_time, user_liveness_log.liveness_cancel_time",
    "liveness_succ_cnt": "user_liveness_log.liveness_success_time",
    "liveness_fail_rate": "user_liveness_log.liveness_fail_time, user_liveness_log.liveness_cancel_time, user_liveness_log.id",
    "liveness_succ_dur_sec": "user_liveness_log.liveness_start_time, user_liveness_log.liveness_success_time",
    "liveness_succ_to_order_sec": "user_liveness_log.liveness_success_time, order_apply.create_time",
    "liveness_first_to_order_min": "user_liveness_log.liveness_start_time, order_apply.create_time",
    "wallet_cnt": "user_wallet_account.id",
    "wallet_bind_to_order_hours": "user_wallet_account.create_time, order_apply.create_time",
    "log_wallet_bind_to_order_min": "user_wallet_account.create_time, order_apply.create_time",
    "latest_wallet_to_order_hours": "user_wallet_account.create_time, order_apply.create_time",
    "wallet_is_mtn": "user_wallet_account.network",
    "wallet_is_airtel": "user_wallet_account.network",
    "wallet_phone_eq_user_phone": "user_wallet_account.account_no, order_apply.user_phone",
    "wallet_name_kyc_jacc": "user_wallet_account.name, user_info.first_name, user_info.middle_name, user_info.sur_name",
    "wallet_name_kyc_exact_hit": "user_wallet_account.name, user_info.first_name, user_info.middle_name, user_info.sur_name",
    "ec_cnt": "user_emergent_contact_info.id",
    "ec_distinct_phone_cnt": "user_emergent_contact_info.phone",
    "ec_has_family_cnt": "user_emergent_contact_info.relationship",
    "ec_family_ratio": "user_emergent_contact_info.relationship, user_emergent_contact_info.id",
    "ec_to_order_hours": "user_emergent_contact_info.create_time, order_apply.create_time",
    "d6m_has_momo_pit": "radar_dt_phill_customer_202411.id, radar_dt_phill_customer_202411.date_key",
    "xv_momo_hit_both_phone_nin": "radar_dt_phill_customer_202411.kyc_msisdn, radar_dt_phill_customer_202411.kyc_id_num",
    "xv_momo_phone_nin_consistent": "radar_dt_phill_customer_202411.kyc_msisdn, radar_dt_phill_customer_202411.kyc_id_num, order_apply.id_card",
    "xv_momo_nin_phone_consistent": "radar_dt_phill_customer_202411.kyc_id_num, radar_dt_phill_customer_202411.kyc_msisdn, order_apply.user_phone",
    "xv_momo_identity_conflict": "radar_dt_phill_customer_202411.kyc_msisdn, radar_dt_phill_customer_202411.kyc_id_num, order_apply.id_card, order_apply.user_phone",
    "xv_momo_name_kyc_jacc": "radar_dt_phill_customer_202411.kyc_first_name, radar_dt_phill_customer_202411.kyc_last_name, user_info.first_name, user_info.sur_name",
    "xv_momo_name_wallet_jacc": "radar_dt_phill_customer_202411.kyc_first_name, radar_dt_phill_customer_202411.kyc_last_name, user_wallet_account.name",
    "xv_momo_name_mismatch": "radar_dt_phill_customer_202411.kyc_first_name, radar_dt_phill_customer_202411.kyc_last_name, user_info.first_name, user_info.sur_name",
    "xv_momo_gender_match": "radar_dt_phill_customer_202411.kyc_gender, user_info.gender",
    "xv_momo_dob_match": "radar_dt_phill_customer_202411.kyc_dob, user_info.birthday",
    "xv_three_factor_score": "user_wallet_account.account_no, user_wallet_account.name, radar_dt_phill_customer_202411.kyc_msisdn, radar_dt_phill_customer_202411.kyc_id_num, radar_dt_phill_customer_202411.kyc_first_name, radar_dt_phill_customer_202411.kyc_last_name, user_info.first_name, user_info.sur_name",
    "d1_has_netease": "netease_device_risk_check_result.id",
    "d1_nd_missing": "netease_device_risk_check_result.id",
    "d1_nd_risk_level": "netease_device_risk_check_result.risk_level",
    "d1_nd_boot_count": "netease_device_risk_check_result.boot_count",
    "d1_nd_charge_state": "netease_device_risk_check_result.charge_state",
    "d1_nd_screen_bright": "netease_device_risk_check_result.screen_bright",
    "d1_nd_check_adb": "netease_device_risk_check_result.check_adb",
    "d1_nd_battery_level": "netease_device_risk_check_result.battery_level",
    "d1_nd_up_time_hours": "netease_device_risk_check_result.up_time",
    "d1_nd_lock_time_hours": "netease_device_risk_check_result.lock_time",
    "d1_nd_lock_to_up_ratio": "netease_device_risk_check_result.lock_time, netease_device_risk_check_result.up_time",
    "d1_nd_log_up_time_h": "netease_device_risk_check_result.up_time",
    "d1_nd_boot_per_up_hour": "netease_device_risk_check_result.boot_count, netease_device_risk_check_result.up_time",
    "d1_nd_mem_total_mb": "netease_device_risk_check_result.mem_total",
    "d1_nd_sd_total_gb": "netease_device_risk_check_result.sd_total",
    "d1_nd_mem_to_sd_ratio": "netease_device_risk_check_result.mem_total, netease_device_risk_check_result.sd_total",
    "d1_nd_screen_area_mp": "netease_device_risk_check_result.screen_info",
    "d1_nd_screen_aspect": "netease_device_risk_check_result.screen_info",
    "d1_nd_os_major": "netease_device_risk_check_result.os_version",
    "d1_nd_hit_vpn": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_no_sim": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_dev_mode": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_fake_tool": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_root": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_old_dev": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_wifi_proxy": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_cnt": "netease_device_risk_check_result.hit_infos",
    "d1_nd_high_risk_tag_sum": "netease_device_risk_check_result.hit_infos",
    "d1_nd_is_mkopa_brand": "netease_device_risk_check_result.phone_brand",
    "d1_nd_snapshot_age_hours": "netease_device_risk_check_result.create_time, order_apply.create_time",
    "d1_nd_log_nd_to_order_sec": "netease_device_risk_check_result.create_time, order_apply.create_time",
    "d1g_nd_dev_prior_diff_nin_cnt": "netease_device_risk_check_result.device_id, user_info.id_card",
    "d1g_nd_dev_prior_diff_nin_90d_cnt": "netease_device_risk_check_result.device_id, netease_device_risk_check_result.create_time, user_info.id_card",
    "d1g_nd_dev_prior_diff_nin_30d_cnt": "netease_device_risk_check_result.device_id, netease_device_risk_check_result.create_time, user_info.id_card",
    "d1g_nd_dev_prior_diff_nin_7d_cnt": "netease_device_risk_check_result.device_id, netease_device_risk_check_result.create_time, user_info.id_card",
    "d1g_nd_dev_prior_same_nin_user_cnt": "netease_device_risk_check_result.device_id, user_info.id_card",
    "d1g_nd_dev_prior_all_user_cnt": "netease_device_risk_check_result.device_id, netease_device_risk_check_result.user_id",
    "d1g_nd_dev_prior_diff_nin_funded_cnt": "netease_device_risk_check_result.device_id, user_info.id_card, order_apply.id_card, order_apply.create_time",
    "d1g_nd_dev_prior_diff_nin_settled_cnt": "netease_device_risk_check_result.device_id, user_info.id_card, order_repay.status",
    "d1g_nd_dev_prior_diff_nin_overdue_cnt": "netease_device_risk_check_result.device_id, user_info.id_card, order_apply.id_card, order_repay.status",
    "d1g_nd_dev_prior_diff_nin_unsettled_cnt": "netease_device_risk_check_result.device_id, user_info.id_card, order_apply.id_card, order_repay.status",
    "d1g_nd_dev_prior_diff_nin_overdue_ratio": "netease_device_risk_check_result.device_id, user_info.id_card, order_apply.id_card, order_repay.status",
    "d1g_nd_dev_has_multi_nin_flag": "netease_device_risk_check_result.device_id, user_info.id_card",
    "d1g_nd_dev_hours_since_last_diff_nin": "netease_device_risk_check_result.device_id, netease_device_risk_check_result.create_time, user_info.id_card",
    "d1g_nd_dev_log_hours_since_last_diff_nin": "netease_device_risk_check_result.device_id, netease_device_risk_check_result.create_time, user_info.id_card",
    "d2_device_swap_cnt": "user_device_update_log.id",
    "d2_extra_swap_cnt": "user_device_update_log.id",
    "d2_is_real_swap": "user_device_update_log.id",
    "d2_device_swap_7d_cnt": "user_device_update_log.create_time, order_apply.create_time",
    "d2_device_swap_after_credit_cnt": "user_device_update_log.create_time, rcp_product_credit.create_time",
    "d2_app_reinstall_cnt": "user_app_instance_id_update_log.id",
    "d2_extra_reinstall_cnt": "user_app_instance_id_update_log.id",
    "d2_is_real_reinstall": "user_app_instance_id_update_log.id",
    "d2_distinct_swap_device_cnt": "user_device_update_log.new_device_id",
    "d2_distinct_reinstall_device_cnt": "user_app_instance_id_update_log.device_id",
    "d2_secs_since_last_swap": "user_device_update_log.create_time, order_apply.create_time",
    "d2_log_secs_since_last_swap": "user_device_update_log.create_time, order_apply.create_time",
    "d2_has_valid_gaid": "user_extra.gaid",
    "d3_reg_to_order_hours": "user_info.create_time, order_apply.create_time",
    "d3_log_reg_to_order_sec": "user_info.create_time, order_apply.create_time",
    "d3_reg_to_credit_hours": "user_info.create_time, rcp_product_credit.create_time",
    "d3_click_to_install_sec": "user_install_attribution.click_timestamp, user_install_attribution.install_timestamp",
    "d3_install_to_order_hours": "user_install_attribution.install_timestamp, order_apply.create_time",
    "d3_gad_source": "user_install_attribution.gad_source",
    "d3_has_gclid": "user_install_attribution.gclid",
    "d3_is_google_play_utm": "user_install_attribution.utm_source",
    "d3_has_inviter": "user_info.inviter_user_id",
    "d3_has_appsflyer_id": "user_extra.appsflyer_id",
    "d4_is_male": "user_info.gender",
    "d4_age_kyc": "user_info.birthday, order_apply.create_time",
    "d4_is_young_male": "user_info.gender, user_info.birthday",
    "d4_req_loan_amount": "user_loan_info.loan_amount, user_info.loan_amount",
    "d4_monthly_income": "user_loan_info.monthly_income, user_info.monthly_income",
    "d4_monthly_expenses": "user_loan_info.monthly_expenses",
    "d4_loan_to_income_ratio": "user_loan_info.loan_amount, user_loan_info.monthly_income",
    "d4_expense_to_income_ratio": "user_loan_info.monthly_expenses, user_loan_info.monthly_income",
    "d4_apply_to_income_ratio": "order_apply.loan_amount, user_loan_info.monthly_income, user_info.monthly_income",
    "d4_years_of_employment": "user_loan_info.years_of_employment",
    "d4_is_airtel_prefix": "user_info.phone",
    "d4_is_mtn_prefix": "user_info.phone",
    "d4_email_missing": "user_info.email",
    "d4_email_local_len": "user_info.email",
    "d4_email_digit_ratio": "user_info.email",
    "d4_email_name_overlap": "user_info.email, user_info.first_name, user_info.sur_name",
    "d4_email_is_non_gmail": "user_info.email",
    "d4_name_token_cnt": "user_info.first_name, user_info.middle_name, user_info.sur_name",
    "d7_has_location": "user_location_record.id",
    "d7_loc_record_cnt": "user_location_record.id",
    "d7_loc_distinct_city_cnt": "user_location_record.locality",
    "d7_loc_distinct_h3_cnt": "user_location_record.h3_index",
    "d7_loc_city_zero_flag": "user_location_record.id, user_location_record.locality",
    "d7_gps_acc_mean": "user_location_record.gps_accuracy_meters",
    "d7_mock_loc_cnt": "user_location_record.mock_location_flag",
    "d7_grid_dist_mean": "user_location_record.grid_distance_meters",
    "d5_co_prior_order_cnt": "order_apply.id_card, order_apply.tenant_id, order_apply.create_time",
    "d5_co_distinct_tenant_cnt": "order_apply.id_card, order_apply.tenant_id",
    "d5_co_funded_cnt": "order_apply.id_card, order_apply.create_time",
    "d5_co_apply_unfunded_cnt": "order_apply.id_card, order_apply.create_time",
    "d5_co_settled_cnt": "order_apply.id_card, order_repay.status, order_repay.create_time",
    "d5_co_unsettled_funded_cnt": "order_apply.id_card, order_repay.status, order_repay.create_time",
    "d5_co_overdue_at_anchor_cnt": "order_apply.id_card, order_apply.create_time, order_repay.status",
    "d5_co_settled_ratio": "order_apply.id_card, order_repay.status, order_repay.create_time",
    "d5_co_prior_7d_cnt": "order_apply.id_card, order_apply.create_time",
    "d5_co_prior_30d_cnt": "order_apply.id_card, order_apply.create_time",
    "d5_co_days_since_last_app": "order_apply.id_card, order_apply.create_time",
    "d5_co_urgent_unsettled_3d": "order_apply.id_card, order_apply.create_time, order_repay.status",
    "d5_co_total_funded_amt": "order_apply.id_card, order_apply.loan_amount",
    "d5_co_max_funded_amt": "order_apply.id_card, order_apply.loan_amount",
    "woe_cat_wallet_network": "user_wallet_account.network",
    "woe_cat_order_app_name": "order_extra.app_name",
    "woe_cat_telco_prefix": "user_info.phone",
    "woe_cat_nd_phone_brand": "netease_device_risk_check_result.phone_brand",
    "woe_cat_nd_model": "netease_device_risk_check_result.model",
    "woe_cat_nd_network_type": "netease_device_risk_check_result.network_type",
    "woe_cat_nd_os_major": "netease_device_risk_check_result.os_version",
    "woe_cat_email_domain": "user_info.email",
    "woe_cat_utm_source": "user_install_attribution.utm_source",
    "woe_cat_reg_app_from": "user_extra.reg_app_from",
    "woe_cat_uli_employment_type": "user_loan_info.employment_type",
    "woe_cat_uli_industry": "user_loan_info.industry",
    "woe_cat_admin_area": "user_location_record.admin_area",
}


# ==================== 底层无状态工具函数 ====================


def _select_allowlist(df: pd.DataFrame, allowlist: tuple[str, ...]) -> pd.DataFrame:
    """按显式白名单裁切 DataFrame，不存在列以 NaN 补齐。"""
    out = pd.DataFrame(index=df.index)
    for col in allowlist:
        out[col] = df[col] if col in df.columns else np.nan
    return out


def _ts_to_sec(series: pd.Series) -> np.ndarray:
    """将时间序列转为秒级时间戳数组（严格使用 total_seconds() 防 Pandas 2.0 千秒偏移 Bug）。"""
    if len(series) == 0:
        return np.empty(0, dtype=np.float64)
    ts = pd.to_datetime(series, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    epoch = pd.Timestamp("1970-01-01")
    return (ts - epoch).dt.total_seconds().to_numpy(dtype=np.float64, copy=True)


def _digits_tail9(val: Any) -> str:
    """提取乌干达手机号末 9 位数字，异常或不足 9 位返回空串。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    digits = re.sub(r"\D+", "", str(val))
    return digits[-9:] if len(digits) >= 9 else ""


def _norm_nin(val: Any) -> str:
    """规范化乌干达 NIN（去除空白并转大写）。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = re.sub(r"\s+", "", str(val).strip()).upper()
    return "" if s in ("", "NONE", "NAN", "NULL") else s


def _norm_str(val: Any) -> str:
    """规范化通用字符串用于精确等值比较（去空白并小写），空值返回空串。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip().lower()
    return "" if s in ("", "none", "nan", "null", "unknown") else s


def _norm_tokens(parts: list[Any]) -> set[str]:
    """规范化姓名词元集合（长度 >= 2）。"""
    joined = " ".join(str(p or "").lower().strip() for p in parts)
    return {t for t in re.split(r"[^a-z0-9]+", joined) if len(t) >= 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    """计算两组词元集合的 Jaccard 相似度（任一为空返回 NaN）。"""
    if not a or not b:
        return np.nan
    return float(len(a & b) / len(a | b))


def _clean_cat(val: Any, upper: bool = True) -> str:
    """规范化离散类别字段，缺失值统一归入 `__MISSING__`。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "__MISSING__"
    s = str(val).strip()
    if not s or s.lower() in ("null", "none", "nan", "unknown"):
        return "__MISSING__"
    return s.upper() if upper else s.lower()


def _parse_mem_mb(val: Any) -> float:
    """解析 NetEase `mem_total` 为 MB（UG 原生裸数值为 Bytes）。"""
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


def _parse_sd_gb(val: Any) -> float:
    """解析 NetEase `sd_total` 为 GB（UG 原生裸数值为 KB）。"""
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
        return num * 1024.0
    if unit in ("GB", "G"):
        return num
    if unit in ("MB", "M"):
        return num / 1024.0
    if unit in ("KB", "K"):
        return num / (1024.0 * 1024.0)
    if unit == "B":
        return num / (1024.0 * 1024.0 * 1024.0)
    if num > 100_000.0:
        return num / (1024.0 * 1024.0)
    return num


def _parse_screen(val: Any) -> tuple[float, float]:
    """解析屏幕分辨率为面积（百万像素）与长宽比。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan, np.nan
    m = re.search(r"(\d+)\s*[x*×,]\s*(\d+)", str(val).strip().lower())
    if not m:
        return np.nan, np.nan
    a, b = float(m.group(1)), float(m.group(2))
    if a <= 0 or b <= 0:
        return np.nan, np.nan
    w, h = min(a, b), max(a, b)
    return (w * h) / 1_000_000.0, h / w


def _parse_android_major_str(val: Any) -> str:
    """解析 Android 系统主版本号为离散类别字符串。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "__MISSING__"
    m = re.search(r"(\d+)", str(val).strip())
    if not m:
        return "__MISSING__"
    v = int(m.group(1))
    return str(v) if 4 <= v <= 20 else "__MISSING__"


def _parse_android_major_num(val: Any) -> float:
    """解析 Android 系统主版本号为数值特征。"""
    s = _parse_android_major_str(val)
    return np.nan if s == "__MISSING__" else float(s)


def _parse_hit_infos_cnt(val: Any) -> float:
    """统计 NetEase `hit_infos` 命中的风险条目数量。"""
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


def _extract_ug_telco_prefix(val: Any) -> str:
    """提取乌干达手机末 9 位中的前 2 位运营商号段（MTN: 77/78/76；Airtel: 70/75/74）。"""
    d = re.sub(r"\D+", "", str(val or ""))
    return d[-9:-7] if len(d) >= 9 else "__MISSING__"


def _normalize_gender(val: Any) -> str:
    """将性别编码统一规范为 `'M'` / `'F'` / `''`。"""
    s = str(val or "").strip().lower()
    if s in ("1", "1.0", "m", "male"):
        return "M"
    if s in ("2", "2.0", "0", "f", "female"):
        return "F"
    return ""


def _parse_date_str(val: Any) -> str:
    """解析出生日期为 `YYYY-MM-DD` 标准化字符串（无法解析返回空串）。"""
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    if not s or s.lower() in ("null", "none", "nan"):
        return ""
    dt = pd.NaT
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%d/%m/%Y", "%Y%m%d", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = pd.to_datetime(s, format=fmt)
            break
        except (ValueError, TypeError):
            continue
    if pd.isna(dt):
        dt = pd.to_datetime(s, errors="coerce", format="mixed")
    if pd.isna(dt):
        return ""
    return dt.strftime("%Y-%m-%d")


def _parse_age_years(dob_val: Any, anc_ts: Any) -> float:
    """根据出生日期与锚点时间计算年龄（限定在 18~80 岁有效区间）。"""
    d_str = _parse_date_str(dob_val)
    if not d_str or pd.isna(anc_ts):
        return np.nan
    dt = pd.to_datetime(d_str, errors="coerce")
    if pd.isna(dt):
        return np.nan
    age = (pd.to_datetime(anc_ts) - dt).total_seconds() / (365.25 * 86400.0)
    return float(age) if 18.0 <= age <= 80.0 else np.nan


def _is_valid_gaid(val: Any) -> float:
    """判断 `user_extra.gaid` 是否为有效非空且非全零默认 UUID。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).strip().lower()
    if not s or s in ("null", "none", "nan", "00000000-0000-0000-0000-000000000000"):
        return 0.0
    return 0.0 if set(s.replace("-", "")) == {"0"} else 1.0


# ==================== 主干特征组装入口 ====================


def build_ug_a_order_feature_frame(
    dataset_dir: Path,
    order_ids: list[Any] | None = None,
    spine_override: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """无状态构建 UG 首贷提单审批 A 卡（`ug_a_order`）全量特征矩阵。

    参数：
        dataset_dir: 多域 Parquet 数据集目录（含 `spine.parquet` 与各 `domain_*.parquet`）。
        order_ids: 可选子集订单 ID 列表（用于 Gate 2 扰动哨兵检验）。
        spine_override: 可选已排序/已去重主干表（用于与 `_load_loop_frame` 同口径复算）。

    返回：
        `(merged_df, num_cols, cat_cols)`，按 `spine` 排序对齐且首列包含 `order_id`。
    """
    ds_dir = Path(dataset_dir)
    if spine_override is not None:
        raw_spine = spine_override.copy()
    else:
        raw_spine = pd.read_parquet(ds_dir / "spine.parquet")
        raw_spine["anchor_time"] = pd.to_datetime(raw_spine["anchor_time"])
        raw_spine = raw_spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)
        if order_ids is not None:
            oid_set = set(order_ids)
            raw_spine = raw_spine[raw_spine["order_id"].isin(oid_set)].reset_index(drop=True)

    base = _select_allowlist(raw_spine, SPINE_ALLOWLIST)
    oid_filter = set(base["order_id"].tolist())

    def _load(name: str, allowlist: tuple[str, ...]) -> pd.DataFrame:
        p = ds_dir / f"{name}.parquet"
        if not p.exists():
            return pd.DataFrame(columns=list(allowlist))
        df = pd.read_parquet(p)
        if "order_id" in df.columns and oid_filter:
            df = df[df["order_id"].isin(oid_filter)].copy()
        return _select_allowlist(df, allowlist)

    d_ob = _load("domain_order_behavior", D1_ORDER_BEHAVIOR_ALLOWLIST)
    d_lwc = _load("domain_liveness_wallet_contact", D2_LWC_ALLOWLIST)
    d_momo = _load("domain_momo_cross_verify", D3_MOMO_XV_ALLOWLIST)
    d_nd = _load("domain_netease_device", D4_NETEASE_ALLOWLIST)
    d_dg = _load("domain_device_graph", D5_DEVICE_GRAPH_ALLOWLIST)
    d_dh = _load("domain_device_history", D6_DEVICE_HISTORY_ALLOWLIST)
    d_ka = _load("domain_kyc_attribution", D7_KYC_ATTR_ALLOWLIST)
    d_loc = _load("domain_location", D8_LOCATION_ALLOWLIST)
    d_cd = _load("domain_co_debt", D9_CODEBT_ALLOWLIST)

    base_keys = base[["order_id", "anchor_time"]].copy()
    m_ob = base_keys.merge(d_ob.drop_duplicates("order_id"), on="order_id", how="left")
    m_lwc = base_keys.merge(d_lwc.drop_duplicates("order_id"), on="order_id", how="left")
    m_momo = base_keys.merge(d_momo.drop_duplicates("order_id"), on="order_id", how="left")
    m_nd = base_keys.merge(d_nd.drop_duplicates("order_id"), on="order_id", how="left")
    m_dh = base_keys.merge(d_dh.drop_duplicates("order_id"), on="order_id", how="left")
    m_ka = base_keys.merge(d_ka.drop_duplicates("order_id"), on="order_id", how="left")

    cols: dict[str, Any] = {"order_id": base["order_id"].to_numpy()}
    num_cols: list[str] = []
    cat_cols: list[str] = []

    def add_num(name: str, arr: Any) -> pd.Series:
        s = pd.to_numeric(pd.Series(arr, index=base.index), errors="coerce").astype("float64")
        s = s.replace([np.inf, -np.inf], np.nan)
        cols[name] = s.to_numpy(dtype=np.float64)
        num_cols.append(name)
        return s

    def add_cat(name: str, arr: Any) -> None:
        s = pd.Series(arr, index=base.index, dtype="object").fillna("__MISSING__").astype(str)
        cols[name] = s.to_numpy()
        cat_cols.append(name)

    anc_ts = pd.to_datetime(base["anchor_time"], errors="coerce")
    anc_s = _ts_to_sec(anc_ts)

    # =========================================================================
    # Step 1: 域 1 — 授信至提单转化行为与当笔设备网络一致性
    # =========================================================================
    cred_s = _ts_to_sec(m_ob["credit_create_time"])
    c2o_sec = np.where(np.isfinite(cred_s) & np.isfinite(anc_s) & (anc_s >= cred_s), anc_s - cred_s, np.nan)
    c2o_min = np.clip(c2o_sec / 60.0, 0.0, 2160.0 * 60.0)
    add_num("credit_to_order_min", c2o_min)
    add_num("log_credit_to_order_min", np.log1p(c2o_min))
    add_num("credit_to_order_hours", np.clip(c2o_sec / 3600.0, 0.0, 2160.0))

    cred_lim = pd.to_numeric(m_ob["credit_limit"], errors="coerce")
    apply_amt = pd.to_numeric(base["apply_loan_amount"], errors="coerce")
    add_num("credit_limit", cred_lim)
    add_num("credit_basic_rate", m_ob["credit_basic_rate"])
    add_num("credit_day_rate", m_ob["credit_day_rate"])
    add_num("credit_record_cnt", pd.to_numeric(m_ob["credit_record_cnt"], errors="coerce").fillna(0.0))
    add_num("apply_loan_amount", apply_amt)
    add_num("apply_day_interest_rate", base["apply_day_interest_rate"])
    add_num("apply_to_credit_limit_ratio", (apply_amt / cred_lim.replace(0.0, np.nan)).clip(lower=0.0, upper=2.0))

    o_hour = anc_ts.dt.hour.astype("float64")
    add_num("order_hour", o_hour)
    add_num("order_is_night", anc_ts.dt.hour.between(0, 5).astype(float))
    add_num("order_is_afternoon", anc_ts.dt.hour.between(12, 17).astype(float))
    add_num("order_dow", anc_ts.dt.dayofweek.astype("float64"))
    add_num("order_hour_sin", np.sin(2.0 * np.pi * o_hour / 24.0))
    add_num("order_hour_cos", np.cos(2.0 * np.pi * o_hour / 24.0))

    add_num("prior_in_tenant_apply_cnt", pd.to_numeric(m_ob["prior_in_tenant_apply_cnt"], errors="coerce").fillna(0.0))
    add_num("prior_in_tenant_apply_30d_cnt", pd.to_numeric(m_ob["prior_in_tenant_apply_30d_cnt"], errors="coerce").fillna(0.0))
    prior_s = _ts_to_sec(m_ob["last_prior_apply_time"])
    p2o_h = np.where(np.isfinite(prior_s) & (anc_s > prior_s), np.clip((anc_s - prior_s) / 3600.0, 0.0, 2160.0), np.nan)
    add_num("hours_since_last_prior_apply", p2o_h)

    ip_match = [
        (1.0 if _norm_str(a) == _norm_str(b) else 0.0) if (_norm_str(a) and _norm_str(b)) else np.nan
        for a, b in zip(m_ob["order_ip_address"], m_dh["reg_ip_address"], strict=False)
    ]
    wifi_match = [
        (1.0 if _norm_str(a) == _norm_str(b) else 0.0) if (_norm_str(a) and _norm_str(b)) else np.nan
        for a, b in zip(m_ob["order_wifi_address"], m_dh["reg_wifi_address"], strict=False)
    ]
    dev_match = [
        (1.0 if _norm_str(a) == _norm_str(b) else 0.0) if (_norm_str(a) and _norm_str(b)) else np.nan
        for a, b in zip(base["apply_device_id"], m_dh["reg_device"], strict=False)
    ]
    add_num("order_ip_eq_reg_ip", ip_match)
    add_num("order_wifi_eq_reg_wifi", wifi_match)
    add_num("order_dev_eq_reg_dev", dev_match)

    # =========================================================================
    # Step 2: 域 2 — 活体行为（字段级 PIT）、收款手机钱包与紧急联系人
    # =========================================================================
    att_cnt = pd.to_numeric(m_lwc["liveness_attempt_cnt"], errors="coerce").fillna(0.0)
    fail_cnt = pd.to_numeric(m_lwc["liveness_fail_cnt"], errors="coerce").fillna(0.0)
    canc_cnt = pd.to_numeric(m_lwc["liveness_cancel_cnt"], errors="coerce").fillna(0.0)
    succ_cnt = pd.to_numeric(m_lwc["liveness_succ_cnt"], errors="coerce").fillna(0.0)
    add_num("liveness_attempt_cnt", att_cnt)
    add_num("liveness_fail_cnt", fail_cnt)
    add_num("liveness_cancel_cnt", canc_cnt)
    add_num("liveness_fail_or_cancel_cnt", fail_cnt + canc_cnt)
    add_num("liveness_succ_cnt", succ_cnt)
    add_num("liveness_fail_rate", (fail_cnt + canc_cnt) / (att_cnt + 1.0))
    add_num("liveness_succ_dur_sec", pd.to_numeric(m_lwc["latest_succ_dur_sec"], errors="coerce").clip(lower=0.0, upper=3600.0))

    l_first_s = _ts_to_sec(m_lwc["first_liveness_start_time"])
    l_succ_s = _ts_to_sec(m_lwc["latest_liveness_succ_time"])
    add_num("liveness_succ_to_order_sec", np.where(np.isfinite(l_succ_s) & (anc_s >= l_succ_s), np.clip(anc_s - l_succ_s, 0.0, 86400.0), np.nan))
    add_num("liveness_first_to_order_min", np.where(np.isfinite(l_first_s) & (anc_s >= l_first_s), np.clip((anc_s - l_first_s) / 60.0, 0.0, 10080.0), np.nan))

    w_cnt = pd.to_numeric(m_lwc["wallet_cnt"], errors="coerce").fillna(0.0)
    w_first_s = _ts_to_sec(m_lwc["first_wallet_bind_time"])
    w_last_s = _ts_to_sec(m_lwc["latest_wallet_bind_time"])
    w_bind_sec = np.where(np.isfinite(w_first_s) & (anc_s >= w_first_s), anc_s - w_first_s, np.nan)
    add_num("wallet_cnt", w_cnt)
    add_num("wallet_bind_to_order_hours", np.clip(w_bind_sec / 3600.0, 0.0, 2160.0))
    add_num("log_wallet_bind_to_order_min", np.log1p(np.clip(w_bind_sec / 60.0, 0.0, None)))
    add_num("latest_wallet_to_order_hours", np.where(np.isfinite(w_last_s) & (anc_s >= w_last_s), np.clip((anc_s - w_last_s) / 3600.0, 0.0, 2160.0), np.nan))

    w_net = pd.to_numeric(m_lwc["wallet_network"], errors="coerce")
    add_num("wallet_is_mtn", np.where(w_net.notna(), (w_net == 1.0).astype(float), np.nan))
    add_num("wallet_is_airtel", np.where(w_net.notna(), (w_net == 2.0).astype(float), np.nan))

    w_phone_eq: list[float] = []
    w_name_jacc: list[float] = []
    w_name_hit: list[float] = []
    kyc_tokens_list: list[set[str]] = []
    wallet_tokens_list: list[set[str]] = []

    for i in range(len(base)):
        r_sp = base.iloc[i]
        r_ka = m_ka.iloc[i]
        r_lwc = m_lwc.iloc[i]

        up_t9 = _digits_tail9(r_sp.get("user_phone"))
        wa_t9 = _digits_tail9(r_lwc.get("wallet_account_no"))
        w_phone_eq.append((1.0 if up_t9 == wa_t9 else 0.0) if (up_t9 and wa_t9) else np.nan)

        kt = _norm_tokens([r_ka.get("kyc_first_name"), r_ka.get("kyc_middle_name"), r_ka.get("kyc_sur_name")])
        wt = _norm_tokens([r_lwc.get("wallet_holder_name")])
        kyc_tokens_list.append(kt)
        wallet_tokens_list.append(wt)
        w_name_jacc.append(_jaccard(kt, wt))
        if kt and wt:
            w_name_hit.append(1.0 if any((t in wt and len(t) >= 3) for t in kt) else 0.0)
        else:
            w_name_hit.append(np.nan)

    s_w_phone_eq = add_num("wallet_phone_eq_user_phone", w_phone_eq)
    s_w_name_jacc = add_num("wallet_name_kyc_jacc", w_name_jacc)
    add_num("wallet_name_kyc_exact_hit", w_name_hit)

    ec_c = pd.to_numeric(m_lwc["ec_cnt"], errors="coerce").fillna(0.0)
    ec_fam = pd.to_numeric(m_lwc["ec_has_family_cnt"], errors="coerce").fillna(0.0)
    add_num("ec_cnt", ec_c)
    add_num("ec_distinct_phone_cnt", pd.to_numeric(m_lwc["ec_distinct_phone_cnt"], errors="coerce").fillna(0.0))
    add_num("ec_has_family_cnt", ec_fam)
    add_num("ec_family_ratio", ec_fam / np.maximum(ec_c, 1.0))
    ec_last_s = _ts_to_sec(m_lwc["latest_ec_create_time"])
    add_num("ec_to_order_hours", np.where(np.isfinite(ec_last_s) & (anc_s >= ec_last_s), np.clip((anc_s - ec_last_s) / 3600.0, 0.0, 2160.0), np.nan))

    # =========================================================================
    # Step 3: 域 3 — 静态 MoMo 三要素交叉核验与盲区切片（严禁任何流水金额/笔数）
    # =========================================================================
    match_src = m_momo["wallet_match_source"].fillna("none").astype(str).str.strip().str.lower()
    has_momo = (match_src != "none").astype(float)
    add_num("d6m_has_momo_pit", has_momo)
    add_num("xv_momo_hit_both_phone_nin", (match_src == "both").astype(float))

    p_nin_cons: list[float] = []
    n_phone_cons: list[float] = []
    id_conflict: list[float] = []
    momo_kyc_jacc: list[float] = []
    momo_wallet_jacc: list[float] = []
    momo_name_mis: list[float] = []
    momo_gen_match: list[float] = []
    momo_dob_match: list[float] = []
    xv_3f_score: list[float] = []

    for i in range(len(base)):
        r_sp = base.iloc[i]
        r_ka = m_ka.iloc[i]
        r_m = m_momo.iloc[i]

        self_nin = _norm_nin(r_sp.get("nin_number"))
        self_t9 = _digits_tail9(r_sp.get("user_phone"))
        hit_m = int(pd.to_numeric(r_m.get("momo_hit_by_msisdn"), errors="coerce") or 0) == 1
        hit_n = int(pd.to_numeric(r_m.get("momo_hit_by_nin"), errors="coerce") or 0) == 1

        # 手机号查 MoMo 档案所得 NIN vs 申请 NIN
        m_nin = _norm_nin(r_m.get("momo_msisdn_kyc_id_num"))
        if hit_m and self_nin and m_nin:
            v_pn = 1.0 if m_nin == self_nin else 0.0
        else:
            v_pn = np.nan
        p_nin_cons.append(v_pn)

        # NIN 查 MoMo 档案所得手机号 vs 注册手机末 9 位
        m_t9 = _digits_tail9(r_m.get("momo_nin_kyc_msisdn"))
        if hit_n and self_t9 and m_t9:
            v_np = 1.0 if m_t9 == self_t9 else 0.0
        else:
            v_np = np.nan
        n_phone_cons.append(v_np)

        if has_momo.iloc[i] == 1.0 and (np.isfinite(v_pn) or np.isfinite(v_np)):
            c_flag = 1.0 if ((v_pn == 0.0) or (v_np == 0.0)) else 0.0
        else:
            c_flag = np.nan
        id_conflict.append(c_flag)

        mt = _norm_tokens([r_m.get("momo_kyc_first_name"), r_m.get("momo_kyc_last_name")])
        kt = kyc_tokens_list[i]
        wt = wallet_tokens_list[i]
        mk_j = _jaccard(kt, mt)
        mw_j = _jaccard(wt, mt)
        momo_kyc_jacc.append(mk_j)
        momo_wallet_jacc.append(mw_j)
        momo_name_mis.append((1.0 if mk_j == 0.0 else 0.0) if np.isfinite(mk_j) else np.nan)

        g_k = _normalize_gender(r_ka.get("kyc_gender"))
        g_m = _normalize_gender(r_m.get("momo_kyc_gender"))
        momo_gen_match.append((1.0 if g_k == g_m else 0.0) if (g_k and g_m) else np.nan)

        d_k = _parse_date_str(r_ka.get("kyc_birthday"))
        d_m = _parse_date_str(r_m.get("momo_kyc_dob"))
        momo_dob_match.append((1.0 if d_k == d_m else 0.0) if (d_k and d_m) else np.nan)

        # 汇总可用三要素一致性信号（显式避开空集合均值 RuntimeWarning）
        avail = [v for v in (s_w_phone_eq.iloc[i], s_w_name_jacc.iloc[i], v_pn, v_np, mk_j) if np.isfinite(v)]
        xv_3f_score.append(float(sum(avail) / len(avail)) if avail else np.nan)

    add_num("xv_momo_phone_nin_consistent", p_nin_cons)
    add_num("xv_momo_nin_phone_consistent", n_phone_cons)
    add_num("xv_momo_identity_conflict", id_conflict)
    add_num("xv_momo_name_kyc_jacc", momo_kyc_jacc)
    add_num("xv_momo_name_wallet_jacc", momo_wallet_jacc)
    add_num("xv_momo_name_mismatch", momo_name_mis)
    add_num("xv_momo_gender_match", momo_gen_match)
    add_num("xv_momo_dob_match", momo_dob_match)
    add_num("xv_three_factor_score", xv_3f_score)

    # =========================================================================
    # Step 4: 域 4 — NetEase 设备指纹与环境异常
    # =========================================================================
    has_nd = m_nd["nd_id"].notna().astype(float)
    add_num("d1_has_netease", has_nd)
    add_num("d1_nd_missing", 1.0 - has_nd)
    add_num("d1_nd_risk_level", m_nd["nd_risk_level"])
    nd_boot = pd.to_numeric(m_nd["nd_boot_count"], errors="coerce")
    add_num("d1_nd_boot_count", nd_boot)
    add_num("d1_nd_charge_state", m_nd["nd_charge_state"])
    add_num("d1_nd_screen_bright", m_nd["nd_screen_bright"])
    add_num("d1_nd_check_adb", m_nd["nd_check_adb"])
    add_num("d1_nd_battery_level", m_nd["nd_battery_level"])

    nd_up = pd.to_numeric(m_nd["nd_up_time"], errors="coerce")
    nd_lk = pd.to_numeric(m_nd["nd_lock_time"], errors="coerce")
    nd_up_h = pd.Series(np.where(nd_up >= 0, nd_up / 3600.0, np.nan), index=base.index, dtype="float64")
    nd_lk_h = np.where(nd_lk >= 0, nd_lk / 3600.0, np.nan)
    add_num("d1_nd_up_time_hours", nd_up_h)
    add_num("d1_nd_lock_time_hours", nd_lk_h)
    add_num("d1_nd_lock_to_up_ratio", (nd_lk / nd_up.replace(0, np.nan)).clip(lower=0.0, upper=2.0))
    add_num("d1_nd_log_up_time_h", np.log1p(np.clip(nd_up_h, 0.0, None)))
    add_num("d1_nd_boot_per_up_hour", nd_boot / (nd_up_h.clip(lower=0.0) + 1.0))

    mem_mb = m_nd["nd_mem_total"].map(_parse_mem_mb)
    sd_gb = m_nd["nd_sd_total"].map(_parse_sd_gb)
    add_num("d1_nd_mem_total_mb", mem_mb)
    add_num("d1_nd_sd_total_gb", sd_gb)
    add_num("d1_nd_mem_to_sd_ratio", (mem_mb / (sd_gb * 1024.0).replace(0, np.nan)).clip(lower=0.0, upper=2.0))

    scr_parsed = [_parse_screen(x) for x in m_nd["nd_screen_info"]]
    add_num("d1_nd_screen_area_mp", [x[0] for x in scr_parsed])
    add_num("d1_nd_screen_aspect", [x[1] for x in scr_parsed])
    add_num("d1_nd_os_major", m_nd["nd_os_version"].map(_parse_android_major_num))

    hit_str = m_nd["nd_hit_infos"].fillna("").astype(str)
    hit_vpn = np.where(has_nd == 1.0, hit_str.str.contains("VPN", case=False, regex=False).astype(float), np.nan)
    hit_no_sim = np.where(has_nd == 1.0, hit_str.str.contains("未插入SIM卡", regex=False).astype(float), np.nan)
    hit_dev = np.where(has_nd == 1.0, hit_str.str.contains("开发者模式", regex=False).astype(float), np.nan)
    hit_fake = np.where(has_nd == 1.0, hit_str.str.contains("改机工具", regex=False).astype(float), np.nan)
    hit_root = np.where(has_nd == 1.0, hit_str.str.contains("ROOT|Root", regex=True).astype(float), np.nan)
    hit_old = np.where(has_nd == 1.0, hit_str.str.contains("老旧设备", regex=False).astype(float), np.nan)
    hit_proxy = np.where(has_nd == 1.0, hit_str.str.contains("wifi代理", case=False, regex=False).astype(float), np.nan)
    add_num("d1_nd_hit_vpn", hit_vpn)
    add_num("d1_nd_hit_no_sim", hit_no_sim)
    add_num("d1_nd_hit_dev_mode", hit_dev)
    add_num("d1_nd_hit_fake_tool", hit_fake)
    add_num("d1_nd_hit_root", hit_root)
    add_num("d1_nd_hit_old_dev", hit_old)
    add_num("d1_nd_hit_wifi_proxy", hit_proxy)
    add_num("d1_nd_hit_cnt", np.where(has_nd == 1.0, m_nd["nd_hit_infos"].map(_parse_hit_infos_cnt), np.nan))
    high_risk_sum = np.where(
        has_nd == 1.0,
        np.nan_to_num(hit_vpn, nan=0.0)
        + np.nan_to_num(hit_no_sim, nan=0.0)
        + np.nan_to_num(hit_dev, nan=0.0)
        + np.nan_to_num(hit_fake, nan=0.0),
        np.nan,
    )
    add_num("d1_nd_high_risk_tag_sum", high_risk_sum)

    brand_clean = m_nd["nd_phone_brand"].map(lambda x: _clean_cat(x, upper=True))
    add_num("d1_nd_is_mkopa_brand", np.where(has_nd == 1.0, (brand_clean == "M-KOPA").astype(float), np.nan))

    nd_s = _ts_to_sec(m_nd["nd_create_time"])
    nd_to_order = np.where(np.isfinite(nd_s) & (anc_s >= nd_s), anc_s - nd_s, np.nan)
    add_num("d1_nd_snapshot_age_hours", np.clip(nd_to_order / 3600.0, 0.0, 2160.0))
    add_num("d1_nd_log_nd_to_order_sec", np.log1p(np.clip(nd_to_order, 0.0, None)))

    # =========================================================================
    # Step 5: 域 5 — Tier-1 NetEase 跨自然人（NIN）设备传染图谱
    # =========================================================================
    d1g_map: dict[int, dict[str, float]] = {}
    if len(d_dg):
        order_id_set = set(base["order_id"].tolist())
        g_w = d_dg[d_dg["order_id"].isin(order_id_set)].copy()
        if len(g_w):
            g_anc_s = _ts_to_sec(g_w["anchor_time"])
            g_oth_s = _ts_to_sec(g_w["other_nd_create_time"])
            g_w["_gap_sec"] = g_anc_s - g_oth_s
            g_w = g_w[np.isfinite(g_w["_gap_sec"]) & (g_w["_gap_sec"] > 0.0)].copy()

            self_nin_s = g_w["nin_number"].fillna("").astype(str).str.strip().str.upper()
            other_nin_s = g_w["other_nin_number"].fillna("").astype(str).str.strip().str.upper()
            is_same_nin = (self_nin_s != "") & (other_nin_s != "") & (self_nin_s == other_nin_s)
            g_w["_is_same_nin"] = is_same_nin
            g_w["_is_diff_nin"] = ~is_same_nin
            g_w["_entity_key"] = np.where(
                other_nin_s != "",
                other_nin_s,
                "UID_" + g_w["other_user_id"].fillna(-1).astype(int).astype(str),
            )
            g_w["_funded"] = pd.to_numeric(g_w["other_has_funded"], errors="coerce").fillna(0.0)
            g_w["_settled"] = pd.to_numeric(g_w["other_has_settled"], errors="coerce").fillna(0.0)
            g_w["_overdue"] = pd.to_numeric(g_w["other_has_overdue"], errors="coerce").fillna(0.0)

            for oid, grp in g_w.groupby("order_id", sort=False):
                same_g = grp[grp["_is_same_nin"]]
                diff_g = grp[grp["_is_diff_nin"]]
                all_u_cnt = float(grp["other_user_id"].nunique())
                same_u_cnt = float(same_g["other_user_id"].nunique())

                if len(diff_g):
                    diff_ent = diff_g.groupby("_entity_key", as_index=False).agg(
                        min_gap_sec=("_gap_sec", "min"),
                        funded=("_funded", "max"),
                        settled=("_settled", "max"),
                        overdue=("_overdue", "max"),
                    )
                    diff_nin_cnt = float(len(diff_ent))
                    diff_90d = float((diff_ent["min_gap_sec"] <= 90.0 * 86400.0).sum())
                    diff_30d = float((diff_ent["min_gap_sec"] <= 30.0 * 86400.0).sum())
                    diff_7d = float((diff_ent["min_gap_sec"] <= 7.0 * 86400.0).sum())
                    diff_funded = float((diff_ent["funded"] >= 1.0).sum())
                    diff_settled = float((diff_ent["settled"] >= 1.0).sum())
                    diff_overdue = float((diff_ent["overdue"] >= 1.0).sum())
                    diff_unsettled = float(((diff_ent["funded"] >= 1.0) & (diff_ent["settled"] < 1.0)).sum())
                    hours_last = float(diff_ent["min_gap_sec"].min() / 3600.0)
                else:
                    diff_nin_cnt = diff_90d = diff_30d = diff_7d = 0.0
                    diff_funded = diff_settled = diff_overdue = diff_unsettled = 0.0
                    hours_last = np.nan

                d1g_map[int(oid)] = {
                    "d1g_nd_dev_prior_diff_nin_cnt": diff_nin_cnt,
                    "d1g_nd_dev_prior_diff_nin_90d_cnt": diff_90d,
                    "d1g_nd_dev_prior_diff_nin_30d_cnt": diff_30d,
                    "d1g_nd_dev_prior_diff_nin_7d_cnt": diff_7d,
                    "d1g_nd_dev_prior_same_nin_user_cnt": same_u_cnt,
                    "d1g_nd_dev_prior_all_user_cnt": all_u_cnt,
                    "d1g_nd_dev_prior_diff_nin_funded_cnt": diff_funded,
                    "d1g_nd_dev_prior_diff_nin_settled_cnt": diff_settled,
                    "d1g_nd_dev_prior_diff_nin_overdue_cnt": diff_overdue,
                    "d1g_nd_dev_prior_diff_nin_unsettled_cnt": diff_unsettled,
                    "d1g_nd_dev_prior_diff_nin_overdue_ratio": float(diff_overdue / (diff_funded + 1.0)),
                    "d1g_nd_dev_has_multi_nin_flag": 1.0 if diff_nin_cnt >= 1.0 else 0.0,
                    "d1g_nd_dev_hours_since_last_diff_nin": hours_last,
                    "d1g_nd_dev_log_hours_since_last_diff_nin": float(np.log1p(max(hours_last, 0.0))) if np.isfinite(hours_last) else np.nan,
                }

    has_nd_dev = m_nd["nd_device_id"].fillna("").astype(str).str.strip() != ""
    for cn in (
        "d1g_nd_dev_prior_diff_nin_cnt",
        "d1g_nd_dev_prior_diff_nin_90d_cnt",
        "d1g_nd_dev_prior_diff_nin_30d_cnt",
        "d1g_nd_dev_prior_diff_nin_7d_cnt",
        "d1g_nd_dev_prior_same_nin_user_cnt",
        "d1g_nd_dev_prior_all_user_cnt",
        "d1g_nd_dev_prior_diff_nin_funded_cnt",
        "d1g_nd_dev_prior_diff_nin_settled_cnt",
        "d1g_nd_dev_prior_diff_nin_overdue_cnt",
        "d1g_nd_dev_prior_diff_nin_unsettled_cnt",
        "d1g_nd_dev_prior_diff_nin_overdue_ratio",
        "d1g_nd_dev_has_multi_nin_flag",
    ):
        add_num(cn, [(d1g_map.get(int(oid), {}).get(cn, 0.0) if hd else np.nan) for oid, hd in zip(base["order_id"], has_nd_dev, strict=False)])
    for cn in ("d1g_nd_dev_hours_since_last_diff_nin", "d1g_nd_dev_log_hours_since_last_diff_nin"):
        add_num(cn, [(d1g_map.get(int(oid), {}).get(cn, np.nan) if hd else np.nan) for oid, hd in zip(base["order_id"], has_nd_dev, strict=False)])

    # =========================================================================
    # Step 6: 域 6 — 换机与重装历史
    # =========================================================================
    swap_cnt = pd.to_numeric(m_dh["device_swap_cnt"], errors="coerce").fillna(0.0)
    reinst_cnt = pd.to_numeric(m_dh["app_reinstall_cnt"], errors="coerce").fillna(0.0)
    add_num("d2_device_swap_cnt", swap_cnt)
    add_num("d2_extra_swap_cnt", (swap_cnt - 1.0).clip(lower=0.0))
    add_num("d2_is_real_swap", (swap_cnt >= 2.0).astype(float))
    add_num("d2_device_swap_7d_cnt", pd.to_numeric(m_dh["device_swap_7d_cnt"], errors="coerce").fillna(0.0))
    add_num("d2_device_swap_after_credit_cnt", pd.to_numeric(m_dh["device_swap_after_credit_cnt"], errors="coerce").fillna(0.0))
    add_num("d2_app_reinstall_cnt", reinst_cnt)
    add_num("d2_extra_reinstall_cnt", (reinst_cnt - 1.0).clip(lower=0.0))
    add_num("d2_is_real_reinstall", (reinst_cnt >= 2.0).astype(float))
    add_num("d2_distinct_swap_device_cnt", pd.to_numeric(m_dh["distinct_swap_new_device_cnt"], errors="coerce").fillna(0.0))
    add_num("d2_distinct_reinstall_device_cnt", pd.to_numeric(m_dh["distinct_reinstall_device_cnt"], errors="coerce").fillna(0.0))
    swap_s = _ts_to_sec(m_dh["last_device_swap_time"])
    swap_gap = np.where(np.isfinite(swap_s) & (anc_s >= swap_s), anc_s - swap_s, np.nan)
    add_num("d2_secs_since_last_swap", swap_gap)
    add_num("d2_log_secs_since_last_swap", np.log1p(np.clip(swap_gap, 0.0, None)))
    add_num("d2_has_valid_gaid", m_dh["ue_gaid"].map(_is_valid_gaid))

    # =========================================================================
    # Step 7: 域 7 — 静态 KYC 画像、收入负债比与安装归因漏斗
    # =========================================================================
    reg_s = _ts_to_sec(m_ka["user_reg_time"])
    r2o_sec = np.where(np.isfinite(reg_s) & (anc_s >= reg_s), anc_s - reg_s, np.nan)
    r2c_sec = np.where(np.isfinite(reg_s) & np.isfinite(cred_s) & (cred_s >= reg_s), cred_s - reg_s, np.nan)
    add_num("d3_reg_to_order_hours", np.clip(r2o_sec / 3600.0, 0.0, 2160.0))
    add_num("d3_log_reg_to_order_sec", np.log1p(np.clip(r2o_sec, 0.0, None)))
    add_num("d3_reg_to_credit_hours", np.clip(r2c_sec / 3600.0, 0.0, 2160.0))

    clk_num = pd.to_numeric(m_ka["click_timestamp"], errors="coerce")
    inst_num = pd.to_numeric(m_ka["install_timestamp"], errors="coerce")
    clk_sec = np.where(clk_num > 1e12, clk_num / 1000.0, clk_num)
    inst_sec = np.where(inst_num > 1e12, inst_num / 1000.0, inst_num)
    c2i = np.where(np.isfinite(clk_sec) & np.isfinite(inst_sec) & (inst_sec >= clk_sec), inst_sec - clk_sec, np.nan)
    i2o = np.where(np.isfinite(inst_sec) & (anc_s >= inst_sec), (anc_s - inst_sec) / 3600.0, np.nan)
    add_num("d3_click_to_install_sec", c2i)
    add_num("d3_install_to_order_hours", np.clip(i2o, 0.0, 2160.0))
    add_num("d3_gad_source", m_ka["gad_source"])
    add_num("d3_has_gclid", m_ka["has_gclid"])
    utm_clean = m_ka["utm_source"].map(lambda x: _clean_cat(x, upper=False))
    add_num("d3_is_google_play_utm", (utm_clean == "google-play").astype(float))
    inv = pd.to_numeric(m_ka["inviter_user_id"], errors="coerce")
    add_num("d3_has_inviter", np.where(inv.notna() & (inv > 0), 1.0, 0.0))
    add_num("d3_has_appsflyer_id", pd.to_numeric(m_ka["has_appsflyer_id"], errors="coerce").fillna(0.0))

    gen_norm = m_ka["kyc_gender"].map(_normalize_gender)
    is_male = np.where(gen_norm == "M", 1.0, np.where(gen_norm == "F", 0.0, np.nan))
    ages = [_parse_age_years(dob, at) for dob, at in zip(m_ka["kyc_birthday"], base["anchor_time"], strict=False)]
    is_ym = [1.0 if (m == 1.0 and np.isfinite(a) and a < 26.0) else (0.0 if (np.isfinite(m) and np.isfinite(a)) else np.nan) for m, a in zip(is_male, ages, strict=False)]
    add_num("d4_is_male", is_male)
    add_num("d4_age_kyc", ages)
    add_num("d4_is_young_male", is_ym)

    loan_amt_req = pd.to_numeric(m_ka["uli_loan_amount"], errors="coerce").fillna(pd.to_numeric(m_ka["ui_loan_amount"], errors="coerce"))
    loan_amt_req = loan_amt_req.where(loan_amt_req > 0.0, np.nan).clip(upper=20_000_000.0)
    inc_amt = pd.to_numeric(m_ka["uli_monthly_income"], errors="coerce").fillna(pd.to_numeric(m_ka["ui_monthly_income"], errors="coerce"))
    inc_amt = inc_amt.where(inc_amt > 0.0, np.nan).clip(upper=50_000_000.0)
    exp_amt = pd.to_numeric(m_ka["uli_monthly_expenses"], errors="coerce").where(lambda s: s > 0.0, np.nan).clip(upper=50_000_000.0)
    add_num("d4_req_loan_amount", loan_amt_req)
    add_num("d4_monthly_income", inc_amt)
    add_num("d4_monthly_expenses", exp_amt)
    add_num("d4_loan_to_income_ratio", (loan_amt_req / inc_amt.replace(0.0, np.nan)).clip(lower=0.0, upper=10.0))
    add_num("d4_expense_to_income_ratio", (exp_amt / inc_amt.replace(0.0, np.nan)).clip(lower=0.0, upper=5.0))
    add_num("d4_apply_to_income_ratio", (apply_amt / inc_amt.replace(0.0, np.nan)).clip(lower=0.0, upper=10.0))
    add_num("d4_years_of_employment", pd.to_numeric(m_ka["uli_years_of_employment"], errors="coerce").clip(lower=0.0, upper=60.0))

    telco_pref = m_ka["kyc_phone"].fillna(base["user_phone"]).map(_extract_ug_telco_prefix)
    add_num("d4_is_airtel_prefix", telco_pref.isin({"70", "75", "74"}).astype(float))
    add_num("d4_is_mtn_prefix", telco_pref.isin({"77", "78", "76"}).astype(float))

    email_missing: list[float] = []
    email_local_len: list[float] = []
    email_digit: list[float] = []
    email_name_ov: list[float] = []
    email_non_gmail: list[float] = []
    email_domains: list[str] = []
    name_token_cnts: list[float] = []

    for i in range(len(base)):
        kt = kyc_tokens_list[i]
        name_token_cnts.append(float(len(kt)) if kt else np.nan)
        em = str(m_ka.iloc[i].get("kyc_email") or "").strip().lower()
        if "@" in em:
            loc_p, dom_p = em.split("@", 1)
            dom_c = dom_p.strip()
            email_missing.append(0.0)
            email_local_len.append(float(len(loc_p)))
            email_digit.append(sum(ch.isdigit() for ch in loc_p) / max(len(loc_p), 1))
            email_name_ov.append(1.0 if any(t in loc_p for t in kt if len(t) >= 3) else 0.0)
            email_non_gmail.append(0.0 if dom_c == "gmail.com" else 1.0)
            email_domains.append(dom_c if dom_c else "__MISSING__")
        else:
            email_missing.append(1.0)
            email_local_len.append(np.nan)
            email_digit.append(np.nan)
            email_name_ov.append(np.nan)
            email_non_gmail.append(np.nan)
            email_domains.append("__MISSING__")

    add_num("d4_email_missing", email_missing)
    add_num("d4_email_local_len", email_local_len)
    add_num("d4_email_digit_ratio", email_digit)
    add_num("d4_email_name_overlap", email_name_ov)
    add_num("d4_email_is_non_gmail", email_non_gmail)
    add_num("d4_name_token_cnt", name_token_cnts)

    # =========================================================================
    # Step 8: 域 8 — 稳态窗口 GPS 定位轨迹（2026-05+，无覆盖断崖）
    # =========================================================================
    d7_map: dict[int, dict[str, Any]] = {}
    if len(d_loc):
        d7_w = d_loc[d_loc["order_id"].isin(oid_filter)].copy()
        if len(d7_w):
            d7_w["loc_create_time"] = pd.to_datetime(d7_w["loc_create_time"], errors="coerce")
            d7_w["_mock"] = pd.to_numeric(d7_w["mock_location_flag"], errors="coerce").fillna(0.0)
            d7_w["_acc"] = pd.to_numeric(d7_w["gps_accuracy_meters"], errors="coerce")
            d7_w["_gdist"] = pd.to_numeric(d7_w["grid_distance_meters"], errors="coerce")
            d7_w = d7_w.sort_values(["order_id", "loc_create_time"], kind="mergesort")
            agg7 = d7_w.groupby("order_id", as_index=True).agg(
                loc_cnt=("order_id", "size"),
                city_cnt=("locality", "nunique"),
                h3_cnt=("h3_index", "nunique"),
                admin_area=("admin_area", "last"),
                gps_acc_mean=("_acc", "mean"),
                mock_cnt=("_mock", "sum"),
                grid_dist_mean=("_gdist", "mean"),
            )
            d7_map = agg7.to_dict(orient="index")

    has_loc = [1.0 if int(oid) in d7_map else 0.0 for oid in base["order_id"]]
    city_cnt_arr = [float(d7_map[int(oid)]["city_cnt"]) if int(oid) in d7_map else np.nan for oid in base["order_id"]]
    h3_cnt_arr = [float(d7_map[int(oid)]["h3_cnt"]) if int(oid) in d7_map else np.nan for oid in base["order_id"]]
    acc_arr = [
        float(d7_map[int(oid)]["gps_acc_mean"]) if (int(oid) in d7_map and pd.notna(d7_map[int(oid)]["gps_acc_mean"])) else np.nan
        for oid in base["order_id"]
    ]
    gdist_arr = [
        float(d7_map[int(oid)]["grid_dist_mean"]) if (int(oid) in d7_map and pd.notna(d7_map[int(oid)]["grid_dist_mean"])) else np.nan
        for oid in base["order_id"]
    ]
    add_num("d7_has_location", has_loc)
    add_num("d7_loc_record_cnt", [float(d7_map[int(oid)]["loc_cnt"]) if int(oid) in d7_map else 0.0 for oid in base["order_id"]])
    add_num("d7_loc_distinct_city_cnt", city_cnt_arr)
    add_num("d7_loc_distinct_h3_cnt", h3_cnt_arr)
    add_num("d7_loc_city_zero_flag", [1.0 if (hl == 1.0 and cc == 0.0) else 0.0 for hl, cc in zip(has_loc, city_cnt_arr, strict=False)])
    add_num("d7_gps_acc_mean", acc_arr)
    add_num("d7_mock_loc_cnt", [float(d7_map[int(oid)]["mock_cnt"]) if int(oid) in d7_map else 0.0 for oid in base["order_id"]])
    add_num("d7_grid_dist_mean", gdist_arr)

    # =========================================================================
    # Step 9: 域 9 — 跨 UG 租户（85/89/90/91/92）同 NIN 共债与在逾压力
    # =========================================================================
    d5_map: dict[int, dict[str, float]] = {}
    if len(d_cd):
        d5_w = d_cd[d_cd["order_id"].isin(oid_filter)].copy()
        if len(d5_w):
            anc5_s = _ts_to_sec(d5_w["anchor_time"])
            hc5_s = _ts_to_sec(d5_w["hist_create_time"])
            hl5_s = _ts_to_sec(d5_w["hist_loan_time"])
            hd5_s = _ts_to_sec(d5_w["hist_first_must_refund_time"])
            d5_w["_gap_days"] = (anc5_s - hc5_s) / 86400.0
            d5_w["_is_funded"] = np.isfinite(hl5_s) & (hl5_s < anc5_s)
            d5_w["_is_settled"] = d5_w["_is_funded"] & (pd.to_numeric(d5_w["pit_has_settled_repay"], errors="coerce").fillna(0) == 1)
            d5_w["_is_unsettled"] = d5_w["_is_funded"] & (~d5_w["_is_settled"])
            d5_w["_is_overdue"] = d5_w["_is_unsettled"] & np.isfinite(hd5_s) & (hd5_s < anc5_s)
            d5_w = d5_w[np.isfinite(d5_w["_gap_days"]) & (d5_w["_gap_days"] > 0.0)]
            if len(d5_w):
                d5_w = d5_w.sort_values(["order_id", "hist_order_id"], kind="mergesort").drop_duplicates(["order_id", "hist_order_id"], keep="last")
                for oid, grp in d5_w.groupby("order_id", sort=False):
                    n_all = float(len(grp))
                    n_funded = float(grp["_is_funded"].sum())
                    n_settled = float(grp["_is_settled"].sum())
                    n_unsettled = float(grp["_is_unsettled"].sum())
                    n_overdue = float(grp["_is_overdue"].sum())
                    days_last = float(grp["_gap_days"].min())
                    f_amts = pd.to_numeric(grp.loc[grp["_is_funded"], "hist_loan_amount"], errors="coerce").dropna()
                    d5_map[int(oid)] = {
                        "d5_co_prior_order_cnt": n_all,
                        "d5_co_distinct_tenant_cnt": float(grp["hist_tenant_id"].nunique()),
                        "d5_co_funded_cnt": n_funded,
                        "d5_co_apply_unfunded_cnt": float(max(0.0, n_all - n_funded)),
                        "d5_co_settled_cnt": n_settled,
                        "d5_co_unsettled_funded_cnt": n_unsettled,
                        "d5_co_overdue_at_anchor_cnt": n_overdue,
                        "d5_co_settled_ratio": float(n_settled / (n_funded + 1.0)),
                        "d5_co_prior_7d_cnt": float((grp["_gap_days"] <= 7.0).sum()),
                        "d5_co_prior_30d_cnt": float((grp["_gap_days"] <= 30.0).sum()),
                        "d5_co_days_since_last_app": days_last,
                        "d5_co_urgent_unsettled_3d": 1.0 if (days_last <= 3.0 and n_settled == 0.0) else 0.0,
                        "d5_co_total_funded_amt": float(f_amts.sum()) if len(f_amts) else 0.0,
                        "d5_co_max_funded_amt": float(f_amts.max()) if len(f_amts) else 0.0,
                    }

    for cn, def_v in (
        ("d5_co_prior_order_cnt", 0.0),
        ("d5_co_distinct_tenant_cnt", 0.0),
        ("d5_co_funded_cnt", 0.0),
        ("d5_co_apply_unfunded_cnt", 0.0),
        ("d5_co_settled_cnt", 0.0),
        ("d5_co_unsettled_funded_cnt", 0.0),
        ("d5_co_overdue_at_anchor_cnt", 0.0),
        ("d5_co_settled_ratio", 0.0),
        ("d5_co_prior_7d_cnt", 0.0),
        ("d5_co_prior_30d_cnt", 0.0),
        ("d5_co_days_since_last_app", np.nan),
        ("d5_co_urgent_unsettled_3d", 0.0),
        ("d5_co_total_funded_amt", 0.0),
        ("d5_co_max_funded_amt", 0.0),
    ):
        add_num(cn, [d5_map.get(int(oid), {}).get(cn, def_v) for oid in base["order_id"]])

    # =========================================================================
    # Step 10: 离散类别特征列（供折内 LoopFoldWoEEncoder 拟合）
    # =========================================================================
    nd_net_num = pd.to_numeric(m_nd["nd_network_type"], errors="coerce")
    add_cat("cat_wallet_network", [str(int(v)) if pd.notna(v) else "__MISSING__" for v in w_net])
    add_cat("cat_order_app_name", m_ob["order_app_name"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_telco_prefix", telco_pref)
    add_cat("cat_nd_phone_brand", brand_clean)
    add_cat("cat_nd_model", m_nd["nd_model"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_nd_network_type", [str(int(v)) if pd.notna(v) else "__MISSING__" for v in nd_net_num])
    add_cat("cat_nd_os_major", m_nd["nd_os_version"].map(_parse_android_major_str))
    add_cat("cat_email_domain", email_domains)
    add_cat("cat_utm_source", utm_clean)
    add_cat("cat_reg_app_from", m_ka["reg_app_from"].map(lambda x: _clean_cat(x, upper=False)))
    add_cat("cat_uli_employment_type", m_ka["uli_employment_type"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_uli_industry", m_ka["uli_industry"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_admin_area", [_clean_cat(d7_map[int(oid)]["admin_area"], upper=True) if int(oid) in d7_map else "__MISSING__" for oid in base["order_id"]])

    merged = pd.DataFrame(cols, index=base.index)
    return merged, num_cols, cat_cols


def materialize_modeling_table(dataset_dir: Path | None = None) -> Path:
    """将全量无状态特征与评估标签合并落盘至 `modeling_table.parquet`（严格按 NIN 首单去重）。"""
    project_root = Path(__file__).resolve().parents[1]
    ds_dir = (dataset_dir or (project_root / "tmp" / "datasets" / "prod" / "ug_a_order")).resolve()

    spine = pd.read_parquet(ds_dir / "spine.parquet")
    spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
    spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort")
    if "nin_number" in spine.columns:
        spine = spine.drop_duplicates("nin_number", keep="first")
    spine = spine.reset_index(drop=True)

    eval_path = ds_dir / "domain_eval_labels.parquet"
    if eval_path.exists():
        eval_df = pd.read_parquet(eval_path)
        extra_cols = [c for c in ("fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
        if extra_cols:
            spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

    feat_df, num_cols, cat_cols = build_ug_a_order_feature_frame(ds_dir, spine_override=spine)
    dup_cols = [c for c in feat_df.columns if c in spine.columns]
    combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
    out_path = ds_dir / "modeling_table.parquet"
    combined.to_parquet(out_path, index=False)
    print(f"Materialized modeling_table: rows={len(combined)}, num_cols={len(num_cols)}, cat_cols={len(cat_cols)} -> {out_path}")
    return out_path


if __name__ == "__main__":
    materialize_modeling_table()
