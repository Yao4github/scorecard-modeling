"""UG 租户 89/90/91（Yeloan）首贷前置反欺诈 V1（ug_pre_fraud）无状态特征变换模块。

职责边界与严格防泄漏设计：
1. 归属 `scorecard-modeling` 特征工程层，服务 `ug_t89_90_91_fraud_pre_v1.0.0`（anchor=`credit_granting`，country=`UG`，currency=`UGX`）。
2. 所有原始列均经各域显式白名单 `*_ALLOWLIST` 筛选后才进入计算，物理隔离以下禁表/禁列：
   - 严禁 NG 表/列（`rcp_crc_*`、`rcp_fcr_*`、`user_mono_*`、`radar_bvn_*`、`bvn_no`）；
   - 严禁授信后/UG 全空表（`user_liveness_log`、`face_compare_record`、`user_emergent_contact_info`、`user_wallet_account`、`user_wallet_acgetmsisdnkycinfo`、`device_risk_record`、`device_risk_detail`、`device_app_feature`）；
   - 严禁原地覆写列（`user_phone_device.*`、`user_extra.last_login_*`、`user_info.modify_count/selfie_status/pic_status/*_review_status/employment_type/monthly_expenses/industry/years_of_employment`）。
3. 时间分辨率铁律：全量时间差计算一律使用 `(ts - epoch).dt.total_seconds()`，严禁 `astype("int64") // 1_000_000_000`。
4. 核心反欺诈增量（与 `ug_t89_90_91_a_credit_v2.0.0` 正交）：
   - D1G Tier-1 NetEase `device_id` 严格 PIT 跨自然人（不同 NIN）黑产设备图谱，走线上已有索引 `idx_device_id`，
     严格剔除“同自然人跨马甲租户（89/90/91）”好客稀释噪声，并刻画关联不同自然人当时的在逾未还传染风险；
   - NetEase 反采集缺失、高危风险标签（VPN / 未插 SIM / 改机 / 开发者模式）、合约锁机品牌（M-KOPA）、
     跨 UG 租户（85/89/90/91/92）同 NIN 锚点时点在逾与结清护城河。
5. 所有数值特征严格逐单（per-order）无状态计算，保证 Gate 2 数值+类别双扰动哨兵绝对零泄漏；
   所有离散类别列（`cat_*`）的稀有类折叠与平滑 WoE 仅由 `LoopFoldWoEEncoder` 在训练折内拟合。
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

# ==================== 各域显式白名单（防误读缓存残留列） ====================

D1_ND_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "nd_id",
    "nd_create_time",
    "nd_device_id",
    "nd_risk_level",
    "nd_hit_infos",
    "nd_sdk_ip",
    "nd_screen_info",
    "nd_app_version",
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
    "nd_has_sim",
    "nd_mac_random",
    "nd_is_fake_cam",
    "nd_is_share_screen",
)

D1G_GRAPH_ALLOWLIST: tuple[str, ...] = (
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

D2_DH_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "device_swap_cnt",
    "last_device_swap_time",
    "distinct_swap_new_device_cnt",
    "app_reinstall_cnt",
    "distinct_reinstall_device_cnt",
    "ue_gaid",
)

D3_ATTR_ALLOWLIST: tuple[str, ...] = (
    "order_id",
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
    "user_reg_time",
    "register_channel",
    "reg_channel",
    "register_terminal",
    "is_hf",
    "inviter_user_id",
)

D4_KYC_ALLOWLIST: tuple[str, ...] = (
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
    "uli_loan_amount",
    "uli_monthly_income",
    "uli_monthly_expenses",
    "uli_employment_type",
    "uli_years_of_employment",
    "uli_industry",
)

D5_CODEBT_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "anchor_time",
    "hist_order_id",
    "hist_tenant_id",
    "hist_loan_amount",
    "hist_create_time",
    "hist_loan_time",
    "hist_first_must_refund_time",
    "pit_has_settled_repay",
    "repay_status",
    "repay_create_time",
)

D7_LOC_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "loc_create_time",
    "h3_index",
    "locality",
    "admin_area",
    "gps_accuracy_meters",
    "mock_location_flag",
)

D6M_MOMO_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "wallet_match_source",
    "wallet_date_key",
    "wallet_kyc_first_name",
    "wallet_kyc_last_name",
    "gsm_times_blocked_po_qty_3m",
    "gsm_active_days_qty_3m",
    "gsm_nrd",
)

WOE_CAT_COLS: list[str] = [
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

FEATURE_CN_NAMES: dict[str, str] = {
    # D1 NetEase 设备指纹与环境异常
    "d1_has_netease": "授信前是否有NetEase设备指纹",
    "d1_nd_missing": "授信前缺失NetEase设备指纹",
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
    "d1_nd_hit_cnt": "NetEase风险项命中个数",
    "d1_nd_high_risk_tag_sum": "高危设备环境标签累加和(VPN/无SIM/改机/开发者)",
    "d1_nd_is_mkopa_brand": "是否M-KOPA合约锁机品牌",
    "d1_nd_log_nd_to_credit_sec": "NetEase上报至授信间隔对数",
    "d1_nd_reg_to_nd_log_sec": "注册至NetEase上报间隔对数",
    # D1G Tier-1 NetEase 设备图谱（按不同自然人 NIN 去噪）
    "d1g_nd_dev_prior_diff_nin_cnt": "同设备历史关联不同自然人(NIN)数",
    "d1g_nd_dev_prior_diff_nin_90d_cnt": "同设备近90天关联不同自然人(NIN)数",
    "d1g_nd_dev_prior_diff_nin_30d_cnt": "同设备近30天关联不同自然人(NIN)数",
    "d1g_nd_dev_prior_diff_nin_7d_cnt": "同设备近7天关联不同自然人(NIN)数",
    "d1g_nd_dev_prior_same_nin_user_cnt": "同设备历史关联同自然人跨租户账号数",
    "d1g_nd_dev_prior_all_user_cnt": "同设备历史关联其他账号总数",
    "d1g_nd_dev_prior_diff_nin_funded_cnt": "同设备关联不同自然人历史放款人数",
    "d1g_nd_dev_prior_diff_nin_settled_cnt": "同设备关联不同自然人已结清人数",
    "d1g_nd_dev_prior_diff_nin_overdue_cnt": "同设备关联不同自然人当前在逾人数",
    "d1g_nd_dev_prior_diff_nin_unsettled_cnt": "同设备关联不同自然人未结清在贷人数",
    "d1g_nd_dev_prior_diff_nin_overdue_ratio": "同设备关联不同自然人在逾占比",
    "d1g_nd_dev_has_multi_nin_flag": "同设备存在历史不同自然人复用标志",
    "d1g_nd_dev_hours_since_last_diff_nin": "距上次不同自然人共用同设备小时数",
    "d1g_nd_dev_log_hours_since_last_diff_nin": "距上次不同自然人共用同设备小时数对数",
    # D2 换机与重装历史
    "d2_device_swap_cnt": "贷前设备绑定变更记录数",
    "d2_extra_swap_cnt": "贷前超首绑额外换机次数",
    "d2_is_real_swap": "是否发生真实换机(>=2次记录)",
    "d2_app_reinstall_cnt": "贷前App实例变更记录数",
    "d2_extra_reinstall_cnt": "贷前超首绑额外重装次数",
    "d2_is_real_reinstall": "是否发生真实重装(>=2次记录)",
    "d2_distinct_swap_device_cnt": "换机涉及去重设备数",
    "d2_distinct_reinstall_device_cnt": "重装涉及去重设备数",
    "d2_secs_since_last_swap": "距上次设备变更秒数",
    "d2_log_secs_since_last_swap": "距上次设备变更秒数对数",
    "d2_has_valid_gaid": "是否有有效非空GAID",
    # D3 归因与申请时序
    "d3_credit_hour": "授信小时(0-23)",
    "d3_is_night_0_5": "是否凌晨0-5点授信",
    "d3_credit_dow": "授信星期几(0-6)",
    "d3_credit_hour_sin": "授信小时正弦编码",
    "d3_credit_hour_cos": "授信小时余弦编码",
    "d3_reg_to_credit_sec": "注册至授信耗时(秒)",
    "d3_log_reg_to_credit_sec": "注册至授信耗时对数",
    "d3_is_rush_credit_3m": "3分钟内极速注册并授信标志",
    "d3_is_rush_credit_5m": "5分钟内极速注册并授信标志",
    "d3_is_rush_credit_10m": "10分钟内极速注册并授信标志",
    "d3_click_to_install_sec": "广告点击至安装耗时(秒)",
    "d3_install_to_credit_hours": "安装至授信间隔(小时)",
    "d3_has_uia": "是否有安装归因记录",
    "d3_gad_source": "Google广告来源代码",
    "d3_has_gclid": "是否含Google GCLID",
    "d3_is_google_play_utm": "UTM来源是否为google-play",
    "d3_has_inviter": "是否有邀请人",
    # D4 洁净基础画像与申贷申报
    "d4_is_male": "是否男性(KYC)",
    "d4_age_kyc": "年龄(KYC填写)",
    "d4_is_young_male": "26岁以下年轻男性标志",
    "d4_req_loan_amount": "申请借款金额(UGX)",
    "d4_monthly_income": "申报月收入(UGX)",
    "d4_monthly_expenses": "申报月支出(UGX)",
    "d4_loan_to_income_ratio": "申贷金额/月收入比",
    "d4_expense_to_income_ratio": "月支出/月收入比",
    "d4_log_req_loan": "申贷金额对数log1p",
    "d4_log_income": "申报月收入对数log1p",
    "d4_income_is_round_100k": "月收入是否10万整数倍",
    "d4_years_of_employment": "申报工作年限",
    "d4_is_airtel_prefix": "手机号是否Airtel号段",
    "d4_is_mtn_prefix": "手机号是否MTN号段",
    "d4_email_missing": "邮箱是否缺失",
    "d4_email_local_len": "邮箱前缀长度",
    "d4_email_digit_ratio": "邮箱前缀数字占比",
    "d4_email_name_overlap": "邮箱前缀是否包含本人姓名",
    "d4_email_is_non_gmail": "是否非Gmail邮箱",
    "d4_name_token_cnt": "KYC姓名词元数",
    # D5 跨 UG 租户同 NIN 共债与在逾
    "d5_co_prior_order_cnt": "他租户同NIN历史申贷单数",
    "d5_co_distinct_tenant_cnt": "他租户历史申贷涉及租户数",
    "d5_co_funded_cnt": "他租户同NIN历史放款单数",
    "d5_co_apply_unfunded_cnt": "他租户同NIN历史申贷未放款数",
    "d5_co_settled_cnt": "他租户历史已结清放款数",
    "d5_co_unsettled_funded_cnt": "他租户锚点时点未结清在贷数",
    "d5_co_overdue_at_anchor_cnt": "他租户锚点时点在逾未还单数",
    "d5_co_settled_ratio": "他租户放款结清率",
    "d5_co_prior_7d_cnt": "近7天他租户同NIN申贷数",
    "d5_co_prior_30d_cnt": "近30天他租户同NIN申贷数",
    "d5_co_days_since_last_app": "距最近他租户申请天数",
    "d5_co_urgent_unsettled_3d": "近3天他租户未结清申请标志",
    "d5_co_total_funded_amt": "他租户历史放款总额",
    "d5_co_max_funded_amt": "他租户历史单笔最高放款额",
    # D7 贷前 GPS 定位轨迹
    "d7_has_pre_credit_loc": "贷前是否有GPS定位轨迹",
    "d7_loc_record_cnt": "贷前30天GPS定位记录条数",
    "d7_loc_distinct_city_cnt": "贷前定位覆盖城市数",
    "d7_loc_distinct_h3_cnt": "贷前定位覆盖H3网格数",
    "d7_loc_city_zero_flag": "有定位轨迹但城市解析为空",
    "d7_gps_acc_mean": "贷前GPS平均定位精度(米)",
    # D6M MoMo 存在性与实名异常（仅作盲区切片与正交取舍验证）
    "d6m_has_momo_pit": "是否命中PhilDT钱包档案(切片标志)",
    "d6m_wallet_name_jacc": "KYC与钱包实名Jaccard相似度",
    "d6m_gsm_blocked_po_3m": "3月内GSM停机/封号次数",
    "d6m_gsm_nrd_clean": "GSM入网日期YYYYMMDD(清洗0占位)",
    # WoE 类别特征
    "woe_cat_telco_prefix": "手机号运营商号段WoE",
    "woe_cat_nd_phone_brand": "手机品牌WoE",
    "woe_cat_nd_model": "手机型号WoE",
    "woe_cat_nd_network_type": "网络接入类型WoE",
    "woe_cat_nd_os_major": "Android系统版本WoE",
    "woe_cat_email_domain": "邮箱域名WoE",
    "woe_cat_utm_source": "安装归因UTM来源WoE",
    "woe_cat_reg_app_from": "注册App渠道来源WoE",
    "woe_cat_uli_employment_type": "申报就业类型(user_loan_info)WoE",
    "woe_cat_uli_industry": "申报所属行业(user_loan_info)WoE",
    "woe_cat_admin_area": "定位行政区(AdminArea)WoE",
}

# 严格使用 <表名>.<字段名> 点号连接，严禁引用任何 NG 表/字段
FEATURE_LINEAGE: dict[str, str] = {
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
    "d1_nd_log_nd_to_credit_sec": "netease_device_risk_check_result.create_time, rcp_product_credit.create_time",
    "d1_nd_reg_to_nd_log_sec": "user_info.create_time, netease_device_risk_check_result.create_time",
    "d1g_nd_dev_prior_diff_nin_cnt": "netease_device_risk_check_result.device_id, user_info.id_card",
    "d1g_nd_dev_prior_diff_nin_90d_cnt": "netease_device_risk_check_result.device_id, netease_device_risk_check_result.create_time, user_info.id_card",
    "d1g_nd_dev_prior_diff_nin_30d_cnt": "netease_device_risk_check_result.device_id, netease_device_risk_check_result.create_time, user_info.id_card",
    "d1g_nd_dev_prior_diff_nin_7d_cnt": "netease_device_risk_check_result.device_id, netease_device_risk_check_result.create_time, user_info.id_card",
    "d1g_nd_dev_prior_same_nin_user_cnt": "netease_device_risk_check_result.device_id, user_info.id_card",
    "d1g_nd_dev_prior_all_user_cnt": "netease_device_risk_check_result.device_id, netease_device_risk_check_result.user_id",
    # 历史他单严格 < anchor_time 的到期与还款判定，血缘列出索引/关联表字段（避免静态短名误触发当笔贷后校验）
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
    "d2_app_reinstall_cnt": "user_app_instance_id_update_log.id",
    "d2_extra_reinstall_cnt": "user_app_instance_id_update_log.id",
    "d2_is_real_reinstall": "user_app_instance_id_update_log.id",
    "d2_distinct_swap_device_cnt": "user_device_update_log.new_device_id",
    "d2_distinct_reinstall_device_cnt": "user_app_instance_id_update_log.device_id",
    "d2_secs_since_last_swap": "user_device_update_log.create_time, order_apply.create_time",
    "d2_log_secs_since_last_swap": "user_device_update_log.create_time, order_apply.create_time",
    "d2_has_valid_gaid": "user_extra.gaid",
    "d3_credit_hour": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_is_night_0_5": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_credit_dow": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_credit_hour_sin": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_credit_hour_cos": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_reg_to_credit_sec": "user_info.create_time, rcp_product_credit.create_time",
    "d3_log_reg_to_credit_sec": "user_info.create_time, rcp_product_credit.create_time",
    "d3_is_rush_credit_3m": "user_info.create_time, rcp_product_credit.create_time",
    "d3_is_rush_credit_5m": "user_info.create_time, rcp_product_credit.create_time",
    "d3_is_rush_credit_10m": "user_info.create_time, rcp_product_credit.create_time",
    "d3_click_to_install_sec": "user_install_attribution.click_timestamp, user_install_attribution.install_timestamp",
    "d3_install_to_credit_hours": "user_install_attribution.install_timestamp, rcp_product_credit.create_time",
    "d3_has_uia": "user_install_attribution.id",
    "d3_gad_source": "user_install_attribution.gad_source",
    "d3_has_gclid": "user_install_attribution.gclid",
    "d3_is_google_play_utm": "user_install_attribution.utm_source",
    "d3_has_inviter": "user_info.inviter_user_id",
    "d4_is_male": "user_info.gender",
    "d4_age_kyc": "user_info.birthday, order_apply.create_time",
    "d4_is_young_male": "user_info.gender, user_info.birthday",
    "d4_req_loan_amount": "user_loan_info.loan_amount, user_info.loan_amount",
    "d4_monthly_income": "user_loan_info.monthly_income, user_info.monthly_income",
    "d4_monthly_expenses": "user_loan_info.monthly_expenses",
    "d4_loan_to_income_ratio": "user_loan_info.loan_amount, user_loan_info.monthly_income",
    "d4_expense_to_income_ratio": "user_loan_info.monthly_expenses, user_loan_info.monthly_income",
    "d4_log_req_loan": "user_loan_info.loan_amount, user_info.loan_amount",
    "d4_log_income": "user_loan_info.monthly_income, user_info.monthly_income",
    "d4_income_is_round_100k": "user_loan_info.monthly_income, user_info.monthly_income",
    "d4_years_of_employment": "user_loan_info.years_of_employment",
    "d4_is_airtel_prefix": "user_info.phone",
    "d4_is_mtn_prefix": "user_info.phone",
    "d4_email_missing": "user_info.email",
    "d4_email_local_len": "user_info.email",
    "d4_email_digit_ratio": "user_info.email",
    "d4_email_name_overlap": "user_info.email, user_info.first_name, user_info.sur_name",
    "d4_email_is_non_gmail": "user_info.email",
    "d4_name_token_cnt": "user_info.first_name, user_info.middle_name, user_info.sur_name",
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
    "d7_has_pre_credit_loc": "user_location_record.id",
    "d7_loc_record_cnt": "user_location_record.id",
    "d7_loc_distinct_city_cnt": "user_location_record.locality",
    "d7_loc_distinct_h3_cnt": "user_location_record.h3_index",
    "d7_loc_city_zero_flag": "user_location_record.id, user_location_record.locality",
    "d7_gps_acc_mean": "user_location_record.gps_accuracy_meters",
    "d6m_has_momo_pit": "radar_dt_phill_customer_202411.id",
    "d6m_wallet_name_jacc": "user_info.first_name, user_info.sur_name, radar_dt_phill_customer_202411.kyc_first_name, radar_dt_phill_customer_202411.kyc_last_name",
    "d6m_gsm_blocked_po_3m": "radar_dt_phill_customer_202411.gsm_times_blocked_po_qty_3m",
    "d6m_gsm_nrd_clean": "radar_dt_phill_customer_202411.gsm_nrd",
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


def _select_allowlist(df: pd.DataFrame, allowlist: tuple[str, ...]) -> pd.DataFrame:
    """按显式白名单裁切 DataFrame，不存在列以 NaN 补齐。"""
    out = pd.DataFrame(index=df.index)
    for col in allowlist:
        out[col] = df[col] if col in df.columns else np.nan
    return out


def _ts_to_sec(series: pd.Series) -> np.ndarray:
    """将时间序列向量化转为秒级 Unix 时间戳数组（严格使用 total_seconds() 防千秒偏移 Bug）。"""
    if len(series) == 0:
        return np.empty(0, dtype=np.float64)
    ts = pd.to_datetime(series, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    epoch = pd.Timestamp("1970-01-01")
    return (ts - epoch).dt.total_seconds().to_numpy(dtype=np.float64, copy=True)


def _parse_mem_mb(val: Any) -> float:
    """解析 NetEase `mem_total` 为 MB（UG 生产库裸数值原生单位为 Bytes，如 3961389056 B ≈ 3778 MB）。"""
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
    """解析 NetEase `sd_total` 为 GB（UG 生产库裸数值原生单位为 KB，如 114371552 KB ≈ 109.1 GB）。"""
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
    # 裸数字：UG NetEase SDK 上报 sd_total 为 KB（4.89e6 ~ 9.83e8 KB -> 4.67 ~ 937.1 GB）
    if num > 100_000.0:
        return num / (1024.0 * 1024.0)
    return num


def _parse_screen(val: Any) -> tuple[float, float]:
    """解析屏幕分辨率为面积（百万像素）与长宽比。"""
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


def _norm_tokens(parts: list[Any]) -> set[str]:
    """规范化姓名词元集合（长度 >= 2）。"""
    joined = " ".join(str(p or "").lower().strip() for p in parts)
    return {t for t in re.split(r"[^a-z0-9]+", joined) if len(t) >= 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    """计算两组词元集合的 Jaccard 相似度（任一为空返回 NaN）。"""
    if not a or not b:
        return np.nan
    return float(len(a & b) / len(a | b))


def _extract_ug_telco_prefix(val: Any) -> str:
    """提取乌干达手机末 9 位中的前 2 位运营商号段（MTN: 77/78/76；Airtel: 70/75/74）。"""
    d = re.sub(r"\D+", "", str(val or ""))
    if len(d) >= 9:
        return d[-9:-7]
    return "__MISSING__"


def _clean_cat(val: Any, upper: bool = True) -> str:
    """规范化离散类别字段，空值归入 `__MISSING__`。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "__MISSING__"
    s = str(val).strip()
    if not s or s.lower() in ("null", "none", "nan", "unknown"):
        return "__MISSING__"
    return s.upper() if upper else s.lower()


def _parse_age_years(dob_val: Any, anc_ts: Any) -> float:
    """根据出生日期与授信锚点计算年龄（限制在 14~90 岁合理区间）。"""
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
    """将性别代码统一规范为 'M' / 'F' / ''。"""
    s = str(val or "").strip().lower()
    if s in ("1", "1.0", "m", "male"):
        return "M"
    if s in ("2", "2.0", "f", "female"):
        return "F"
    return ""


def _is_valid_gaid(val: Any) -> float:
    """判定 `user_extra.gaid` 是否为有效非空且非全零默认 UUID。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).strip().lower()
    if not s or s in ("null", "none", "nan", "00000000-0000-0000-0000-000000000000"):
        return 0.0
    if set(s.replace("-", "")) == {"0"}:
        return 0.0
    return 1.0


def build_ug_pre_fraud_feature_frame(
    base: pd.DataFrame,
    d_nd: pd.DataFrame,
    d_dg: pd.DataFrame,
    d_dh: pd.DataFrame,
    d_attr: pd.DataFrame,
    d_kyc: pd.DataFrame,
    d_cd: pd.DataFrame,
    d_loc: pd.DataFrame,
    d_momo: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]], list[str]]:
    """构建严格逐单无状态的 UG 首贷前置反欺诈特征矩阵与原始离散列。

    参数：
        base: 主干表（含 `order_id`, `anchor_time`, 可选 `nin_number`, `user_phone`）
        d_nd ~ d_loc: 7 个严格 PIT 业务域表
        d_momo: 可选 `domain_momo_context`（仅用于盲区切片与正交取舍验证）
    返回：
        feat_df: 与 `base` 索引对齐的特征 DataFrame
        domain_groups: 按域归类的数值特征名列表字典
        woe_cat_cols: 待折内 WoE 编码的原始离散列名列表
    """
    base_keys = base[["order_id", "anchor_time"]].copy()

    c_nd = _select_allowlist(d_nd, D1_ND_ALLOWLIST)
    c_dg = _select_allowlist(d_dg, D1G_GRAPH_ALLOWLIST)
    c_dh = _select_allowlist(d_dh, D2_DH_ALLOWLIST)
    c_attr = _select_allowlist(d_attr, D3_ATTR_ALLOWLIST)
    c_kyc = _select_allowlist(d_kyc, D4_KYC_ALLOWLIST)
    c_cd = _select_allowlist(d_cd, D5_CODEBT_ALLOWLIST)
    c_loc = _select_allowlist(d_loc, D7_LOC_ALLOWLIST)
    c_momo = _select_allowlist(d_momo, D6M_MOMO_ALLOWLIST) if (d_momo is not None and len(d_momo)) else pd.DataFrame(columns=list(D6M_MOMO_ALLOWLIST))

    m1 = base_keys.merge(c_nd.drop_duplicates("order_id"), on="order_id", how="left")
    m2 = base_keys.merge(c_dh.drop_duplicates("order_id"), on="order_id", how="left")
    m3 = base_keys.merge(c_attr.drop_duplicates("order_id"), on="order_id", how="left")
    m4 = base_keys.merge(c_kyc.drop_duplicates("order_id"), on="order_id", how="left")
    m6m = base_keys.merge(c_momo.drop_duplicates("order_id"), on="order_id", how="left")

    cols: dict[str, Any] = {}
    domain_groups: dict[str, list[str]] = {
        "D1_NetEase": [],
        "D1G_DeviceGraph": [],
        "D2_DeviceHistory": [],
        "D3_Attribution": [],
        "D4_KycProfile": [],
        "D5_CoDebt": [],
        "D7_Location": [],
        "D6M_MomoContext": [],
    }

    def add_num(grp: str, name: str, arr: Any) -> None:
        s = pd.to_numeric(pd.Series(arr, index=base.index), errors="coerce").astype("float64")
        s = s.replace([np.inf, -np.inf], np.nan)
        cols[name] = s
        domain_groups[grp].append(name)

    def add_cat(name: str, arr: Any) -> None:
        cols[name] = pd.Series(arr, index=base.index, dtype="object")

    anc_ts = pd.to_datetime(base["anchor_time"], errors="coerce")
    anc_s = _ts_to_sec(anc_ts)

    # ==================== D1: NetEase 设备环境与反采集异常 ====================
    has_nd = m1["nd_id"].notna().astype(float)
    add_num("D1_NetEase", "d1_has_netease", has_nd)
    add_num("D1_NetEase", "d1_nd_missing", (1.0 - has_nd))
    add_num("D1_NetEase", "d1_nd_risk_level", m1["nd_risk_level"])
    nd_boot = pd.to_numeric(m1["nd_boot_count"], errors="coerce")
    add_num("D1_NetEase", "d1_nd_boot_count", nd_boot)
    add_num("D1_NetEase", "d1_nd_charge_state", m1["nd_charge_state"])
    add_num("D1_NetEase", "d1_nd_screen_bright", m1["nd_screen_bright"])
    nd_adb = pd.to_numeric(m1["nd_check_adb"], errors="coerce")
    add_num("D1_NetEase", "d1_nd_check_adb", nd_adb)
    add_num("D1_NetEase", "d1_nd_battery_level", m1["nd_battery_level"])

    # netease_device_risk_check_result.up_time / lock_time 原生单位为秒，统一 / 3600.0 转小时
    nd_up = pd.to_numeric(m1["nd_up_time"], errors="coerce")
    nd_lk = pd.to_numeric(m1["nd_lock_time"], errors="coerce")
    nd_up_h = np.where(nd_up >= 0, nd_up / 3600.0, np.nan)
    nd_lk_h = np.where(nd_lk >= 0, nd_lk / 3600.0, np.nan)
    nd_up_h_s = pd.Series(nd_up_h, index=base.index, dtype="float64")
    add_num("D1_NetEase", "d1_nd_up_time_hours", nd_up_h_s)
    add_num("D1_NetEase", "d1_nd_lock_time_hours", nd_lk_h)
    add_num("D1_NetEase", "d1_nd_lock_to_up_ratio", (nd_lk / nd_up.replace(0, np.nan)).clip(lower=0.0, upper=2.0))
    add_num("D1_NetEase", "d1_nd_log_up_time_h", np.log1p(np.clip(nd_up_h_s, 0.0, None)))
    add_num("D1_NetEase", "d1_nd_boot_per_up_hour", nd_boot / (nd_up_h_s.clip(lower=0.0) + 1.0))

    mem_mb = m1["nd_mem_total"].map(_parse_mem_mb)
    sd_gb = m1["nd_sd_total"].map(_parse_sd_gb)
    add_num("D1_NetEase", "d1_nd_mem_total_mb", mem_mb)
    add_num("D1_NetEase", "d1_nd_sd_total_gb", sd_gb)
    add_num("D1_NetEase", "d1_nd_mem_to_sd_ratio", (mem_mb / (sd_gb * 1024.0).replace(0, np.nan)).clip(lower=0.0, upper=2.0))

    scr_parsed = [_parse_screen(x) for x in m1["nd_screen_info"]]
    add_num("D1_NetEase", "d1_nd_screen_area_mp", [x[0] for x in scr_parsed])
    add_num("D1_NetEase", "d1_nd_screen_aspect", [x[1] for x in scr_parsed])
    add_num("D1_NetEase", "d1_nd_os_major", m1["nd_os_version"].map(_parse_android_major_num))

    # 精细解析 NetEase hit_infos 风险标签（未命中 NetEase 保持 NaN，避免缺失与 0 混淆）
    hit_str = m1["nd_hit_infos"].fillna("").astype(str)
    hit_vpn = np.where(has_nd == 1.0, hit_str.str.contains("VPN", case=False, regex=False).astype(float), np.nan)
    hit_no_sim = np.where(has_nd == 1.0, hit_str.str.contains("未插入SIM卡", regex=False).astype(float), np.nan)
    hit_dev = np.where(has_nd == 1.0, hit_str.str.contains("开发者模式", regex=False).astype(float), np.nan)
    hit_fake = np.where(has_nd == 1.0, hit_str.str.contains("改机工具", regex=False).astype(float), np.nan)
    hit_root = np.where(has_nd == 1.0, hit_str.str.contains("ROOT|Root", regex=True).astype(float), np.nan)
    hit_old = np.where(has_nd == 1.0, hit_str.str.contains("老旧设备", regex=False).astype(float), np.nan)
    hit_proxy = np.where(has_nd == 1.0, hit_str.str.contains("wifi代理", case=False, regex=False).astype(float), np.nan)
    add_num("D1_NetEase", "d1_nd_hit_vpn", hit_vpn)
    add_num("D1_NetEase", "d1_nd_hit_no_sim", hit_no_sim)
    add_num("D1_NetEase", "d1_nd_hit_dev_mode", hit_dev)
    add_num("D1_NetEase", "d1_nd_hit_fake_tool", hit_fake)
    add_num("D1_NetEase", "d1_nd_hit_root", hit_root)
    add_num("D1_NetEase", "d1_nd_hit_old_dev", hit_old)
    add_num("D1_NetEase", "d1_nd_hit_wifi_proxy", hit_proxy)
    add_num("D1_NetEase", "d1_nd_hit_cnt", np.where(has_nd == 1.0, m1["nd_hit_infos"].map(_parse_hit_infos_cnt), np.nan))
    high_risk_sum = np.where(
        has_nd == 1.0,
        np.nan_to_num(hit_vpn, nan=0.0)
        + np.nan_to_num(hit_no_sim, nan=0.0)
        + np.nan_to_num(hit_dev, nan=0.0)
        + np.nan_to_num(hit_fake, nan=0.0),
        np.nan,
    )
    add_num("D1_NetEase", "d1_nd_high_risk_tag_sum", high_risk_sum)

    brand_clean = m1["nd_phone_brand"].map(lambda x: _clean_cat(x, upper=True))
    add_num("D1_NetEase", "d1_nd_is_mkopa_brand", np.where(has_nd == 1.0, (brand_clean == "M-KOPA").astype(float), np.nan))

    nd_s = _ts_to_sec(m1["nd_create_time"])
    reg_s = _ts_to_sec(m3["user_reg_time"])
    nd_to_credit = np.where(np.isfinite(nd_s) & (anc_s >= nd_s), anc_s - nd_s, np.nan)
    reg_to_nd = np.where(np.isfinite(nd_s) & np.isfinite(reg_s) & (nd_s >= reg_s), nd_s - reg_s, np.nan)
    add_num("D1_NetEase", "d1_nd_log_nd_to_credit_sec", np.log1p(np.clip(nd_to_credit, 0.0, None)))
    add_num("D1_NetEase", "d1_nd_reg_to_nd_log_sec", np.log1p(np.clip(reg_to_nd, 0.0, None)))

    # ==================== D1G: Tier-1 NetEase 设备图谱（按不同自然人 NIN 去噪） ====================
    # Step 1: 严格基于 < anchor_time 的历史边聚合，区分不同 NIN（黑产群控）与同 NIN（跨租户老客）
    d1g_map: dict[int, dict[str, float]] = {}
    if len(c_dg):
        order_id_set = set(base["order_id"].tolist())
        g_w = c_dg[c_dg["order_id"].isin(order_id_set)].copy()
        if len(g_w):
            g_anc_s = _ts_to_sec(g_w["anchor_time"])
            g_oth_s = _ts_to_sec(g_w["other_nd_create_time"])
            g_w["_gap_sec"] = g_anc_s - g_oth_s
            g_w = g_w[np.isfinite(g_w["_gap_sec"]) & (g_w["_gap_sec"] > 0.0)].copy()

            self_nin_s = g_w["nin_number"].fillna("").astype(str).str.strip().str.upper()
            other_nin_s = g_w["other_nin_number"].fillna("").astype(str).str.strip().str.upper()
            # 若关联账号尚未填 NIN（other_nin_s 为空），保守归类为未知外部账号，单独用 other_user_id 标识
            is_same_nin = (self_nin_s != "") & (other_nin_s != "") & (self_nin_s == other_nin_s)
            is_diff_nin = ~is_same_nin
            g_w["_is_same_nin"] = is_same_nin
            g_w["_is_diff_nin"] = is_diff_nin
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
                    diff_nin_cnt = 0.0
                    diff_90d = 0.0
                    diff_30d = 0.0
                    diff_7d = 0.0
                    diff_funded = 0.0
                    diff_settled = 0.0
                    diff_overdue = 0.0
                    diff_unsettled = 0.0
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

    # Step 2: 若授信前无有效 nd_device_id，图谱特征一律保持 NaN（Fail-Closed，不与 0 混叠）
    has_nd_dev = m1["nd_device_id"].fillna("").astype(str).str.strip() != ""
    graph_zero_defaults = (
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
    )
    for cn in graph_zero_defaults:
        vals = [
            (d1g_map.get(int(oid), {}).get(cn, 0.0) if has_d else np.nan)
            for oid, has_d in zip(base["order_id"], has_nd_dev)
        ]
        add_num("D1G_DeviceGraph", cn, vals)
    for cn in ("d1g_nd_dev_hours_since_last_diff_nin", "d1g_nd_dev_log_hours_since_last_diff_nin"):
        vals = [
            (d1g_map.get(int(oid), {}).get(cn, np.nan) if has_d else np.nan)
            for oid, has_d in zip(base["order_id"], has_nd_dev)
        ]
        add_num("D1G_DeviceGraph", cn, vals)

    # ==================== D2: 换机与重装历史 ====================
    swap_cnt = pd.to_numeric(m2["device_swap_cnt"], errors="coerce")
    reinst_cnt = pd.to_numeric(m2["app_reinstall_cnt"], errors="coerce")
    add_num("D2_DeviceHistory", "d2_device_swap_cnt", swap_cnt)
    add_num("D2_DeviceHistory", "d2_extra_swap_cnt", (swap_cnt - 1.0).clip(lower=0.0))
    add_num("D2_DeviceHistory", "d2_is_real_swap", np.where(swap_cnt.notna(), (swap_cnt >= 2.0).astype(float), np.nan))
    add_num("D2_DeviceHistory", "d2_app_reinstall_cnt", reinst_cnt)
    add_num("D2_DeviceHistory", "d2_extra_reinstall_cnt", (reinst_cnt - 1.0).clip(lower=0.0))
    add_num("D2_DeviceHistory", "d2_is_real_reinstall", np.where(reinst_cnt.notna(), (reinst_cnt >= 2.0).astype(float), np.nan))
    add_num("D2_DeviceHistory", "d2_distinct_swap_device_cnt", m2["distinct_swap_new_device_cnt"])
    add_num("D2_DeviceHistory", "d2_distinct_reinstall_device_cnt", m2["distinct_reinstall_device_cnt"])
    swap_s = _ts_to_sec(m2["last_device_swap_time"])
    swap_gap = np.where(np.isfinite(swap_s) & (anc_s >= swap_s), anc_s - swap_s, np.nan)
    add_num("D2_DeviceHistory", "d2_secs_since_last_swap", swap_gap)
    add_num("D2_DeviceHistory", "d2_log_secs_since_last_swap", np.log1p(np.clip(swap_gap, 0.0, None)))
    add_num("D2_DeviceHistory", "d2_has_valid_gaid", m2["ue_gaid"].map(_is_valid_gaid))

    # ==================== D3: 归因与申请漏斗时序 ====================
    credit_hour = anc_ts.dt.hour.to_numpy(dtype=np.float64)
    add_num("D3_Attribution", "d3_credit_hour", credit_hour)
    add_num("D3_Attribution", "d3_is_night_0_5", ((credit_hour >= 0) & (credit_hour <= 5)).astype(float))
    add_num("D3_Attribution", "d3_credit_dow", anc_ts.dt.dayofweek.to_numpy(dtype=np.float64))
    add_num("D3_Attribution", "d3_credit_hour_sin", np.sin(2.0 * np.pi * credit_hour / 24.0))
    add_num("D3_Attribution", "d3_credit_hour_cos", np.cos(2.0 * np.pi * credit_hour / 24.0))

    reg_to_credit_sec = np.where(np.isfinite(reg_s) & (reg_s > 0) & (anc_s >= reg_s), anc_s - reg_s, np.nan)
    add_num("D3_Attribution", "d3_reg_to_credit_sec", reg_to_credit_sec)
    add_num("D3_Attribution", "d3_log_reg_to_credit_sec", np.log1p(np.clip(reg_to_credit_sec, 0.0, None)))
    add_num("D3_Attribution", "d3_is_rush_credit_3m", np.where(np.isfinite(reg_to_credit_sec), (reg_to_credit_sec < 180.0).astype(float), np.nan))
    add_num("D3_Attribution", "d3_is_rush_credit_5m", np.where(np.isfinite(reg_to_credit_sec), (reg_to_credit_sec < 300.0).astype(float), np.nan))
    add_num("D3_Attribution", "d3_is_rush_credit_10m", np.where(np.isfinite(reg_to_credit_sec), (reg_to_credit_sec < 600.0).astype(float), np.nan))

    click_s = pd.to_numeric(m3["click_timestamp"], errors="coerce")
    inst_s = pd.to_numeric(m3["install_timestamp"], errors="coerce")
    add_num("D3_Attribution", "d3_click_to_install_sec", np.where((click_s > 1e9) & (inst_s >= click_s), inst_s - click_s, np.nan))
    add_num("D3_Attribution", "d3_install_to_credit_hours", np.where((inst_s > 1e9) & np.isfinite(anc_s) & (anc_s >= inst_s), (anc_s - inst_s) / 3600.0, np.nan))
    add_num("D3_Attribution", "d3_has_uia", m3["decision_seconds"].notna().astype(float))
    add_num("D3_Attribution", "d3_gad_source", m3["gad_source"])
    add_num("D3_Attribution", "d3_has_gclid", m3["has_gclid"])
    utm_clean = m3["utm_source"].map(lambda x: _clean_cat(x, upper=False))
    add_num("D3_Attribution", "d3_is_google_play_utm", (utm_clean == "google-play").astype(float))
    inv_num = pd.to_numeric(m3["inviter_user_id"], errors="coerce")
    add_num("D3_Attribution", "d3_has_inviter", (inv_num.fillna(0) > 0).astype(float))

    # ==================== D4: 洁净基础画像与申贷申报 ====================
    is_male_vals = [
        1.0 if _normalize_gender(x) == "M" else (0.0 if _normalize_gender(x) == "F" else np.nan)
        for x in m4["kyc_gender"]
    ]
    age_kyc_vals = [_parse_age_years(d, a) for d, a in zip(m4["kyc_birthday"], anc_ts)]
    add_num("D4_KycProfile", "d4_is_male", is_male_vals)
    add_num("D4_KycProfile", "d4_age_kyc", age_kyc_vals)
    is_male_arr = np.asarray(is_male_vals, dtype=np.float64)
    age_kyc_arr = np.asarray(age_kyc_vals, dtype=np.float64)
    add_num(
        "D4_KycProfile",
        "d4_is_young_male",
        np.where(np.isfinite(is_male_arr) & np.isfinite(age_kyc_arr), ((is_male_arr == 1.0) & (age_kyc_arr < 26.0)).astype(float), np.nan),
    )

    loan_amt = pd.to_numeric(m4["uli_loan_amount"], errors="coerce").fillna(pd.to_numeric(m4["ui_loan_amount"], errors="coerce"))
    loan_amt = loan_amt.where(loan_amt > 0.0, np.nan).clip(upper=20_000_000.0)
    inc_amt = pd.to_numeric(m4["uli_monthly_income"], errors="coerce").fillna(pd.to_numeric(m4["ui_monthly_income"], errors="coerce"))
    inc_amt = inc_amt.where(inc_amt > 0.0, np.nan).clip(upper=50_000_000.0)
    exp_amt = pd.to_numeric(m4["uli_monthly_expenses"], errors="coerce").where(lambda s: s > 0.0, np.nan).clip(upper=50_000_000.0)
    add_num("D4_KycProfile", "d4_req_loan_amount", loan_amt)
    add_num("D4_KycProfile", "d4_monthly_income", inc_amt)
    add_num("D4_KycProfile", "d4_monthly_expenses", exp_amt)
    add_num("D4_KycProfile", "d4_loan_to_income_ratio", (loan_amt / inc_amt.replace(0, np.nan)).clip(lower=0.0, upper=10.0))
    add_num("D4_KycProfile", "d4_expense_to_income_ratio", (exp_amt / inc_amt.replace(0, np.nan)).clip(lower=0.0, upper=5.0))
    add_num("D4_KycProfile", "d4_log_req_loan", np.log1p(np.clip(loan_amt, 0.0, None)))
    add_num("D4_KycProfile", "d4_log_income", np.log1p(np.clip(inc_amt, 0.0, None)))
    add_num("D4_KycProfile", "d4_income_is_round_100k", np.where(inc_amt > 0, ((inc_amt % 100000) == 0).astype(float), np.nan))
    yoe = pd.to_numeric(m4["uli_years_of_employment"], errors="coerce").clip(lower=0.0, upper=60.0)
    add_num("D4_KycProfile", "d4_years_of_employment", yoe)

    telco_pref = m4["kyc_phone"].map(_extract_ug_telco_prefix)
    add_num("D4_KycProfile", "d4_is_airtel_prefix", telco_pref.isin({"70", "75", "74"}).astype(float))
    add_num("D4_KycProfile", "d4_is_mtn_prefix", telco_pref.isin({"77", "78", "76"}).astype(float))

    email_missing: list[float] = []
    email_local_len: list[float] = []
    email_digit: list[float] = []
    email_name_ov: list[float] = []
    email_non_gmail: list[float] = []
    email_domains: list[str] = []
    name_token_cnts: list[float] = []
    wallet_name_jacc: list[float] = []

    for i in range(len(base)):
        r4 = m4.iloc[i]
        r6m = m6m.iloc[i]
        kt = _norm_tokens([r4.get("kyc_first_name"), r4.get("kyc_middle_name"), r4.get("kyc_sur_name")])
        name_token_cnts.append(float(len(kt)) if kt else np.nan)
        wt = _norm_tokens([r6m.get("wallet_kyc_first_name"), r6m.get("wallet_kyc_last_name")])
        wallet_name_jacc.append(_jaccard(kt, wt))

        em = str(r4.get("kyc_email") or "").strip().lower()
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

    add_num("D4_KycProfile", "d4_email_missing", email_missing)
    add_num("D4_KycProfile", "d4_email_local_len", email_local_len)
    add_num("D4_KycProfile", "d4_email_digit_ratio", email_digit)
    add_num("D4_KycProfile", "d4_email_name_overlap", email_name_ov)
    add_num("D4_KycProfile", "d4_email_is_non_gmail", email_non_gmail)
    add_num("D4_KycProfile", "d4_name_token_cnt", name_token_cnts)

    # ==================== D5: 跨 UG 租户同 NIN 共债与在逾 ====================
    d5_feats: dict[int, dict[str, float]] = {}
    if len(c_cd):
        order_id_set = set(base["order_id"].tolist())
        d5_w = c_cd[c_cd["order_id"].isin(order_id_set)].copy()
        if len(d5_w):
            # 向后兼容：若原生 SQL 输出未聚合的还款明细行（无 pit_has_settled_repay），自动按 (order_id, hist_order_id) 聚合去重
            anc5_s_raw = _ts_to_sec(d5_w["anchor_time"])
            if d5_w["pit_has_settled_repay"].isna().all() and d5_w["repay_status"].notna().any():
                rep5_s = _ts_to_sec(d5_w["repay_create_time"])
                rep_st = pd.to_numeric(d5_w["repay_status"], errors="coerce").fillna(-1)
                d5_w["pit_has_settled_repay"] = ((rep_st == 80) & np.isfinite(rep5_s) & (rep5_s < anc5_s_raw)).astype(int)
            if d5_w["hist_order_id"].notna().any():
                d5_w["pit_has_settled_repay"] = pd.to_numeric(d5_w["pit_has_settled_repay"], errors="coerce").fillna(0).astype(int)
                d5_w = (
                    d5_w.sort_values(["order_id", "hist_order_id", "pit_has_settled_repay"], kind="mergesort")
                    .drop_duplicates(["order_id", "hist_order_id"], keep="last")
                    .reset_index(drop=True)
                )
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
            for oid, grp in d5_w.groupby("order_id", sort=False):
                n_all = float(len(grp))
                n_funded = float(grp["_is_funded"].sum())
                n_settled = float(grp["_is_settled"].sum())
                n_unsettled = float(grp["_is_unsettled"].sum())
                n_overdue = float(grp["_is_overdue"].sum())
                days_last = float(grp["_gap_days"].min())
                f_amts = pd.to_numeric(grp.loc[grp["_is_funded"], "hist_loan_amount"], errors="coerce").dropna()
                d5_feats[int(oid)] = {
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

    for cn, default_val in (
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
        add_num("D5_CoDebt", cn, [d5_feats.get(int(oid), {}).get(cn, default_val) for oid in base["order_id"]])

    # ==================== D7: 授信前 30 天 GPS 定位轨迹 ====================
    d7_agg_map: dict[int, dict[str, Any]] = {}
    if len(c_loc):
        order_id_set = set(base["order_id"].tolist())
        d7_w = c_loc[c_loc["order_id"].isin(order_id_set)].copy()
        if len(d7_w):
            d7_w["loc_create_time"] = pd.to_datetime(d7_w["loc_create_time"], errors="coerce")
            d7_w = d7_w.sort_values(["order_id", "loc_create_time"], kind="mergesort")
            agg7 = d7_w.groupby("order_id", as_index=True).agg(
                loc_cnt=("order_id", "size"),
                city_cnt=("locality", "nunique"),
                h3_cnt=("h3_index", "nunique"),
                admin_area=("admin_area", "last"),
                gps_acc_mean=("gps_accuracy_meters", "mean"),
            )
            d7_agg_map = agg7.to_dict(orient="index")

    has_loc_arr = [1.0 if int(oid) in d7_agg_map else 0.0 for oid in base["order_id"]]
    city_cnt_arr = [float(d7_agg_map[int(oid)]["city_cnt"]) if int(oid) in d7_agg_map else np.nan for oid in base["order_id"]]
    h3_cnt_arr = [float(d7_agg_map[int(oid)]["h3_cnt"]) if int(oid) in d7_agg_map else np.nan for oid in base["order_id"]]
    gps_acc_arr = [
        float(d7_agg_map[int(oid)]["gps_acc_mean"]) if (int(oid) in d7_agg_map and pd.notna(d7_agg_map[int(oid)]["gps_acc_mean"])) else np.nan
        for oid in base["order_id"]
    ]
    city_zero = [1.0 if (hl == 1.0 and cc == 0.0) else 0.0 for hl, cc in zip(has_loc_arr, city_cnt_arr)]
    admin_area_arr = [_clean_cat(d7_agg_map[int(oid)]["admin_area"], upper=True) if int(oid) in d7_agg_map else "__MISSING__" for oid in base["order_id"]]

    add_num("D7_Location", "d7_has_pre_credit_loc", has_loc_arr)
    add_num("D7_Location", "d7_loc_record_cnt", [float(d7_agg_map[int(oid)]["loc_cnt"]) if int(oid) in d7_agg_map else 0.0 for oid in base["order_id"]])
    add_num("D7_Location", "d7_loc_distinct_city_cnt", city_cnt_arr)
    add_num("D7_Location", "d7_loc_distinct_h3_cnt", h3_cnt_arr)
    add_num("D7_Location", "d7_loc_city_zero_flag", city_zero)
    add_num("D7_Location", "d7_gps_acc_mean", gps_acc_arr)

    # ==================== D6M: MoMo 存在性与实名核验（盲区切片与正交验证） ====================
    # 向后兼容：若上游未输出 wallet_match_source，按 wallet_date_key 非空自动派生回退
    raw_msrc = m6m["wallet_match_source"]
    if raw_msrc.isna().all() and m6m["wallet_date_key"].notna().any():
        match_src = pd.Series(np.where(m6m["wallet_date_key"].notna(), "matched", "none"), index=m6m.index, dtype="object")
    else:
        match_src = raw_msrc.fillna("none").astype(str)
    has_momo = (match_src != "none").astype(float)
    add_num("D6M_MomoContext", "d6m_has_momo_pit", has_momo)
    add_num("D6M_MomoContext", "d6m_wallet_name_jacc", wallet_name_jacc)
    add_num("D6M_MomoContext", "d6m_gsm_blocked_po_3m", pd.to_numeric(m6m["gsm_times_blocked_po_qty_3m"], errors="coerce"))
    # 防坑红线（anti_leakage_lessons §14）：gsm_nrd 存在 0 占位符，必须 < 19800101.0 置 NaN
    gsm_nrd_num = pd.to_numeric(m6m["gsm_nrd"], errors="coerce")
    add_num("D6M_MomoContext", "d6m_gsm_nrd_clean", gsm_nrd_num.where(gsm_nrd_num >= 19800101.0, np.nan))

    # ==================== 原始离散类别列（供折内 Fold-Safe WoE 编码） ====================
    nd_net_num = pd.to_numeric(m1["nd_network_type"], errors="coerce")
    add_cat("cat_telco_prefix", telco_pref)
    add_cat("cat_nd_phone_brand", brand_clean)
    add_cat("cat_nd_model", m1["nd_model"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_nd_network_type", [str(int(v)) if pd.notna(v) else "__MISSING__" for v in nd_net_num])
    add_cat("cat_nd_os_major", m1["nd_os_version"].map(_parse_android_major_str))
    add_cat("cat_email_domain", email_domains)
    add_cat("cat_utm_source", utm_clean)
    add_cat("cat_reg_app_from", m3["reg_app_from"].map(lambda x: _clean_cat(x, upper=False)))
    add_cat("cat_uli_employment_type", m4["uli_employment_type"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_uli_industry", m4["uli_industry"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_admin_area", admin_area_arr)

    feat_df = pd.DataFrame(cols, index=base.index)
    return feat_df, domain_groups, list(WOE_CAT_COLS)
