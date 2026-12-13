"""UG 首贷多域授信 A 卡（ug_a_prod）无状态特征工程与防泄漏变换模块。

严格防泄漏与 PIT 约束：
1. 所有原始列均经各域显式白名单 `_ALLOWLIST` 筛选后再进入运算，杜绝读取任何就地覆写列
   （`user_phone_device.*`、`user_extra.last_login_*`、`user_info.*_review_status`）或贷后字段。
2. `build_ug_a_prod_feature_frame` 中所有数值特征均为严格逐单（per-order）无状态计算，
   不跨行聚合或拟合缩放参数，保证 Gate 2 数值+类别双扰动哨兵绝对零泄漏。
3. 所有离散类别特征（`cat_*`）的频次折叠与平滑 WoE 映射均通过 `LoopFoldWoEEncoder`
   严格在各训练折（In-Fold）内拟合。
4. 严禁引用任何 NG 专有表/列（`bvn_no`、`rcp_crc_*`、`rcp_fcr_*`、`user_mono_*`）。
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

# 各域显式允许读取的原始列白名单
D1_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "nd_id",
    "nd_create_time",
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

D2_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "device_swap_cnt",
    "last_device_swap_time",
    "distinct_swap_new_device_cnt",
    "app_reinstall_cnt",
    "distinct_reinstall_device_cnt",
)

D3_ALLOWLIST: tuple[str, ...] = (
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

D4_ALLOWLIST: tuple[str, ...] = (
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
    "ui_monthly_expenses",
    "ui_employment_type",
    "ui_years_of_employment",
    "ui_industry",
    "uli_loan_amount",
    "uli_monthly_income",
    "uli_income_legacy",
    "uli_monthly_expenses",
    "uli_employment_type",
    "uli_years_of_employment",
    "uli_industry",
)

D5_ALLOWLIST: tuple[str, ...] = (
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

D6_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "wallet_match_source",
    "wallet_date_key",
    "wallet_kyc_first_name",
    "wallet_kyc_last_name",
    "wallet_network",
    "wallet_bind_time",
    "mom_deposit_amt_1m",
    "mom_deposit_amt_3m",
    "mom_deposit_amt_6m",
    "mom_deposit_qty_1m",
    "mom_deposit_qty_3m",
    "mom_deposit_qty_6m",
    "mom_deposit_max_amt_1m",
    "mom_deposit_max_amt_3m",
    "mom_deposit_max_amt_6m",
    "mom_withdrawal_amt_1m",
    "mom_withdrawal_amt_3m",
    "mom_withdrawal_amt_6m",
    "mom_withdrawal_qty_1m",
    "mom_withdrawal_qty_3m",
    "mom_withdrawal_qty_6m",
    "mom_withdrawal_max_amt_6m",
    "mom_p2p_send_amt_1m",
    "mom_p2p_send_amt_3m",
    "mom_p2p_send_amt_6m",
    "mom_p2p_send_max_amt_3m",
    "mom_p2p_send_max_amt_6m",
    "mom_p2p_received_amt_1m",
    "mom_p2p_received_amt_3m",
    "mom_p2p_received_amt_6m",
    "mom_p2p_received_max_amt_3m",
    "mom_p2p_received_max_amt_6m",
    "mom_bill_payment_amt_1m",
    "mom_bill_payment_amt_3m",
    "mom_bill_payment_amt_6m",
    "mom_bill_payment_max_amt_6m",
    "mom_bank_pull_amt_1m",
    "mom_bank_pull_amt_3m",
    "mom_bank_pull_amt_6m",
    "mom_bank_pull_max_amt_3m",
    "mom_bank_pull_max_amt_6m",
    "gsm_nta_amt_1m",
    "gsm_nta_amt_3m",
    "gsm_nta_amt_6m",
    "gsm_active_days_qty_1m",
    "gsm_active_days_qty_3m",
    "gsm_active_days_qty_6m",
    "gsm_times_blocked_po_qty_1m",
    "gsm_times_blocked_po_qty_3m",
    "gsm_times_blocked_po_qty_6m",
    "gsm_avg_topup_amt_1m",
    "gsm_avg_topup_amt_3m",
    "gsm_avg_topup_amt_6m",
    "gsm_avg_bund_size_1m",
    "gsm_avg_bund_size_3m",
    "gsm_avg_bund_size_6m",
    "gsm_nrd",
)

D7_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "loc_create_time",
    "h3_index",
    "locality",
    "admin_area",
    "gps_accuracy_meters",
    "mock_location_flag",
)

WOE_CAT_COLS: list[str] = [
    "cat_telco_prefix",
    "cat_nd_phone_brand",
    "cat_nd_model",
    "cat_nd_network_type",
    "cat_nd_os_major",
    "cat_email_domain",
    "cat_nd_sdk_ip24",
    "cat_utm_source",
    "cat_reg_app_from",
    "cat_employment_type",
    "cat_industry",
    "cat_admin_area",
    "cat_wallet_match_source",
]

FEATURE_CN_NAMES: dict[str, str] = {
    # D1 NetEase 设备指纹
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
    "d1_nd_mem_to_sd_ratio": "内存/存储容量比",
    "d1_nd_os_major": "Android系统主版本号",
    "d1_nd_is_wifi": "是否Wi-Fi网络环境",
    "d1_nd_hit_root": "NetEase命中ROOT标记",
    "d1_nd_hit_dev_mode": "NetEase命中开发者模式",
    "d1_nd_hit_old_dev": "NetEase命中老旧设备",
    "d1_nd_hit_cnt": "NetEase风险项命中个数",
    "d1_nd_risk_flag_sum": "设备风险标志累加和",
    "d1_nd_screen_area_mp": "屏幕分辨率面积(百万像素)",
    "d1_nd_screen_aspect": "屏幕高宽比",
    "d1_nd_boot_per_up_hour": "单位开机小时启动频次",
    "d1_nd_log_up_time_h": "开机时长对数log1p(h)",
    "d1_nd_log_nd_to_credit_sec": "NetEase上报至授信间隔对数",
    "d1_nd_reg_to_nd_log_sec": "注册至NetEase上报间隔对数",
    # D2 换机与重装
    "d2_device_swap_cnt": "贷前换机次数",
    "d2_app_reinstall_cnt": "贷前重装App次数",
    "d2_distinct_swap_device_cnt": "换机涉及去重设备数",
    "d2_distinct_reinstall_device_cnt": "重装涉及去重设备数",
    "d2_secs_since_last_swap": "距上次换机秒数",
    "d2_log_secs_since_last_swap": "距上次换机秒数对数",
    # D3 归因与申请时序
    "d3_credit_hour": "授信小时(0-23)",
    "d3_is_night_0_5": "是否凌晨0-5点授信",
    "d3_credit_dow": "授信星期几(0-6)",
    "d3_credit_hour_sin": "授信小时正弦编码",
    "d3_credit_hour_cos": "授信小时余弦编码",
    "d3_reg_to_credit_sec": "注册至授信耗时(秒)",
    "d3_log_reg_to_credit_sec": "注册至授信耗时对数",
    "d3_is_rush_credit_10m": "10分钟内极速注册并授信标志",
    "d3_click_to_install_sec": "广告点击至安装耗时(秒)",
    "d3_install_to_credit_hours": "安装至授信间隔(小时)",
    "d3_has_uia": "是否有安装归因记录",
    "d3_gad_source": "Google广告来源代码",
    "d3_has_gclid": "是否含Google GCLID",
    "d3_decision_seconds": "归因决策时长(秒)",
    "d3_quality_score": "渠道安装质量分",
    "d3_is_fraud_suspected": "归因疑似欺诈标记",
    "d3_has_inviter": "是否有邀请人",
    # D4 基础画像与申贷申报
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
    "d4_email_local_len": "邮箱前缀长度",
    "d4_email_digit_ratio": "邮箱前缀数字占比",
    "d4_email_name_overlap": "邮箱前缀是否包含本人姓名",
    "d4_years_of_employment": "申报工作年限",
    "d4_is_mtn_prefix": "手机号是否MTN号段",
    # D5 跨租户同NIN共债
    "d5_co_prior_order_cnt": "他租户同NIN历史申贷单数",
    "d5_co_distinct_tenant_cnt": "他租户历史申贷涉及租户数",
    "d5_co_funded_cnt": "他租户同NIN历史放款单数",
    "d5_co_settled_cnt": "他租户历史已结清放款数",
    "d5_co_unsettled_funded_cnt": "他租户锚点时点未结清在贷数",
    "d5_co_overdue_at_anchor_cnt": "他租户锚点时点在逾单数",
    "d5_co_settled_ratio": "他租户放款结清率",
    "d5_co_prior_7d_cnt": "近7天他租户同NIN申贷数",
    "d5_co_prior_30d_cnt": "近30天他租户同NIN申贷数",
    "d5_co_days_since_last_app": "距最近他租户申请天数",
    "d5_co_urgent_unsettled_3d": "近3天他租户未结清申请标志",
    "d5_co_total_funded_amt": "他租户历史放款总额",
    "d5_co_max_funded_amt": "他租户历史单笔最高放款额",
    # D6 Phil DT MoMo 钱包与 GSM 面板
    "d6_has_wallet_panel": "是否命中PhilDT钱包档案",
    "d6_wallet_matched_by_msisdn": "是否通过手机号精准命中钱包",
    "d6_wallet_snapshot_age_days": "钱包快照距授信天数",
    "d6_wallet_name_jacc": "KYC与钱包实名Jaccard相似度",
    "d6_has_wallet_account": "贷前是否已绑钱包收款账户",
    "d6_mom_deposit_amt_1m": "1月内钱包存入金额",
    "d6_mom_deposit_amt_3m": "3月内钱包存入金额",
    "d6_mom_deposit_amt_6m": "6月内钱包存入金额",
    "d6_mom_deposit_qty_3m": "3月内钱包存入笔数",
    "d6_mom_deposit_max_amt_3m": "3月内钱包单笔最大存入额",
    "d6_mom_withdrawal_amt_1m": "1月内钱包取现金额",
    "d6_mom_withdrawal_amt_3m": "3月内钱包取现金额",
    "d6_mom_withdrawal_amt_6m": "6月内钱包取现金额",
    "d6_mom_withdrawal_qty_3m": "3月内钱包取现笔数",
    "d6_mom_p2p_send_amt_1m": "1月内P2P转出金额",
    "d6_mom_p2p_send_amt_3m": "3月内P2P转出金额",
    "d6_mom_p2p_send_amt_6m": "6月内P2P转出金额",
    "d6_mom_p2p_recv_amt_1m": "1月内P2P收款金额",
    "d6_mom_p2p_recv_amt_3m": "3月内P2P收款金额",
    "d6_mom_p2p_recv_amt_6m": "6月内P2P收款金额",
    "d6_mom_p2p_recv_max_amt_3m": "3月内P2P单笔最大收款额",
    "d6_mom_bill_amt_3m": "3月内账单支付金额",
    "d6_mom_bill_amt_6m": "6月内账单支付金额",
    "d6_mom_bank_pull_amt_3m": "3月内银行转账到钱包金额",
    "d6_mom_bank_pull_amt_6m": "6月内银行转账到钱包金额",
    "d6_mom_withdraw_to_deposit_3m": "3月取现/存入金额比",
    "d6_mom_net_inflow_3m": "3月钱包净流入金额",
    "d6_mom_deposit_1m_vs_3m_avg": "1月存入相对3月均值趋势比",
    "d6_mom_p2p_send_to_recv_3m": "3月P2P转出/收款比",
    "d6_mom_bill_to_withdraw_3m": "3月账单支付占取现比",
    "d6_mom_total_turnover_3m": "3月钱包总流水额",
    "d6_mom_log_turnover_3m": "3月钱包总流水对数log1p",
    "d6_gsm_nta_amt_1m": "1月内GSM消费额(nta)",
    "d6_gsm_nta_amt_3m": "3月内GSM消费额(nta)",
    "d6_gsm_nta_amt_6m": "6月内GSM消费额(nta)",
    "d6_gsm_active_days_1m": "1月内GSM活跃天数",
    "d6_gsm_active_days_3m": "3月内GSM活跃天数",
    "d6_gsm_active_days_6m": "6月内GSM活跃天数",
    "d6_gsm_blocked_po_1m": "1月内停机/封号次数",
    "d6_gsm_blocked_po_3m": "3月内停机/封号次数",
    "d6_gsm_blocked_po_6m": "6月内停机/封号次数",
    "d6_gsm_avg_topup_amt_3m": "3月内平均充值金额",
    "d6_gsm_avg_bund_size_3m": "3月内平均流量包大小",
    "d6_gsm_nrd": "GSM入网时长/首次记录天数(nrd)",
    "d6_gsm_active_ratio_1m_vs_3m": "1月GSM活跃天数占3月比",
    # D7 定位轨迹
    "d7_has_pre_credit_loc": "贷前是否有GPS定位轨迹",
    "d7_loc_record_cnt": "贷前GPS定位记录条数",
    "d7_loc_distinct_city_cnt": "贷前定位覆盖城市数",
    "d7_loc_distinct_h3_cnt": "贷前定位覆盖H3网格数",
    "d7_loc_city_zero_flag": "有定位轨迹但城市解析为空",
    "d7_gps_acc_mean": "贷前GPS平均定位精度(米)",
    "d7_has_mock_loc": "贷前是否命中模拟定位",
    # WoE 类别特征
    "woe_cat_telco_prefix": "手机号前3位运营商号段WoE",
    "woe_cat_nd_phone_brand": "手机品牌WoE",
    "woe_cat_nd_model": "手机型号WoE",
    "woe_cat_nd_network_type": "网络接入类型WoE",
    "woe_cat_nd_os_major": "Android系统版本WoE",
    "woe_cat_email_domain": "邮箱域名WoE",
    "woe_cat_nd_sdk_ip24": "SDK IP /24网段WoE",
    "woe_cat_utm_source": "安装归因UTM来源WoE",
    "woe_cat_reg_app_from": "注册App渠道来源WoE",
    "woe_cat_employment_type": "就业类型WoE",
    "woe_cat_industry": "所属行业WoE",
    "woe_cat_admin_area": "定位行政区(AdminArea)WoE",
    "woe_cat_wallet_match_source": "钱包档案匹配方式WoE",
}

FEATURE_LINEAGE: dict[str, str] = {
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
    "d1_nd_mem_to_sd_ratio": "netease_device_risk_check_result.mem_total, netease_device_risk_check_result.sd_total",
    "d1_nd_os_major": "netease_device_risk_check_result.os_version",
    "d1_nd_is_wifi": "netease_device_risk_check_result.network_type",
    "d1_nd_hit_root": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_dev_mode": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_old_dev": "netease_device_risk_check_result.hit_infos",
    "d1_nd_hit_cnt": "netease_device_risk_check_result.hit_infos",
    "d1_nd_risk_flag_sum": "netease_device_risk_check_result.hit_infos, netease_device_risk_check_result.check_adb",
    "d1_nd_screen_area_mp": "netease_device_risk_check_result.screen_info",
    "d1_nd_screen_aspect": "netease_device_risk_check_result.screen_info",
    "d1_nd_boot_per_up_hour": "netease_device_risk_check_result.boot_count, netease_device_risk_check_result.up_time",
    "d1_nd_log_up_time_h": "netease_device_risk_check_result.up_time",
    "d1_nd_log_nd_to_credit_sec": "netease_device_risk_check_result.create_time, rcp_product_credit.create_time",
    "d1_nd_reg_to_nd_log_sec": "user_info.create_time, netease_device_risk_check_result.create_time",
    "d2_device_swap_cnt": "user_device_update_log.id",
    "d2_app_reinstall_cnt": "user_app_instance_id_update_log.id",
    "d2_distinct_swap_device_cnt": "user_device_update_log.new_device_id",
    "d2_distinct_reinstall_device_cnt": "user_app_instance_id_update_log.device_id",
    "d2_secs_since_last_swap": "user_device_update_log.create_time, order_apply.create_time",
    "d2_log_secs_since_last_swap": "user_device_update_log.create_time, order_apply.create_time",
    "d3_credit_hour": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_is_night_0_5": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_credit_dow": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_credit_hour_sin": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_credit_hour_cos": "rcp_product_credit.create_time, order_apply.create_time",
    "d3_reg_to_credit_sec": "user_info.create_time, rcp_product_credit.create_time",
    "d3_log_reg_to_credit_sec": "user_info.create_time, rcp_product_credit.create_time",
    "d3_is_rush_credit_10m": "user_info.create_time, rcp_product_credit.create_time",
    "d3_click_to_install_sec": "user_install_attribution.click_timestamp, user_install_attribution.install_timestamp",
    "d3_install_to_credit_hours": "user_install_attribution.install_timestamp, rcp_product_credit.create_time",
    "d3_has_uia": "user_install_attribution.id",
    "d3_gad_source": "user_install_attribution.gad_source",
    "d3_has_gclid": "user_install_attribution.gclid",
    "d3_decision_seconds": "user_install_attribution.decision_seconds",
    "d3_quality_score": "user_install_attribution.quality_score",
    "d3_is_fraud_suspected": "user_install_attribution.is_fraud_suspected",
    "d3_has_inviter": "user_info.inviter_user_id",
    "d4_is_male": "user_info.gender",
    "d4_age_kyc": "user_info.birthday, order_apply.create_time",
    "d4_is_young_male": "user_info.gender, user_info.birthday",
    "d4_req_loan_amount": "user_loan_info.loan_amount, user_info.loan_amount",
    "d4_monthly_income": "user_loan_info.monthly_income, user_info.monthly_income",
    "d4_monthly_expenses": "user_loan_info.monthly_expenses, user_info.monthly_expenses",
    "d4_loan_to_income_ratio": "user_loan_info.loan_amount, user_loan_info.monthly_income",
    "d4_expense_to_income_ratio": "user_loan_info.monthly_expenses, user_loan_info.monthly_income",
    "d4_log_req_loan": "user_loan_info.loan_amount, user_info.loan_amount",
    "d4_log_income": "user_loan_info.monthly_income, user_info.monthly_income",
    "d4_income_is_round_100k": "user_loan_info.monthly_income, user_info.monthly_income",
    "d4_email_local_len": "user_info.email",
    "d4_email_digit_ratio": "user_info.email",
    "d4_email_name_overlap": "user_info.email, user_info.first_name, user_info.sur_name",
    "d4_years_of_employment": "user_loan_info.years_of_employment, user_info.years_of_employment",
    "d4_is_mtn_prefix": "user_info.phone",
    "d5_co_prior_order_cnt": "order_apply.id_card, order_apply.tenant_id, order_apply.create_time",
    "d5_co_distinct_tenant_cnt": "order_apply.id_card, order_apply.tenant_id",
    "d5_co_funded_cnt": "order_apply.id_card, order_apply.loan_time",
    "d5_co_settled_cnt": "order_apply.id_card, order_repay.status, order_repay.create_time",
    "d5_co_unsettled_funded_cnt": "order_apply.id_card, order_apply.loan_time, order_repay.status",
    "d5_co_overdue_at_anchor_cnt": "order_apply.id_card, order_apply.first_must_refund_time, order_repay.status",
    "d5_co_settled_ratio": "order_apply.id_card, order_apply.loan_time, order_repay.status",
    "d5_co_prior_7d_cnt": "order_apply.id_card, order_apply.create_time",
    "d5_co_prior_30d_cnt": "order_apply.id_card, order_apply.create_time",
    "d5_co_days_since_last_app": "order_apply.id_card, order_apply.create_time",
    "d5_co_urgent_unsettled_3d": "order_apply.id_card, order_apply.create_time, order_repay.status",
    "d5_co_total_funded_amt": "order_apply.id_card, order_apply.loan_amount",
    "d5_co_max_funded_amt": "order_apply.id_card, order_apply.loan_amount",
    "d6_has_wallet_panel": "radar_dt_phill_customer_202411.id",
    "d6_wallet_matched_by_msisdn": "radar_dt_phill_customer_202411.kyc_msisdn",
    "d6_wallet_snapshot_age_days": "radar_dt_phill_customer_202411.date_key, order_apply.create_time",
    "d6_wallet_name_jacc": "user_info.first_name, user_info.sur_name, radar_dt_phill_customer_202411.kyc_first_name, radar_dt_phill_customer_202411.kyc_last_name",
    "d6_has_wallet_account": "user_wallet_account.id",
    "d6_mom_deposit_amt_1m": "radar_dt_phill_customer_202411.mom_deposit_amt_1m",
    "d6_mom_deposit_amt_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m",
    "d6_mom_deposit_amt_6m": "radar_dt_phill_customer_202411.mom_deposit_amt_6m",
    "d6_mom_deposit_qty_3m": "radar_dt_phill_customer_202411.mom_deposit_qty_3m",
    "d6_mom_deposit_max_amt_3m": "radar_dt_phill_customer_202411.mom_deposit_max_amt_3m",
    "d6_mom_withdrawal_amt_1m": "radar_dt_phill_customer_202411.mom_withdrawal_amt_1m",
    "d6_mom_withdrawal_amt_3m": "radar_dt_phill_customer_202411.mom_withdrawal_amt_3m",
    "d6_mom_withdrawal_amt_6m": "radar_dt_phill_customer_202411.mom_withdrawal_amt_6m",
    "d6_mom_withdrawal_qty_3m": "radar_dt_phill_customer_202411.mom_withdrawal_qty_3m",
    "d6_mom_p2p_send_amt_1m": "radar_dt_phill_customer_202411.mom_p2p_send_amt_1m",
    "d6_mom_p2p_send_amt_3m": "radar_dt_phill_customer_202411.mom_p2p_send_amt_3m",
    "d6_mom_p2p_send_amt_6m": "radar_dt_phill_customer_202411.mom_p2p_send_amt_6m",
    "d6_mom_p2p_recv_amt_1m": "radar_dt_phill_customer_202411.mom_p2p_received_amt_1m",
    "d6_mom_p2p_recv_amt_3m": "radar_dt_phill_customer_202411.mom_p2p_received_amt_3m",
    "d6_mom_p2p_recv_amt_6m": "radar_dt_phill_customer_202411.mom_p2p_received_amt_6m",
    "d6_mom_p2p_recv_max_amt_3m": "radar_dt_phill_customer_202411.mom_p2p_received_max_amt_3m",
    "d6_mom_bill_amt_3m": "radar_dt_phill_customer_202411.mom_bill_payment_amt_3m",
    "d6_mom_bill_amt_6m": "radar_dt_phill_customer_202411.mom_bill_payment_amt_6m",
    "d6_mom_bank_pull_amt_3m": "radar_dt_phill_customer_202411.mom_bank_pull_amt_3m",
    "d6_mom_bank_pull_amt_6m": "radar_dt_phill_customer_202411.mom_bank_pull_amt_6m",
    "d6_mom_withdraw_to_deposit_3m": "radar_dt_phill_customer_202411.mom_withdrawal_amt_3m, radar_dt_phill_customer_202411.mom_deposit_amt_3m",
    "d6_mom_net_inflow_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m, radar_dt_phill_customer_202411.mom_withdrawal_amt_3m",
    "d6_mom_deposit_1m_vs_3m_avg": "radar_dt_phill_customer_202411.mom_deposit_amt_1m, radar_dt_phill_customer_202411.mom_deposit_amt_3m",
    "d6_mom_p2p_send_to_recv_3m": "radar_dt_phill_customer_202411.mom_p2p_send_amt_3m, radar_dt_phill_customer_202411.mom_p2p_received_amt_3m",
    "d6_mom_bill_to_withdraw_3m": "radar_dt_phill_customer_202411.mom_bill_payment_amt_3m, radar_dt_phill_customer_202411.mom_withdrawal_amt_3m",
    "d6_mom_total_turnover_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m, radar_dt_phill_customer_202411.mom_withdrawal_amt_3m, radar_dt_phill_customer_202411.mom_p2p_send_amt_3m, radar_dt_phill_customer_202411.mom_p2p_received_amt_3m",
    "d6_mom_log_turnover_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m, radar_dt_phill_customer_202411.mom_withdrawal_amt_3m",
    "d6_gsm_nta_amt_1m": "radar_dt_phill_customer_202411.gsm_nta_amt_1m",
    "d6_gsm_nta_amt_3m": "radar_dt_phill_customer_202411.gsm_nta_amt_3m",
    "d6_gsm_nta_amt_6m": "radar_dt_phill_customer_202411.gsm_nta_amt_6m",
    "d6_gsm_active_days_1m": "radar_dt_phill_customer_202411.gsm_active_days_qty_1m",
    "d6_gsm_active_days_3m": "radar_dt_phill_customer_202411.gsm_active_days_qty_3m",
    "d6_gsm_active_days_6m": "radar_dt_phill_customer_202411.gsm_active_days_qty_6m",
    "d6_gsm_blocked_po_1m": "radar_dt_phill_customer_202411.gsm_times_blocked_po_qty_1m",
    "d6_gsm_blocked_po_3m": "radar_dt_phill_customer_202411.gsm_times_blocked_po_qty_3m",
    "d6_gsm_blocked_po_6m": "radar_dt_phill_customer_202411.gsm_times_blocked_po_qty_6m",
    "d6_gsm_avg_topup_amt_3m": "radar_dt_phill_customer_202411.gsm_avg_topup_amt_3m",
    "d6_gsm_avg_bund_size_3m": "radar_dt_phill_customer_202411.gsm_avg_bund_size_3m",
    "d6_gsm_nrd": "radar_dt_phill_customer_202411.gsm_nrd",
    "d6_gsm_active_ratio_1m_vs_3m": "radar_dt_phill_customer_202411.gsm_active_days_qty_1m, radar_dt_phill_customer_202411.gsm_active_days_qty_3m",
    "d7_has_pre_credit_loc": "user_location_record.id",
    "d7_loc_record_cnt": "user_location_record.id",
    "d7_loc_distinct_city_cnt": "user_location_record.locality",
    "d7_loc_distinct_h3_cnt": "user_location_record.h3_index",
    "d7_loc_city_zero_flag": "user_location_record.id, user_location_record.locality",
    "d7_gps_acc_mean": "user_location_record.gps_accuracy_meters",
    "d7_has_mock_loc": "user_location_record.mock_location_flag",
    "woe_cat_telco_prefix": "user_info.phone",
    "woe_cat_nd_phone_brand": "netease_device_risk_check_result.phone_brand",
    "woe_cat_nd_model": "netease_device_risk_check_result.model",
    "woe_cat_nd_network_type": "netease_device_risk_check_result.network_type",
    "woe_cat_nd_os_major": "netease_device_risk_check_result.os_version",
    "woe_cat_email_domain": "user_info.email",
    "woe_cat_nd_sdk_ip24": "netease_device_risk_check_result.sdk_ip",
    "woe_cat_utm_source": "user_install_attribution.utm_source",
    "woe_cat_reg_app_from": "user_extra.reg_app_from",
    "woe_cat_employment_type": "user_loan_info.employment_type, user_info.employment_type",
    "woe_cat_industry": "user_loan_info.industry, user_info.industry",
    "woe_cat_admin_area": "user_location_record.admin_area",
    "woe_cat_wallet_match_source": "radar_dt_phill_customer_202411.kyc_msisdn, radar_dt_phill_customer_202411.kyc_id_num",
}


def _select_allowlist(df: pd.DataFrame, allowlist: tuple[str, ...]) -> pd.DataFrame:
    """按显式白名单裁切 DataFrame，不存在的列以 NaN 补齐。"""
    out = pd.DataFrame(index=df.index)
    for c in allowlist:
        out[c] = df[c] if c in df.columns else np.nan
    return out


def _parse_storage_mb(val: Any) -> float:
    """解析 NetEase 内存/存储容量字符串为 MB 浮点数。"""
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
    """解析 Android 系统主版本号为标准离散类别字符串。"""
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
    """切分并规范化姓名词元集合（长度 >= 2 的字母数字段）。"""
    joined = " ".join(str(p or "").lower().strip() for p in parts)
    return {t for t in re.split(r"[^a-z0-9]+", joined) if len(t) >= 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    """计算两组词元集合的 Jaccard 相似度（任一为空返回 NaN）。"""
    if not a or not b:
        return np.nan
    return float(len(a & b) / len(a | b))


def _extract_ug_telco_prefix(val: Any) -> str:
    """提取乌干达手机末 9 位中的前 2 位运营商号段（如 77/78/76/70/75/74）。"""
    d = re.sub(r"\D+", "", str(val or ""))
    if len(d) >= 9:
        return d[-9:-7]
    return "__MISSING__"


def _extract_ip24(val: Any) -> str:
    """提取 IPv4 的 /24 网段前缀用于弱聚合 WoE。"""
    s = str(val or "").strip()
    parts = s.split(".")
    if len(parts) == 4 and all(p.isdigit() for p in parts[:3]):
        return f"{parts[0]}.{parts[1]}.{parts[2]}"
    return "__MISSING__"


def _clean_cat(val: Any, upper: bool = True) -> str:
    """规范化离散类别字段，空值统一归入 `__MISSING__`。"""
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


def build_ug_a_prod_feature_frame(
    base: pd.DataFrame,
    d_nd: pd.DataFrame,
    d_dh: pd.DataFrame,
    d_attr: pd.DataFrame,
    d_kyc: pd.DataFrame,
    d_cd: pd.DataFrame,
    d_wallet: pd.DataFrame,
    d_loc: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, list[str]], list[str]]:
    """构建严格逐单无状态的 UG 首贷多域 A 卡特征矩阵与原始离散列。

    参数：
        base: 基干表（含 `order_id`, `anchor_time`, 可选 `user_phone`）
        d_nd ~ d_loc: 7 个严格 PIT 过滤后的业务域 DataFrame
    返回：
        feat_df: 与 `base` 索引对齐的特征 DataFrame（float64 数值特征 + `cat_*` 字符串）
        domain_groups: 按域归类的数值特征名字典
        woe_cat_cols: 待折内 WoE 编码的原始离散列名列表
    """
    base_keys = base[["order_id", "anchor_time"]].copy()

    c_nd = _select_allowlist(d_nd, D1_ALLOWLIST)
    c_dh = _select_allowlist(d_dh, D2_ALLOWLIST)
    c_attr = _select_allowlist(d_attr, D3_ALLOWLIST)
    c_kyc = _select_allowlist(d_kyc, D4_ALLOWLIST)
    c_cd = _select_allowlist(d_cd, D5_ALLOWLIST)
    c_wal = _select_allowlist(d_wallet, D6_ALLOWLIST)
    c_loc = _select_allowlist(d_loc, D7_ALLOWLIST)

    m1 = base_keys.merge(c_nd, on="order_id", how="left")
    m2 = base_keys.merge(c_dh, on="order_id", how="left")
    m3 = base_keys.merge(c_attr, on="order_id", how="left")
    m4 = base_keys.merge(c_kyc, on="order_id", how="left")
    m6 = base_keys.merge(c_wal, on="order_id", how="left")

    cols: dict[str, Any] = {}
    domain_groups: dict[str, list[str]] = {
        "D1_NetEase": [],
        "D2_DeviceHistory": [],
        "D3_Attribution": [],
        "D4_KycProfile": [],
        "D5_CoDebt": [],
        "D6_UgWallet": [],
        "D7_Location": [],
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

    # ==================== D1: NetEase 设备环境 ====================
    has_nd = m1["nd_id"].notna().astype(float)
    add_num("D1_NetEase", "d1_has_netease", has_nd)
    add_num("D1_NetEase", "d1_nd_risk_level", m1["nd_risk_level"])
    nd_boot = pd.to_numeric(m1["nd_boot_count"], errors="coerce")
    add_num("D1_NetEase", "d1_nd_boot_count", nd_boot)
    add_num("D1_NetEase", "d1_nd_charge_state", m1["nd_charge_state"])
    add_num("D1_NetEase", "d1_nd_screen_bright", m1["nd_screen_bright"])
    nd_adb = pd.to_numeric(m1["nd_check_adb"], errors="coerce")
    add_num("D1_NetEase", "d1_nd_check_adb", nd_adb)
    add_num("D1_NetEase", "d1_nd_battery_level", m1["nd_battery_level"])

    nd_up = pd.to_numeric(m1["nd_up_time"], errors="coerce")
    nd_lk = pd.to_numeric(m1["nd_lock_time"], errors="coerce")
    # netease_device_risk_check_result.up_time / lock_time 原生单位为秒，统一 /3600.0 转小时
    nd_up_h = nd_up / 3600.0
    nd_lk_h = nd_lk / 3600.0
    add_num("D1_NetEase", "d1_nd_up_time_hours", nd_up_h)
    add_num("D1_NetEase", "d1_nd_lock_time_hours", nd_lk_h)
    add_num("D1_NetEase", "d1_nd_lock_to_up_ratio", nd_lk / nd_up.replace(0, np.nan))

    mem_mb = m1["nd_mem_total"].map(_parse_storage_mb)
    sd_mb = m1["nd_sd_total"].map(_parse_storage_mb)
    add_num("D1_NetEase", "d1_nd_mem_total_mb", mem_mb)
    add_num("D1_NetEase", "d1_nd_sd_total_mb", sd_mb)
    add_num("D1_NetEase", "d1_nd_mem_to_sd_ratio", mem_mb / sd_mb.replace(0, np.nan))
    add_num("D1_NetEase", "d1_nd_os_major", m1["nd_os_version"].map(_parse_android_major_num))

    nd_net_num = pd.to_numeric(m1["nd_network_type"], errors="coerce")
    add_num("D1_NetEase", "d1_nd_is_wifi", np.where(has_nd == 1.0, (nd_net_num == 1).astype(float), np.nan))

    hit_str = m1["nd_hit_infos"].fillna("").astype(str)
    hit_root = np.where(has_nd == 1.0, hit_str.str.contains("ROOT|Root", regex=True).astype(float), np.nan)
    hit_dev = np.where(has_nd == 1.0, hit_str.str.contains("开发者模式", regex=False).astype(float), np.nan)
    hit_old = np.where(has_nd == 1.0, hit_str.str.contains("老旧设备", regex=False).astype(float), np.nan)
    add_num("D1_NetEase", "d1_nd_hit_root", hit_root)
    add_num("D1_NetEase", "d1_nd_hit_dev_mode", hit_dev)
    add_num("D1_NetEase", "d1_nd_hit_old_dev", hit_old)
    add_num("D1_NetEase", "d1_nd_hit_cnt", np.where(has_nd == 1.0, m1["nd_hit_infos"].map(_parse_hit_infos_cnt), np.nan))

    adb_flag = np.where(has_nd == 1.0, (nd_adb == 1).astype(float), np.nan)
    risk_sum = np.where(
        has_nd == 1.0,
        np.nan_to_num(hit_root, nan=0.0)
        + np.nan_to_num(hit_dev, nan=0.0)
        + np.nan_to_num(hit_old, nan=0.0)
        + np.nan_to_num(adb_flag, nan=0.0),
        np.nan,
    )
    add_num("D1_NetEase", "d1_nd_risk_flag_sum", risk_sum)

    scr_parsed = [_parse_screen(x) for x in m1["nd_screen_info"]]
    add_num("D1_NetEase", "d1_nd_screen_area_mp", [x[0] for x in scr_parsed])
    add_num("D1_NetEase", "d1_nd_screen_aspect", [x[1] for x in scr_parsed])
    add_num("D1_NetEase", "d1_nd_boot_per_up_hour", nd_boot / (nd_up_h.clip(lower=0.0) + 1.0))
    add_num("D1_NetEase", "d1_nd_log_up_time_h", np.log1p(np.clip(nd_up_h, 0.0, None)))

    nd_s = _ts_to_sec(m1["nd_create_time"])
    reg_s = _ts_to_sec(m3["user_reg_time"])
    nd_to_credit = np.where(np.isfinite(nd_s) & (anc_s >= nd_s), anc_s - nd_s, np.nan)
    reg_to_nd = np.where(np.isfinite(nd_s) & np.isfinite(reg_s) & (nd_s >= reg_s), nd_s - reg_s, np.nan)
    add_num("D1_NetEase", "d1_nd_log_nd_to_credit_sec", np.log1p(np.clip(nd_to_credit, 0.0, None)))
    add_num("D1_NetEase", "d1_nd_reg_to_nd_log_sec", np.log1p(np.clip(reg_to_nd, 0.0, None)))

    # ==================== D2: 换机与重装历史 ====================
    add_num("D2_DeviceHistory", "d2_device_swap_cnt", m2["device_swap_cnt"])
    add_num("D2_DeviceHistory", "d2_app_reinstall_cnt", m2["app_reinstall_cnt"])
    add_num("D2_DeviceHistory", "d2_distinct_swap_device_cnt", m2["distinct_swap_new_device_cnt"])
    add_num("D2_DeviceHistory", "d2_distinct_reinstall_device_cnt", m2["distinct_reinstall_device_cnt"])
    swap_s = _ts_to_sec(m2["last_device_swap_time"])
    swap_gap = np.where(np.isfinite(swap_s) & (anc_s >= swap_s), anc_s - swap_s, np.nan)
    add_num("D2_DeviceHistory", "d2_secs_since_last_swap", swap_gap)
    add_num("D2_DeviceHistory", "d2_log_secs_since_last_swap", np.log1p(np.clip(swap_gap, 0.0, None)))

    # ==================== D3: 归因与申请时序 ====================
    credit_hour = anc_ts.dt.hour.to_numpy(dtype=np.float64)
    add_num("D3_Attribution", "d3_credit_hour", credit_hour)
    add_num("D3_Attribution", "d3_is_night_0_5", ((credit_hour >= 0) & (credit_hour <= 5)).astype(float))
    add_num("D3_Attribution", "d3_credit_dow", anc_ts.dt.dayofweek.to_numpy(dtype=np.float64))
    add_num("D3_Attribution", "d3_credit_hour_sin", np.sin(2.0 * np.pi * credit_hour / 24.0))
    add_num("D3_Attribution", "d3_credit_hour_cos", np.cos(2.0 * np.pi * credit_hour / 24.0))

    reg_to_credit_sec = np.where(np.isfinite(reg_s) & (reg_s > 0) & (anc_s >= reg_s), anc_s - reg_s, np.nan)
    add_num("D3_Attribution", "d3_reg_to_credit_sec", reg_to_credit_sec)
    add_num("D3_Attribution", "d3_log_reg_to_credit_sec", np.log1p(np.clip(reg_to_credit_sec, 0.0, None)))
    add_num(
        "D3_Attribution",
        "d3_is_rush_credit_10m",
        np.where(np.isfinite(reg_to_credit_sec), (reg_to_credit_sec < 600.0).astype(float), np.nan),
    )

    click_s = pd.to_numeric(m3["click_timestamp"], errors="coerce")
    inst_s = pd.to_numeric(m3["install_timestamp"], errors="coerce")
    add_num(
        "D3_Attribution",
        "d3_click_to_install_sec",
        np.where((click_s > 1e9) & (inst_s >= click_s), inst_s - click_s, np.nan),
    )
    add_num(
        "D3_Attribution",
        "d3_install_to_credit_hours",
        np.where((inst_s > 1e9) & np.isfinite(anc_s) & (anc_s >= inst_s), (anc_s - inst_s) / 3600.0, np.nan),
    )
    add_num("D3_Attribution", "d3_has_uia", m3["decision_seconds"].notna().astype(float))
    add_num("D3_Attribution", "d3_gad_source", m3["gad_source"])
    add_num("D3_Attribution", "d3_has_gclid", m3["has_gclid"])
    add_num("D3_Attribution", "d3_decision_seconds", m3["decision_seconds"])
    add_num("D3_Attribution", "d3_quality_score", m3["quality_score"])
    add_num("D3_Attribution", "d3_is_fraud_suspected", m3["is_fraud_suspected"])
    inv_num = pd.to_numeric(m3["inviter_user_id"], errors="coerce")
    add_num("D3_Attribution", "d3_has_inviter", ((inv_num.fillna(0) > 0)).astype(float))

    # ==================== D4: 基础画像与申贷申报 ====================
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

    loan_amt = pd.to_numeric(m4["uli_loan_amount"], errors="coerce").fillna(
        pd.to_numeric(m4["ui_loan_amount"], errors="coerce")
    )
    inc_amt = pd.to_numeric(m4["uli_monthly_income"], errors="coerce").fillna(
        pd.to_numeric(m4["ui_monthly_income"], errors="coerce")
    ).fillna(pd.to_numeric(m4["uli_income_legacy"], errors="coerce"))
    exp_amt = pd.to_numeric(m4["uli_monthly_expenses"], errors="coerce").fillna(
        pd.to_numeric(m4["ui_monthly_expenses"], errors="coerce")
    )
    add_num("D4_KycProfile", "d4_req_loan_amount", loan_amt)
    add_num("D4_KycProfile", "d4_monthly_income", inc_amt)
    add_num("D4_KycProfile", "d4_monthly_expenses", exp_amt)
    add_num("D4_KycProfile", "d4_loan_to_income_ratio", (loan_amt / inc_amt.replace(0, np.nan)).clip(lower=0.0, upper=10.0))
    add_num("D4_KycProfile", "d4_expense_to_income_ratio", (exp_amt / inc_amt.replace(0, np.nan)).clip(lower=0.0, upper=5.0))
    add_num("D4_KycProfile", "d4_log_req_loan", np.log1p(np.clip(loan_amt, 0.0, None)))
    add_num("D4_KycProfile", "d4_log_income", np.log1p(np.clip(inc_amt, 0.0, None)))
    add_num(
        "D4_KycProfile",
        "d4_income_is_round_100k",
        np.where(inc_amt > 0, ((inc_amt % 100000) == 0).astype(float), np.nan),
    )
    yoe = pd.to_numeric(m4["uli_years_of_employment"], errors="coerce").fillna(
        pd.to_numeric(m4["ui_years_of_employment"], errors="coerce")
    )
    add_num("D4_KycProfile", "d4_years_of_employment", yoe.clip(lower=0.0, upper=60.0))

    telco_pref = m4["kyc_phone"].map(_extract_ug_telco_prefix)
    add_num("D4_KycProfile", "d4_is_mtn_prefix", telco_pref.isin({"77", "78", "76"}).astype(float))

    email_local_len: list[float] = []
    email_digit: list[float] = []
    email_name_ov: list[float] = []
    email_domains: list[str] = []
    wallet_name_jacc: list[float] = []

    for i in range(len(base)):
        r4 = m4.iloc[i]
        r6 = m6.iloc[i]
        kt = _norm_tokens([r4.get("kyc_first_name"), r4.get("kyc_middle_name"), r4.get("kyc_sur_name")])
        wt = _norm_tokens([r6.get("wallet_kyc_first_name"), r6.get("wallet_kyc_last_name")])
        wallet_name_jacc.append(_jaccard(kt, wt))

        em = str(r4.get("kyc_email") or "").strip().lower()
        if "@" in em:
            loc_p, dom_p = em.split("@", 1)
            email_local_len.append(float(len(loc_p)))
            email_digit.append(sum(ch.isdigit() for ch in loc_p) / max(len(loc_p), 1))
            email_name_ov.append(1.0 if any(t in loc_p for t in kt if len(t) >= 3) else 0.0)
            email_domains.append(dom_p.strip() if dom_p.strip() else "__MISSING__")
        else:
            email_local_len.append(np.nan)
            email_digit.append(np.nan)
            email_name_ov.append(np.nan)
            email_domains.append("__MISSING__")

    add_num("D4_KycProfile", "d4_email_local_len", email_local_len)
    add_num("D4_KycProfile", "d4_email_digit_ratio", email_digit)
    add_num("D4_KycProfile", "d4_email_name_overlap", email_name_ov)

    # ==================== D5: 跨租户同 NIN 共债 ====================
    d5_feats: dict[int, dict[str, float]] = {}
    if len(c_cd):
        order_id_set = set(base["order_id"].tolist())
        d5_w = c_cd[c_cd["order_id"].isin(order_id_set)].copy()
        if len(d5_w):
            d5_w["anchor_time"] = pd.to_datetime(d5_w["anchor_time"], errors="coerce")
            d5_w["hist_create_time"] = pd.to_datetime(d5_w["hist_create_time"], errors="coerce")
            d5_w["hist_loan_time"] = pd.to_datetime(d5_w["hist_loan_time"], errors="coerce")
            d5_w["hist_due"] = pd.to_datetime(d5_w["hist_first_must_refund_time"], errors="coerce")
            d5_w = d5_w[d5_w["hist_create_time"] < d5_w["anchor_time"]]
            for oid, grp in d5_w.groupby("order_id", sort=False):
                funded = grp[grp["hist_loan_time"].notna()]
                settled = funded[pd.to_numeric(funded["pit_has_settled_repay"], errors="coerce").fillna(0) == 1]
                unsettled = funded[pd.to_numeric(funded["pit_has_settled_repay"], errors="coerce").fillna(0) == 0]
                od_anc = unsettled[unsettled["hist_due"].notna() & (unsettled["hist_due"] < unsettled["anchor_time"])]
                gaps_days = (grp["anchor_time"] - grp["hist_create_time"]).dt.total_seconds() / 86400.0
                days_last = float(gaps_days.min())
                urgent_3d = 1.0 if (days_last <= 3.0 and len(settled) == 0) else 0.0
                f_amts = pd.to_numeric(funded["hist_loan_amount"], errors="coerce").dropna()
                d5_feats[int(oid)] = {
                    "d5_co_prior_order_cnt": float(len(grp)),
                    "d5_co_distinct_tenant_cnt": float(grp["hist_tenant_id"].nunique()),
                    "d5_co_funded_cnt": float(len(funded)),
                    "d5_co_settled_cnt": float(len(settled)),
                    "d5_co_unsettled_funded_cnt": float(len(unsettled)),
                    "d5_co_overdue_at_anchor_cnt": float(len(od_anc)),
                    "d5_co_settled_ratio": float(len(settled) / (len(funded) + 1.0)),
                    "d5_co_prior_7d_cnt": float((gaps_days <= 7.0).sum()),
                    "d5_co_prior_30d_cnt": float((gaps_days <= 30.0).sum()),
                    "d5_co_days_since_last_app": days_last,
                    "d5_co_urgent_unsettled_3d": urgent_3d,
                    "d5_co_total_funded_amt": float(f_amts.sum()) if len(f_amts) else 0.0,
                    "d5_co_max_funded_amt": float(f_amts.max()) if len(f_amts) else 0.0,
                }

    for cn, default_val in (
        ("d5_co_prior_order_cnt", 0.0),
        ("d5_co_distinct_tenant_cnt", 0.0),
        ("d5_co_funded_cnt", 0.0),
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

    # ==================== D6: UG Phil DT MoMo 钱包与 GSM 面板 ====================
    match_src = m6["wallet_match_source"].fillna("none").astype(str)
    has_wal = (match_src != "none").astype(float)
    add_num("D6_UgWallet", "d6_has_wallet_panel", has_wal)
    add_num("D6_UgWallet", "d6_wallet_matched_by_msisdn", (match_src == "msisdn").astype(float))
    dk_s = _ts_to_sec(m6["wallet_date_key"])
    snap_age_days = np.where(np.isfinite(dk_s) & np.isfinite(anc_s) & (anc_s >= dk_s), (anc_s - dk_s) / 86400.0, np.nan)
    add_num("D6_UgWallet", "d6_wallet_snapshot_age_days", snap_age_days)
    add_num("D6_UgWallet", "d6_wallet_name_jacc", wallet_name_jacc)
    add_num("D6_UgWallet", "d6_has_wallet_account", m6["wallet_bind_time"].notna().astype(float))

    def _wcol(c: str) -> pd.Series:
        return pd.to_numeric(m6[c], errors="coerce")

    dep1, dep3, dep6 = _wcol("mom_deposit_amt_1m"), _wcol("mom_deposit_amt_3m"), _wcol("mom_deposit_amt_6m")
    wdr1, wdr3, wdr6 = _wcol("mom_withdrawal_amt_1m"), _wcol("mom_withdrawal_amt_3m"), _wcol("mom_withdrawal_amt_6m")
    p2s1, p2s3, p2s6 = _wcol("mom_p2p_send_amt_1m"), _wcol("mom_p2p_send_amt_3m"), _wcol("mom_p2p_send_amt_6m")
    p2r1, p2r3, p2r6 = _wcol("mom_p2p_received_amt_1m"), _wcol("mom_p2p_received_amt_3m"), _wcol("mom_p2p_received_amt_6m")
    bil3, bil6 = _wcol("mom_bill_payment_amt_3m"), _wcol("mom_bill_payment_amt_6m")
    bnk3, bnk6 = _wcol("mom_bank_pull_amt_3m"), _wcol("mom_bank_pull_amt_6m")

    add_num("D6_UgWallet", "d6_mom_deposit_amt_1m", dep1)
    add_num("D6_UgWallet", "d6_mom_deposit_amt_3m", dep3)
    add_num("D6_UgWallet", "d6_mom_deposit_amt_6m", dep6)
    add_num("D6_UgWallet", "d6_mom_deposit_qty_3m", _wcol("mom_deposit_qty_3m"))
    add_num("D6_UgWallet", "d6_mom_deposit_max_amt_3m", _wcol("mom_deposit_max_amt_3m"))
    add_num("D6_UgWallet", "d6_mom_withdrawal_amt_1m", wdr1)
    add_num("D6_UgWallet", "d6_mom_withdrawal_amt_3m", wdr3)
    add_num("D6_UgWallet", "d6_mom_withdrawal_amt_6m", wdr6)
    add_num("D6_UgWallet", "d6_mom_withdrawal_qty_3m", _wcol("mom_withdrawal_qty_3m"))
    add_num("D6_UgWallet", "d6_mom_p2p_send_amt_1m", p2s1)
    add_num("D6_UgWallet", "d6_mom_p2p_send_amt_3m", p2s3)
    add_num("D6_UgWallet", "d6_mom_p2p_send_amt_6m", p2s6)
    add_num("D6_UgWallet", "d6_mom_p2p_recv_amt_1m", p2r1)
    add_num("D6_UgWallet", "d6_mom_p2p_recv_amt_3m", p2r3)
    add_num("D6_UgWallet", "d6_mom_p2p_recv_amt_6m", p2r6)
    add_num("D6_UgWallet", "d6_mom_p2p_recv_max_amt_3m", _wcol("mom_p2p_received_max_amt_3m"))
    add_num("D6_UgWallet", "d6_mom_bill_amt_3m", bil3)
    add_num("D6_UgWallet", "d6_mom_bill_amt_6m", bil6)
    add_num("D6_UgWallet", "d6_mom_bank_pull_amt_3m", bnk3)
    add_num("D6_UgWallet", "d6_mom_bank_pull_amt_6m", bnk6)

    add_num("D6_UgWallet", "d6_mom_withdraw_to_deposit_3m", (wdr3 / (dep3 + 100.0)).clip(upper=20.0))
    add_num("D6_UgWallet", "d6_mom_net_inflow_3m", dep3 - wdr3)
    add_num("D6_UgWallet", "d6_mom_deposit_1m_vs_3m_avg", (dep1 / ((dep3 / 3.0) + 100.0)).clip(upper=10.0))
    add_num("D6_UgWallet", "d6_mom_p2p_send_to_recv_3m", (p2s3 / (p2r3 + 100.0)).clip(upper=20.0))
    add_num("D6_UgWallet", "d6_mom_bill_to_withdraw_3m", (bil3 / (wdr3 + 100.0)).clip(upper=10.0))
    turnover_3m = dep3.fillna(0.0) + wdr3.fillna(0.0) + p2s3.fillna(0.0) + p2r3.fillna(0.0)
    turnover_3m = np.where(has_wal == 1.0, turnover_3m, np.nan)
    add_num("D6_UgWallet", "d6_mom_total_turnover_3m", turnover_3m)
    add_num("D6_UgWallet", "d6_mom_log_turnover_3m", np.log1p(np.clip(turnover_3m, 0.0, None)))

    act1, act3, act6 = _wcol("gsm_active_days_qty_1m"), _wcol("gsm_active_days_qty_3m"), _wcol("gsm_active_days_qty_6m")
    add_num("D6_UgWallet", "d6_gsm_nta_amt_1m", _wcol("gsm_nta_amt_1m"))
    add_num("D6_UgWallet", "d6_gsm_nta_amt_3m", _wcol("gsm_nta_amt_3m"))
    add_num("D6_UgWallet", "d6_gsm_nta_amt_6m", _wcol("gsm_nta_amt_6m"))
    add_num("D6_UgWallet", "d6_gsm_active_days_1m", act1)
    add_num("D6_UgWallet", "d6_gsm_active_days_3m", act3)
    add_num("D6_UgWallet", "d6_gsm_active_days_6m", act6)
    add_num("D6_UgWallet", "d6_gsm_blocked_po_1m", _wcol("gsm_times_blocked_po_qty_1m"))
    add_num("D6_UgWallet", "d6_gsm_blocked_po_3m", _wcol("gsm_times_blocked_po_qty_3m"))
    add_num("D6_UgWallet", "d6_gsm_blocked_po_6m", _wcol("gsm_times_blocked_po_qty_6m"))
    add_num("D6_UgWallet", "d6_gsm_avg_topup_amt_3m", _wcol("gsm_avg_topup_amt_3m"))
    add_num("D6_UgWallet", "d6_gsm_avg_bund_size_3m", _wcol("gsm_avg_bund_size_3m"))
    add_num("D6_UgWallet", "d6_gsm_nrd", _wcol("gsm_nrd"))
    add_num("D6_UgWallet", "d6_gsm_active_ratio_1m_vs_3m", (act1 / (act3 + 1.0)).clip(upper=1.0))

    # ==================== D7: 授信前 30 天定位轨迹 ====================
    d7_agg_map: dict[int, dict[str, Any]] = {}
    if len(c_loc):
        order_id_set = set(base["order_id"].tolist())
        d7_w = c_loc[c_loc["order_id"].isin(order_id_set)].copy()
        if len(d7_w):
            d7_w["loc_create_time"] = pd.to_datetime(d7_w["loc_create_time"], errors="coerce")
            d7_w["mock_num"] = pd.to_numeric(d7_w["mock_location_flag"], errors="coerce").fillna(0.0)
            d7_w = d7_w.sort_values(["order_id", "loc_create_time"], kind="mergesort")
            agg7 = d7_w.groupby("order_id", as_index=True).agg(
                loc_cnt=("order_id", "size"),
                city_cnt=("locality", "nunique"),
                h3_cnt=("h3_index", "nunique"),
                admin_area=("admin_area", "last"),
                gps_acc_mean=("gps_accuracy_meters", "mean"),
                has_mock=("mock_num", "max"),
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
    add_num(
        "D7_Location",
        "d7_loc_record_cnt",
        [float(d7_agg_map[int(oid)]["loc_cnt"]) if int(oid) in d7_agg_map else 0.0 for oid in base["order_id"]],
    )
    add_num("D7_Location", "d7_loc_distinct_city_cnt", city_cnt_arr)
    add_num("D7_Location", "d7_loc_distinct_h3_cnt", h3_cnt_arr)
    add_num("D7_Location", "d7_loc_city_zero_flag", city_zero)
    add_num("D7_Location", "d7_gps_acc_mean", gps_acc_arr)
    add_num(
        "D7_Location",
        "d7_has_mock_loc",
        [float(d7_agg_map[int(oid)]["has_mock"]) if int(oid) in d7_agg_map else 0.0 for oid in base["order_id"]],
    )

    # ==================== 原始离散类别列（供 Fold-Safe WoE 编码） ====================
    emp_raw = m4["uli_employment_type"].where(m4["uli_employment_type"].notna(), m4["ui_employment_type"])
    ind_raw = m4["uli_industry"].where(m4["uli_industry"].notna(), m4["ui_industry"])
    add_cat("cat_telco_prefix", telco_pref)
    add_cat("cat_nd_phone_brand", m1["nd_phone_brand"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_nd_model", m1["nd_model"].map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_nd_network_type", [str(int(v)) if pd.notna(v) else "__MISSING__" for v in nd_net_num])
    add_cat("cat_nd_os_major", m1["nd_os_version"].map(_parse_android_major_str))
    add_cat("cat_email_domain", email_domains)
    add_cat("cat_nd_sdk_ip24", m1["nd_sdk_ip"].map(_extract_ip24))
    add_cat("cat_utm_source", m3["utm_source"].map(lambda x: _clean_cat(x, upper=False)))
    add_cat("cat_reg_app_from", m3["reg_app_from"].map(lambda x: _clean_cat(x, upper=False)))
    add_cat("cat_employment_type", emp_raw.map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_industry", ind_raw.map(lambda x: _clean_cat(x, upper=True)))
    add_cat("cat_admin_area", admin_area_arr)
    add_cat("cat_wallet_match_source", match_src.replace({"": "__MISSING__"}))

    feat_df = pd.DataFrame(cols, index=base.index)
    return feat_df, domain_groups, list(WOE_CAT_COLS)
