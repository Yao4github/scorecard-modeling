"""UG（乌干达 / Yeloan）租户 89/90/91 贷后催收 S1 分案 C 卡（`ug_t89_90_91_c_collect`）无状态 PIT 特征变换模块。

职责边界与防泄漏红线：
1. 归属 `scorecard-modeling` 特征工程层，服务 `ug_t89_90_91_c_collect_v1.0.0`（`anchor_type = post_loan_collect`，
   锚点 `T_dpd1 = DPD 1 自然日零点`，`country = UG`，`currency = UGX`，`target_polarity = bad_is_1`，
   主标签 `unpaid_7d`）。
2. 所有原始列严格经白名单裁切且仅接收 `T_dpd1` 截断前的数据：
   - 严禁读取任何未来或终态覆写列（`order_apply.status`、`order_apply.overdue_days`、
     `order_apply.refund_amount`、`collection_dispatch.current_collection_amount`、`eval_labels`）；
   - 严禁跨国引用任何 NG 表/字段；
   - 历史未结清订单的 `hist_last_refund_time` 在上游 PIT 抽取层已按 `< T_dpd1` 置空，本模块再次复核截断；
   - `radar_dt_phill_customer_202411` 仅接收 `date_key < DATE(T_dpd1)` 数据且严格封顶清洗异常极值。
3. 时间分辨率与无状态铁律：
   - 所有时间差计算统一通过 `_ts_to_sec`（基于 `Timedelta.total_seconds()`），严禁 `astype("int64") // 1e9`；
   - NetEase 物理单位严格分函数换算：`mem_total`（Bytes -> MB）、`sd_total`（KB -> GB）、`up_time`（秒 -> 小时）；
   - 所有特征均按单笔订单独立计算，零跨行全局缩放/统计，保证 Gate 2 扰动哨兵 `max_diff == 0.0`。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ==================== 各域显式白名单（防误读未来或冗余列，严格 UG 隔离） ====================

SPINE_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "tenant_id",
    "user_id",
    "id_card",
    "is_usernew",
    "product_id",
    "product_period",
    "loan_amount",
    "actual_loan_amount",
    "fee_amount",
    "beheading_fee",
    "day_interest_rate",
    "order_create_time",
    "loan_time",
    "due_date",
    "anchor_time",
)

S0_COLLECTION_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "anchor_time",
    "row_kind",
    "rec_id",
    "collect_form",
    "collection_status",
    "contact_duration",
    "contact_relation",
    "promise",
    "promise_time",
    "promise_amount",
    "contact_time",
    "rec_create_time",
    "dispatch_id",
    "dispatch_collection_type",
    "dispatch_create_time",
)

CURR_REPAY_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "anchor_time",
    "repay_id",
    "repay_amount",
    "repay_total_amount",
    "repay_coupon_amount",
    "repay_pay_type",
    "repay_third_channel",
    "repay_status",
    "repay_trade_time",
    "repay_create_time",
)

RELOAN_HIST_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "anchor_time",
    "hist_order_id",
    "hist_loan_amount",
    "hist_product_period",
    "hist_create_time",
    "hist_loan_time",
    "hist_first_must_refund_time",
    "hist_last_refund_time",
    "hist_loan_type",
    "hist_coll_rec_cnt",
    "hist_reduce_cnt",
)

CO_DEBT_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "anchor_time",
    "hist_order_id",
    "hist_tenant_id",
    "hist_loan_amount",
    "hist_product_period",
    "hist_create_time",
    "hist_loan_time",
    "hist_first_must_refund_time",
    "hist_last_refund_time",
    "hist_loan_type",
)

UG_WALLET_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "anchor_time",
    "wallet_date_key",
    "mom_deposit_amt_1m",
    "mom_deposit_amt_3m",
    "mom_deposit_amt_6m",
    "mom_withdrawal_amt_3m",
    "mom_withdrawal_amt_6m",
    "mom_p2p_send_amt_3m",
    "mom_p2p_send_amt_6m",
    "mom_p2p_received_amt_3m",
    "mom_p2p_received_amt_6m",
    "mom_bill_payment_amt_3m",
    "gsm_nta_amt_3m",
    "gsm_nta_amt_6m",
    "gsm_active_days_qty_3m",
    "gsm_active_days_qty_6m",
    "gsm_avg_topup_amt_3m",
    "gsm_nrd",
    "atc_loans_qty_3m",
    "atc_loans_overdue",
    "wallet_bind_cnt",
    "wallet_network",
    "wallet_state",
    "wallet_bind_time",
)

DEVICE_BEHAVIOR_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "anchor_time",
    "nd_id",
    "nd_device_id",
    "nd_create_time",
    "nd_risk_level",
    "nd_boot_count",
    "nd_charge_state",
    "nd_mac_random",
    "nd_screen_bright",
    "nd_check_adb",
    "nd_up_time",
    "nd_lock_time",
    "nd_is_fake_cam",
    "nd_has_sim",
    "nd_is_share_screen",
    "nd_network_type",
    "nd_phone_brand",
    "nd_battery_level",
    "nd_mem_total",
    "nd_sd_total",
    "nd_device_diff_nin_cnt",
    "nd_device_diff_nin_overdue_cnt",
    "total_device_swap_cnt",
    "post_loan_device_swap_cnt",
    "last_device_swap_time",
    "total_app_reinstall_cnt",
    "post_loan_app_reinstall_cnt",
    "liveness_attempt_cnt",
    "liveness_succ_cnt",
    "order_device_type",
    "order_loan_use",
)

PROFILE_STATIC_ALLOWLIST: tuple[str, ...] = (
    "order_id",
    "anchor_time",
    "credit_limit",
    "credit_day_rate",
    "credit_create_time",
    "credit_cnt",
    "kyc_birthday",
    "kyc_gender",
    "ui_monthly_income",
    "ui_monthly_expenses",
    "ui_employment_type",
    "ui_years_of_employment",
    "ui_industry",
    "register_channel",
    "reg_app_from",
    "af_channel",
    "af_status",
    "marketing_type",
    "utm_source",
    "utm_medium",
    "gad_source",
    "attr_click_timestamp",
    "attr_install_timestamp",
    "uia_quality_score",
    "uia_is_fraud_suspected",
    "user_reg_time",
)

WOE_CAT_COLS: list[str] = [
    "cat_wallet_network",
    "cat_s0_last_status",
    "cat_nd_phone_brand",
    "cat_utm_source",
]

# ==================== 中文名称与严格 `<表名>.<字段名>` 血缘字典 ====================

FEATURE_CN_NAMES: dict[str, str] = {
    # 1. 合同与到期日历
    "is_usernew": "新老客标识(1首贷/2复贷)",
    "loan_amount": "当笔合同放款本金(UGX)",
    "actual_loan_amount": "当笔实际到手金额(UGX)",
    "fee_ratio": "当笔综合前置费率",
    "day_interest_rate": "当笔日利率",
    "product_period": "当笔借款期限(天)",
    "due_is_payday_window": "是否发薪窗口(25日-次月5日)到期",
    "due_days_to_month_end": "应还日距当月末天数",
    "due_is_weekend": "是否周末(周六/日)到期",
    "loan_hour": "放款时刻小时(0-23)",
    "order_to_loan_sec": "下单至放款耗时(秒)",
    # 2. 当笔 S0 阶段催收接触与承诺 (< T_dpd1)
    "s0_disp_cnt": "当笔S0派单次数",
    "s0_rec_cnt": "当笔S0催记总条数",
    "s0_phone_cnt": "当笔S0电话外呼次数",
    "s0_sms_cnt": "当笔S0短信触达次数",
    "s0_wa_cnt": "当笔S0WhatsApp触达次数",
    "s0_tts_cnt": "当笔S0语音TTS触达次数",
    "s0_phone_ratio": "当笔S0电话外呼占比",
    "s0_connected_cnt": "当笔S0有效接通/挂断次数",
    "s0_connect_rate": "当笔S0外呼接通率",
    "s0_total_duration_sec": "当笔S0通话总时长(秒)",
    "s0_max_duration_sec": "当笔S0单次最长通话时长(秒)",
    "s0_avg_duration_sec": "当笔S0平均通话时长(秒)",
    "s0_hangup_cnt": "当笔S0接通后挂断次数",
    "s0_unreached_cnt": "当笔S0未接通/无法接通次数",
    "s0_unreached_rate": "当笔S0未接通占比",
    "s0_promise_cnt": "当笔S0承诺还款(PTP)次数",
    "s0_promise_broken_cnt": "当笔S0入催前已违约承诺次数",
    "s0_promise_active_cnt": "当笔S0入催时仍在途承诺次数",
    "s0_promise_amt_ratio": "当笔S0承诺还款最高金额占本金比",
    "s0_contact_emergent_cnt": "当笔S0联系紧急联系人次数",
    "s0_last_rec_to_dpd1_hours": "最近一次S0催记距DPD1零点小时数",
    "s0_first_rec_to_dpd1_hours": "首次S0催记距DPD1零点小时数",
    "cat_s0_last_status": "当笔S0末次催收状态",
    # 3. 当笔入催前自主还款尝试 (< T_dpd1)
    "curr_repay_attempt_cnt": "当笔入催前还款发起总次数",
    "curr_part_pay_cnt": "当笔入催前部分还款(77)次数",
    "curr_part_pay_amt": "当笔入催前部分还款金额(UGX)",
    "curr_part_pay_amt_ratio": "当笔入催前部分还款占本金比",
    "curr_pending_repay_71_cnt": "当笔入催前未完成支付尝试(71)次数",
    "curr_fail_73_cnt": "当笔入催前支付失败(73)次数",
    "curr_due_day_repay_try_cnt": "到期当日及前1天还款发起次数",
    "curr_last_repay_to_dpd1_hours": "最近一次还款尝试距DPD1零点小时数",
    "curr_distinct_pay_types": "当笔入催前尝试支付方式数",
    # 4. 本租户历史借还与历史 S1 自愈轨迹 (< T_dpd1)
    "hist_apply_cnt": "本租户历史申请总次数",
    "hist_loan_cnt": "本租户历史放款总笔数",
    "hist_settled_cnt": "本租户历史已结清笔数",
    "hist_rejected_cnt": "本租户历史未放款/被拒次数",
    "hist_apply_to_loan_ratio": "本租户历史申贷放款成功率",
    "hist_overdue_cnt": "本租户历史逾期结清笔数",
    "hist_overdue_rate": "本租户历史逾期结清占比",
    "hist_max_dpd_days": "本租户历史已结清最大逾期天数",
    "hist_avg_dpd_days": "本租户历史已结清平均逾期天数",
    "hist_early_repay_cnt": "本租户历史提前结清笔数",
    "hist_avg_early_days": "本租户历史平均提前天数",
    "hist_last_settled_dpd_days": "最近一笔结清订单逾期天数",
    "hist_days_since_last_settle": "距最近一笔结清间隔天数",
    "loan_amt_vs_hist_avg_ratio": "当笔本金相对历史均值倍数",
    "loan_amt_vs_hist_max_ratio": "当笔本金占历史最高本金比",
    "hist_s1_cnt": "历史曾进入S1逾期次数",
    "hist_s1_paid_7d_rate": "历史入S1后7天内回款率",
    "hist_coll_rec_cnt": "本租户历史订单累计催记总次数",
    "hist_reduce_cnt": "本租户历史订单减免次数",
    # 5. 跨 UG 租户 (85/89/90/91/92) 实时共债 (< T_dpd1)
    "cross_apply_cnt": "跨UG租户历史申请总数",
    "cross_loan_cnt": "跨UG租户历史放款总数",
    "cross_settled_cnt": "跨UG租户历史已结清笔数",
    "cross_active_loan_cnt": "跨UG租户入催时刻并发在贷笔数",
    "cross_active_overdue_cnt": "跨UG租户入催时刻并发在逾笔数",
    "cross_active_overdue_amt_ratio": "跨UG租户并发在逾本金占当笔比",
    "cross_recent_30d_apply_cnt": "跨UG租户近30天申请次数",
    # 6. UG 移动钱包与 GSM 面板 (date_key < DATE(T_dpd1) / <= T_dpd1)
    "wallet_bind_cnt": "已绑定收款钱包数量",
    "wallet_is_mtn": "收款钱包是否MTN MoMo",
    "ug_mom_has_record": "是否有历史MoMo/GSM雷达档案",
    "ug_mom_deposit_amt_3m": "近3月MoMo充值入金总额(UGX)",
    "ug_mom_deposit_amt_6m": "近6月MoMo充值入金总额(UGX)",
    "ug_mom_p2p_send_amt_3m": "近3月MoMoP2P转出总额(UGX)",
    "ug_mom_p2p_send_amt_6m": "近6月MoMoP2P转出总额(UGX)",
    "ug_mom_p2p_recv_amt_3m": "近3月MoMoP2P收款总额(UGX)",
    "ug_mom_p2p_recv_amt_6m": "近6月MoMoP2P收款总额(UGX)",
    "ug_mom_withdrawal_amt_3m": "近3月MoMo提现出金总额(UGX)",
    "ug_mom_bill_payment_amt_3m": "近3月MoMo账单缴费总额(UGX)",
    "ug_mom_log_turnover_3m": "近3月MoMo对数总流水(log1p)",
    "ug_gsm_nta_amt_3m": "近3月GSM话费消费总额(UGX)",
    "ug_gsm_active_days_3m": "近3月GSM在网活跃天数",
    "ug_gsm_avg_topup_amt_3m": "近3月GSM单次平均充值额(UGX)",
    "ug_gsm_nrd_age_years": "SIM卡入网账龄(年)",
    "ug_atc_loans_qty_3m": "近3月通话/运营商关联借贷笔数",
    "ug_atc_loans_overdue": "运营商记录在逾笔数",
    "cat_wallet_network": "收款钱包运营商(1MTN/2Airtel)",
    # 7. 设备指纹、活体与放款后异动 (<= T_dpd1)
    "post_loan_device_swap_cnt": "放款后至DPD1前换机次数",
    "post_loan_app_reinstall_cnt": "放款后至DPD1前App重装次数",
    "total_device_swap_cnt": "累计换机次数",
    "total_app_reinstall_cnt": "累计App重装次数",
    "liveness_attempt_cnt": "累计活体检测发起次数",
    "liveness_succ_cnt": "累计活体检测通过次数",
    "nd_risk_level": "网易设备风险等级",
    "nd_boot_count": "设备启动次数",
    "nd_check_adb": "是否开启ADB调试",
    "nd_has_sim": "是否插入SIM卡",
    "nd_up_time_hours": "设备连续运行时长(小时)",
    "nd_mem_mb": "设备内存容量(MB)",
    "nd_sd_gb": "设备存储容量(GB)",
    "nd_device_diff_nin_cnt": "同设备关联其他自然人NIN数",
    "nd_device_diff_nin_overdue_cnt": "同设备关联其他自然人历史逾期数",
    "cat_nd_phone_brand": "设备手机品牌",
    # 8. 授信与静态画像 (<= T_dpd1)
    "credit_limit": "最新有效授信额度(UGX)",
    "credit_util_ratio": "当笔用信率(本金/授信额度)",
    "credit_to_order_sec": "授信至下单间隔(秒)",
    "credit_cnt": "历史授信记录次数",
    "credit_day_rate": "授信日利率",
    "user_age_years": "用户年龄(岁)",
    "user_reg_tenure_days": "用户注册至入催账龄(天)",
    "ui_monthly_income": "申报月收入(UGX)",
    "loan_to_income_ratio": "当笔本金占申报月收入比",
    "attr_click_to_reg_sec": "广告点击至注册耗时(秒)",
    "uia_quality_score": "安装归因质量分",
    "cat_utm_source": "广告归因来源",
}

FEATURE_LINEAGE: dict[str, str] = {
    "is_usernew": "order_apply.is_usernew",
    "loan_amount": "order_apply.loan_amount",
    "actual_loan_amount": "order_apply.actual_loan_amount",
    "fee_ratio": "order_apply.fee_amount, order_apply.beheading_fee, order_apply.loan_amount",
    "day_interest_rate": "order_apply.day_interest_rate",
    "product_period": "order_apply.product_period",
    "due_is_payday_window": "order_apply.first_must_refund_time",
    "due_days_to_month_end": "order_apply.first_must_refund_time",
    "due_is_weekend": "order_apply.first_must_refund_time",
    "loan_hour": "order_apply.loan_time",
    "order_to_loan_sec": "order_apply.create_time, order_apply.loan_time",
    "s0_disp_cnt": "collection_dispatch.id",
    "s0_rec_cnt": "collection_record.id",
    "s0_phone_cnt": "collection_record.collect_form",
    "s0_sms_cnt": "collection_record.collect_form",
    "s0_wa_cnt": "collection_record.collect_form",
    "s0_tts_cnt": "collection_record.collect_form",
    "s0_phone_ratio": "collection_record.collect_form",
    "s0_connected_cnt": "collection_record.collection_status",
    "s0_connect_rate": "collection_record.collect_form, collection_record.collection_status",
    "s0_total_duration_sec": "collection_record.contact_duration",
    "s0_max_duration_sec": "collection_record.contact_duration",
    "s0_avg_duration_sec": "collection_record.contact_duration",
    "s0_hangup_cnt": "collection_record.collection_status",
    "s0_unreached_cnt": "collection_record.collection_status",
    "s0_unreached_rate": "collection_record.collection_status",
    "s0_promise_cnt": "collection_record.promise",
    "s0_promise_broken_cnt": "collection_record.promise, collection_record.promise_time",
    "s0_promise_active_cnt": "collection_record.promise, collection_record.promise_time",
    "s0_promise_amt_ratio": "collection_record.promise_amount, order_apply.loan_amount",
    "s0_contact_emergent_cnt": "collection_record.contact_relation",
    "s0_last_rec_to_dpd1_hours": "collection_record.create_time, order_apply.first_must_refund_time",
    "s0_first_rec_to_dpd1_hours": "collection_record.create_time, order_apply.first_must_refund_time",
    "cat_s0_last_status": "collection_record.collection_status",
    "curr_repay_attempt_cnt": "order_repay.id",
    "curr_part_pay_cnt": "order_repay.status",
    "curr_part_pay_amt": "order_repay.repay_amount, order_repay.status",
    "curr_part_pay_amt_ratio": "order_repay.repay_amount, order_apply.loan_amount",
    "curr_pending_repay_71_cnt": "order_repay.status",
    "curr_fail_73_cnt": "order_repay.status",
    "curr_due_day_repay_try_cnt": "order_repay.trade_time, order_repay.create_time, order_apply.first_must_refund_time",
    "curr_last_repay_to_dpd1_hours": "order_repay.trade_time, order_repay.create_time, order_apply.first_must_refund_time",
    "curr_distinct_pay_types": "order_repay.pay_type",
    "hist_apply_cnt": "order_apply.create_time",
    "hist_loan_cnt": "order_apply.loan_time",
    "hist_settled_cnt": "order_apply.last_refund_time",
    "hist_rejected_cnt": "order_apply.create_time, order_apply.loan_time",
    "hist_apply_to_loan_ratio": "order_apply.create_time, order_apply.loan_time",
    "hist_overdue_cnt": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_overdue_rate": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_max_dpd_days": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_avg_dpd_days": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_early_repay_cnt": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_avg_early_days": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_last_settled_dpd_days": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_days_since_last_settle": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "loan_amt_vs_hist_avg_ratio": "order_apply.loan_amount",
    "loan_amt_vs_hist_max_ratio": "order_apply.loan_amount",
    "hist_s1_cnt": "order_apply.first_must_refund_time, order_apply.last_refund_time",
    "hist_s1_paid_7d_rate": "order_apply.first_must_refund_time, order_apply.last_refund_time",
    "hist_coll_rec_cnt": "collection_record.id",
    "hist_reduce_cnt": "collection_reduce.id",
    "cross_apply_cnt": "order_apply.tenant_id, order_apply.create_time",
    "cross_loan_cnt": "order_apply.tenant_id, order_apply.loan_time",
    "cross_settled_cnt": "order_apply.tenant_id, order_apply.last_refund_time",
    "cross_active_loan_cnt": "order_apply.tenant_id, order_apply.loan_time, order_apply.last_refund_time",
    "cross_active_overdue_cnt": "order_apply.tenant_id, order_apply.first_must_refund_time, order_apply.last_refund_time",
    "cross_active_overdue_amt_ratio": "order_apply.tenant_id, order_apply.loan_amount, order_apply.last_refund_time",
    "cross_recent_30d_apply_cnt": "order_apply.tenant_id, order_apply.create_time",
    "wallet_bind_cnt": "user_wallet_account.id",
    "wallet_is_mtn": "user_wallet_account.network",
    "ug_mom_has_record": "radar_dt_phill_customer_202411.date_key",
    "ug_mom_deposit_amt_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m",
    "ug_mom_deposit_amt_6m": "radar_dt_phill_customer_202411.mom_deposit_amt_6m",
    "ug_mom_p2p_send_amt_3m": "radar_dt_phill_customer_202411.mom_p2p_send_amt_3m",
    "ug_mom_p2p_send_amt_6m": "radar_dt_phill_customer_202411.mom_p2p_send_amt_6m",
    "ug_mom_p2p_recv_amt_3m": "radar_dt_phill_customer_202411.mom_p2p_received_amt_3m",
    "ug_mom_p2p_recv_amt_6m": "radar_dt_phill_customer_202411.mom_p2p_received_amt_6m",
    "ug_mom_withdrawal_amt_3m": "radar_dt_phill_customer_202411.mom_withdrawal_amt_3m",
    "ug_mom_bill_payment_amt_3m": "radar_dt_phill_customer_202411.mom_bill_payment_amt_3m",
    "ug_mom_log_turnover_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m, radar_dt_phill_customer_202411.mom_p2p_send_amt_3m, radar_dt_phill_customer_202411.mom_p2p_received_amt_3m",
    "ug_gsm_nta_amt_3m": "radar_dt_phill_customer_202411.gsm_nta_amt_3m",
    "ug_gsm_active_days_3m": "radar_dt_phill_customer_202411.gsm_active_days_qty_3m",
    "ug_gsm_avg_topup_amt_3m": "radar_dt_phill_customer_202411.gsm_avg_topup_amt_3m",
    "ug_gsm_nrd_age_years": "radar_dt_phill_customer_202411.gsm_nrd, order_apply.first_must_refund_time",
    "ug_atc_loans_qty_3m": "radar_dt_phill_customer_202411.atc_loans_qty_3m",
    "ug_atc_loans_overdue": "radar_dt_phill_customer_202411.atc_loans_overdue",
    "cat_wallet_network": "user_wallet_account.network",
    "post_loan_device_swap_cnt": "user_device_update_log.create_time, order_apply.loan_time",
    "post_loan_app_reinstall_cnt": "user_app_instance_id_update_log.create_time, order_apply.loan_time",
    "total_device_swap_cnt": "user_device_update_log.id",
    "total_app_reinstall_cnt": "user_app_instance_id_update_log.id",
    "liveness_attempt_cnt": "user_liveness_log.id",
    "liveness_succ_cnt": "user_liveness_log.liveness_success_time",
    "nd_risk_level": "netease_device_risk_check_result.risk_level",
    "nd_boot_count": "netease_device_risk_check_result.boot_count",
    "nd_check_adb": "netease_device_risk_check_result.check_adb",
    "nd_has_sim": "netease_device_risk_check_result.has_sim",
    "nd_up_time_hours": "netease_device_risk_check_result.up_time",
    "nd_mem_mb": "netease_device_risk_check_result.mem_total",
    "nd_sd_gb": "netease_device_risk_check_result.sd_total",
    "nd_device_diff_nin_cnt": "netease_device_risk_check_result.device_id, user_info.id_card",
    "nd_device_diff_nin_overdue_cnt": "netease_device_risk_check_result.device_id, order_apply.first_must_refund_time",
    "cat_nd_phone_brand": "netease_device_risk_check_result.phone_brand",
    "credit_limit": "rcp_product_credit.credit_limit",
    "credit_util_ratio": "order_apply.loan_amount, rcp_product_credit.credit_limit",
    "credit_to_order_sec": "order_apply.create_time, rcp_product_credit.create_time",
    "credit_cnt": "rcp_product_credit.id",
    "credit_day_rate": "rcp_product_credit.credit_day_rate",
    "user_age_years": "user_info.birthday, order_apply.first_must_refund_time",
    "user_reg_tenure_days": "user_info.create_time, order_apply.first_must_refund_time",
    "ui_monthly_income": "user_info.monthly_income",
    "loan_to_income_ratio": "order_apply.loan_amount, user_info.monthly_income",
    "attr_click_to_reg_sec": "user_install_attribution.click_timestamp, user_info.create_time",
    "uia_quality_score": "user_install_attribution.quality_score",
    "cat_utm_source": "user_install_attribution.utm_source",
}


def _slice_cols(df: pd.DataFrame, allowlist: tuple[str, ...]) -> pd.DataFrame:
    """按白名单裁切 DataFrame 列，阻断任何未授权字段进入特征构造。"""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=[c for c in allowlist])
    keep = [c for c in allowlist if c in df.columns]
    return df[keep].copy()


def _ts_to_sec(series: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """分辨率无关的秒级时间戳转换（兼容 s/ms/us/ns 与 tz-aware，严禁 // 1e9）。"""
    s = series if isinstance(series, pd.Series) else pd.Series(series)
    ts = pd.to_datetime(s, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return (ts - pd.Timestamp("1970-01-01")).dt.total_seconds()


def _parse_birth_date_sec(series: pd.Series) -> pd.Series:
    """专用生日解析器：兼容 `YYYY-MM-DD` 与 `DD-MM-YYYY` 格式，消除 dateutil 警告。"""
    s = (series if isinstance(series, pd.Series) else pd.Series(series)).astype(object)
    s_str = s.where(s.notna(), None)
    parsed = pd.to_datetime(s_str, format="%Y-%m-%d", errors="coerce")
    miss = parsed.isna() & s.notna()
    if miss.any():
        parsed = parsed.copy()
        parsed.loc[miss] = pd.to_datetime(s_str[miss], format="%d-%m-%Y", errors="coerce")
    miss2 = parsed.isna() & s.notna()
    if miss2.any():
        parsed = parsed.copy()
        parsed.loc[miss2] = pd.to_datetime(s_str[miss2], format="mixed", dayfirst=True, errors="coerce")
    return (parsed - pd.Timestamp("1970-01-01")).dt.total_seconds()


def _num_col(df: pd.DataFrame, col: str, fill_val: float | None = None) -> pd.Series:
    """安全提取数值列为与 df 同索引的 Series，缺失列返回全 NaN 或指定默认值。"""
    if col not in df.columns:
        val = np.nan if fill_val is None else float(fill_val)
        return pd.Series(val, index=df.index, dtype=float)
    out = pd.to_numeric(df[col], errors="coerce").astype(float)
    if fill_val is not None:
        out = out.fillna(float(fill_val))
    return out


def _cap_momo_col(df: pd.DataFrame, col: str, upper_cap: float) -> pd.Series:
    """清洗 UG MoMo 金额列：负数置 NaN、超过行业合理封顶值（6e8 / 3e8 UGX）置 NaN 或截断。"""
    vals = _num_col(df, col)
    vals = vals.where(vals >= 0.0, np.nan)
    return vals.clip(upper=upper_cap)


def _parse_mem_mb(series: pd.Series) -> pd.Series:
    """将 NetEase `mem_total`（原生 Bytes）转换为 MB（物理隔离 sd_total）。"""
    val = pd.to_numeric(series, errors="coerce")
    val = val.where(val > 0, np.nan)
    return val / (1024.0 * 1024.0)


def _parse_sd_gb(series: pd.Series) -> pd.Series:
    """将 NetEase `sd_total`（原生 KB）转换为 GB（物理隔离 mem_total）。"""
    val = pd.to_numeric(series, errors="coerce")
    val = val.where(val > 0, np.nan)
    return val / (1024.0 * 1024.0)


def _parse_up_hours(series: pd.Series) -> pd.Series:
    """将 NetEase `up_time`（原生秒）转换为小时。"""
    val = pd.to_numeric(series, errors="coerce")
    val = val.where(val >= 0, np.nan)
    return val / 3600.0


def _read_domain_df(source: Path | dict[str, pd.DataFrame], fname: str) -> pd.DataFrame:
    """统一从磁盘目录或内存字典读取分域 DataFrame（便于单测零磁盘 IO）。"""
    if isinstance(source, dict):
        key = fname.replace(".parquet", "")
        if fname in source:
            return source[fname].copy()
        if key in source:
            return source[key].copy()
        return pd.DataFrame()
    fpath = Path(source) / fname
    if not fpath.exists():
        return pd.DataFrame()
    return pd.read_parquet(fpath)


def build_ug_t89_90_91_c_collect_feature_frame(
    dataset_source: Path | dict[str, pd.DataFrame],
    spine_override: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """构造 UG 租户 89/90/91 贷后 S1 C 卡无状态全量候选特征矩阵。

    Args:
        dataset_source: 包含 `spine.parquet` 与 7 个域表的目录路径，或同结构内存字典。
        spine_override: 可选的已过滤排序 Spine DataFrame（避免重复读取或覆盖顺序）。

    Returns:
        `(feat_df, FEATURE_CN_NAMES, FEATURE_LINEAGE)` 三元组，行序与 `spine` 严格对齐。
    """
    # Step 1: 读取并按白名单裁切 Spine 与 7 个特征输入域（严禁读取 eval_labels）
    raw_spine = spine_override.copy() if spine_override is not None else _read_domain_df(dataset_source, "spine.parquet")
    spine = _slice_cols(raw_spine, SPINE_ALLOWLIST)
    if len(spine) == 0:
        return pd.DataFrame(columns=["order_id"]), FEATURE_CN_NAMES, FEATURE_LINEAGE

    for tcol in ("order_create_time", "loan_time", "due_date", "anchor_time"):
        if tcol in spine.columns:
            spine[tcol] = pd.to_datetime(spine[tcol], errors="coerce")
    if "anchor_time" not in spine.columns and "due_date" in spine.columns:
        spine["anchor_time"] = spine["due_date"].dt.normalize() + pd.Timedelta(days=1)

    spine["order_id"] = spine["order_id"].astype(int)
    spine["_anchor_sec"] = _ts_to_sec(spine["anchor_time"])
    spine["_loan_sec"] = _ts_to_sec(spine["loan_time"])
    spine["_order_create_sec"] = _ts_to_sec(spine["order_create_time"])

    anchor_lookup = spine.set_index("order_id")["_anchor_sec"].to_dict()
    loan_amt_lookup = pd.to_numeric(spine.set_index("order_id")["loan_amount"], errors="coerce").fillna(0.0).to_dict()

    df_s0 = _slice_cols(_read_domain_df(dataset_source, "domain_s0_collection.parquet"), S0_COLLECTION_ALLOWLIST)
    df_rep = _slice_cols(_read_domain_df(dataset_source, "domain_curr_repay.parquet"), CURR_REPAY_ALLOWLIST)
    df_rel = _slice_cols(_read_domain_df(dataset_source, "domain_reloan_history.parquet"), RELOAN_HIST_ALLOWLIST)
    df_co = _slice_cols(_read_domain_df(dataset_source, "domain_co_debt.parquet"), CO_DEBT_ALLOWLIST)
    df_wal = _slice_cols(_read_domain_df(dataset_source, "domain_ug_wallet.parquet"), UG_WALLET_ALLOWLIST)
    df_dev = _slice_cols(_read_domain_df(dataset_source, "domain_device_behavior.parquet"), DEVICE_BEHAVIOR_ALLOWLIST)
    df_prof = _slice_cols(_read_domain_df(dataset_source, "domain_profile_static.parquet"), PROFILE_STATIC_ALLOWLIST)

    feat = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})

    # Step 2: 特征族 1 — 合同与到期日历特征
    loan_amt = pd.to_numeric(spine.get("loan_amount"), errors="coerce")
    act_amt = pd.to_numeric(spine.get("actual_loan_amount"), errors="coerce")
    fee_amt = pd.to_numeric(spine.get("fee_amount"), errors="coerce").fillna(0.0)
    beh_fee = pd.to_numeric(spine.get("beheading_fee"), errors="coerce").fillna(0.0)
    feat["is_usernew"] = pd.to_numeric(spine.get("is_usernew"), errors="coerce")
    feat["loan_amount"] = loan_amt
    feat["actual_loan_amount"] = act_amt
    feat["fee_ratio"] = np.where(loan_amt > 0, (fee_amt + beh_fee) / loan_amt, np.nan)
    feat["day_interest_rate"] = pd.to_numeric(spine.get("day_interest_rate"), errors="coerce")
    feat["product_period"] = pd.to_numeric(spine.get("product_period"), errors="coerce")

    due_dt = spine["due_date"]
    due_dom = due_dt.dt.day
    feat["due_is_payday_window"] = np.where(due_dt.notna(), np.where((due_dom >= 25) | (due_dom <= 5), 1.0, 0.0), np.nan)
    feat["due_days_to_month_end"] = np.where(due_dt.notna(), (due_dt.dt.days_in_month - due_dom).astype(float), np.nan)
    feat["due_is_weekend"] = np.where(due_dt.notna(), np.where(due_dt.dt.dayofweek.isin([5, 6]), 1.0, 0.0), np.nan)
    feat["loan_hour"] = np.where(spine["loan_time"].notna(), spine["loan_time"].dt.hour.astype(float), np.nan)
    feat["order_to_loan_sec"] = np.maximum(0.0, spine["_loan_sec"] - spine["_order_create_sec"])

    # Step 3: 特征族 2 — 当笔 S0 阶段催收接触与承诺 (< T_dpd1)
    s0_cols_num = [
        "s0_disp_cnt", "s0_rec_cnt", "s0_phone_cnt", "s0_sms_cnt", "s0_wa_cnt", "s0_tts_cnt",
        "s0_phone_ratio", "s0_connected_cnt", "s0_connect_rate", "s0_total_duration_sec",
        "s0_max_duration_sec", "s0_avg_duration_sec", "s0_hangup_cnt", "s0_unreached_cnt",
        "s0_unreached_rate", "s0_promise_cnt", "s0_promise_broken_cnt", "s0_promise_active_cnt",
        "s0_promise_amt_ratio", "s0_contact_emergent_cnt", "s0_last_rec_to_dpd1_hours",
        "s0_first_rec_to_dpd1_hours",
    ]
    s0_out: dict[int, dict[str, Any]] = {}
    if len(df_s0) > 0:
        df_s0["order_id"] = df_s0["order_id"].astype(int)
        df_s0["_a_sec"] = df_s0["order_id"].map(anchor_lookup)
        if "row_kind" not in df_s0.columns:
            df_s0["row_kind"] = np.where(df_s0["rec_id"].notna(), "record", "dispatch")

        df_s0_disp = df_s0[df_s0["row_kind"] == "dispatch"].copy()
        if len(df_s0_disp) > 0:
            df_s0_disp["_d_sec"] = _ts_to_sec(df_s0_disp["dispatch_create_time"])
            df_s0_disp = df_s0_disp[df_s0_disp["_d_sec"] < df_s0_disp["_a_sec"]]
            disp_cnt_map = df_s0_disp.groupby("order_id")["dispatch_id"].count().to_dict()
        else:
            disp_cnt_map = {}

        df_s0_rec = df_s0[df_s0["row_kind"] == "record"].copy()
        if len(df_s0_rec) > 0:
            df_s0_rec["_r_sec"] = _ts_to_sec(df_s0_rec["rec_create_time"])
            df_s0_rec = df_s0_rec[df_s0_rec["_r_sec"] < df_s0_rec["_a_sec"]].sort_values(["order_id", "_r_sec", "rec_id"])
            df_s0_rec["_prom_sec"] = _ts_to_sec(df_s0_rec["promise_time"])
            df_s0_rec["contact_duration"] = pd.to_numeric(df_s0_rec["contact_duration"], errors="coerce").fillna(0.0).clip(lower=0.0)
            df_s0_rec["promise_amount"] = pd.to_numeric(df_s0_rec["promise_amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
            for oid, grp in df_s0_rec.groupby("order_id", sort=False):
                oid_i = int(oid)
                a_sec = float(anchor_lookup.get(oid_i, np.nan))
                l_amt = float(loan_amt_lookup.get(oid_i, 0.0))
                rec_cnt = int(len(grp))
                cf = pd.to_numeric(grp["collect_form"], errors="coerce")
                cs = pd.to_numeric(grp["collection_status"], errors="coerce")
                cr = grp["contact_relation"].astype(str)
                phone_cnt = int((cf == 1).sum())
                sms_cnt = int((cf == 2).sum())
                wa_cnt = int((cf == 3).sum())
                tts_cnt = int((cf == 4).sum())
                conn_mask = cs.isin([1, 2, 3, 4, 6, 9])
                conn_cnt = int(conn_mask.sum())
                hangup_cnt = int((cs == 6).sum())
                unreached_cnt = int(cs.isin([5, 7, 8]).sum())
                dur_vals = grp.loc[cf == 1, "contact_duration"]
                tot_dur = float(dur_vals.sum()) if len(dur_vals) > 0 else 0.0
                max_dur = float(dur_vals.max()) if len(dur_vals) > 0 else 0.0
                avg_dur = float(tot_dur / max(phone_cnt, 1)) if phone_cnt > 0 else 0.0

                prom_mask = pd.to_numeric(grp["promise"], errors="coerce") == 1
                prom_cnt = int(prom_mask.sum())
                if prom_cnt > 0:
                    p_secs = grp.loc[prom_mask, "_prom_sec"]
                    broken_cnt = int((p_secs.notna() & (p_secs < a_sec)).sum())
                    active_cnt = int((p_secs.isna() | (p_secs >= a_sec)).sum())
                    prom_max_amt = float(grp.loc[prom_mask, "promise_amount"].max())
                else:
                    broken_cnt = 0
                    active_cnt = 0
                    prom_max_amt = 0.0

                last_cs = cs.iloc[-1]
                last_status_cat = f"STATUS_{int(last_cs)}" if pd.notna(last_cs) else "MISSING"

                s0_out[oid_i] = {
                    "s0_disp_cnt": int(disp_cnt_map.get(oid_i, 0)),
                    "s0_rec_cnt": rec_cnt,
                    "s0_phone_cnt": phone_cnt,
                    "s0_sms_cnt": sms_cnt,
                    "s0_wa_cnt": wa_cnt,
                    "s0_tts_cnt": tts_cnt,
                    "s0_phone_ratio": float(phone_cnt / rec_cnt),
                    "s0_connected_cnt": conn_cnt,
                    "s0_connect_rate": float(conn_cnt / phone_cnt) if phone_cnt > 0 else np.nan,
                    "s0_total_duration_sec": tot_dur,
                    "s0_max_duration_sec": max_dur,
                    "s0_avg_duration_sec": avg_dur,
                    "s0_hangup_cnt": hangup_cnt,
                    "s0_unreached_cnt": unreached_cnt,
                    "s0_unreached_rate": float(unreached_cnt / phone_cnt) if phone_cnt > 0 else np.nan,
                    "s0_promise_cnt": prom_cnt,
                    "s0_promise_broken_cnt": broken_cnt,
                    "s0_promise_active_cnt": active_cnt,
                    "s0_promise_amt_ratio": float(prom_max_amt / l_amt) if (prom_cnt > 0 and l_amt > 0) else 0.0,
                    "s0_contact_emergent_cnt": int(cr.isin(["2", "3"]).sum()),
                    "s0_last_rec_to_dpd1_hours": max(0.0, float((a_sec - grp["_r_sec"].iloc[-1]) / 3600.0)),
                    "s0_first_rec_to_dpd1_hours": max(0.0, float((a_sec - grp["_r_sec"].iloc[0]) / 3600.0)),
                    "cat_s0_last_status": last_status_cat,
                }
        for oid_i, d_cnt in disp_cnt_map.items():
            if oid_i not in s0_out:
                s0_out[oid_i] = {
                    "s0_disp_cnt": int(d_cnt),
                    "s0_rec_cnt": 0,
                    "s0_phone_cnt": 0,
                    "s0_sms_cnt": 0,
                    "s0_wa_cnt": 0,
                    "s0_tts_cnt": 0,
                    "s0_phone_ratio": np.nan,
                    "s0_connected_cnt": 0,
                    "s0_connect_rate": np.nan,
                    "s0_total_duration_sec": 0.0,
                    "s0_max_duration_sec": 0.0,
                    "s0_avg_duration_sec": 0.0,
                    "s0_hangup_cnt": 0,
                    "s0_unreached_cnt": 0,
                    "s0_unreached_rate": np.nan,
                    "s0_promise_cnt": 0,
                    "s0_promise_broken_cnt": 0,
                    "s0_promise_active_cnt": 0,
                    "s0_promise_amt_ratio": 0.0,
                    "s0_contact_emergent_cnt": 0,
                    "s0_last_rec_to_dpd1_hours": np.nan,
                    "s0_first_rec_to_dpd1_hours": np.nan,
                    "cat_s0_last_status": "NO_S0_REC",
                }

    for c in s0_cols_num:
        default_v = 0.0 if c.endswith("_cnt") or c.endswith("_sec") or c == "s0_promise_amt_ratio" else np.nan
        feat[c] = [s0_out.get(oid, {}).get(c, default_v) for oid in feat["order_id"]]
    feat["cat_s0_last_status"] = [s0_out.get(oid, {}).get("cat_s0_last_status", "NO_S0_REC") for oid in feat["order_id"]]

    # Step 4: 特征族 3 — 当笔入催前自主还款尝试 (< T_dpd1)
    rep_out: dict[int, dict[str, Any]] = {}
    if len(df_rep) > 0:
        df_rep["order_id"] = df_rep["order_id"].astype(int)
        df_rep["_a_sec"] = df_rep["order_id"].map(anchor_lookup)
        eff_t = pd.to_datetime(df_rep["repay_trade_time"], errors="coerce").fillna(
            pd.to_datetime(df_rep["repay_create_time"], errors="coerce")
        )
        df_rep["_eff_sec"] = _ts_to_sec(eff_t)
        df_rep = df_rep[df_rep["_eff_sec"] < df_rep["_a_sec"]].sort_values(["order_id", "_eff_sec"])
        df_rep["repay_amount"] = pd.to_numeric(df_rep["repay_amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
        df_rep["repay_status"] = pd.to_numeric(df_rep["repay_status"], errors="coerce")
        for oid, grp in df_rep.groupby("order_id", sort=False):
            oid_i = int(oid)
            a_sec = float(anchor_lookup.get(oid_i, np.nan))
            l_amt = float(loan_amt_lookup.get(oid_i, 0.0))
            part_mask = grp["repay_status"] == 77
            part_amt = float(grp.loc[part_mask, "repay_amount"].sum())
            rep_out[oid_i] = {
                "curr_repay_attempt_cnt": int(len(grp)),
                "curr_part_pay_cnt": int(part_mask.sum()),
                "curr_part_pay_amt": part_amt,
                "curr_part_pay_amt_ratio": float(part_amt / l_amt) if l_amt > 0 else 0.0,
                "curr_pending_repay_71_cnt": int((grp["repay_status"] == 71).sum()),
                "curr_fail_73_cnt": int((grp["repay_status"] == 73).sum()),
                "curr_due_day_repay_try_cnt": int((grp["_eff_sec"] >= (a_sec - 2 * 86400)).sum()),
                "curr_last_repay_to_dpd1_hours": max(0.0, float((a_sec - grp["_eff_sec"].iloc[-1]) / 3600.0)),
                "curr_distinct_pay_types": int(grp["repay_pay_type"].dropna().nunique()),
            }

    for c in (
        "curr_repay_attempt_cnt", "curr_part_pay_cnt", "curr_part_pay_amt",
        "curr_part_pay_amt_ratio", "curr_pending_repay_71_cnt", "curr_fail_73_cnt",
        "curr_due_day_repay_try_cnt", "curr_distinct_pay_types",
    ):
        feat[c] = [rep_out.get(oid, {}).get(c, 0.0) for oid in feat["order_id"]]
    feat["curr_last_repay_to_dpd1_hours"] = [rep_out.get(oid, {}).get("curr_last_repay_to_dpd1_hours", np.nan) for oid in feat["order_id"]]

    # Step 5: 特征族 4 — 本租户历史借还与历史 S1 自愈轨迹 (< T_dpd1)
    rel_out: dict[int, dict[str, Any]] = {}
    if len(df_rel) > 0:
        df_rel["order_id"] = df_rel["order_id"].astype(int)
        df_rel["_a_sec"] = df_rel["order_id"].map(anchor_lookup)
        df_rel["_hc_sec"] = _ts_to_sec(df_rel["hist_create_time"])
        df_rel["_hl_sec"] = _ts_to_sec(df_rel["hist_loan_time"])
        df_rel["_hd_sec"] = _ts_to_sec(df_rel["hist_first_must_refund_time"])
        df_rel["_hr_sec"] = _ts_to_sec(df_rel["hist_last_refund_time"])
        df_rel["_hdpd1_sec"] = _ts_to_sec(pd.to_datetime(df_rel["hist_first_must_refund_time"], errors="coerce").dt.normalize() + pd.Timedelta(days=1))
        df_rel.loc[df_rel["_hl_sec"] >= df_rel["_a_sec"], "_hl_sec"] = np.nan
        df_rel.loc[df_rel["_hr_sec"] >= df_rel["_a_sec"], "_hr_sec"] = np.nan
        df_rel = df_rel[df_rel["_hc_sec"] < df_rel["_a_sec"]].sort_values(["order_id", "_hc_sec"])
        df_rel["hist_loan_amount"] = pd.to_numeric(df_rel["hist_loan_amount"], errors="coerce")
        df_rel["hist_coll_rec_cnt"] = pd.to_numeric(df_rel["hist_coll_rec_cnt"], errors="coerce").fillna(0.0)
        df_rel["hist_reduce_cnt"] = pd.to_numeric(df_rel["hist_reduce_cnt"], errors="coerce").fillna(0.0)

        for oid, grp in df_rel.groupby("order_id", sort=False):
            oid_i = int(oid)
            a_sec = float(anchor_lookup.get(oid_i, np.nan))
            cur_amt = float(loan_amt_lookup.get(oid_i, 0.0))
            apply_cnt = int(len(grp))
            loaned = grp[grp["_hl_sec"].notna() & (grp["hist_loan_type"].fillna("NORMAL") != "EXTENSION")]
            loan_cnt = int(len(loaned))
            rejected_cnt = int((grp["_hl_sec"].isna()).sum())

            settled = loaned[loaned["_hr_sec"].notna()]
            settled_cnt = int(len(settled))
            if settled_cnt > 0:
                dpd_calc = np.maximum(0.0, np.floor((settled["_hr_sec"] - settled["_hd_sec"]) / 86400.0))
                early_calc = np.maximum(0.0, np.floor((settled["_hd_sec"] - settled["_hr_sec"]) / 86400.0))
                ov_cnt = int((dpd_calc >= 1.0).sum())
                early_cnt = int((settled["_hr_sec"] < settled["_hd_sec"]).sum())
                max_dpd = float(dpd_calc.max())
                avg_dpd = float(dpd_calc.mean())
                avg_early = float(early_calc.mean())
                settled_sorted = settled.sort_values("_hr_sec")
                last_dpd = float(max(0.0, np.floor((settled_sorted["_hr_sec"].iloc[-1] - settled_sorted["_hd_sec"].iloc[-1]) / 86400.0)))
                days_since_settle = max(0.0, float((a_sec - settled_sorted["_hr_sec"].iloc[-1]) / 86400.0))
            else:
                ov_cnt = 0
                early_cnt = 0
                max_dpd = np.nan
                avg_dpd = np.nan
                avg_early = np.nan
                last_dpd = np.nan
                days_since_settle = np.nan

            if loan_cnt > 0:
                l_amts = loaned["hist_loan_amount"].dropna()
                avg_hist_amt = float(l_amts.mean()) if len(l_amts) > 0 else np.nan
                max_hist_amt = float(l_amts.max()) if len(l_amts) > 0 else np.nan
                amt_vs_avg = float(cur_amt / avg_hist_amt) if (pd.notna(avg_hist_amt) and avg_hist_amt > 0) else np.nan
                amt_vs_max = float(cur_amt / max_hist_amt) if (pd.notna(max_hist_amt) and max_hist_amt > 0) else np.nan
            else:
                amt_vs_avg = np.nan
                amt_vs_max = np.nan

            hist_s1 = loaned[
                loaned["_hdpd1_sec"].notna()
                & ((loaned["_hdpd1_sec"] + 7 * 86400.0) <= a_sec)
                & (loaned["_hr_sec"].isna() | (loaned["_hr_sec"] >= loaned["_hdpd1_sec"]))
            ]
            s1_cnt = int(len(hist_s1))
            if s1_cnt > 0:
                paid_7d_cnt = int(
                    (hist_s1["_hr_sec"].notna() & (hist_s1["_hr_sec"] < (hist_s1["_hdpd1_sec"] + 7 * 86400.0))).sum()
                )
                s1_paid_7d_rate = float(paid_7d_cnt / s1_cnt)
            else:
                s1_paid_7d_rate = np.nan

            rel_out[oid_i] = {
                "hist_apply_cnt": apply_cnt,
                "hist_loan_cnt": loan_cnt,
                "hist_settled_cnt": settled_cnt,
                "hist_rejected_cnt": rejected_cnt,
                "hist_apply_to_loan_ratio": float(loan_cnt / apply_cnt) if apply_cnt > 0 else np.nan,
                "hist_overdue_cnt": ov_cnt,
                "hist_overdue_rate": float(ov_cnt / settled_cnt) if settled_cnt > 0 else np.nan,
                "hist_max_dpd_days": max_dpd,
                "hist_avg_dpd_days": avg_dpd,
                "hist_early_repay_cnt": early_cnt,
                "hist_avg_early_days": avg_early,
                "hist_last_settled_dpd_days": last_dpd,
                "hist_days_since_last_settle": days_since_settle,
                "loan_amt_vs_hist_avg_ratio": amt_vs_avg,
                "loan_amt_vs_hist_max_ratio": amt_vs_max,
                "hist_s1_cnt": s1_cnt,
                "hist_s1_paid_7d_rate": s1_paid_7d_rate,
                "hist_coll_rec_cnt": int(grp["hist_coll_rec_cnt"].sum()),
                "hist_reduce_cnt": int(grp["hist_reduce_cnt"].sum()),
            }

    for c in (
        "hist_apply_cnt", "hist_loan_cnt", "hist_settled_cnt", "hist_rejected_cnt",
        "hist_overdue_cnt", "hist_early_repay_cnt", "hist_s1_cnt",
        "hist_coll_rec_cnt", "hist_reduce_cnt",
    ):
        feat[c] = [rel_out.get(oid, {}).get(c, 0.0) for oid in feat["order_id"]]
    for c in (
        "hist_apply_to_loan_ratio", "hist_overdue_rate", "hist_max_dpd_days",
        "hist_avg_dpd_days", "hist_avg_early_days", "hist_last_settled_dpd_days",
        "hist_days_since_last_settle", "loan_amt_vs_hist_avg_ratio",
        "loan_amt_vs_hist_max_ratio", "hist_s1_paid_7d_rate",
    ):
        feat[c] = [rel_out.get(oid, {}).get(c, np.nan) for oid in feat["order_id"]]

    # Step 6: 特征族 5 — 跨 UG 租户 (85/89/90/91/92) 实时共债 (< T_dpd1)
    co_out: dict[int, dict[str, Any]] = {}
    if len(df_co) > 0:
        df_co["order_id"] = df_co["order_id"].astype(int)
        df_co["_a_sec"] = df_co["order_id"].map(anchor_lookup)
        df_co["_hc_sec"] = _ts_to_sec(df_co["hist_create_time"])
        df_co["_hl_sec"] = _ts_to_sec(df_co["hist_loan_time"])
        df_co["_hd_sec"] = _ts_to_sec(df_co["hist_first_must_refund_time"])
        df_co["_hr_sec"] = _ts_to_sec(df_co["hist_last_refund_time"])
        df_co["_hdpd1_sec"] = _ts_to_sec(pd.to_datetime(df_co["hist_first_must_refund_time"], errors="coerce").dt.normalize() + pd.Timedelta(days=1))
        df_co.loc[df_co["_hl_sec"] >= df_co["_a_sec"], "_hl_sec"] = np.nan
        df_co.loc[df_co["_hr_sec"] >= df_co["_a_sec"], "_hr_sec"] = np.nan
        df_co = df_co[df_co["_hc_sec"] < df_co["_a_sec"]].copy()
        df_co["hist_loan_amount"] = pd.to_numeric(df_co["hist_loan_amount"], errors="coerce").fillna(0.0)

        for oid, grp in df_co.groupby("order_id", sort=False):
            oid_i = int(oid)
            a_sec = float(anchor_lookup.get(oid_i, np.nan))
            cur_amt = float(loan_amt_lookup.get(oid_i, 0.0))
            loaned = grp[grp["_hl_sec"].notna() & (grp["hist_loan_type"].fillna("NORMAL") != "EXTENSION")]
            settled_mask = loaned["_hr_sec"].notna()
            active = loaned[~settled_mask]
            ov_active = active[active["_hdpd1_sec"].notna() & (active["_hdpd1_sec"] <= a_sec)]
            ov_amt = float(ov_active["hist_loan_amount"].sum()) if len(ov_active) > 0 else 0.0
            co_out[oid_i] = {
                "cross_apply_cnt": int(len(grp)),
                "cross_loan_cnt": int(len(loaned)),
                "cross_settled_cnt": int(settled_mask.sum()),
                "cross_active_loan_cnt": int(len(active)),
                "cross_active_overdue_cnt": int(len(ov_active)),
                "cross_active_overdue_amt_ratio": float(ov_amt / cur_amt) if cur_amt > 0 else 0.0,
                "cross_recent_30d_apply_cnt": int((grp["_hc_sec"] >= (a_sec - 30 * 86400.0)).sum()),
            }

    for c in (
        "cross_apply_cnt", "cross_loan_cnt", "cross_settled_cnt",
        "cross_active_loan_cnt", "cross_active_overdue_cnt",
        "cross_active_overdue_amt_ratio", "cross_recent_30d_apply_cnt",
    ):
        feat[c] = [co_out.get(oid, {}).get(c, 0.0) for oid in feat["order_id"]]

    # Step 7: 特征族 6 — UG 移动钱包与 GSM 雷达 (date_key < DATE(T_dpd1) / <= T_dpd1)
    if len(df_wal) > 0:
        df_wal["order_id"] = df_wal["order_id"].astype(int)
        wal_m = spine[["order_id"]].merge(df_wal.drop_duplicates("order_id"), on="order_id", how="left")
    else:
        wal_m = pd.DataFrame({"order_id": spine["order_id"]})

    feat["wallet_bind_cnt"] = _num_col(wal_m, "wallet_bind_cnt", fill_val=0.0).to_numpy()
    w_net = _num_col(wal_m, "wallet_network")
    feat["wallet_is_mtn"] = np.where(w_net == 1.0, 1.0, np.where(w_net == 2.0, 0.0, np.nan))
    feat["cat_wallet_network"] = (
        wal_m.get("wallet_network", pd.Series("MISSING", index=spine.index))
        .map(lambda x: "MISSING" if pd.isna(x) else str(int(float(x))) if str(x).replace(".", "", 1).isdigit() else str(x).strip())
    )

    # 双重 PIT 校验 wallet_date_key < DATE(anchor_time)
    if "wallet_date_key" in wal_m.columns:
        dk_num = pd.to_numeric(wal_m["wallet_date_key"].astype(str).str.replace("-", ""), errors="coerce")
        anc_dk = pd.to_numeric(spine["anchor_time"].dt.strftime("%Y%m%d"), errors="coerce")
        pit_wal_ok = dk_num.notna() & (dk_num < anc_dk)
    else:
        pit_wal_ok = pd.Series(False, index=spine.index)
    feat["ug_mom_has_record"] = np.where(pit_wal_ok, 1.0, 0.0)

    def _pit_momo(col_name: str, cap_val: float) -> np.ndarray:
        s = _cap_momo_col(wal_m, col_name, cap_val)
        return np.where(pit_wal_ok, s.to_numpy(), np.nan)

    feat["ug_mom_deposit_amt_3m"] = _pit_momo("mom_deposit_amt_3m", 600_000_000.0)
    feat["ug_mom_deposit_amt_6m"] = _pit_momo("mom_deposit_amt_6m", 600_000_000.0)
    feat["ug_mom_p2p_send_amt_3m"] = _pit_momo("mom_p2p_send_amt_3m", 300_000_000.0)
    feat["ug_mom_p2p_send_amt_6m"] = _pit_momo("mom_p2p_send_amt_6m", 300_000_000.0)
    feat["ug_mom_p2p_recv_amt_3m"] = _pit_momo("mom_p2p_received_amt_3m", 300_000_000.0)
    feat["ug_mom_p2p_recv_amt_6m"] = _pit_momo("mom_p2p_received_amt_6m", 300_000_000.0)
    feat["ug_mom_withdrawal_amt_3m"] = _pit_momo("mom_withdrawal_amt_3m", 600_000_000.0)
    feat["ug_mom_bill_payment_amt_3m"] = _pit_momo("mom_bill_payment_amt_3m", 300_000_000.0)

    turn3 = (
        np.nan_to_num(feat["ug_mom_deposit_amt_3m"], nan=0.0)
        + np.nan_to_num(feat["ug_mom_p2p_send_amt_3m"], nan=0.0)
        + np.nan_to_num(feat["ug_mom_p2p_recv_amt_3m"], nan=0.0)
    )
    feat["ug_mom_log_turnover_3m"] = np.where(pit_wal_ok, np.log1p(np.maximum(0.0, turn3)), np.nan)

    feat["ug_gsm_nta_amt_3m"] = _pit_momo("gsm_nta_amt_3m", 100_000_000.0)
    feat["ug_gsm_active_days_3m"] = np.where(
        pit_wal_ok,
        _num_col(wal_m, "gsm_active_days_qty_3m").where(lambda x: x >= 0.0, np.nan).to_numpy(),
        np.nan,
    )
    feat["ug_gsm_avg_topup_amt_3m"] = _pit_momo("gsm_avg_topup_amt_3m", 50_000_000.0)

    nrd_raw = _num_col(wal_m, "gsm_nrd")
    nrd_str = nrd_raw.where(nrd_raw >= 19800101.0, np.nan).dropna().astype(int).astype(str)
    nrd_dt = pd.to_datetime(nrd_str.reindex(wal_m.index), format="%Y%m%d", errors="coerce")
    nrd_sec = _ts_to_sec(nrd_dt)
    nrd_age = (spine["_anchor_sec"].to_numpy() - nrd_sec.to_numpy()) / (365.25 * 86400.0)
    feat["ug_gsm_nrd_age_years"] = np.where(
        pit_wal_ok & np.isfinite(nrd_age) & (nrd_age >= 0.0) & (nrd_age <= 35.0),
        nrd_age,
        np.nan,
    )
    feat["ug_atc_loans_qty_3m"] = np.where(
        pit_wal_ok,
        _num_col(wal_m, "atc_loans_qty_3m").where(lambda x: x >= 0.0, np.nan).to_numpy(),
        np.nan,
    )
    feat["ug_atc_loans_overdue"] = np.where(
        pit_wal_ok,
        _num_col(wal_m, "atc_loans_overdue").where(lambda x: x >= 0.0, np.nan).to_numpy(),
        np.nan,
    )

    # Step 8: 特征族 7 — 设备指纹、活体与放款后异动 (<= T_dpd1)
    if len(df_dev) > 0:
        df_dev["order_id"] = df_dev["order_id"].astype(int)
        dev_m = spine[["order_id"]].merge(df_dev.drop_duplicates("order_id"), on="order_id", how="left")
    else:
        dev_m = pd.DataFrame({"order_id": spine["order_id"]})

    for col in (
        "post_loan_device_swap_cnt", "post_loan_app_reinstall_cnt",
        "total_device_swap_cnt", "total_app_reinstall_cnt",
        "liveness_attempt_cnt", "liveness_succ_cnt",
    ):
        feat[col] = _num_col(dev_m, col, fill_val=0.0).to_numpy()

    feat["nd_risk_level"] = _num_col(dev_m, "nd_risk_level").to_numpy()
    feat["nd_boot_count"] = _num_col(dev_m, "nd_boot_count").to_numpy()
    feat["nd_check_adb"] = _num_col(dev_m, "nd_check_adb").to_numpy()
    feat["nd_has_sim"] = _num_col(dev_m, "nd_has_sim").to_numpy()
    feat["nd_up_time_hours"] = _parse_up_hours(dev_m["nd_up_time"]).to_numpy() if "nd_up_time" in dev_m.columns else np.nan
    feat["nd_mem_mb"] = _parse_mem_mb(dev_m["nd_mem_total"]).to_numpy() if "nd_mem_total" in dev_m.columns else np.nan
    feat["nd_sd_gb"] = _parse_sd_gb(dev_m["nd_sd_total"]).to_numpy() if "nd_sd_total" in dev_m.columns else np.nan

    has_nd_dev = dev_m["nd_device_id"].notna().to_numpy() if "nd_device_id" in dev_m.columns else np.zeros(len(dev_m), dtype=bool)
    feat["nd_device_diff_nin_cnt"] = np.where(has_nd_dev, _num_col(dev_m, "nd_device_diff_nin_cnt").to_numpy(), np.nan)
    feat["nd_device_diff_nin_overdue_cnt"] = np.where(has_nd_dev, _num_col(dev_m, "nd_device_diff_nin_overdue_cnt").to_numpy(), np.nan)
    feat["cat_nd_phone_brand"] = (
        dev_m.get("nd_phone_brand", pd.Series("MISSING", index=spine.index))
        .fillna("MISSING")
        .astype(str)
        .str.strip()
        .replace("", "MISSING")
    )

    # Step 9: 特征族 8 — 授信与静态用户画像 (<= T_dpd1)
    if len(df_prof) > 0:
        df_prof["order_id"] = df_prof["order_id"].astype(int)
        prof_m = spine[["order_id"]].merge(df_prof.drop_duplicates("order_id"), on="order_id", how="left")
    else:
        prof_m = pd.DataFrame({"order_id": spine["order_id"]})

    cred_lim = _num_col(prof_m, "credit_limit")
    cred_lim = cred_lim.where(cred_lim > 0, np.nan)
    feat["credit_limit"] = cred_lim.to_numpy()
    feat["credit_util_ratio"] = np.where(cred_lim > 0, loan_amt / cred_lim, np.nan)
    cred_sec = _ts_to_sec(prof_m["credit_create_time"]) if "credit_create_time" in prof_m.columns else pd.Series(np.nan, index=spine.index)
    feat["credit_to_order_sec"] = np.maximum(0.0, spine["_order_create_sec"].to_numpy() - cred_sec.to_numpy())
    feat["credit_cnt"] = _num_col(prof_m, "credit_cnt", fill_val=0.0).to_numpy()
    feat["credit_day_rate"] = _num_col(prof_m, "credit_day_rate").to_numpy()

    bday_raw = prof_m["kyc_birthday"] if "kyc_birthday" in prof_m.columns else pd.Series(pd.NaT, index=spine.index)
    bday_sec = _parse_birth_date_sec(bday_raw)
    age_years = (spine["_anchor_sec"].to_numpy() - bday_sec.to_numpy()) / (365.25 * 86400.0)
    feat["user_age_years"] = np.where((age_years >= 18.0) & (age_years <= 90.0), age_years, np.nan)

    ureg_sec = _ts_to_sec(prof_m["user_reg_time"]) if "user_reg_time" in prof_m.columns else pd.Series(np.nan, index=spine.index)
    feat["user_reg_tenure_days"] = np.maximum(0.0, (spine["_anchor_sec"].to_numpy() - ureg_sec.to_numpy()) / 86400.0)

    # UGX 申报月收入上限放宽至 50,000,000 UGX
    m_inc = _num_col(prof_m, "ui_monthly_income")
    m_inc = m_inc.where((m_inc > 0) & (m_inc <= 50_000_000.0), np.nan)
    feat["ui_monthly_income"] = m_inc.to_numpy()
    feat["loan_to_income_ratio"] = np.where(m_inc > 0, loan_amt / m_inc, np.nan)

    clk_ts = _num_col(prof_m, "attr_click_timestamp")
    clk_ts = clk_ts.where(clk_ts > 0, np.nan)
    feat["attr_click_to_reg_sec"] = np.maximum(0.0, ureg_sec.to_numpy() - clk_ts.to_numpy())
    feat["uia_quality_score"] = _num_col(prof_m, "uia_quality_score").to_numpy()

    feat["cat_utm_source"] = (
        prof_m.get("utm_source", pd.Series("MISSING", index=spine.index))
        .fillna("MISSING")
        .astype(str)
        .str.strip()
        .replace("", "MISSING")
    )

    return feat.reset_index(drop=True), FEATURE_CN_NAMES, FEATURE_LINEAGE
