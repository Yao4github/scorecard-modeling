"""UG 租户 89/90/91 结清调额 B 卡（`ug_b_adjust`）无状态 PIT 特征转换模块。

职责边界与防泄漏红线：
1. 所有特征严格以 `anchor_time = T_settle`（上一笔已结清订单 `order_apply.last_refund_time`）为截断锚点，
   严禁读取目标单 `oa` 的授信后/放款后/当笔下单行为字段（如 `oa.loan_amount`、`oa.overdue_days`、`oa.liveness_score`）；
2. 严格 UG 物理隔离：零 `bvn_no`、零 `rcp_crc_*`、零 `user_mono_account`、零 `user_features`、零 `user_phone_device`；
3. 规避采集开关断层：排除 `2025-12` 至 `2026-04` 上线的 `netease_device` / `user_location_record` / 换机重装日志 / 归因表；
4. 每个特征严格逐单无状态计算（零跨行缩放、零全局频次编码），保证 Gate 2 数值+类别双扰动哨兵 `max_diff == 0.0`；
5. `order_repay.status` 枚举真源：
   - `80`: `PAYMENT_SETTLEMENT`（已还款/成功入账）
   - `77`: `PARTIAL_REPAYMENT_OF_ORDERS`（订单部分还款）
   - `71`: `THREE_PARTY_REPAYMENT_CREATE_SUCCESSFUL`（三方还款创建未回调）
   - `73`: `THREE_PARTY_REPAYMENT_FAILED`（三方还款失败）
   - `62`: `LENDING_SUCCESS`（放款成功）
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# 全量特征简体中文名称映射（用于诊断报告、特征分解释与上线契约）
FEATURE_CN_NAMES: dict[str, str] = {
    # 域 1：历史借还与履约轨迹 (order_apply)
    "hist_settled_cnt": "截至结清锚点累计已结清笔数",
    "hist_active_concurrent_cnt": "结清锚点时刻并发在贷笔数",
    "hist_tenure_days": "首贷至结清锚点借贷账龄(天)",
    "hist_settled_monthly_freq": "历史月均结清频率",
    "prev_loan_amount": "最近结清订单合同本金(UGX)",
    "prev_actual_loan_amount": "最近结清订单实放本金(UGX)",
    "prev_product_period": "最近结清订单约定周期(天)",
    "prev_day_interest_rate": "最近结清订单日利率",
    "prev_hold_days": "最近结清订单实际用款天数",
    "prev_hold_to_period_ratio": "最近结清订单实际用款占合同期比",
    "prev_overdue_days_calc": "最近结清订单自然日逾期天数",
    "prev_overdue_hours": "最近结清订单精确逾期小时数",
    "prev_early_repay_days": "最近结清订单提前还款天数",
    "prev_settled_hour": "最近结清时刻小时(0-23)",
    "prev_settled_is_night": "最近结清是否在凌晨(0-5点)",
    "prev_coupon_ratio": "最近结清订单用券减免占本金比",
    "hist_loan_amt_max": "历史最高单笔借款本金(UGX)",
    "hist_loan_amt_mean": "历史平均单笔借款本金(UGX)",
    "hist_loan_amt_std": "历史借款本金标准差(UGX)",
    "prev_amt_to_max_ratio": "最近结清本金占历史最高比",
    "prev_amt_to_first_ratio": "最近结清本金相对首笔放大倍数",
    "prev_amt_to_avg_ratio": "最近结清本金相对历史均值倍数",
    "prev_amt_surge_vs_avg": "最近结清本金相对历史均值增幅比",
    "first_loan_delay_days": "注册至首笔放款等待天数",
    "hist_overdue_orders_cnt": "历史累计逾期结清笔数",
    "hist_overdue_order_ratio": "历史逾期结清笔数占比",
    "hist_on_time_repay_ratio": "历史按时/提前结清占比",
    "hist_dpd3_plus_cnt": "历史DPD>=3逾期笔数",
    "hist_dpd7_plus_cnt": "历史DPD>=7重度逾期笔数",
    "hist_max_overdue_days": "历史最大逾期天数",
    "hist_avg_overdue_days": "历史平均逾期天数",
    "hist_recent3_avg_overdue_days": "近3笔结清平均逾期天数",
    "hist_overdue_trend_last_minus_prev": "最近两笔逾期天数恶化差值",
    "hist_early_repay_cnt": "历史提前结清笔数",
    "hist_early_repay_ratio": "历史提前结清笔数占比",
    "hist_instant_repay_cnt": "历史24小时内闪电结清笔数",
    "hist_instant_repay_ratio": "历史24小时内闪电结清占比",
    "hist_avg_hold_to_period_ratio": "历史平均用款周期比",
    "hist_avg_reborrow_interval_hours": "历史相邻复借平均间隔(小时)",
    "hist_min_reborrow_interval_hours": "历史相邻复借最短间隔(小时)",
    "hist_last_reborrow_interval_hours": "上次历史复借间隔(小时)",
    "hist_coupon_used_cnt": "历史使用优惠券次数",
    "hist_coupon_used_ratio": "历史使用优惠券订单占比",
    "hist_reduce_used_cnt": "历史减免结清订单次数",
    # 域 2：还款顺畅度与支付尝试 (order_repay)
    "repay_total_rows": "历史还款尝试总次数",
    "repay_succ_80_cnt": "历史成功入账(80)次数",
    "repay_partial_77_cnt": "历史部分还款(77)次数",
    "repay_pending_71_cnt": "历史三方未回调(71)次数",
    "repay_failed_73_cnt": "历史明确失败(73)次数",
    "repay_non80_attempt_cnt": "历史非一次成功(71/73/77)次数",
    "repay_succ_rate": "历史还款尝试成功率(80占比)",
    "repay_71_ratio": "历史未回调支付(71)占比",
    "repay_77_ratio": "历史部分还款(77)占比",
    "repay_73_ratio": "历史失败支付(73)占比",
    "repay_avg_attempts_per_settled": "历史单均还款尝试次数",
    "prev_repay_attempts_cnt": "最近结清订单还款尝试次数",
    "prev_repay_non80_cnt": "最近结清订单非成功尝试次数",
    "prev_repay_partial_77_cnt": "最近结清订单部分还款次数",
    "prev_repay_pending_71_cnt": "最近结清订单三方未回调次数",
    "prev_repay_failed_73_cnt": "最近结清订单明确失败次数",
    "repay_withhold_ratio": "历史自动代扣占比",
    "repay_extension_cnt": "历史展期关联还款次数",
    "repay_30d_total_attempts": "近30天还款尝试总次数",
    "repay_30d_non80_attempts": "近30天非成功还款尝试次数",
    "repay_distinct_pay_types": "历史使用支付方式数",
    "repay_distinct_channels": "历史使用三方支付渠道数",
    # 域 3：授信额度与定价轨迹 (rcp_product_credit)
    "credit_record_cnt": "历史授信记录次数",
    "credit_last_limit": "最新有效授信额度(UGX)",
    "credit_first_limit": "首笔初始授信额度(UGX)",
    "credit_max_limit": "历史最高授信额度(UGX)",
    "credit_min_limit": "历史最低授信额度(UGX)",
    "credit_limit_ratio_last_to_first": "最新额度相对首笔提额倍数",
    "credit_limit_drawdown_from_max": "最新额度相对峰值回撤比例",
    "credit_demotion_cnt": "历史授信降额次数",
    "credit_promotion_cnt": "历史授信提额次数",
    "credit_limit_cv": "历史授信额度波动系数",
    "credit_last_day_rate": "最新授信日利率",
    "credit_last_basic_rate": "最新授信基础费率",
    "credit_zero_limit_cnt": "历史授信归零拒绝次数",
    "prev_amt_utilization_vs_last_limit": "最近借款占最新授信额度比",
    # 域 4：跨租户 NIN 共债实时压力 (order_apply)
    "cd_apply_cnt": "截至结清锚点跨平台累计申请笔数",
    "cd_loan_cnt": "截至结清锚点跨平台放款笔数",
    "cd_distinct_tenants": "跨平台共债活跃租户数",
    "cd_active_at_anchor_cnt": "结清锚点时刻他平台在贷笔数",
    "cd_overdue_at_anchor_cnt": "结清锚点时刻他平台在贷逾期笔数",
    "cd_settled_cnt": "截至结清锚点他平台已结清笔数",
    "cd_apply_30d_cnt": "近30天他平台申请笔数",
    "cd_loan_30d_cnt": "近30天他平台放款笔数",
    "cd_active_loan_amt_sum": "结清锚点时刻他平台在贷总额(UGX)",
    # 域 5：静态档案与注册不可变属性 (user_info / user_extra)
    "user_age_years": "用户年龄(岁)",
    "user_gender_code": "用户性别编码",
    "ui_monthly_income": "申报月收入(UGX)",
    "ui_monthly_expenses": "申报月支出(UGX)",
    "ui_expense_to_income_ratio": "申报收支比",
    "prev_amt_to_monthly_income_ratio": "最近借款占月收入比",
    "user_reg_tenure_days": "用户注册至结清锚点天数",
    "is_mtn_prefix": "手机号是否MTN号段",
    # 域 6：UG 移动钱包与 GSM 面板 (radar_dt_phill_customer_202411 + user_wallet_account)
    "ug_mom_deposit_amt_1m": "1月内MoMo钱包存入金额",
    "ug_mom_deposit_amt_3m": "3月内MoMo钱包存入金额",
    "ug_mom_deposit_amt_6m": "6月内MoMo钱包存入金额",
    "ug_mom_deposit_qty_3m": "3月内MoMo钱包存入笔数",
    "ug_mom_withdrawal_amt_3m": "3月内MoMo钱包取现金额",
    "ug_mom_p2p_send_amt_3m": "3月内P2P转出金额",
    "ug_mom_p2p_recv_amt_3m": "3月内P2P收款金额",
    "ug_mom_bill_amt_3m": "3月内账单支付金额",
    "ug_mom_bank_pull_amt_3m": "3月内银行转账到钱包金额",
    "ug_mom_withdraw_to_deposit_3m": "3月钱包取现/存入金额比",
    "ug_mom_net_inflow_3m": "3月钱包净流入金额",
    "ug_mom_deposit_1m_vs_3m_avg": "1月存入相对3月均值趋势比",
    "ug_mom_p2p_send_to_recv_3m": "3月P2P转出/收款比",
    "ug_mom_log_turnover_3m": "3月钱包总流水对数log1p",
    "ug_gsm_nta_amt_3m": "3月内GSM消费额(nta)",
    "ug_gsm_active_days_1m": "1月内GSM活跃天数",
    "ug_gsm_active_days_3m": "3月内GSM活跃天数",
    "ug_gsm_active_days_6m": "6月内GSM活跃天数",
    "ug_gsm_blocked_po_3m": "3月内停机/封号次数",
    "ug_gsm_avg_topup_amt_3m": "3月内平均话费充值金额",
    "ug_gsm_avg_bund_size_3m": "3月内平均流量包大小",
    "ug_gsm_nrd": "GSM入网日期(YYYYMMDD)",
    "ug_gsm_active_ratio_1m_vs_3m": "1月GSM活跃天数占3月比",
    "ug_atc_loans_qty_3m": "3月内Airtime小贷笔数",
    "ug_atc_loans_amt_tot": "历史Airtime小贷总额",
    "ug_atc_loans_overdue": "历史Airtime小贷累计逾期次数",
    "ug_atc_loans_last_overdue": "最近Airtime小贷逾期标记",
    # 离散类别特征 (In-Fold WoE 候选)
    "cat_last_repay_pay_type": "最近还款支付方式类别",
    "cat_last_repay_channel": "最近还款三方渠道类别",
    "cat_last_repay_wallet_network": "最近还款钱包运营商网络",
    "cat_ui_employment_type": "职业类型",
    "cat_ui_industry": "所属行业",
    "cat_register_channel": "注册渠道",
    "cat_af_channel": "AppsFlyer渠道",
    "cat_wallet_network": "绑定钱包运营商网络",
}


# 严格 `<表名>.<字段名>` 血缘字典
FEATURE_LINEAGE: dict[str, str] = {
    "hist_settled_cnt": "order_apply.last_refund_time",
    "hist_active_concurrent_cnt": "order_apply.loan_time, order_apply.last_refund_time",
    "hist_tenure_days": "order_apply.loan_time, order_apply.last_refund_time",
    "hist_settled_monthly_freq": "order_apply.last_refund_time, order_apply.loan_time",
    "prev_loan_amount": "order_apply.loan_amount",
    "prev_actual_loan_amount": "order_apply.actual_loan_amount",
    "prev_product_period": "order_apply.product_period",
    "prev_day_interest_rate": "order_apply.day_interest_rate",
    "prev_hold_days": "order_apply.loan_time, order_apply.last_refund_time",
    "prev_hold_to_period_ratio": "order_apply.loan_time, order_apply.last_refund_time, order_apply.product_period",
    "prev_overdue_days_calc": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "prev_overdue_hours": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "prev_early_repay_days": "order_apply.first_must_refund_time, order_apply.last_refund_time",
    "prev_settled_hour": "order_apply.last_refund_time",
    "prev_settled_is_night": "order_apply.last_refund_time",
    "prev_coupon_ratio": "order_apply.coupon_amount, order_apply.reduce_amount, order_apply.loan_amount",
    "hist_loan_amt_max": "order_apply.loan_amount",
    "hist_loan_amt_mean": "order_apply.loan_amount",
    "hist_loan_amt_std": "order_apply.loan_amount",
    "prev_amt_to_max_ratio": "order_apply.loan_amount",
    "prev_amt_to_first_ratio": "order_apply.loan_amount",
    "prev_amt_to_avg_ratio": "order_apply.loan_amount",
    "prev_amt_surge_vs_avg": "order_apply.loan_amount",
    "first_loan_delay_days": "user_info.create_time, order_apply.loan_time",
    "hist_overdue_orders_cnt": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_overdue_order_ratio": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_on_time_repay_ratio": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_dpd3_plus_cnt": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_dpd7_plus_cnt": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_max_overdue_days": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_avg_overdue_days": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_recent3_avg_overdue_days": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_overdue_trend_last_minus_prev": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_early_repay_cnt": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_early_repay_ratio": "order_apply.last_refund_time, order_apply.first_must_refund_time",
    "hist_instant_repay_cnt": "order_apply.last_refund_time, order_apply.loan_time",
    "hist_instant_repay_ratio": "order_apply.last_refund_time, order_apply.loan_time",
    "hist_avg_hold_to_period_ratio": "order_apply.last_refund_time, order_apply.loan_time, order_apply.product_period",
    "hist_avg_reborrow_interval_hours": "order_apply.create_time, order_apply.last_refund_time",
    "hist_min_reborrow_interval_hours": "order_apply.create_time, order_apply.last_refund_time",
    "hist_last_reborrow_interval_hours": "order_apply.create_time, order_apply.last_refund_time",
    "hist_coupon_used_cnt": "order_apply.coupon_amount",
    "hist_coupon_used_ratio": "order_apply.coupon_amount",
    "hist_reduce_used_cnt": "order_apply.reduce_amount",
    "repay_total_rows": "order_repay.id",
    "repay_succ_80_cnt": "order_repay.status",
    "repay_partial_77_cnt": "order_repay.status",
    "repay_pending_71_cnt": "order_repay.status",
    "repay_failed_73_cnt": "order_repay.status",
    "repay_non80_attempt_cnt": "order_repay.status",
    "repay_succ_rate": "order_repay.status",
    "repay_71_ratio": "order_repay.status",
    "repay_77_ratio": "order_repay.status",
    "repay_73_ratio": "order_repay.status",
    "repay_avg_attempts_per_settled": "order_repay.id, order_apply.last_refund_time",
    "prev_repay_attempts_cnt": "order_repay.order_id",
    "prev_repay_non80_cnt": "order_repay.order_id, order_repay.status",
    "prev_repay_partial_77_cnt": "order_repay.order_id, order_repay.status",
    "prev_repay_pending_71_cnt": "order_repay.order_id, order_repay.status",
    "prev_repay_failed_73_cnt": "order_repay.order_id, order_repay.status",
    "repay_withhold_ratio": "order_repay.withhold_id",
    "repay_extension_cnt": "order_repay.extension_id",
    "repay_30d_total_attempts": "order_repay.create_time",
    "repay_30d_non80_attempts": "order_repay.create_time, order_repay.status",
    "repay_distinct_pay_types": "order_repay.pay_type",
    "repay_distinct_channels": "order_repay.third_channel",
    "credit_record_cnt": "rcp_product_credit.id",
    "credit_last_limit": "rcp_product_credit.credit_limit",
    "credit_first_limit": "rcp_product_credit.credit_limit",
    "credit_max_limit": "rcp_product_credit.credit_limit",
    "credit_min_limit": "rcp_product_credit.credit_limit",
    "credit_limit_ratio_last_to_first": "rcp_product_credit.credit_limit",
    "credit_limit_drawdown_from_max": "rcp_product_credit.credit_limit",
    "credit_demotion_cnt": "rcp_product_credit.credit_limit",
    "credit_promotion_cnt": "rcp_product_credit.credit_limit",
    "credit_limit_cv": "rcp_product_credit.credit_limit",
    "credit_last_day_rate": "rcp_product_credit.credit_day_rate",
    "credit_last_basic_rate": "rcp_product_credit.credit_basic_rate",
    "credit_zero_limit_cnt": "rcp_product_credit.credit_limit",
    "prev_amt_utilization_vs_last_limit": "order_apply.loan_amount, rcp_product_credit.credit_limit",
    "cd_apply_cnt": "order_apply.id_card",
    "cd_loan_cnt": "order_apply.id_card, order_apply.loan_time",
    "cd_distinct_tenants": "order_apply.tenant_id",
    "cd_active_at_anchor_cnt": "order_apply.loan_time, order_apply.last_refund_time",
    "cd_overdue_at_anchor_cnt": "order_apply.first_must_refund_time, order_apply.last_refund_time",
    "cd_settled_cnt": "order_apply.last_refund_time",
    "cd_apply_30d_cnt": "order_apply.create_time",
    "cd_loan_30d_cnt": "order_apply.loan_time",
    "cd_active_loan_amt_sum": "order_apply.loan_amount, order_apply.last_refund_time",
    "user_age_years": "user_info.birthday, order_apply.last_refund_time",
    "user_gender_code": "user_info.gender",
    "ui_monthly_income": "user_info.monthly_income",
    "ui_monthly_expenses": "user_info.monthly_expenses",
    "ui_expense_to_income_ratio": "user_info.monthly_expenses, user_info.monthly_income",
    "prev_amt_to_monthly_income_ratio": "order_apply.loan_amount, user_info.monthly_income",
    "user_reg_tenure_days": "user_info.create_time, order_apply.last_refund_time",
    "is_mtn_prefix": "order_apply.user_phone",
    "ug_mom_deposit_amt_1m": "radar_dt_phill_customer_202411.mom_deposit_amt_1m",
    "ug_mom_deposit_amt_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m",
    "ug_mom_deposit_amt_6m": "radar_dt_phill_customer_202411.mom_deposit_amt_6m",
    "ug_mom_deposit_qty_3m": "radar_dt_phill_customer_202411.mom_deposit_qty_3m",
    "ug_mom_withdrawal_amt_3m": "radar_dt_phill_customer_202411.mom_withdrawal_amt_3m",
    "ug_mom_p2p_send_amt_3m": "radar_dt_phill_customer_202411.mom_p2p_send_amt_3m",
    "ug_mom_p2p_recv_amt_3m": "radar_dt_phill_customer_202411.mom_p2p_received_amt_3m",
    "ug_mom_bill_amt_3m": "radar_dt_phill_customer_202411.mom_bill_payment_amt_3m",
    "ug_mom_bank_pull_amt_3m": "radar_dt_phill_customer_202411.mom_bank_pull_amt_3m",
    "ug_mom_withdraw_to_deposit_3m": "radar_dt_phill_customer_202411.mom_withdrawal_amt_3m, radar_dt_phill_customer_202411.mom_deposit_amt_3m",
    "ug_mom_net_inflow_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m, radar_dt_phill_customer_202411.mom_withdrawal_amt_3m",
    "ug_mom_deposit_1m_vs_3m_avg": "radar_dt_phill_customer_202411.mom_deposit_amt_1m, radar_dt_phill_customer_202411.mom_deposit_amt_3m",
    "ug_mom_p2p_send_to_recv_3m": "radar_dt_phill_customer_202411.mom_p2p_send_amt_3m, radar_dt_phill_customer_202411.mom_p2p_received_amt_3m",
    "ug_mom_log_turnover_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m, radar_dt_phill_customer_202411.mom_withdrawal_amt_3m",
    "ug_gsm_nta_amt_3m": "radar_dt_phill_customer_202411.gsm_nta_amt_3m",
    "ug_gsm_active_days_1m": "radar_dt_phill_customer_202411.gsm_active_days_qty_1m",
    "ug_gsm_active_days_3m": "radar_dt_phill_customer_202411.gsm_active_days_qty_3m",
    "ug_gsm_active_days_6m": "radar_dt_phill_customer_202411.gsm_active_days_qty_6m",
    "ug_gsm_blocked_po_3m": "radar_dt_phill_customer_202411.gsm_times_blocked_po_qty_3m",
    "ug_gsm_avg_topup_amt_3m": "radar_dt_phill_customer_202411.gsm_avg_topup_amt_3m",
    "ug_gsm_avg_bund_size_3m": "radar_dt_phill_customer_202411.gsm_avg_bund_size_3m",
    "ug_gsm_nrd": "radar_dt_phill_customer_202411.gsm_nrd",
    "ug_gsm_active_ratio_1m_vs_3m": "radar_dt_phill_customer_202411.gsm_active_days_qty_1m, radar_dt_phill_customer_202411.gsm_active_days_qty_3m",
    "ug_atc_loans_qty_3m": "radar_dt_phill_customer_202411.atc_loans_qty_3m",
    "ug_atc_loans_amt_tot": "radar_dt_phill_customer_202411.atc_loans_amt_tot",
    "ug_atc_loans_overdue": "radar_dt_phill_customer_202411.atc_loans_overdue",
    "ug_atc_loans_last_overdue": "radar_dt_phill_customer_202411.atc_loans_last_overdue",
    "cat_last_repay_pay_type": "order_repay.pay_type",
    "cat_last_repay_channel": "order_repay.third_channel",
    "cat_last_repay_wallet_network": "order_repay.wallet_network",
    "cat_ui_employment_type": "user_info.employment_type",
    "cat_ui_industry": "user_info.industry",
    "cat_register_channel": "user_info.register_channel",
    "cat_af_channel": "user_extra.af_channel",
    "cat_wallet_network": "user_wallet_account.network",
}


def _compute_reloan_history_features(spine: pd.DataFrame, hist_df: pd.DataFrame) -> pd.DataFrame:
    """域 1：向量化/单次分组聚合租户内历史借还与履约轨迹特征（严格 <= T_settle）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if hist_df.empty:
        return out

    df = hist_df.copy()
    for col in ("anchor_time", "hist_create_time", "hist_loan_time", "hist_first_must_refund_time", "hist_last_refund_time"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("hist_loan_amount", "hist_actual_loan_amount", "hist_product_period", "hist_day_interest_rate", "hist_coupon_amount", "hist_reduce_amount"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["order_id", "hist_create_time", "hist_order_id"], kind="mergesort")

    is_settled = df["hist_last_refund_time"].notna()
    is_active = (~is_settled) & df["hist_loan_time"].notna()

    due_day = df["hist_first_must_refund_time"].dt.normalize()
    settle_day = df["hist_last_refund_time"].dt.normalize()
    ov_days_raw = (settle_day - due_day).dt.total_seconds() / 86400.0
    ov_days = ov_days_raw.where(is_settled)
    ov_days_pos = ov_days.clip(lower=0.0)
    ov_hours = ((df["hist_last_refund_time"] - df["hist_first_must_refund_time"]).dt.total_seconds() / 3600.0).where(is_settled)
    # 实际用款天数物理下限非负清洗（消除极少数时钟回拨/提前入账导致的负天数）
    hold_days = (((df["hist_last_refund_time"] - df["hist_loan_time"]).dt.total_seconds() / 86400.0).clip(lower=0.0)).where(is_settled)
    hold_ratio = (hold_days / df["hist_product_period"].replace(0.0, np.nan)).where(is_settled)

    df["_is_settled"] = is_settled.astype("int8")
    df["_is_active"] = is_active.astype("int8")
    df["_ov_days"] = ov_days
    df["_ov_days_pos"] = ov_days_pos
    df["_ov_hours"] = ov_hours
    df["_is_ov"] = (ov_days > 0).where(is_settled).astype("float64")
    df["_is_dpd3"] = (ov_days >= 3).where(is_settled).astype("float64")
    df["_is_dpd7"] = (ov_days >= 7).where(is_settled).astype("float64")
    df["_is_early"] = (ov_days < 0).where(is_settled).astype("float64")
    df["_is_instant"] = (((df["hist_last_refund_time"] - df["hist_loan_time"]).dt.total_seconds() / 3600.0) < 24.0).where(is_settled).astype("float64")
    df["_hold_days"] = hold_days
    df["_hold_ratio"] = hold_ratio
    df["_has_coupon"] = (df["hist_coupon_amount"].fillna(0) > 0).astype("int8")
    df["_has_reduce"] = (df["hist_reduce_amount"].fillna(0) > 0).astype("int8")

    # 历史相邻订单复借间隔（下一笔 hist_create_time - 上一笔 hist_last_refund_time，均严格在 T_settle 之前）
    prev_settle_in_hist = df.groupby("order_id")["hist_last_refund_time"].shift(1)
    reborrow_gap_h = (df["hist_create_time"] - prev_settle_in_hist).dt.total_seconds() / 3600.0
    df["_reborrow_gap_h"] = reborrow_gap_h.where(prev_settle_in_hist.notna() & (reborrow_gap_h >= 0))

    grp = df.groupby("order_id", sort=False)
    agg_all = pd.DataFrame(
        {
            "order_id": grp["order_id"].first().to_numpy(),
            "hist_settled_cnt": grp["_is_settled"].sum().to_numpy(dtype=np.float64),
            "hist_active_concurrent_cnt": grp["_is_active"].sum().to_numpy(dtype=np.float64),
            "hist_tenure_days": ((grp["anchor_time"].first() - grp["hist_loan_time"].min()).dt.total_seconds() / 86400.0).to_numpy(dtype=np.float64),
            "hist_loan_amt_max": grp["hist_loan_amount"].max().to_numpy(dtype=np.float64),
            "hist_loan_amt_mean": grp["hist_loan_amount"].mean().to_numpy(dtype=np.float64),
            "hist_loan_amt_std": grp["hist_loan_amount"].std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64),
            "first_loan_amt": grp["hist_loan_amount"].first().to_numpy(dtype=np.float64),
            "hist_coupon_used_cnt": grp["_has_coupon"].sum().to_numpy(dtype=np.float64),
            "hist_reduce_used_cnt": grp["_has_reduce"].sum().to_numpy(dtype=np.float64),
            # 复借间隔上限截断至 2160 小时（90 天），消除长周期沉睡用户的极值长尾
            "hist_avg_reborrow_interval_hours": grp["_reborrow_gap_h"].mean().clip(upper=2160.0).to_numpy(dtype=np.float64),
            "hist_min_reborrow_interval_hours": grp["_reborrow_gap_h"].min().clip(upper=2160.0).to_numpy(dtype=np.float64),
            "hist_last_reborrow_interval_hours": grp["_reborrow_gap_h"].last().clip(upper=2160.0).to_numpy(dtype=np.float64),
        }
    )

    settled_df = df[is_settled].sort_values(["order_id", "hist_last_refund_time", "hist_order_id"], kind="mergesort")
    sgrp = settled_df.groupby("order_id", sort=False)
    agg_settled = pd.DataFrame(
        {
            "order_id": sgrp["order_id"].first().to_numpy(),
            "hist_overdue_orders_cnt": sgrp["_is_ov"].sum().to_numpy(dtype=np.float64),
            "hist_dpd3_plus_cnt": sgrp["_is_dpd3"].sum().to_numpy(dtype=np.float64),
            "hist_dpd7_plus_cnt": sgrp["_is_dpd7"].sum().to_numpy(dtype=np.float64),
            "hist_max_overdue_days": sgrp["_ov_days_pos"].max().to_numpy(dtype=np.float64),
            "hist_avg_overdue_days": sgrp["_ov_days_pos"].mean().to_numpy(dtype=np.float64),
            "hist_early_repay_cnt": sgrp["_is_early"].sum().to_numpy(dtype=np.float64),
            "hist_instant_repay_cnt": sgrp["_is_instant"].sum().to_numpy(dtype=np.float64),
            "hist_avg_hold_to_period_ratio": sgrp["_hold_ratio"].mean().to_numpy(dtype=np.float64),
        }
    )

    tail3 = settled_df.groupby("order_id", sort=False).tail(3)
    recent3_ov = tail3.groupby("order_id")["_ov_days_pos"].mean().rename("hist_recent3_avg_overdue_days").reset_index()

    tail2 = settled_df.groupby("order_id", sort=False).tail(2).copy()
    tail2["_rank_desc"] = tail2.groupby("order_id").cumcount(ascending=False)
    piv2 = tail2.pivot(index="order_id", columns="_rank_desc", values="_ov_days_pos")
    trend_df = pd.DataFrame({"order_id": piv2.index.to_numpy()})
    if 0 in piv2.columns and 1 in piv2.columns:
        trend_df["hist_overdue_trend_last_minus_prev"] = (piv2[0] - piv2[1]).to_numpy(dtype=np.float64)
    else:
        trend_df["hist_overdue_trend_last_minus_prev"] = np.nan

    prev_df = settled_df.groupby("order_id", as_index=False).last()
    prev_feats = pd.DataFrame(
        {
            "order_id": prev_df["order_id"].to_numpy(),
            "prev_loan_amount": prev_df["hist_loan_amount"].to_numpy(dtype=np.float64),
            "prev_actual_loan_amount": prev_df["hist_actual_loan_amount"].to_numpy(dtype=np.float64),
            "prev_product_period": prev_df["hist_product_period"].to_numpy(dtype=np.float64),
            "prev_day_interest_rate": prev_df["hist_day_interest_rate"].to_numpy(dtype=np.float64),
            "prev_hold_days": prev_df["_hold_days"].to_numpy(dtype=np.float64),
            "prev_hold_to_period_ratio": prev_df["_hold_ratio"].to_numpy(dtype=np.float64),
            "prev_overdue_days_calc": prev_df["_ov_days"].to_numpy(dtype=np.float64),
            "prev_overdue_hours": prev_df["_ov_hours"].to_numpy(dtype=np.float64),
            "prev_early_repay_days": (-prev_df["_ov_days"]).clip(lower=0.0).to_numpy(dtype=np.float64),
            "prev_settled_hour": prev_df["hist_last_refund_time"].dt.hour.to_numpy(dtype=np.float64),
            "prev_settled_is_night": prev_df["hist_last_refund_time"].dt.hour.isin([0, 1, 2, 3, 4, 5]).astype("float64").to_numpy(),
            "prev_coupon_ratio": (
                (prev_df["hist_coupon_amount"].fillna(0.0) + prev_df["hist_reduce_amount"].fillna(0.0))
                / prev_df["hist_loan_amount"].replace(0.0, np.nan)
            ).to_numpy(dtype=np.float64),
        }
    )

    merged = (
        out.merge(agg_all, on="order_id", how="left")
        .merge(agg_settled, on="order_id", how="left")
        .merge(recent3_ov, on="order_id", how="left")
        .merge(trend_df, on="order_id", how="left")
        .merge(prev_feats, on="order_id", how="left")
    )

    sc = merged["hist_settled_cnt"].replace(0.0, np.nan)
    tot_hist = (merged["hist_settled_cnt"] + merged["hist_active_concurrent_cnt"]).replace(0.0, np.nan)
    merged["hist_settled_monthly_freq"] = merged["hist_settled_cnt"] / np.maximum(merged["hist_tenure_days"] / 30.0, 1.0)
    merged["hist_overdue_order_ratio"] = merged["hist_overdue_orders_cnt"] / sc
    merged["hist_on_time_repay_ratio"] = 1.0 - merged["hist_overdue_order_ratio"]
    merged["hist_early_repay_ratio"] = merged["hist_early_repay_cnt"] / sc
    merged["hist_instant_repay_ratio"] = merged["hist_instant_repay_cnt"] / sc
    merged["hist_coupon_used_ratio"] = merged["hist_coupon_used_cnt"] / tot_hist
    merged["prev_amt_to_max_ratio"] = merged["prev_loan_amount"] / merged["hist_loan_amt_max"].replace(0.0, np.nan)
    merged["prev_amt_to_first_ratio"] = merged["prev_loan_amount"] / merged["first_loan_amt"].replace(0.0, np.nan)
    merged["prev_amt_to_avg_ratio"] = merged["prev_loan_amount"] / merged["hist_loan_amt_mean"].replace(0.0, np.nan)
    merged["prev_amt_surge_vs_avg"] = (merged["prev_loan_amount"] - merged["hist_loan_amt_mean"]) / merged["hist_loan_amt_mean"].replace(0.0, np.nan)
    return merged.drop(columns=["first_loan_amt"])


def _compute_repay_behavior_features(
    spine: pd.DataFrame,
    rep_df: pd.DataFrame,
    settled_cnt_series: pd.Series,
) -> pd.DataFrame:
    """域 2：向量化聚合 order_repay 支付成功/重试/部分还款/代扣特征（严格 <= T_settle）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if rep_df.empty:
        return out

    df = rep_df.copy()
    if "prev_order_id" in spine.columns:
        prev_map = spine[["order_id", "prev_order_id"]].drop_duplicates("order_id")
        df = df.merge(prev_map, on="order_id", how="left")
        df["is_prev_order_repay"] = (
            pd.to_numeric(df["repay_order_id"], errors="coerce") == pd.to_numeric(df["prev_order_id"], errors="coerce")
        ).astype("int8")
    else:
        df["is_prev_order_repay"] = 0

    df["repay_create_time"] = pd.to_datetime(df["repay_create_time"], errors="coerce")
    df["anchor_time"] = pd.to_datetime(df["anchor_time"], errors="coerce")
    st = pd.to_numeric(df["repay_status"], errors="coerce")
    df["_is_80"] = (st == 80).astype("int8")
    df["_is_77"] = (st == 77).astype("int8")
    df["_is_71"] = (st == 71).astype("int8")
    df["_is_73"] = (st == 73).astype("int8")
    df["_is_non80"] = (st != 80).astype("int8")
    df["_is_withhold"] = (pd.to_numeric(df["repay_withhold_id"], errors="coerce").fillna(0) > 0).astype("int8")
    df["_is_ext"] = (pd.to_numeric(df["repay_extension_id"], errors="coerce").fillna(0) > 0).astype("int8")
    df["_in_30d"] = (df["repay_create_time"] >= df["anchor_time"] - pd.Timedelta(days=30)).astype("int8")
    df["_in_30d_non80"] = ((df["_in_30d"] == 1) & (df["_is_non80"] == 1)).astype("int8")
    df["_pay_type_str"] = df["repay_pay_type"].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
    df["_chan_str"] = df["repay_third_channel"].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
    df["_wnet_str"] = df["repay_wallet_network"].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})

    df = df.sort_values(["order_id", "repay_create_time", "repay_id"], kind="mergesort")
    grp = df.groupby("order_id", sort=False)

    agg = pd.DataFrame(
        {
            "order_id": grp["order_id"].first().to_numpy(),
            "repay_total_rows": grp["repay_id"].count().to_numpy(dtype=np.float64),
            "repay_succ_80_cnt": grp["_is_80"].sum().to_numpy(dtype=np.float64),
            "repay_partial_77_cnt": grp["_is_77"].sum().to_numpy(dtype=np.float64),
            "repay_pending_71_cnt": grp["_is_71"].sum().to_numpy(dtype=np.float64),
            "repay_failed_73_cnt": grp["_is_73"].sum().to_numpy(dtype=np.float64),
            "repay_non80_attempt_cnt": grp["_is_non80"].sum().to_numpy(dtype=np.float64),
            "repay_withhold_cnt": grp["_is_withhold"].sum().to_numpy(dtype=np.float64),
            "repay_extension_cnt": grp["_is_ext"].sum().to_numpy(dtype=np.float64),
            "repay_30d_total_attempts": grp["_in_30d"].sum().to_numpy(dtype=np.float64),
            "repay_30d_non80_attempts": grp["_in_30d_non80"].sum().to_numpy(dtype=np.float64),
            "repay_distinct_pay_types": grp["_pay_type_str"].nunique().to_numpy(dtype=np.float64),
            "repay_distinct_channels": grp["_chan_str"].nunique().to_numpy(dtype=np.float64),
            "cat_last_repay_pay_type": grp["_pay_type_str"].last().to_numpy(),
            "cat_last_repay_channel": grp["_chan_str"].last().to_numpy(),
            "cat_last_repay_wallet_network": grp["_wnet_str"].last().to_numpy(),
        }
    )

    prev_rep = df[df["is_prev_order_repay"] == 1]
    if not prev_rep.empty:
        pgrp = prev_rep.groupby("order_id", sort=False)
        prev_agg = pd.DataFrame(
            {
                "order_id": pgrp["order_id"].first().to_numpy(),
                "prev_repay_attempts_cnt": pgrp["repay_id"].count().to_numpy(dtype=np.float64),
                "prev_repay_non80_cnt": pgrp["_is_non80"].sum().to_numpy(dtype=np.float64),
                "prev_repay_partial_77_cnt": pgrp["_is_77"].sum().to_numpy(dtype=np.float64),
                "prev_repay_pending_71_cnt": pgrp["_is_71"].sum().to_numpy(dtype=np.float64),
                "prev_repay_failed_73_cnt": pgrp["_is_73"].sum().to_numpy(dtype=np.float64),
            }
        )
        agg = agg.merge(prev_agg, on="order_id", how="left")
    else:
        for c in ("prev_repay_attempts_cnt", "prev_repay_non80_cnt", "prev_repay_partial_77_cnt", "prev_repay_pending_71_cnt", "prev_repay_failed_73_cnt"):
            agg[c] = np.nan

    res = out[["order_id"]].merge(agg, on="order_id", how="left")
    tot = res["repay_total_rows"].replace(0.0, np.nan)
    res["repay_succ_rate"] = res["repay_succ_80_cnt"] / tot
    res["repay_71_ratio"] = res["repay_pending_71_cnt"] / tot
    res["repay_77_ratio"] = res["repay_partial_77_cnt"] / tot
    res["repay_73_ratio"] = res["repay_failed_73_cnt"] / tot
    res["repay_withhold_ratio"] = res["repay_withhold_cnt"] / tot
    res["repay_avg_attempts_per_settled"] = res["repay_total_rows"] / settled_cnt_series.replace(0.0, np.nan).to_numpy()
    for c in ("cat_last_repay_pay_type", "cat_last_repay_channel", "cat_last_repay_wallet_network"):
        res[c] = res[c].fillna("__MISSING__")
    return res.drop(columns=["repay_withhold_cnt"])


def _compute_credit_trajectory_features(spine: pd.DataFrame, pc_df: pd.DataFrame, prev_loan_amt: pd.Series) -> pd.DataFrame:
    """域 3：向量化聚合 rcp_product_credit 授信额度演变与定价轨迹（严格 <= T_settle）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if pc_df.empty:
        return out

    df = pc_df.copy()
    df["credit_create_time"] = pd.to_datetime(df["credit_create_time"], errors="coerce")
    for col in ("credit_limit", "credit_basic_rate", "credit_day_rate"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["order_id", "credit_create_time", "credit_id"], kind="mergesort")

    df["_is_zero"] = (df["credit_limit"].fillna(0.0) <= 0.0).astype("int8")
    pos_df = df[df["credit_limit"] > 0].copy()
    pos_df["_prev_lim"] = pos_df.groupby("order_id")["credit_limit"].shift(1)
    pos_df["_demote"] = (pos_df["_prev_lim"].notna() & (pos_df["credit_limit"] < pos_df["_prev_lim"])).astype("int8")
    pos_df["_promote"] = (pos_df["_prev_lim"].notna() & (pos_df["credit_limit"] > pos_df["_prev_lim"])).astype("int8")

    grp_all = df.groupby("order_id", sort=False)
    agg_all = pd.DataFrame(
        {
            "order_id": grp_all["order_id"].first().to_numpy(),
            "credit_record_cnt": grp_all["credit_id"].count().to_numpy(dtype=np.float64),
            "credit_zero_limit_cnt": grp_all["_is_zero"].sum().to_numpy(dtype=np.float64),
        }
    )

    if not pos_df.empty:
        pgrp = pos_df.groupby("order_id", sort=False)
        lim_mean = pgrp["credit_limit"].mean().replace(0.0, np.nan)
        lim_std = pgrp["credit_limit"].std(ddof=0).fillna(0.0)
        agg_pos = pd.DataFrame(
            {
                "order_id": pgrp["order_id"].first().to_numpy(),
                "credit_last_limit": pgrp["credit_limit"].last().to_numpy(dtype=np.float64),
                "credit_first_limit": pgrp["credit_limit"].first().to_numpy(dtype=np.float64),
                "credit_max_limit": pgrp["credit_limit"].max().to_numpy(dtype=np.float64),
                "credit_min_limit": pgrp["credit_limit"].min().to_numpy(dtype=np.float64),
                "credit_demotion_cnt": pgrp["_demote"].sum().to_numpy(dtype=np.float64),
                "credit_promotion_cnt": pgrp["_promote"].sum().to_numpy(dtype=np.float64),
                "credit_limit_cv": (lim_std / lim_mean).to_numpy(dtype=np.float64),
                "credit_last_day_rate": pgrp["credit_day_rate"].last().to_numpy(dtype=np.float64),
                "credit_last_basic_rate": pgrp["credit_basic_rate"].last().to_numpy(dtype=np.float64),
            }
        )
    else:
        agg_pos = pd.DataFrame(columns=["order_id"])

    res = out.merge(agg_all, on="order_id", how="left").merge(agg_pos, on="order_id", how="left")
    res["credit_limit_ratio_last_to_first"] = res["credit_last_limit"] / res["credit_first_limit"].replace(0.0, np.nan)
    res["credit_limit_drawdown_from_max"] = (res["credit_max_limit"] - res["credit_last_limit"]) / res["credit_max_limit"].replace(0.0, np.nan)
    res["prev_amt_utilization_vs_last_limit"] = prev_loan_amt.to_numpy(dtype=np.float64) / res["credit_last_limit"].replace(0.0, np.nan)
    return res


def _compute_co_debt_features(spine: pd.DataFrame, cd_df: pd.DataFrame) -> pd.DataFrame:
    """域 4：跨租户 NIN (order_apply.id_card) 共债实时压力特征（严格 <= T_settle）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    zero_cols = [
        "cd_apply_cnt",
        "cd_loan_cnt",
        "cd_distinct_tenants",
        "cd_active_at_anchor_cnt",
        "cd_overdue_at_anchor_cnt",
        "cd_settled_cnt",
        "cd_apply_30d_cnt",
        "cd_loan_30d_cnt",
        "cd_active_loan_amt_sum",
    ]
    if cd_df.empty:
        for c in zero_cols:
            out[c] = 0.0
        return out

    df = cd_df.copy()
    for col in ("anchor_time", "hist_create_time", "hist_loan_time", "hist_first_must_refund_time", "hist_last_refund_time"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["hist_loan_amount"] = pd.to_numeric(df["hist_loan_amount"], errors="coerce").fillna(0.0)

    is_loaned = df["hist_loan_time"].notna()
    is_settled = is_loaned & df["hist_last_refund_time"].notna() & (df["hist_last_refund_time"] <= df["anchor_time"])
    is_active = is_loaned & (~is_settled)
    is_ov_at_anchor = is_active & df["hist_first_must_refund_time"].notna() & (df["hist_first_must_refund_time"] < df["anchor_time"])

    df["_is_loaned"] = is_loaned.astype("int8")
    df["_is_settled"] = is_settled.astype("int8")
    df["_is_active"] = is_active.astype("int8")
    df["_is_ov_anchor"] = is_ov_at_anchor.astype("int8")
    df["_in_30d_apply"] = (df["hist_create_time"] >= df["anchor_time"] - pd.Timedelta(days=30)).astype("int8")
    df["_in_30d_loan"] = (is_loaned & (df["hist_loan_time"] >= df["anchor_time"] - pd.Timedelta(days=30))).astype("int8")
    df["_active_amt"] = np.where(is_active, df["hist_loan_amount"], 0.0)

    grp = df.groupby("order_id", sort=False)
    agg = pd.DataFrame(
        {
            "order_id": grp["order_id"].first().to_numpy(),
            "cd_apply_cnt": grp["hist_order_id"].count().to_numpy(dtype=np.float64),
            "cd_loan_cnt": grp["_is_loaned"].sum().to_numpy(dtype=np.float64),
            "cd_distinct_tenants": grp["hist_tenant_id"].nunique().to_numpy(dtype=np.float64),
            "cd_active_at_anchor_cnt": grp["_is_active"].sum().to_numpy(dtype=np.float64),
            "cd_overdue_at_anchor_cnt": grp["_is_ov_anchor"].sum().to_numpy(dtype=np.float64),
            "cd_settled_cnt": grp["_is_settled"].sum().to_numpy(dtype=np.float64),
            "cd_apply_30d_cnt": grp["_in_30d_apply"].sum().to_numpy(dtype=np.float64),
            "cd_loan_30d_cnt": grp["_in_30d_loan"].sum().to_numpy(dtype=np.float64),
            "cd_active_loan_amt_sum": grp["_active_amt"].sum().to_numpy(dtype=np.float64),
        }
    )
    res = out.merge(agg, on="order_id", how="left")
    for c in zero_cols:
        res[c] = res[c].fillna(0.0).astype("float64")
    return res


def _compute_profile_static_features(spine: pd.DataFrame, prof_df: pd.DataFrame, prev_loan_amt: pd.Series) -> pd.DataFrame:
    """域 5：UG 静态用户档案与注册不可变属性（UGX 收入按 20,000,000 UGX 截断）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if prof_df.empty:
        return out

    m = out.merge(prof_df.drop_duplicates("order_id"), on="order_id", how="left")
    anchor_t = pd.to_datetime(m["anchor_time"], errors="coerce")

    kyc_dob = pd.to_datetime(m.get("kyc_birthday", pd.Series(index=m.index, dtype=object)), errors="coerce", format="mixed")
    age_y = ((anchor_t - kyc_dob).dt.total_seconds() / (86400.0 * 365.25)).clip(lower=18.0, upper=90.0)

    def _norm_gender(val: Any) -> float:
        s = str(val or "").strip().lower()
        if s in ("m", "male", "1", "man"):
            return 1.0
        if s in ("f", "female", "2", "0", "woman"):
            return 0.0
        return np.nan

    eff_g = m.get("kyc_gender", pd.Series(index=m.index, dtype=object)).map(_norm_gender)
    raw_inc = pd.to_numeric(m.get("ui_monthly_income"), errors="coerce")
    # 乌干达先令（UGX）月收入：<= 0 置 NaN，上限截断至 20,000,000 UGX 防极端值畸变
    inc = raw_inc.where(raw_inc > 0.0).clip(upper=20_000_000.0)
    raw_exp = pd.to_numeric(m.get("ui_monthly_expenses"), errors="coerce")
    exp = raw_exp.where(raw_exp > 0.0).clip(upper=20_000_000.0)
    reg_t = pd.to_datetime(m.get("user_reg_time"), errors="coerce")

    # 乌干达手机前缀识别（MTN: 077 / 078 / 076 / 039）
    phones = spine["user_phone"].astype(str).str.strip()
    local9 = phones.map(lambda s: s[-9:] if len(s) >= 9 else "")
    is_mtn = local9.str.startswith(("77", "78", "76", "39")).astype("float64")

    res = pd.DataFrame(
        {
            "order_id": m["order_id"].to_numpy(),
            "user_age_years": age_y.to_numpy(dtype=np.float64),
            "user_gender_code": eff_g.to_numpy(dtype=np.float64),
            "ui_monthly_income": inc.to_numpy(dtype=np.float64),
            "ui_monthly_expenses": exp.to_numpy(dtype=np.float64),
            "ui_expense_to_income_ratio": (exp / inc.replace(0.0, np.nan)).clip(upper=5.0).to_numpy(dtype=np.float64),
            "prev_amt_to_monthly_income_ratio": (prev_loan_amt.to_numpy(dtype=np.float64) / inc.replace(0.0, np.nan)).clip(upper=10.0).to_numpy(dtype=np.float64),
            "user_reg_tenure_days": ((anchor_t - reg_t).dt.total_seconds() / 86400.0).to_numpy(dtype=np.float64),
            "is_mtn_prefix": is_mtn.to_numpy(dtype=np.float64),
        }
    )

    for raw_c, out_c in [
        ("ui_employment_type", "cat_ui_employment_type"),
        ("ui_industry", "cat_ui_industry"),
        ("register_channel", "cat_register_channel"),
        ("af_channel", "cat_af_channel"),
    ]:
        if raw_c in m.columns:
            res[out_c] = m[raw_c].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
        else:
            res[out_c] = "__MISSING__"

    return res


def _compute_ug_wallet_features(spine: pd.DataFrame, wal_df: pd.DataFrame) -> pd.DataFrame:
    """域 6：UG 移动钱包 MoMo 与 GSM 面板特征（严格 <= T_settle）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if wal_df.empty:
        out["cat_wallet_network"] = "__MISSING__"
        return out

    m = out.merge(wal_df.drop_duplicates("order_id"), on="order_id", how="left")

    def _num(col: str, upper: float | None = None) -> pd.Series:
        s = pd.to_numeric(m.get(col), errors="coerce")
        if upper is not None:
            s = s.clip(upper=upper)
        return s

    dep_1m = _num("mom_deposit_amt_1m", 100_000_000.0)
    dep_3m = _num("mom_deposit_amt_3m", 300_000_000.0)
    dep_6m = _num("mom_deposit_amt_6m", 600_000_000.0)
    dep_q3 = _num("mom_deposit_qty_3m", 1000.0)
    wdr_3m = _num("mom_withdrawal_amt_3m", 300_000_000.0)
    p2p_s3 = _num("mom_p2p_send_amt_3m", 300_000_000.0)
    p2p_r3 = _num("mom_p2p_received_amt_3m", 300_000_000.0)
    bill_3 = _num("mom_bill_payment_amt_3m", 100_000_000.0)
    pull_3 = _num("mom_bank_pull_amt_3m", 200_000_000.0)

    act_1m = _num("gsm_active_days_qty_1m", 31.0)
    act_3m = _num("gsm_active_days_qty_3m", 93.0)
    act_6m = _num("gsm_active_days_qty_6m", 186.0)
    raw_nrd = _num("gsm_nrd")
    # YYYYMMDD 格式入网日期清洗：将 0 等异常占位日期置为 NaN，防止与 2007 年老号混淆
    clean_nrd = raw_nrd.where(raw_nrd >= 19800101.0)

    turnover_3m = dep_3m.fillna(0.0) + wdr_3m.fillna(0.0) + p2p_s3.fillna(0.0) + p2p_r3.fillna(0.0)
    has_mom = dep_3m.notna() | wdr_3m.notna() | p2p_s3.notna() | p2p_r3.notna()

    res = pd.DataFrame(
        {
            "order_id": m["order_id"].to_numpy(),
            "ug_mom_deposit_amt_1m": dep_1m.to_numpy(dtype=np.float64),
            "ug_mom_deposit_amt_3m": dep_3m.to_numpy(dtype=np.float64),
            "ug_mom_deposit_amt_6m": dep_6m.to_numpy(dtype=np.float64),
            "ug_mom_deposit_qty_3m": dep_q3.to_numpy(dtype=np.float64),
            "ug_mom_withdrawal_amt_3m": wdr_3m.to_numpy(dtype=np.float64),
            "ug_mom_p2p_send_amt_3m": p2p_s3.to_numpy(dtype=np.float64),
            "ug_mom_p2p_recv_amt_3m": p2p_r3.to_numpy(dtype=np.float64),
            "ug_mom_bill_amt_3m": bill_3.to_numpy(dtype=np.float64),
            "ug_mom_bank_pull_amt_3m": pull_3.to_numpy(dtype=np.float64),
            "ug_mom_withdraw_to_deposit_3m": (wdr_3m / dep_3m.replace(0.0, np.nan)).clip(upper=10.0).to_numpy(dtype=np.float64),
            "ug_mom_net_inflow_3m": (dep_3m + p2p_r3 - wdr_3m - p2p_s3).to_numpy(dtype=np.float64),
            "ug_mom_deposit_1m_vs_3m_avg": (dep_1m / (dep_3m / 3.0).replace(0.0, np.nan)).clip(upper=5.0).to_numpy(dtype=np.float64),
            "ug_mom_p2p_send_to_recv_3m": (p2p_s3 / p2p_r3.replace(0.0, np.nan)).clip(upper=10.0).to_numpy(dtype=np.float64),
            "ug_mom_log_turnover_3m": np.where(has_mom, np.log1p(np.maximum(turnover_3m, 0.0)), np.nan),
            "ug_gsm_nta_amt_3m": _num("gsm_nta_amt_3m", 50_000_000.0).to_numpy(dtype=np.float64),
            "ug_gsm_active_days_1m": act_1m.to_numpy(dtype=np.float64),
            "ug_gsm_active_days_3m": act_3m.to_numpy(dtype=np.float64),
            "ug_gsm_active_days_6m": act_6m.to_numpy(dtype=np.float64),
            "ug_gsm_blocked_po_3m": _num("gsm_times_blocked_po_qty_3m", 500.0).to_numpy(dtype=np.float64),
            "ug_gsm_avg_topup_amt_3m": _num("gsm_avg_topup_amt_3m", 5_000_000.0).to_numpy(dtype=np.float64),
            "ug_gsm_avg_bund_size_3m": _num("gsm_avg_bund_size_3m").to_numpy(dtype=np.float64),
            "ug_gsm_nrd": clean_nrd.to_numpy(dtype=np.float64),
            "ug_gsm_active_ratio_1m_vs_3m": (act_1m / (act_3m / 3.0).replace(0.0, np.nan)).clip(upper=3.0).to_numpy(dtype=np.float64),
            "ug_atc_loans_qty_3m": _num("atc_loans_qty_3m", 500.0).to_numpy(dtype=np.float64),
            "ug_atc_loans_amt_tot": _num("atc_loans_amt_tot", 50_000_000.0).to_numpy(dtype=np.float64),
            "ug_atc_loans_overdue": _num("atc_loans_overdue", 500.0).to_numpy(dtype=np.float64),
            "ug_atc_loans_last_overdue": _num("atc_loans_last_overdue").to_numpy(dtype=np.float64),
        }
    )

    if "wallet_network" in m.columns:
        res["cat_wallet_network"] = m["wallet_network"].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
    else:
        res["cat_wallet_network"] = "__MISSING__"
    return res


def build_ug_b_adjust_feature_frame(
    dataset_dir: Path,
    order_ids: set[int] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """从 PIT 域表目录构建 UG 租户 89/90/91 结清调额 B 卡无状态宽表特征帧。

    Returns:
        (feat_df, numeric_cols, cat_cols) — 严格对齐 `spine.parquet` 升序行序。
    """
    ds_dir = Path(dataset_dir).resolve()
    spine = pd.read_parquet(ds_dir / "spine.parquet")
    if order_ids is not None:
        spine = spine[spine["order_id"].isin(order_ids)].copy()
    spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
    spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)
    oid_filter = set(int(x) for x in spine["order_id"].tolist())

    def _load(name: str) -> pd.DataFrame:
        p = ds_dir / f"{name}.parquet"
        if not p.exists():
            return pd.DataFrame(columns=["order_id"])
        df = pd.read_parquet(p)
        if "order_id" in df.columns and order_ids is not None:
            df = df[df["order_id"].isin(oid_filter)].copy()
        return df

    hist_feats = _compute_reloan_history_features(spine, _load("domain_reloan_history"))
    rep_feats = _compute_repay_behavior_features(
        spine,
        _load("domain_repay_behavior"),
        hist_feats["hist_settled_cnt"] if "hist_settled_cnt" in hist_feats.columns else pd.Series(np.nan, index=spine.index),
    )
    cred_feats = _compute_credit_trajectory_features(
        spine,
        _load("domain_credit_trajectory"),
        hist_feats["prev_loan_amount"] if "prev_loan_amount" in hist_feats.columns else pd.Series(np.nan, index=spine.index),
    )
    cd_feats = _compute_co_debt_features(spine, _load("domain_co_debt"))
    prof_feats = _compute_profile_static_features(
        spine,
        _load("domain_profile_static"),
        hist_feats["prev_loan_amount"] if "prev_loan_amount" in hist_feats.columns else pd.Series(np.nan, index=spine.index),
    )
    wal_feats = _compute_ug_wallet_features(spine, _load("domain_ug_wallet"))

    merged = (
        spine[["order_id"]]
        .merge(hist_feats, on="order_id", how="left")
        .merge(rep_feats, on="order_id", how="left")
        .merge(cred_feats, on="order_id", how="left")
        .merge(cd_feats, on="order_id", how="left")
        .merge(prof_feats, on="order_id", how="left")
        .merge(wal_feats, on="order_id", how="left")
    )

    # 注册至首笔放款等待天数（严格无状态行级计算）
    merged["first_loan_delay_days"] = np.maximum(
        0.0,
        pd.to_numeric(merged.get("user_reg_tenure_days"), errors="coerce")
        - pd.to_numeric(merged.get("hist_tenure_days"), errors="coerce"),
    )

    cat_cols = [c for c in merged.columns if str(c).startswith("cat_")]
    num_cols = [c for c in merged.columns if c != "order_id" and c not in cat_cols]
    for c in num_cols:
        merged[c] = pd.to_numeric(merged[c], errors="coerce").astype("float64")
    for c in cat_cols:
        merged[c] = merged[c].fillna("__MISSING__").astype(str)

    return merged, num_cols, cat_cols
