"""UG 租户 89/90/91 复贷提单准入 B 卡（`ug_b_order`）无状态 PIT 特征转换模块。

职责边界与防泄漏红线：
1. 所有特征严格以 `anchor_time = T_order`（当笔复贷提单时刻 `order_apply.create_time`）为截断锚点，
   严禁读取当笔订单的放款后/结清后/机人审回填字段（如当笔 `loan_time`、`last_refund_time`、`overdue_days`、
   `liveness_score`、`fr_similarity`、`coupon_amount`、`reduce_amount`、`loan_type`）；
2. 吸收 `XYCLoan` 源码覆写审计黑名单：严禁引用 `order_apply.coupon_amount`、`order_apply.reduce_amount`、
   `order_extra.approve_dispatch_*`、`user_features`、`user_phone_device`、`user_extra.last_login_*`；
3. 严格 UG 物理隔离：仅限 UGX / NIN / `radar_dt_phill_customer_202411` / `user_wallet_account`，
   严禁引用任何 NG 表（`rcp_crc_*`、`rcp_fcr_*`、`user_mono_*`、`radar_bvn_*`）；
4. 规避上线期采集开关断崖：主动隔离 `netease_device_risk_check_result`、`user_device_update_log`、
   `user_app_instance_id_update_log`、`user_liveness_log`、`face_compare_record`、`user_install_attribution`
   等在 2025-12~2026-02 存在 `0%~53% -> 98%+` 采集断崖的域（且在租户 85 覆盖率为 0%）；
5. 物理清洗与无状态守恒（保证 Gate 2 数值+类别双扰动哨兵 `max_diff == 0.0`）：
   - 所有非 Spine 辅助列增加 `col in df.columns` 判空/派生回退，兼容原生 `data/pit_sql/ug_b_order/*.sql`；
   - 实际用款天数/时间差强制 `max(0.0, ...)` 非负清洗；
   - `hours_since_last_settle`、`hist_*_reborrow_interval_hours`、`hours_since_last_rejected_apply` 上限截断 `2160.0` 小时（90 天）；
   - `radar_dt_phill_customer_202411.gsm_nrd < 19800101.0`（含 `0` 占位）置 `np.nan`；
   - UGX 申报月收入/月支出 `<= 0` 置 `np.nan`，上限截断 `20_000_000.0` UGX；
   - 子表（`order_repay` / `radar_dt_phill_customer_202411`）无匹配流水保持 `np.nan`，严禁默认补 `0`；
   - `order_repay.status` 枚举：`80`=入账、`77`=部分还、`71`=未回调、`73`=明确失败。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# 全量特征简体中文名称映射（用于诊断报告、特征分解释与上线契约）
FEATURE_CN_NAMES: dict[str, str] = {
    # 域 0：当笔提单与结清->提单实时增量特征
    "hours_since_last_settle": "距上次结清复借间隔(小时)",
    "log_hours_since_last_settle": "距上次结清间隔对数log1p",
    "apply_amt_to_credit_limit_ratio": "当笔申请占最新授信额度比",
    "apply_is_full_utilization": "当笔是否满额借款(>=99.9%)",
    "apply_amt_to_prev_loan_ratio": "当笔申请相对上笔借款倍数",
    "apply_amt_to_hist_max_ratio": "当笔申请占历史最高借款比",
    "apply_amt_to_hist_mean_ratio": "当笔申请相对历史均值倍数",
    "apply_amt_surge_vs_prev": "当笔申请相对上笔增幅比",
    "apply_amt_to_monthly_income_ratio": "当笔申请占申报月收入比",
    "apply_amt_to_mom_deposit_6m_ratio": "当笔申请占MoMo月均存入比",
    "apply_fee_to_loan_ratio": "当笔申请手续费率",
    "apply_day_interest_rate": "当笔申请日利率",
    "apply_period_diff_vs_prev": "当笔相对上笔期限变化(天)",
    "order_hour": "当笔提单小时(0-23)",
    "order_is_night": "当笔是否凌晨提单(0-5点)",
    "order_dow": "当笔提单星期几(0-6)",
    "order_is_weekend": "当笔是否周末提单",
    "apply_bank_changed_vs_prev": "当笔是否更换收款钱包账号",
    "apply_ip_changed_vs_prev": "当笔提单IP是否相对上笔变化",
    "apply_wifi_changed_vs_prev": "当笔提单WiFi是否相对上笔变化",
    "apply_devicetoken_changed_vs_prev": "当笔设备Token是否相对上笔变化",
    # 域 1：历史借还、履约与未放款/被拒申请轨迹 (order_apply < T_order)
    "hist_total_apply_cnt": "历史累计申请总次数",
    "hist_loaned_cnt": "历史累计放款总笔数",
    "hist_rejected_apply_cnt": "历史未放款/被拒申请次数",
    "hist_rejected_apply_30d_cnt": "近30天未放款/被拒申请次数",
    "between_settle_order_rejected_cnt": "结清后至提单间未放款/被拒次数",
    "hours_since_last_rejected_apply": "距最近一次未放款/被拒间隔(小时)",
    "hist_apply_to_loan_ratio": "历史申请放款成功转化率",
    "hist_settled_cnt": "截至提单累计已结清笔数",
    "hist_active_concurrent_cnt": "提单时刻并发在贷笔数",
    "hist_tenure_days": "首贷至提单借贷账龄(天)",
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
    "reborrow_speed_ratio_curr_vs_hist_avg": "当笔复借间隔相对历史均值比",
    "hist_extension_settled_cnt": "历史展期结清订单次数",
    # 域 2：还款顺畅度与支付尝试 (order_repay < T_order)
    "repay_total_rows": "历史还款尝试总次数",
    "repay_succ_80_cnt": "历史成功入账(80)次数",
    "repay_partial_77_cnt": "历史部分还款(77)次数",
    "repay_pending_71_cnt": "历史三方未回调(71)次数",
    "repay_failed_73_cnt": "历史明确失败(73)次数",
    "repay_non80_attempt_cnt": "历史非一次成功(71/73/77)次数",
    "repay_succ_rate": "历史还款尝试成功率(80占比)",
    "repay_71_ratio": "历史未回调支付(71)占比",
    "repay_77_ratio": "历史部分还款(77)占比",
    "repay_73_ratio": "历史明确失败(73)占比",
    "repay_avg_attempts_per_settled": "历史单均还款尝试次数",
    "prev_repay_attempts_cnt": "最近结清订单还款尝试次数",
    "prev_repay_non80_cnt": "最近结清订单非成功尝试次数",
    "prev_repay_partial_77_cnt": "最近结清订单部分还款次数",
    "prev_repay_pending_71_cnt": "最近结清订单三方未回调次数",
    "prev_repay_failed_73_cnt": "最近结清订单明确失败次数",
    "repay_withhold_ratio": "历史自动代扣占比",
    "repay_extension_cnt": "历史展期关联还款次数",
    "repay_7d_total_attempts": "近7天还款尝试总次数",
    "repay_7d_failed_73_cnt": "近7天还款明确失败(73)次数",
    "repay_7d_non80_attempts": "近7天非成功还款尝试次数",
    "repay_30d_total_attempts": "近30天还款尝试总次数",
    "repay_30d_failed_73_cnt": "近30天还款明确失败(73)次数",
    "repay_30d_non80_attempts": "近30天非成功还款尝试次数",
    "repay_distinct_pay_types": "历史使用支付方式数",
    "repay_distinct_channels": "历史使用三方支付渠道数",
    # 域 3：授信额度与定价轨迹 (rcp_product_credit <= T_order)
    "credit_record_cnt": "历史授信记录次数",
    "credit_zero_limit_cnt": "历史授信归零拒绝次数",
    "credit_last_limit": "最新有效授信额度(UGX)",
    "credit_first_limit": "首笔初始授信额度(UGX)",
    "credit_max_limit": "历史最高授信额度(UGX)",
    "credit_min_limit": "历史最低授信额度(UGX)",
    "credit_limit_ratio_last_to_first": "最新额度相对首笔提额倍数",
    "credit_limit_drawdown_from_max": "最新额度相对峰值回撤比例",
    "credit_last_to_prev_loan_ratio": "最新额度相对上笔借款本金倍数",
    "prev_amt_utilization_vs_last_limit": "最近借款占最新授信额度比",
    "credit_demotion_cnt": "历史授信降额次数",
    "credit_promotion_cnt": "历史授信提额次数",
    "credit_limit_cv": "历史授信额度波动系数",
    "credit_last_day_rate": "最新授信日利率",
    "credit_last_basic_rate": "最新授信基础费率",
    # 域 4：跨租户 NIN 共债实时压力 (order_apply < T_order)
    "cd_apply_cnt": "截至提单跨平台累计申请笔数",
    "cd_loan_cnt": "截至提单跨平台放款笔数",
    "cd_distinct_tenants": "跨平台共债活跃租户数",
    "cd_active_at_anchor_cnt": "提单时刻他平台在贷笔数",
    "cd_overdue_at_anchor_cnt": "提单时刻他平台在贷逾期笔数",
    "cd_settled_cnt": "截至提单他平台已结清笔数",
    "cd_apply_30d_cnt": "近30天他平台申请笔数",
    "cd_loan_30d_cnt": "近30天他平台放款笔数",
    "between_codebt_apply_cnt": "结清后至提单间他平台申请次数",
    "between_codebt_loan_cnt": "结清后至提单间他平台放款次数",
    "cd_active_loan_amt_sum": "提单时刻他平台在贷总额(UGX)",
    # 域 5：静态档案与注册不可变属性 (user_info / user_extra)
    "user_age_years": "用户年龄(岁)",
    "user_gender_code": "用户性别编码",
    "ui_monthly_income": "申报月收入(UGX)",
    "ui_monthly_expenses": "申报月支出(UGX)",
    "ui_expense_to_income_ratio": "申报收支比",
    "prev_amt_to_monthly_income_ratio": "最近借款占月收入比",
    "user_reg_tenure_days": "用户注册至提单锚点天数",
    "is_mtn_prefix": "手机号是否MTN号段",
    # 域 6：UG 移动钱包与 GSM 面板 (radar_dt_phill_customer_202411 + user_wallet_account)
    "ug_mom_deposit_amt_1m": "1月内MoMo钱包存入金额",
    "ug_mom_deposit_amt_3m": "3月内MoMo钱包存入金额",
    "ug_mom_deposit_amt_6m": "6月内MoMo钱包存入金额",
    "ug_mom_deposit_qty_3m": "3月内MoMo钱包存入笔数",
    "ug_mom_deposit_qty_6m": "6月内MoMo钱包存入笔数",
    "ug_mom_withdrawal_amt_3m": "3月内MoMo钱包取现金额",
    "ug_mom_withdrawal_amt_6m": "6月内MoMo钱包取现金额",
    "ug_mom_p2p_send_amt_3m": "3月内P2P转出金额",
    "ug_mom_p2p_send_amt_6m": "6月内P2P转出金额",
    "ug_mom_p2p_recv_amt_3m": "3月内P2P收款金额",
    "ug_mom_p2p_recv_amt_6m": "6月内P2P收款金额",
    "ug_mom_bill_amt_3m": "3月内账单支付金额",
    "ug_mom_bank_pull_amt_3m": "3月内银行转账到钱包金额",
    "ug_mom_withdraw_to_deposit_3m": "3月钱包取现/存入金额比",
    "ug_mom_net_inflow_3m": "3月钱包净流入金额",
    "ug_mom_deposit_1m_vs_3m_avg": "1月存入相对3月均值趋势比",
    "ug_mom_deposit_3m_vs_6m_avg": "3月存入相对6月均值趋势比",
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
    "cat_apply_bank_name": "当笔收款钱包名称",
    "cat_order_loan_use": "当笔借款用途",
}


# 严格 `<表名>.<字段名>` 血缘字典
FEATURE_LINEAGE: dict[str, str] = {
    "hours_since_last_settle": "order_apply.create_time, order_apply.last_refund_time",
    "log_hours_since_last_settle": "order_apply.create_time, order_apply.last_refund_time",
    "apply_amt_to_credit_limit_ratio": "order_apply.loan_amount, rcp_product_credit.credit_limit",
    "apply_is_full_utilization": "order_apply.loan_amount, rcp_product_credit.credit_limit",
    "apply_amt_to_prev_loan_ratio": "order_apply.loan_amount",
    "apply_amt_to_hist_max_ratio": "order_apply.loan_amount",
    "apply_amt_to_hist_mean_ratio": "order_apply.loan_amount",
    "apply_amt_surge_vs_prev": "order_apply.loan_amount",
    "apply_amt_to_monthly_income_ratio": "order_apply.loan_amount, user_info.monthly_income",
    "apply_amt_to_mom_deposit_6m_ratio": "order_apply.loan_amount, radar_dt_phill_customer_202411.mom_deposit_amt_6m",
    "apply_fee_to_loan_ratio": "order_apply.fee_amount, order_apply.loan_amount",
    "apply_day_interest_rate": "order_apply.day_interest_rate",
    "apply_period_diff_vs_prev": "order_apply.product_period",
    "order_hour": "order_apply.create_time",
    "order_is_night": "order_apply.create_time",
    "order_dow": "order_apply.create_time",
    "order_is_weekend": "order_apply.create_time",
    "apply_bank_changed_vs_prev": "order_apply.bank_account, order_apply.bank_id",
    "apply_ip_changed_vs_prev": "order_extra.ip_address",
    "apply_wifi_changed_vs_prev": "order_extra.wifi_address",
    "apply_devicetoken_changed_vs_prev": "order_extra.order_devicetoken",
    "hist_total_apply_cnt": "order_apply.create_time",
    "hist_loaned_cnt": "order_apply.loan_time",
    "hist_rejected_apply_cnt": "order_apply.create_time, order_apply.loan_time",
    "hist_rejected_apply_30d_cnt": "order_apply.create_time, order_apply.loan_time",
    "between_settle_order_rejected_cnt": "order_apply.create_time, order_apply.loan_time, order_apply.last_refund_time",
    "hours_since_last_rejected_apply": "order_apply.create_time, order_apply.loan_time",
    "hist_apply_to_loan_ratio": "order_apply.loan_time, order_apply.create_time",
    "hist_settled_cnt": "order_apply.last_refund_time",
    "hist_active_concurrent_cnt": "order_apply.loan_time, order_apply.last_refund_time",
    "hist_tenure_days": "order_apply.loan_time, order_apply.create_time",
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
    "reborrow_speed_ratio_curr_vs_hist_avg": "order_apply.create_time, order_apply.last_refund_time",
    "hist_extension_settled_cnt": "order_apply.settlement_type, order_apply.last_refund_time",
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
    "repay_7d_total_attempts": "order_repay.create_time",
    "repay_7d_failed_73_cnt": "order_repay.create_time, order_repay.status",
    "repay_7d_non80_attempts": "order_repay.create_time, order_repay.status",
    "repay_30d_total_attempts": "order_repay.create_time",
    "repay_30d_failed_73_cnt": "order_repay.create_time, order_repay.status",
    "repay_30d_non80_attempts": "order_repay.create_time, order_repay.status",
    "repay_distinct_pay_types": "order_repay.pay_type",
    "repay_distinct_channels": "order_repay.third_channel",
    "credit_record_cnt": "rcp_product_credit.id",
    "credit_zero_limit_cnt": "rcp_product_credit.credit_limit",
    "credit_last_limit": "rcp_product_credit.credit_limit",
    "credit_first_limit": "rcp_product_credit.credit_limit",
    "credit_max_limit": "rcp_product_credit.credit_limit",
    "credit_min_limit": "rcp_product_credit.credit_limit",
    "credit_limit_ratio_last_to_first": "rcp_product_credit.credit_limit",
    "credit_limit_drawdown_from_max": "rcp_product_credit.credit_limit",
    "credit_last_to_prev_loan_ratio": "rcp_product_credit.credit_limit, order_apply.loan_amount",
    "prev_amt_utilization_vs_last_limit": "order_apply.loan_amount, rcp_product_credit.credit_limit",
    "credit_demotion_cnt": "rcp_product_credit.credit_limit",
    "credit_promotion_cnt": "rcp_product_credit.credit_limit",
    "credit_limit_cv": "rcp_product_credit.credit_limit",
    "credit_last_day_rate": "rcp_product_credit.credit_day_rate",
    "credit_last_basic_rate": "rcp_product_credit.credit_basic_rate",
    "cd_apply_cnt": "order_apply.id_card",
    "cd_loan_cnt": "order_apply.id_card, order_apply.loan_time",
    "cd_distinct_tenants": "order_apply.tenant_id",
    "cd_active_at_anchor_cnt": "order_apply.loan_time, order_apply.last_refund_time",
    "cd_overdue_at_anchor_cnt": "order_apply.first_must_refund_time, order_apply.last_refund_time",
    "cd_settled_cnt": "order_apply.last_refund_time",
    "cd_apply_30d_cnt": "order_apply.create_time",
    "cd_loan_30d_cnt": "order_apply.loan_time",
    "between_codebt_apply_cnt": "order_apply.create_time, order_apply.last_refund_time",
    "between_codebt_loan_cnt": "order_apply.loan_time, order_apply.last_refund_time",
    "cd_active_loan_amt_sum": "order_apply.loan_amount, order_apply.last_refund_time",
    "user_age_years": "user_info.birthday, order_apply.create_time",
    "user_gender_code": "user_info.gender",
    "ui_monthly_income": "user_info.monthly_income",
    "ui_monthly_expenses": "user_info.monthly_expenses",
    "ui_expense_to_income_ratio": "user_info.monthly_expenses, user_info.monthly_income",
    "prev_amt_to_monthly_income_ratio": "order_apply.loan_amount, user_info.monthly_income",
    "user_reg_tenure_days": "user_info.create_time, order_apply.create_time",
    "is_mtn_prefix": "order_apply.user_phone",
    "ug_mom_deposit_amt_1m": "radar_dt_phill_customer_202411.mom_deposit_amt_1m",
    "ug_mom_deposit_amt_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m",
    "ug_mom_deposit_amt_6m": "radar_dt_phill_customer_202411.mom_deposit_amt_6m",
    "ug_mom_deposit_qty_3m": "radar_dt_phill_customer_202411.mom_deposit_qty_3m",
    "ug_mom_deposit_qty_6m": "radar_dt_phill_customer_202411.mom_deposit_qty_6m",
    "ug_mom_withdrawal_amt_3m": "radar_dt_phill_customer_202411.mom_withdrawal_amt_3m",
    "ug_mom_withdrawal_amt_6m": "radar_dt_phill_customer_202411.mom_withdrawal_amt_6m",
    "ug_mom_p2p_send_amt_3m": "radar_dt_phill_customer_202411.mom_p2p_send_amt_3m",
    "ug_mom_p2p_send_amt_6m": "radar_dt_phill_customer_202411.mom_p2p_send_amt_6m",
    "ug_mom_p2p_recv_amt_3m": "radar_dt_phill_customer_202411.mom_p2p_received_amt_3m",
    "ug_mom_p2p_recv_amt_6m": "radar_dt_phill_customer_202411.mom_p2p_received_amt_6m",
    "ug_mom_bill_amt_3m": "radar_dt_phill_customer_202411.mom_bill_payment_amt_3m",
    "ug_mom_bank_pull_amt_3m": "radar_dt_phill_customer_202411.mom_bank_pull_amt_3m",
    "ug_mom_withdraw_to_deposit_3m": "radar_dt_phill_customer_202411.mom_withdrawal_amt_3m, radar_dt_phill_customer_202411.mom_deposit_amt_3m",
    "ug_mom_net_inflow_3m": "radar_dt_phill_customer_202411.mom_deposit_amt_3m, radar_dt_phill_customer_202411.mom_withdrawal_amt_3m",
    "ug_mom_deposit_1m_vs_3m_avg": "radar_dt_phill_customer_202411.mom_deposit_amt_1m, radar_dt_phill_customer_202411.mom_deposit_amt_3m",
    "ug_mom_deposit_3m_vs_6m_avg": "radar_dt_phill_customer_202411.mom_deposit_amt_3m, radar_dt_phill_customer_202411.mom_deposit_amt_6m",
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
    "cat_apply_bank_name": "order_apply.bank_name",
    "cat_order_loan_use": "order_extra.loan_use",
}


def _compute_reloan_history_features(spine: pd.DataFrame, hist_df: pd.DataFrame) -> pd.DataFrame:
    """域 1：向量化聚合租户内历史放款履约与未放款/被拒申请特征（严格 < T_order）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if hist_df.empty:
        return out

    df = hist_df.copy()
    # Step 1: 解析时间戳与数值列；非 Spine 核心列先判列存在再转型，兼容原生 SQL 抽数
    for col in ("anchor_time", "hist_create_time", "hist_loan_time", "hist_first_must_refund_time", "hist_last_refund_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
        else:
            df[col] = pd.NaT
    for col in ("hist_loan_amount", "hist_actual_loan_amount", "hist_product_period", "hist_day_interest_rate", "hist_fee_amount"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "prev_settle_time" in spine.columns:
        df = df.merge(spine[["order_id", "prev_settle_time"]], on="order_id", how="left")
        df["prev_settle_time"] = pd.to_datetime(df["prev_settle_time"], errors="coerce")
    else:
        df["prev_settle_time"] = pd.NaT

    df = df.sort_values(["order_id", "hist_create_time", "hist_order_id"], kind="mergesort")

    # Step 2: 区分历史已放款单与未放款/被拒尝试单，防止未放款金额污染历史放款统计
    is_loaned = df["hist_loan_time"].notna()
    is_unloaned = ~is_loaned
    df["_is_loaned_row"] = is_loaned.astype("int8")
    df["_is_unloaned_row"] = is_unloaned.astype("int8")
    df["_is_unloaned_30d"] = (is_unloaned & (df["hist_create_time"] >= df["anchor_time"] - pd.Timedelta(days=30))).astype("int8")
    df["_is_unloaned_between"] = (
        is_unloaned & df["prev_settle_time"].notna() & (df["hist_create_time"] > df["prev_settle_time"])
    ).astype("int8")
    df["_unloaned_ct"] = df["hist_create_time"].where(is_unloaned)

    apply_grp = df.groupby("order_id", sort=False)
    apply_agg = pd.DataFrame(
        {
            "order_id": apply_grp["order_id"].first().to_numpy(),
            "hist_total_apply_cnt": apply_grp["hist_order_id"].count().to_numpy(dtype=np.float64),
            "hist_loaned_cnt": apply_grp["_is_loaned_row"].sum().to_numpy(dtype=np.float64),
            "hist_rejected_apply_cnt": apply_grp["_is_unloaned_row"].sum().to_numpy(dtype=np.float64),
            "hist_rejected_apply_30d_cnt": apply_grp["_is_unloaned_30d"].sum().to_numpy(dtype=np.float64),
            "between_settle_order_rejected_cnt": apply_grp["_is_unloaned_between"].sum().to_numpy(dtype=np.float64),
            # 距上次未放款/被拒尝试间隔（小时）：物理非负且上限截断 2160h（90 天）
            "hours_since_last_rejected_apply": (
                ((apply_grp["anchor_time"].first() - apply_grp["_unloaned_ct"].max()).dt.total_seconds() / 3600.0)
                .clip(lower=0.0, upper=2160.0)
                .to_numpy(dtype=np.float64)
            ),
        }
    )
    apply_agg["hist_apply_to_loan_ratio"] = apply_agg["hist_loaned_cnt"] / apply_agg["hist_total_apply_cnt"].replace(0.0, np.nan)

    # Step 3: 仅在已放款订单上计算借还、账龄、实际用款天数、逾期与历史复借间隔
    ldf = df[is_loaned].copy()
    is_settled = ldf["hist_last_refund_time"].notna()
    is_active = ~is_settled

    due_day = ldf["hist_first_must_refund_time"].dt.normalize()
    settle_day = ldf["hist_last_refund_time"].dt.normalize()
    ov_days = ((settle_day - due_day).dt.total_seconds() / 86400.0).where(is_settled)
    ov_days_pos = ov_days.clip(lower=0.0)
    ov_hours = ((ldf["hist_last_refund_time"] - ldf["hist_first_must_refund_time"]).dt.total_seconds() / 3600.0).where(is_settled)
    # 实际用款天数强制 max(0.0, ...) 非负清洗，防范极少数时钟回拨/提前入账产生负数
    hold_days = np.maximum(0.0, (ldf["hist_last_refund_time"] - ldf["hist_loan_time"]).dt.total_seconds() / 86400.0).where(is_settled)
    hold_ratio = (hold_days / ldf["hist_product_period"].replace(0.0, np.nan)).where(is_settled)

    ldf["_is_settled"] = is_settled.astype("int8")
    ldf["_is_active"] = is_active.astype("int8")
    ldf["_ov_days"] = ov_days
    ldf["_ov_days_pos"] = ov_days_pos
    ldf["_ov_hours"] = ov_hours
    ldf["_is_ov"] = (ov_days > 0).where(is_settled).astype("float64")
    ldf["_is_dpd3"] = (ov_days >= 3).where(is_settled).astype("float64")
    ldf["_is_dpd7"] = (ov_days >= 7).where(is_settled).astype("float64")
    ldf["_is_early"] = (ov_days < 0).where(is_settled).astype("float64")
    ldf["_is_instant"] = (
        ((ldf["hist_last_refund_time"] - ldf["hist_loan_time"]).dt.total_seconds() / 3600.0) < 24.0
    ).where(is_settled).astype("float64")
    ldf["_hold_days"] = hold_days
    ldf["_hold_ratio"] = hold_ratio

    # 兼容原生 SQL 的结算类型字段（仅对 < T_order 已结清单有效）
    if "hist_settlement_type" in ldf.columns:
        st_str = ldf["hist_settlement_type"].fillna("").astype(str).str.upper()
        ldf["_is_ext_settled"] = (is_settled & st_str.str.contains("EXT", na=False)).astype("int8")
    else:
        ldf["_is_ext_settled"] = np.int8(0)

    prev_settle_in_hist = ldf.groupby("order_id")["hist_last_refund_time"].shift(1)
    reborrow_gap_h = (ldf["hist_create_time"] - prev_settle_in_hist).dt.total_seconds() / 3600.0
    ldf["_reborrow_gap_h"] = reborrow_gap_h.where(prev_settle_in_hist.notna() & (reborrow_gap_h >= 0))

    grp = ldf.groupby("order_id", sort=False)
    agg_loaned = pd.DataFrame(
        {
            "order_id": grp["order_id"].first().to_numpy(),
            "hist_settled_cnt": grp["_is_settled"].sum().to_numpy(dtype=np.float64),
            "hist_active_concurrent_cnt": grp["_is_active"].sum().to_numpy(dtype=np.float64),
            "hist_tenure_days": (
                ((grp["anchor_time"].first() - grp["hist_loan_time"].min()).dt.total_seconds() / 86400.0)
                .clip(lower=0.0)
                .to_numpy(dtype=np.float64)
            ),
            "hist_loan_amt_max": grp["hist_loan_amount"].max().to_numpy(dtype=np.float64),
            "hist_loan_amt_mean": grp["hist_loan_amount"].mean().to_numpy(dtype=np.float64),
            "hist_loan_amt_std": grp["hist_loan_amount"].std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64),
            "first_loan_amt": grp["hist_loan_amount"].first().to_numpy(dtype=np.float64),
            "hist_extension_settled_cnt": grp["_is_ext_settled"].sum().to_numpy(dtype=np.float64),
            # 历史复借间隔非负清洗并上限截断 2160h（90 天）
            "hist_avg_reborrow_interval_hours": grp["_reborrow_gap_h"].mean().clip(lower=0.0, upper=2160.0).to_numpy(dtype=np.float64),
            "hist_min_reborrow_interval_hours": grp["_reborrow_gap_h"].min().clip(lower=0.0, upper=2160.0).to_numpy(dtype=np.float64),
            "hist_last_reborrow_interval_hours": grp["_reborrow_gap_h"].last().clip(lower=0.0, upper=2160.0).to_numpy(dtype=np.float64),
        }
    )

    settled_df = ldf[is_settled].sort_values(["order_id", "hist_last_refund_time", "hist_order_id"], kind="mergesort")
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
            "prev_actual_loan_amount": (
                prev_df["hist_actual_loan_amount"].to_numpy(dtype=np.float64)
                if "hist_actual_loan_amount" in prev_df.columns
                else np.nan
            ),
            "prev_product_period": prev_df["hist_product_period"].to_numpy(dtype=np.float64),
            "prev_day_interest_rate": (
                prev_df["hist_day_interest_rate"].to_numpy(dtype=np.float64)
                if "hist_day_interest_rate" in prev_df.columns
                else np.nan
            ),
            "prev_hold_days": prev_df["_hold_days"].to_numpy(dtype=np.float64),
            "prev_hold_to_period_ratio": prev_df["_hold_ratio"].to_numpy(dtype=np.float64),
            "prev_overdue_days_calc": prev_df["_ov_days"].to_numpy(dtype=np.float64),
            "prev_overdue_hours": prev_df["_ov_hours"].to_numpy(dtype=np.float64),
            "prev_early_repay_days": (-prev_df["_ov_days"]).clip(lower=0.0).to_numpy(dtype=np.float64),
            "prev_settled_hour": prev_df["hist_last_refund_time"].dt.hour.to_numpy(dtype=np.float64),
            "prev_settled_is_night": prev_df["hist_last_refund_time"].dt.hour.isin([0, 1, 2, 3, 4, 5]).astype("float64").to_numpy(),
        }
    )

    merged = (
        out.merge(apply_agg, on="order_id", how="left")
        .merge(agg_loaned, on="order_id", how="left")
        .merge(agg_settled, on="order_id", how="left")
        .merge(recent3_ov, on="order_id", how="left")
        .merge(trend_df, on="order_id", how="left")
        .merge(prev_feats, on="order_id", how="left")
    )

    sc = merged["hist_settled_cnt"].replace(0.0, np.nan)
    merged["hist_settled_monthly_freq"] = merged["hist_settled_cnt"] / np.maximum(merged["hist_tenure_days"] / 30.0, 1.0)
    merged["hist_overdue_order_ratio"] = merged["hist_overdue_orders_cnt"] / sc
    merged["hist_on_time_repay_ratio"] = 1.0 - merged["hist_overdue_order_ratio"]
    merged["hist_early_repay_ratio"] = merged["hist_early_repay_cnt"] / sc
    merged["hist_instant_repay_ratio"] = merged["hist_instant_repay_cnt"] / sc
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
    """域 2：向量化聚合 order_repay 支付成功/重试/部分还款/失败特征（严格 < T_order，无流水保留 np.nan）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if rep_df.empty:
        return out

    df = rep_df.copy()
    df["repay_create_time"] = pd.to_datetime(df["repay_create_time"], errors="coerce")
    df["anchor_time"] = pd.to_datetime(df["anchor_time"], errors="coerce")
    st = pd.to_numeric(df["repay_status"], errors="coerce")
    df["_is_80"] = (st == 80).astype("int8")
    df["_is_77"] = (st == 77).astype("int8")
    df["_is_71"] = (st == 71).astype("int8")
    df["_is_73"] = (st == 73).astype("int8")
    df["_is_non80"] = (st != 80).astype("int8")
    df["_is_withhold"] = (
        (pd.to_numeric(df["repay_withhold_id"], errors="coerce").fillna(0) > 0).astype("int8")
        if "repay_withhold_id" in df.columns
        else np.int8(0)
    )
    df["_is_ext"] = (
        (pd.to_numeric(df["repay_extension_id"], errors="coerce").fillna(0) > 0).astype("int8")
        if "repay_extension_id" in df.columns
        else np.int8(0)
    )

    df["_in_7d"] = (df["repay_create_time"] >= df["anchor_time"] - pd.Timedelta(days=7)).astype("int8")
    df["_in_7d_73"] = ((df["_in_7d"] == 1) & (df["_is_73"] == 1)).astype("int8")
    df["_in_7d_non80"] = ((df["_in_7d"] == 1) & (df["_is_non80"] == 1)).astype("int8")

    df["_in_30d"] = (df["repay_create_time"] >= df["anchor_time"] - pd.Timedelta(days=30)).astype("int8")
    df["_in_30d_73"] = ((df["_in_30d"] == 1) & (df["_is_73"] == 1)).astype("int8")
    df["_in_30d_non80"] = ((df["_in_30d"] == 1) & (df["_is_non80"] == 1)).astype("int8")

    df["_pay_type_str"] = (
        df["repay_pay_type"].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
        if "repay_pay_type" in df.columns
        else "__MISSING__"
    )
    df["_chan_str"] = (
        df["repay_third_channel"].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
        if "repay_third_channel" in df.columns
        else "__MISSING__"
    )
    df["_wnet_str"] = (
        df["repay_wallet_network"].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
        if "repay_wallet_network" in df.columns
        else "__MISSING__"
    )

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
            "repay_7d_total_attempts": grp["_in_7d"].sum().to_numpy(dtype=np.float64),
            "repay_7d_failed_73_cnt": grp["_in_7d_73"].sum().to_numpy(dtype=np.float64),
            "repay_7d_non80_attempts": grp["_in_7d_non80"].sum().to_numpy(dtype=np.float64),
            "repay_30d_total_attempts": grp["_in_30d"].sum().to_numpy(dtype=np.float64),
            "repay_30d_failed_73_cnt": grp["_in_30d_73"].sum().to_numpy(dtype=np.float64),
            "repay_30d_non80_attempts": grp["_in_30d_non80"].sum().to_numpy(dtype=np.float64),
            "repay_distinct_pay_types": grp["_pay_type_str"].nunique().to_numpy(dtype=np.float64),
            "repay_distinct_channels": grp["_chan_str"].nunique().to_numpy(dtype=np.float64),
            "cat_last_repay_pay_type": grp["_pay_type_str"].last().to_numpy(),
            "cat_last_repay_channel": grp["_chan_str"].last().to_numpy(),
            "cat_last_repay_wallet_network": grp["_wnet_str"].last().to_numpy(),
        }
    )

    # 兼容缓存辅助列 `is_prev_order_repay` 与原生 SQL（利用 `spine.prev_order_id` 回退）
    if "is_prev_order_repay" in df.columns:
        prev_rep = df[df["is_prev_order_repay"] == 1]
    elif "prev_order_id" in spine.columns and "repay_order_id" in df.columns:
        df_prev = df.merge(spine[["order_id", "prev_order_id"]], on="order_id", how="left")
        prev_rep = df_prev[
            pd.to_numeric(df_prev["repay_order_id"], errors="coerce")
            == pd.to_numeric(df_prev["prev_order_id"], errors="coerce")
        ]
    else:
        prev_rep = df.iloc[0:0]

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

    # 无匹配 order_repay 流水行时，left join 自然保持 np.nan，绝不补 0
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
    """域 3：向量化聚合 rcp_product_credit 授信额度演变与定价轨迹（严格 <= T_order）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if pc_df.empty:
        return out

    df = pc_df.copy()
    df["credit_create_time"] = pd.to_datetime(df["credit_create_time"], errors="coerce")
    for col in ("credit_limit", "credit_basic_rate", "credit_day_rate"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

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
    prev_la = prev_loan_amt.to_numpy(dtype=np.float64)
    prev_la_safe = np.where(prev_la > 0.0, prev_la, np.nan)
    res["credit_limit_ratio_last_to_first"] = res["credit_last_limit"] / res["credit_first_limit"].replace(0.0, np.nan)
    res["credit_limit_drawdown_from_max"] = (res["credit_max_limit"] - res["credit_last_limit"]) / res["credit_max_limit"].replace(0.0, np.nan)
    res["credit_last_to_prev_loan_ratio"] = res["credit_last_limit"] / prev_la_safe
    res["prev_amt_utilization_vs_last_limit"] = prev_la / res["credit_last_limit"].replace(0.0, np.nan)
    return res


def _compute_co_debt_features(spine: pd.DataFrame, cd_df: pd.DataFrame) -> pd.DataFrame:
    """域 4：跨 UG 租户 NIN (order_apply.id_card) 共债实时压力特征（严格 < T_order，含结清->提单增量）。"""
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
        "between_codebt_apply_cnt",
        "between_codebt_loan_cnt",
        "cd_active_loan_amt_sum",
    ]
    if cd_df.empty:
        for c in zero_cols:
            out[c] = 0.0
        return out

    df = cd_df.copy()
    if "prev_settle_time" in spine.columns:
        df = df.merge(spine[["order_id", "prev_settle_time"]], on="order_id", how="left")
    else:
        df["prev_settle_time"] = pd.NaT

    for col in ("anchor_time", "prev_settle_time", "hist_create_time", "hist_loan_time", "hist_first_must_refund_time", "hist_last_refund_time"):
        df[col] = pd.to_datetime(df[col], errors="coerce") if col in df.columns else pd.NaT
    df["hist_loan_amount"] = pd.to_numeric(df["hist_loan_amount"], errors="coerce").fillna(0.0) if "hist_loan_amount" in df.columns else 0.0

    is_loaned = df["hist_loan_time"].notna()
    is_settled = is_loaned & df["hist_last_refund_time"].notna() & (df["hist_last_refund_time"] < df["anchor_time"])
    is_active = is_loaned & (~is_settled)
    is_ov_at_anchor = is_active & df["hist_first_must_refund_time"].notna() & (df["hist_first_must_refund_time"] < df["anchor_time"])

    df["_is_loaned"] = is_loaned.astype("int8")
    df["_is_settled"] = is_settled.astype("int8")
    df["_is_active"] = is_active.astype("int8")
    df["_is_ov_anchor"] = is_ov_at_anchor.astype("int8")
    df["_in_30d_apply"] = (df["hist_create_time"] >= df["anchor_time"] - pd.Timedelta(days=30)).astype("int8")
    df["_in_30d_loan"] = (is_loaned & (df["hist_loan_time"] >= df["anchor_time"] - pd.Timedelta(days=30))).astype("int8")
    df["_btw_apply"] = (df["prev_settle_time"].notna() & (df["hist_create_time"] > df["prev_settle_time"])).astype("int8")
    df["_btw_loan"] = (is_loaned & df["prev_settle_time"].notna() & (df["hist_loan_time"] > df["prev_settle_time"])).astype("int8")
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
            "between_codebt_apply_cnt": grp["_btw_apply"].sum().to_numpy(dtype=np.float64),
            "between_codebt_loan_cnt": grp["_btw_loan"].sum().to_numpy(dtype=np.float64),
            "cd_active_loan_amt_sum": grp["_active_amt"].sum().to_numpy(dtype=np.float64),
        }
    )
    res = out.merge(agg, on="order_id", how="left")
    for c in zero_cols:
        res[c] = res[c].fillna(0.0).astype("float64")
    return res


def _compute_profile_static_features(spine: pd.DataFrame, prof_df: pd.DataFrame, prev_loan_amt: pd.Series) -> pd.DataFrame:
    """域 5：UG 静态用户档案与注册不可变属性（UGX 收入/支出 <=0 置 NaN，上限 20,000,000 UGX）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if prof_df.empty:
        return out

    m = out.merge(prof_df.drop_duplicates("order_id"), on="order_id", how="left")
    anchor_t = pd.to_datetime(m["anchor_time"] if "anchor_time" in m.columns else spine["anchor_time"], errors="coerce")

    kyc_dob = pd.to_datetime(m["kyc_birthday"] if "kyc_birthday" in m.columns else pd.Series(index=m.index, dtype=object), errors="coerce", format="mixed")
    age_y = ((anchor_t - kyc_dob).dt.total_seconds() / (86400.0 * 365.25)).clip(lower=18.0, upper=90.0)

    def _norm_gender(val: Any) -> float:
        s = str(val or "").strip().lower()
        if s in ("m", "male", "1", "man"):
            return 1.0
        if s in ("f", "female", "2", "0", "woman"):
            return 0.0
        return np.nan

    eff_g = (m["kyc_gender"] if "kyc_gender" in m.columns else pd.Series(index=m.index, dtype=object)).map(_norm_gender)
    raw_inc = pd.to_numeric(m["ui_monthly_income"] if "ui_monthly_income" in m.columns else pd.Series(np.nan, index=m.index), errors="coerce")
    # 乌干达先令（UGX）高偏态月收入清洗：<= 0 置 np.nan，上限截断至 20,000,000 UGX
    inc = raw_inc.where(raw_inc > 0.0).clip(upper=20_000_000.0)

    raw_exp = pd.to_numeric(m["ui_monthly_expenses"] if "ui_monthly_expenses" in m.columns else pd.Series(np.nan, index=m.index), errors="coerce")
    exp = raw_exp.where(raw_exp > 0.0).clip(upper=20_000_000.0)
    reg_t = pd.to_datetime(m["user_reg_time"] if "user_reg_time" in m.columns else pd.Series(pd.NaT, index=m.index), errors="coerce")

    # 乌干达手机前缀识别（MTN: 077 / 078 / 076 / 039）
    phones = spine["user_phone"].astype(str).str.strip() if "user_phone" in spine.columns else pd.Series("", index=spine.index)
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
            "user_reg_tenure_days": ((anchor_t - reg_t).dt.total_seconds() / 86400.0).clip(lower=0.0).to_numpy(dtype=np.float64),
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
    """域 6：UG 移动钱包 MoMo 与 GSM 面板特征（严格 date_key < DATE(T_order)，无流水保持 np.nan）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if wal_df.empty:
        out["cat_wallet_network"] = "__MISSING__"
        return out

    m = out.merge(wal_df.drop_duplicates("order_id"), on="order_id", how="left")

    def _num(col: str, upper: float | None = None) -> pd.Series:
        if col not in m.columns:
            return pd.Series(np.nan, index=m.index, dtype="float64")
        s = pd.to_numeric(m[col], errors="coerce")
        if upper is not None:
            s = s.clip(upper=upper)
        return s

    dep_1m = _num("mom_deposit_amt_1m", 100_000_000.0)
    dep_3m = _num("mom_deposit_amt_3m", 300_000_000.0)
    dep_6m = _num("mom_deposit_amt_6m", 600_000_000.0)
    dep_q3 = _num("mom_deposit_qty_3m", 1000.0)
    dep_q6 = _num("mom_deposit_qty_6m", 2000.0)
    wdr_3m = _num("mom_withdrawal_amt_3m", 300_000_000.0)
    wdr_6m = _num("mom_withdrawal_amt_6m", 600_000_000.0)
    p2p_s3 = _num("mom_p2p_send_amt_3m", 300_000_000.0)
    p2p_s6 = _num("mom_p2p_send_amt_6m", 600_000_000.0)
    p2p_r3 = _num("mom_p2p_received_amt_3m", 300_000_000.0)
    p2p_r6 = _num("mom_p2p_received_amt_6m", 600_000_000.0)
    bill_3 = _num("mom_bill_payment_amt_3m", 100_000_000.0)
    pull_3 = _num("mom_bank_pull_amt_3m", 200_000_000.0)

    act_1m = _num("gsm_active_days_qty_1m", 31.0)
    act_3m = _num("gsm_active_days_qty_3m", 93.0)
    act_6m = _num("gsm_active_days_qty_6m", 186.0)
    raw_nrd = _num("gsm_nrd")
    # YYYYMMDD 格式入网日期下界清洗：< 19800101（含 0 占位符）一律置 np.nan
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
            "ug_mom_deposit_qty_6m": dep_q6.to_numpy(dtype=np.float64),
            "ug_mom_withdrawal_amt_3m": wdr_3m.to_numpy(dtype=np.float64),
            "ug_mom_withdrawal_amt_6m": wdr_6m.to_numpy(dtype=np.float64),
            "ug_mom_p2p_send_amt_3m": p2p_s3.to_numpy(dtype=np.float64),
            "ug_mom_p2p_send_amt_6m": p2p_s6.to_numpy(dtype=np.float64),
            "ug_mom_p2p_recv_amt_3m": p2p_r3.to_numpy(dtype=np.float64),
            "ug_mom_p2p_recv_amt_6m": p2p_r6.to_numpy(dtype=np.float64),
            "ug_mom_bill_amt_3m": bill_3.to_numpy(dtype=np.float64),
            "ug_mom_bank_pull_amt_3m": pull_3.to_numpy(dtype=np.float64),
            "ug_mom_withdraw_to_deposit_3m": (wdr_3m / dep_3m.replace(0.0, np.nan)).clip(upper=10.0).to_numpy(dtype=np.float64),
            "ug_mom_net_inflow_3m": (dep_3m + p2p_r3 - wdr_3m - p2p_s3).to_numpy(dtype=np.float64),
            "ug_mom_deposit_1m_vs_3m_avg": (dep_1m / (dep_3m / 3.0).replace(0.0, np.nan)).clip(upper=5.0).to_numpy(dtype=np.float64),
            "ug_mom_deposit_3m_vs_6m_avg": ((dep_3m / 3.0) / (dep_6m / 6.0).replace(0.0, np.nan)).clip(upper=5.0).to_numpy(dtype=np.float64),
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


def _compute_order_submission_features(
    spine: pd.DataFrame,
    ctx_df: pd.DataFrame,
    merged: pd.DataFrame,
) -> pd.DataFrame:
    """域 0：构造当笔提单与 T_settle -> T_order 实时增量特征（严格基于不可变提单参数）。"""
    sp = spine.copy()
    anchor_t = pd.to_datetime(sp["anchor_time"], errors="coerce")
    prev_settle_t = pd.to_datetime(sp["prev_settle_time"], errors="coerce") if "prev_settle_time" in sp.columns else pd.Series(pd.NaT, index=sp.index)

    apply_amt = pd.to_numeric(sp["apply_loan_amount"], errors="coerce")
    apply_fee = pd.to_numeric(sp["apply_fee_amount"], errors="coerce") if "apply_fee_amount" in sp.columns else pd.Series(np.nan, index=sp.index)
    apply_period = pd.to_numeric(sp["apply_product_period"], errors="coerce") if "apply_product_period" in sp.columns else pd.Series(np.nan, index=sp.index)
    apply_rate = pd.to_numeric(sp["apply_day_interest_rate"], errors="coerce") if "apply_day_interest_rate" in sp.columns else pd.Series(np.nan, index=sp.index)

    credit_lim = pd.to_numeric(merged["credit_last_limit"] if "credit_last_limit" in merged.columns else pd.Series(np.nan, index=merged.index), errors="coerce").replace(0.0, np.nan)
    prev_amt = pd.to_numeric(merged["prev_loan_amount"] if "prev_loan_amount" in merged.columns else pd.Series(np.nan, index=merged.index), errors="coerce").replace(0.0, np.nan)
    hist_max = pd.to_numeric(merged["hist_loan_amt_max"] if "hist_loan_amt_max" in merged.columns else pd.Series(np.nan, index=merged.index), errors="coerce").replace(0.0, np.nan)
    hist_mean = pd.to_numeric(merged["hist_loan_amt_mean"] if "hist_loan_amt_mean" in merged.columns else pd.Series(np.nan, index=merged.index), errors="coerce").replace(0.0, np.nan)
    prev_per = pd.to_numeric(merged["prev_product_period"] if "prev_product_period" in merged.columns else pd.Series(np.nan, index=merged.index), errors="coerce")
    inc = pd.to_numeric(merged["ui_monthly_income"] if "ui_monthly_income" in merged.columns else pd.Series(np.nan, index=merged.index), errors="coerce").replace(0.0, np.nan)
    mom_dep_6m = pd.to_numeric(merged["ug_mom_deposit_amt_6m"] if "ug_mom_deposit_amt_6m" in merged.columns else pd.Series(np.nan, index=merged.index), errors="coerce")
    mom_monthly_dep = (mom_dep_6m / 6.0).replace(0.0, np.nan)
    hist_avg_gap = pd.to_numeric(merged["hist_avg_reborrow_interval_hours"] if "hist_avg_reborrow_interval_hours" in merged.columns else pd.Series(np.nan, index=merged.index), errors="coerce").replace(0.0, np.nan)

    # 结清至提单间隔（小时）：物理非负且上限截断 2160h（90 天）
    hours_gap = ((anchor_t - prev_settle_t).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=2160.0)
    util_ratio = (apply_amt / credit_lim).clip(upper=5.0)

    # 收款钱包变更判定：优先比对不可变银行/钱包账号（兼容原生 SQL），缺失再回退 bank_id
    if "apply_bank_account" in sp.columns and "prev_bank_account" in sp.columns:
        cur_acc = sp["apply_bank_account"].fillna("").astype(str).str.strip()
        prv_acc = sp["prev_bank_account"].fillna("").astype(str).str.strip()
        acc_both = (cur_acc != "") & (prv_acc != "")
        bank_changed = np.where(acc_both, (cur_acc != prv_acc).astype(np.float64), np.nan)
    elif "apply_bank_id" in sp.columns and "prev_bank_id" in sp.columns:
        cur_bank = pd.to_numeric(sp["apply_bank_id"], errors="coerce")
        prv_bank = pd.to_numeric(sp["prev_bank_id"], errors="coerce")
        bank_changed = np.where(cur_bank.notna() & prv_bank.notna(), (cur_bank != prv_bank).astype(np.float64), np.nan)
    else:
        bank_changed = np.nan

    dow = anchor_t.dt.dayofweek
    out = pd.DataFrame(
        {
            "order_id": sp["order_id"].to_numpy(),
            "hours_since_last_settle": hours_gap.to_numpy(dtype=np.float64),
            "log_hours_since_last_settle": np.log1p(hours_gap).to_numpy(dtype=np.float64),
            "apply_amt_to_credit_limit_ratio": util_ratio.to_numpy(dtype=np.float64),
            "apply_is_full_utilization": np.where(util_ratio.notna(), (util_ratio >= 0.999).astype(np.float64), np.nan),
            "apply_amt_to_prev_loan_ratio": (apply_amt / prev_amt).clip(upper=20.0).to_numpy(dtype=np.float64),
            "apply_amt_to_hist_max_ratio": (apply_amt / hist_max).clip(upper=20.0).to_numpy(dtype=np.float64),
            "apply_amt_to_hist_mean_ratio": (apply_amt / hist_mean).clip(upper=20.0).to_numpy(dtype=np.float64),
            "apply_amt_surge_vs_prev": ((apply_amt - prev_amt) / prev_amt).clip(lower=-1.0, upper=10.0).to_numpy(dtype=np.float64),
            "apply_amt_to_monthly_income_ratio": (apply_amt / inc).clip(upper=20.0).to_numpy(dtype=np.float64),
            "apply_amt_to_mom_deposit_6m_ratio": (apply_amt / mom_monthly_dep).clip(upper=50.0).to_numpy(dtype=np.float64),
            "apply_fee_to_loan_ratio": (apply_fee / apply_amt.replace(0.0, np.nan)).to_numpy(dtype=np.float64),
            "apply_day_interest_rate": apply_rate.to_numpy(dtype=np.float64),
            "apply_period_diff_vs_prev": (apply_period - prev_per).to_numpy(dtype=np.float64),
            "order_hour": anchor_t.dt.hour.to_numpy(dtype=np.float64),
            "order_is_night": anchor_t.dt.hour.isin([0, 1, 2, 3, 4, 5]).astype(np.float64).to_numpy(),
            "order_dow": dow.to_numpy(dtype=np.float64),
            "order_is_weekend": dow.isin([5, 6]).astype(np.float64).to_numpy(),
            "apply_bank_changed_vs_prev": bank_changed,
            "reborrow_speed_ratio_curr_vs_hist_avg": (hours_gap / hist_avg_gap).clip(upper=20.0).to_numpy(dtype=np.float64),
            "cat_apply_bank_name": (
                sp["apply_bank_name"].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"}).to_numpy()
                if "apply_bank_name" in sp.columns
                else "__MISSING__"
            ),
        }
    )

    if not ctx_df.empty:
        c = out[["order_id"]].merge(ctx_df.drop_duplicates("order_id"), on="order_id", how="left")
        for cur_col, prv_col, feat_name in [
            ("order_ip_address", "prev_ip_address", "apply_ip_changed_vs_prev"),
            ("order_wifi_address", "prev_wifi_address", "apply_wifi_changed_vs_prev"),
            ("order_devicetoken", "prev_devicetoken", "apply_devicetoken_changed_vs_prev"),
        ]:
            if cur_col in c.columns and prv_col in c.columns:
                cur_v = c[cur_col].fillna("").astype(str).str.strip()
                prv_v = c[prv_col].fillna("").astype(str).str.strip()
                both = cur_v.ne("") & prv_v.ne("")
                out[feat_name] = np.where(both, (cur_v != prv_v).astype(np.float64), np.nan)
            else:
                out[feat_name] = np.nan

        if "order_loan_use" in c.columns:
            out["cat_order_loan_use"] = c["order_loan_use"].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"}).to_numpy()
        else:
            out["cat_order_loan_use"] = "__MISSING__"
    else:
        out["apply_ip_changed_vs_prev"] = np.nan
        out["apply_wifi_changed_vs_prev"] = np.nan
        out["apply_devicetoken_changed_vs_prev"] = np.nan
        out["cat_order_loan_use"] = "__MISSING__"

    return out


def build_ug_b_order_feature_frame(
    dataset_dir: Path,
    order_ids: set[int] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """从 PIT 域表目录构建 UG 租户 89/90/91 复贷提单准入 B 卡无状态宽表特征帧。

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

    # Step 1: 逐域计算严格无状态特征（主动跳过上线断崖域 netease/liveness/attribution）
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

    # Step 2: 基于已聚合域特征构造当笔提单与结清->提单增量特征
    order_ctx_feats = _compute_order_submission_features(spine, _load("domain_order_context"), merged)
    merged = merged.merge(order_ctx_feats, on="order_id", how="left")

    # Step 3: 注册至首笔放款等待天数（非负清洗，严格无状态行级计算）
    merged["first_loan_delay_days"] = np.maximum(
        0.0,
        pd.to_numeric(merged["user_reg_tenure_days"] if "user_reg_tenure_days" in merged.columns else pd.Series(np.nan, index=merged.index), errors="coerce")
        - pd.to_numeric(merged["hist_tenure_days"] if "hist_tenure_days" in merged.columns else pd.Series(np.nan, index=merged.index), errors="coerce"),
    )

    cat_cols = [c for c in merged.columns if str(c).startswith("cat_")]
    num_cols = [c for c in merged.columns if c != "order_id" and c not in cat_cols]
    for c in num_cols:
        merged[c] = pd.to_numeric(merged[c], errors="coerce").astype("float64")
    for c in cat_cols:
        merged[c] = merged[c].fillna("__MISSING__").astype(str)

    return merged, num_cols, cat_cols


def materialize_modeling_table(dataset_dir: Path | None = None) -> Path:
    """将全量特征、评估标签与同源对照基线合并落盘至 `modeling_table.parquet`。"""
    project_root = Path(__file__).resolve().parents[1]
    ds_dir = (dataset_dir or (project_root / "tmp" / "datasets" / "prod" / "ug_b_order")).resolve()
    spine = pd.read_parquet(ds_dir / "spine.parquet")
    spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
    spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)

    eval_path = ds_dir / "domain_eval_labels.parquet"
    if eval_path.exists():
        eval_df = pd.read_parquet(eval_path)
        extra_cols = [c for c in ("overdue_days", "fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
        if extra_cols:
            spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

    base_path = ds_dir / "domain_baseline_scores.parquet"
    if base_path.exists():
        base_df = pd.read_parquet(base_path)
        base_cols = [
            c for c in (
                "champ_b_ug_v1_prob",
                "champ_b_ug_v1_score",
                "champ_b_ug_v1_hit",
                "base_ug_adjust_v1_prob",
                "base_ug_adjust_v1_score",
            )
            if c in base_df.columns and c not in spine.columns
        ]
        if base_cols:
            spine = spine.merge(base_df[["order_id"] + base_cols], on="order_id", how="left")

    feat_df, num_cols, cat_cols = build_ug_b_order_feature_frame(ds_dir)
    dup_cols = [c for c in feat_df.columns if c in spine.columns]
    combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
    out_path = ds_dir / "modeling_table.parquet"
    combined.to_parquet(out_path, index=False)
    print(f"Materialized ug_b_order modeling_table: rows={len(combined)}, num_cols={len(num_cols)}, cat_cols={len(cat_cols)} -> {out_path}")
    return out_path


if __name__ == "__main__":
    materialize_modeling_table()
