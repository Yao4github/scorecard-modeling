"""NG 租户 9 复贷提单准入拒单 B 卡（`ng_t9_b_order`）无状态 PIT 特征转换模块。

职责边界与防泄漏红线：
1. 所有特征严格以 `anchor_time = T_order`（当笔复贷提单时刻 `order_apply.create_time`）为截断锚点，
   严禁读取当笔订单的放款后/结清后/审核结果字段（如当笔 `loan_time`、`last_refund_time`、`overdue_days`、
   `machine_review_time`、`coupon_amount`）；
2. 经 `XYCLoan` 源码核实 `order_apply.coupon_amount` 会在还款环节被覆写，本模块严禁引用该字段；
3. 严格剔除 `loc_*`（早期采集开关伪信号）、纯存在性指示开关（`*_has_record` / `*_has_records` / `crc_report_status`）、
   0% 覆盖列及存在上线期采集开关偏置的 `user_liveness_log` / `face_compare_record` / `device_risk_record`；
4. 每个特征严格逐单无状态计算（零跨行缩放、零全局统计），保证 Gate 2 数值+类别双扰动哨兵 `max_diff == 0.0`；
5. 统一双端清洗与物理约束：
   - 时间差特征（`prev_hold_days`、`hours_since_last_settle` 等）强制非负 `max(0.0, ...)`；
   - `hours_since_last_settle`、`hist_*_reborrow_interval_hours`、`hours_since_last_rejected_apply` 上限截断 `2160.0` 小时；
   - `ui_monthly_income <= 0` 置 `NaN` 且上限截断 `5_000_000.0` NGN；
   - `netease_device_risk_check_result.up_time` / `lock_time` 原生单位为秒，统一 `/ 3600.0` 转小时；
   - `order_repay` 无匹配流水保持 `np.nan`，严禁默认填 `0`。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# 全量特征简体中文名称映射（用于诊断报告、特征分解释与上线契约）
FEATURE_CN_NAMES: dict[str, str] = {
    # 域 0：当笔提单与结清->提单核心增量特征
    "hours_since_last_settle": "距上次结清复借间隔(小时)",
    "apply_amt_to_credit_limit_ratio": "当笔申请占最新授信额度比",
    "apply_is_full_utilization": "当笔是否满额借款(>=99.9%)",
    "apply_amt_to_prev_loan_ratio": "当笔申请相对上笔借款倍数",
    "apply_amt_to_hist_max_ratio": "当笔申请占历史最高借款比",
    "apply_amt_to_monthly_income_ratio": "当笔申请占申报月收入比",
    "apply_period": "当笔申请借款期限(天)",
    "apply_period_diff_vs_prev": "当笔相对上笔期限变化(天)",
    "apply_fee_to_loan_ratio": "当笔申请手续费率",
    "apply_day_interest_rate": "当笔申请日利率",
    "order_hour": "当笔提单小时(0-23)",
    "order_is_night": "当笔是否凌晨提单(0-5点)",
    "order_dow": "当笔提单星期几(0-6)",
    "apply_bank_changed_vs_prev": "当笔是否更换收款银行卡",
    "apply_ip_changed_vs_prev": "当笔提单IP是否相对上笔变化",
    "apply_wifi_changed_vs_prev": "当笔提单WiFi是否相对上笔变化",
    # 域 1：历史借还、履约与未放款/被拒申请轨迹 (order_apply < T_order)
    "hist_settled_cnt": "截至提单累计已结清笔数",
    "hist_active_concurrent_cnt": "提单时刻并发在贷笔数",
    "hist_tenure_days": "首贷至提单借贷账龄(天)",
    "hist_rejected_apply_cnt": "历史未放款/被拒申请次数",
    "hist_rejected_apply_30d_cnt": "近30天未放款/被拒申请次数",
    "between_settle_order_rejected_cnt": "结清后至提单间未放款/被拒次数",
    "hours_since_last_rejected_apply": "距最近一次未放款/被拒间隔(小时)",
    "hist_apply_to_loan_ratio": "历史申请放款成功转化率",
    "prev_loan_amount": "最近结清订单合同本金",
    "prev_actual_loan_amount": "最近结清订单实放本金",
    "prev_product_period": "最近结清订单约定周期(天)",
    "prev_day_interest_rate": "最近结清订单日利率",
    "prev_hold_days": "最近结清订单实际用款天数",
    "prev_hold_to_period_ratio": "最近结清订单实际用款占合同期比",
    "prev_overdue_days_calc": "最近结清订单自然日逾期天数",
    "prev_overdue_hours": "最近结清订单精确逾期小时数",
    "prev_early_repay_days": "最近结清订单提前还款天数",
    "prev_settled_hour": "最近结清时刻小时(0-23)",
    "prev_settled_is_night": "最近结清是否在凌晨(0-5点)",
    "hist_loan_amt_max": "历史最高单笔借款本金",
    "hist_loan_amt_mean": "历史平均单笔借款本金",
    "hist_loan_amt_std": "历史借款本金标准差",
    "prev_amt_to_max_ratio": "最近结清本金占历史最高比",
    "prev_amt_to_first_ratio": "最近结清本金相对首笔放大倍数",
    "prev_amt_to_avg_ratio": "最近结清本金相对历史均值倍数",
    "prev_amt_surge_vs_avg": "最近结清本金相对历史均值增幅比",
    "first_loan_delay_days": "注册至首笔放款等待天数",
    "hist_overdue_orders_cnt": "历史累计逾期结清笔数",
    "hist_overdue_order_ratio": "历史逾期结清笔数占比",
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
    "hist_reduce_used_cnt": "历史减免结清订单次数",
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
    "repay_avg_attempts_per_settled": "历史单均还款尝试次数",
    "prev_repay_attempts_cnt": "最近结清订单还款尝试次数",
    "prev_repay_non80_cnt": "最近结清订单非成功尝试次数",
    "prev_repay_partial_77_cnt": "最近结清订单部分还款次数",
    "prev_repay_pending_71_cnt": "最近结清订单三方未回调次数",
    "repay_withhold_ratio": "历史自动代扣占比",
    "repay_extension_cnt": "历史展期关联还款次数",
    "repay_30d_total_attempts": "近30天还款尝试总次数",
    "repay_30d_non80_attempts": "近30天非成功还款尝试次数",
    "repay_distinct_pay_types": "历史使用支付方式数",
    "repay_distinct_channels": "历史使用三方支付渠道数",
    # 域 3：授信额度与定价轨迹 (rcp_product_credit <= T_order)
    "credit_record_cnt": "历史授信记录次数",
    "credit_last_limit": "最新有效授信额度",
    "credit_first_limit": "首笔初始授信额度",
    "credit_max_limit": "历史最高授信额度",
    "credit_min_limit": "历史最低授信额度",
    "credit_limit_ratio_last_to_first": "最新额度相对首笔提额倍数",
    "credit_limit_drawdown_from_max": "最新额度相对峰值回撤比例",
    "credit_last_to_prev_loan_ratio": "最新额度相对上笔借款本金倍数",
    "credit_demotion_cnt": "历史授信降额次数",
    "credit_promotion_cnt": "历史授信提额次数",
    "credit_limit_cv": "历史授信额度波动系数",
    "credit_last_day_rate": "最新授信日利率",
    "credit_last_basic_rate": "最新授信基础费率",
    "credit_zero_limit_cnt": "历史授信归零拒绝次数",
    "prev_amt_utilization_vs_last_limit": "最近借款占最新授信额度比",
    # 域 5：设备环境、换机与重装 (netease / device_log <= T_order)
    "nd_risk_level": "网易设备风险等级",
    "nd_boot_count": "设备启动次数",
    "nd_charge_state": "设备充电状态",
    "nd_mac_random": "MAC随机化标识",
    "nd_screen_bright": "设备屏幕亮度",
    "nd_check_adb": "ADB调试开启标识",
    "nd_is_fake_cam": "虚假相机风险标识",
    "nd_has_sim": "是否插入SIM卡",
    "nd_is_share_screen": "是否开启屏幕共享",
    "nd_battery_level": "设备电量百分比",
    "nd_up_time_hours": "设备本次开机时长(小时)",
    "nd_lock_time_hours": "设备锁屏累计时长(小时)",
    "nd_snapshot_age_days": "设备快照距提单锚点天数",
    "device_swap_cnt": "历史更换设备次数",
    "device_swap_per_order": "单均更换设备频次",
    "between_device_swap_cnt": "结清后至提单间换机次数",
    "days_since_last_device_swap": "距最近一次换机天数",
    "app_reinstall_cnt": "历史App重装/实例变更次数",
    "app_reinstall_per_order": "单均App重装频次",
    "between_app_reinstall_cnt": "结清后至提单间App重装次数",
    "distinct_swap_device_cnt": "重装日志关联独立设备数",
    # 域 6：跨租户共债、静态档案与归因 (<= T_order)
    "cd_apply_cnt": "跨租户历史总申请次数",
    "cd_loan_cnt": "跨租户历史总放款次数",
    "cd_distinct_tenants": "跨租户共债涉及平台数",
    "cd_active_at_anchor_cnt": "提单时刻他平台在贷笔数",
    "cd_overdue_at_anchor_cnt": "提单时刻他平台在贷逾期笔数",
    "cd_settled_cnt": "提单前他平台已结清笔数",
    "cd_apply_30d_cnt": "提单前30天跨租户申请次数",
    "cd_loan_30d_cnt": "提单前30天跨租户放款次数",
    "between_codebt_apply_cnt": "结清后至提单间他平台申请次数",
    "between_codebt_loan_cnt": "结清后至提单间他平台放款次数",
    "cd_active_loan_amt_sum": "提单时刻他平台在贷总额",
    "user_age_years": "用户年龄(岁)",
    "user_gender_code": "用户性别编码",
    "dob_gender_consistent": "KYC与BVN雷达生日性别一致度",
    "ui_monthly_income": "申报月收入",
    "ui_monthly_expenses": "申报月支出",
    "ui_expense_to_income_ratio": "申报收支比",
    "prev_amt_to_monthly_income_ratio": "最近借款占月收入比",
    "user_reg_tenure_days": "用户注册至提单锚点天数",
    "uia_has_gclid": "是否有Google广告点击ID",
    "uia_quality_score": "归因质量分",
    "uia_is_fraud_suspected": "归因疑似欺诈标记",
    "uia_decision_seconds": "安装至注册/归因耗时(秒)",
    "crc_credit_score": "最近CRC原始信用分",
    "crc_report_age_days": "最近CRC报告距提单锚点天数",
    # 离散类别特征 (In-Fold WoE 候选)
    "cat_last_repay_pay_type": "最近还款支付方式类别",
    "cat_last_repay_channel": "最近还款三方渠道类别",
    "cat_nd_network_type": "网易设备网络类型",
    "cat_nd_device_type": "网易设备类型",
    "cat_nd_phone_brand": "手机品牌",
    "cat_nd_os_version": "操作系统版本",
    "cat_ui_employment_type": "职业类型",
    "cat_ui_industry": "所属行业",
    "cat_register_channel": "注册渠道",
    "cat_af_channel": "AppsFlyer渠道",
    "cat_utm_source": "归因UTM来源",
    "cat_apply_bank_name": "当笔收款银行名称",
}


# 严格 `<表名>.<字段名>` 血缘字典
FEATURE_LINEAGE: dict[str, str] = {
    "hours_since_last_settle": "order_apply.create_time, order_apply.last_refund_time",
    "apply_amt_to_credit_limit_ratio": "order_apply.loan_amount, rcp_product_credit.credit_limit",
    "apply_is_full_utilization": "order_apply.loan_amount, rcp_product_credit.credit_limit",
    "apply_amt_to_prev_loan_ratio": "order_apply.loan_amount",
    "apply_amt_to_hist_max_ratio": "order_apply.loan_amount",
    "apply_amt_to_monthly_income_ratio": "order_apply.loan_amount, user_info.monthly_income",
    "apply_period": "order_apply.product_period",
    "apply_period_diff_vs_prev": "order_apply.product_period",
    "apply_fee_to_loan_ratio": "order_apply.fee_amount, order_apply.loan_amount",
    "apply_day_interest_rate": "order_apply.day_interest_rate",
    "order_hour": "order_apply.create_time",
    "order_is_night": "order_apply.create_time",
    "order_dow": "order_apply.create_time",
    "apply_bank_changed_vs_prev": "order_apply.bank_id",
    "apply_ip_changed_vs_prev": "order_extra.ip_address",
    "apply_wifi_changed_vs_prev": "order_extra.wifi_address",
    "hist_settled_cnt": "order_apply.last_refund_time",
    "hist_active_concurrent_cnt": "order_apply.loan_time, order_apply.last_refund_time",
    "hist_tenure_days": "order_apply.loan_time, order_apply.create_time",
    "hist_rejected_apply_cnt": "order_apply.create_time, order_apply.loan_time",
    "hist_rejected_apply_30d_cnt": "order_apply.create_time, order_apply.loan_time",
    "between_settle_order_rejected_cnt": "order_apply.create_time, order_apply.loan_time, order_apply.last_refund_time",
    "hours_since_last_rejected_apply": "order_apply.create_time, order_apply.loan_time",
    "hist_apply_to_loan_ratio": "order_apply.loan_time, order_apply.create_time",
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
    "repay_avg_attempts_per_settled": "order_repay.id, order_apply.last_refund_time",
    "prev_repay_attempts_cnt": "order_repay.order_id",
    "prev_repay_non80_cnt": "order_repay.order_id, order_repay.status",
    "prev_repay_partial_77_cnt": "order_repay.order_id, order_repay.status",
    "prev_repay_pending_71_cnt": "order_repay.order_id, order_repay.status",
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
    "credit_last_to_prev_loan_ratio": "rcp_product_credit.credit_limit, order_apply.loan_amount",
    "credit_demotion_cnt": "rcp_product_credit.credit_limit",
    "credit_promotion_cnt": "rcp_product_credit.credit_limit",
    "credit_limit_cv": "rcp_product_credit.credit_limit",
    "credit_last_day_rate": "rcp_product_credit.credit_day_rate",
    "credit_last_basic_rate": "rcp_product_credit.credit_basic_rate",
    "credit_zero_limit_cnt": "rcp_product_credit.credit_limit",
    "prev_amt_utilization_vs_last_limit": "order_apply.loan_amount, rcp_product_credit.credit_limit",
    "nd_risk_level": "netease_device_risk_check_result.risk_level",
    "nd_boot_count": "netease_device_risk_check_result.boot_count",
    "nd_charge_state": "netease_device_risk_check_result.charge_state",
    "nd_mac_random": "netease_device_risk_check_result.mac_random",
    "nd_screen_bright": "netease_device_risk_check_result.screen_bright",
    "nd_check_adb": "netease_device_risk_check_result.check_adb",
    "nd_is_fake_cam": "netease_device_risk_check_result.is_fake_cam",
    "nd_has_sim": "netease_device_risk_check_result.has_sim",
    "nd_is_share_screen": "netease_device_risk_check_result.is_share_screen",
    "nd_battery_level": "netease_device_risk_check_result.battery_level",
    "nd_up_time_hours": "netease_device_risk_check_result.up_time",
    "nd_lock_time_hours": "netease_device_risk_check_result.lock_time",
    "nd_snapshot_age_days": "netease_device_risk_check_result.create_time, order_apply.create_time",
    "device_swap_cnt": "user_device_update_log.id",
    "device_swap_per_order": "user_device_update_log.id, order_apply.last_refund_time",
    "between_device_swap_cnt": "user_device_update_log.create_time, order_apply.create_time",
    "days_since_last_device_swap": "user_device_update_log.create_time, order_apply.create_time",
    "app_reinstall_cnt": "user_app_instance_id_update_log.id",
    "app_reinstall_per_order": "user_app_instance_id_update_log.id, order_apply.last_refund_time",
    "between_app_reinstall_cnt": "user_app_instance_id_update_log.create_time, order_apply.create_time",
    "distinct_swap_device_cnt": "user_app_instance_id_update_log.device_id",
    "cd_apply_cnt": "order_apply.bvn_no",
    "cd_loan_cnt": "order_apply.bvn_no, order_apply.loan_time",
    "cd_distinct_tenants": "order_apply.tenant_id",
    "cd_active_at_anchor_cnt": "order_apply.loan_time, order_apply.last_refund_time",
    "cd_overdue_at_anchor_cnt": "order_apply.first_must_refund_time, order_apply.last_refund_time",
    "cd_settled_cnt": "order_apply.last_refund_time",
    "cd_apply_30d_cnt": "order_apply.create_time",
    "cd_loan_30d_cnt": "order_apply.loan_time",
    "between_codebt_apply_cnt": "order_apply.create_time, order_apply.last_refund_time",
    "between_codebt_loan_cnt": "order_apply.loan_time, order_apply.last_refund_time",
    "cd_active_loan_amt_sum": "order_apply.loan_amount, order_apply.last_refund_time",
    "user_age_years": "user_info.birthday, radar_bvn_info_v2.dob",
    "user_gender_code": "user_info.gender, radar_bvn_info_v2.sex",
    "dob_gender_consistent": "user_info.birthday, user_info.gender, radar_bvn_info_v2.dob, radar_bvn_info_v2.sex",
    "ui_monthly_income": "user_info.monthly_income",
    "ui_monthly_expenses": "user_info.monthly_expenses",
    "ui_expense_to_income_ratio": "user_info.monthly_expenses, user_info.monthly_income",
    "prev_amt_to_monthly_income_ratio": "order_apply.loan_amount, user_info.monthly_income",
    "user_reg_tenure_days": "user_info.create_time, order_apply.create_time",
    "uia_has_gclid": "user_install_attribution.gclid",
    "uia_quality_score": "user_install_attribution.quality_score",
    "uia_is_fraud_suspected": "user_install_attribution.is_fraud_suspected",
    "uia_decision_seconds": "user_install_attribution.decision_seconds",
    "crc_credit_score": "rcp_crc_report.credit_score",
    "crc_report_age_days": "rcp_crc_report.create_time, order_apply.create_time",
    "cat_last_repay_pay_type": "order_repay.pay_type",
    "cat_last_repay_channel": "order_repay.third_channel",
    "cat_nd_network_type": "netease_device_risk_check_result.network_type",
    "cat_nd_device_type": "netease_device_risk_check_result.device_type",
    "cat_nd_phone_brand": "netease_device_risk_check_result.phone_brand",
    "cat_nd_os_version": "netease_device_risk_check_result.os_version",
    "cat_ui_employment_type": "user_info.employment_type",
    "cat_ui_industry": "user_info.industry",
    "cat_register_channel": "user_info.register_channel",
    "cat_af_channel": "user_extra.af_channel",
    "cat_utm_source": "user_install_attribution.utm_source",
    "cat_apply_bank_name": "order_apply.bank_name",
}


def _compute_reloan_history_features(spine: pd.DataFrame, hist_df: pd.DataFrame) -> pd.DataFrame:
    """域 1：向量化聚合租户内历史放款履约与未放款/被拒申请特征（严格 < T_order）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if hist_df.empty:
        return out

    df = hist_df.copy()
    for col in ("anchor_time", "hist_create_time", "hist_loan_time", "hist_first_must_refund_time", "hist_last_refund_time"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("hist_loan_amount", "hist_actual_loan_amount", "hist_product_period", "hist_day_interest_rate", "hist_reduce_amount"):
        # domain_reloan_history.sql 受 forbidden_feature_columns 约束刻意不选 reduce_amount，需先判列存在再转换
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.merge(spine[["order_id", "prev_settle_time"]], on="order_id", how="left")
    df["prev_settle_time"] = pd.to_datetime(df["prev_settle_time"], errors="coerce")
    df = df.sort_values(["order_id", "hist_create_time", "hist_order_id"], kind="mergesort")

    # 区分已放款历史单与未放款/被拒申请单，防止未放款金额污染历史放款均值/最大值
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
            "hours_since_last_rejected_apply": (
                ((apply_grp["anchor_time"].first() - apply_grp["_unloaned_ct"].max()).dt.total_seconds() / 3600.0)
                .clip(lower=0.0, upper=2160.0)
                .to_numpy(dtype=np.float64)
            ),
        }
    )
    apply_agg["hist_apply_to_loan_ratio"] = apply_agg["hist_loaned_cnt"] / apply_agg["hist_total_apply_cnt"].replace(0.0, np.nan)

    # 仅在已放款订单上计算借还、账龄、逾期与复借间隔
    ldf = df[is_loaned].copy()
    is_settled = ldf["hist_last_refund_time"].notna()
    is_active = ~is_settled

    due_day = ldf["hist_first_must_refund_time"].dt.normalize()
    settle_day = ldf["hist_last_refund_time"].dt.normalize()
    ov_days = ((settle_day - due_day).dt.total_seconds() / 86400.0).where(is_settled)
    ov_days_pos = ov_days.clip(lower=0.0)
    ov_hours = ((ldf["hist_last_refund_time"] - ldf["hist_first_must_refund_time"]).dt.total_seconds() / 3600.0).where(is_settled)
    # 物理非负清洗实际用款天数，防范极少数时钟回拨/提前入账出现负数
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
    if "hist_reduce_amount" in ldf.columns:
        ldf["_has_reduce"] = (ldf["hist_reduce_amount"].fillna(0) > 0).astype("int8")
    else:
        ldf["_has_reduce"] = np.int8(0)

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
            "hist_reduce_used_cnt": grp["_has_reduce"].sum().to_numpy(dtype=np.float64),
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
        }
    )

    merged = (
        out.merge(apply_agg.drop(columns=["hist_total_apply_cnt", "hist_loaned_cnt"]), on="order_id", how="left")
        .merge(agg_loaned, on="order_id", how="left")
        .merge(agg_settled, on="order_id", how="left")
        .merge(recent3_ov, on="order_id", how="left")
        .merge(trend_df, on="order_id", how="left")
        .merge(prev_feats, on="order_id", how="left")
    )

    sc = merged["hist_settled_cnt"].replace(0.0, np.nan)
    merged["hist_overdue_order_ratio"] = merged["hist_overdue_orders_cnt"] / sc
    merged["hist_early_repay_ratio"] = merged["hist_early_repay_cnt"] / sc
    merged["hist_instant_repay_ratio"] = merged["hist_instant_repay_cnt"] / sc
    merged["prev_amt_to_max_ratio"] = merged["prev_loan_amount"] / merged["hist_loan_amt_max"].replace(0.0, np.nan)
    merged["prev_amt_to_first_ratio"] = merged["prev_loan_amount"] / merged["first_loan_amt"].replace(0.0, np.nan)
    merged["prev_amt_to_avg_ratio"] = merged["prev_loan_amount"] / merged["hist_loan_amt_mean"].replace(0.0, np.nan)
    merged["prev_amt_surge_vs_avg"] = (merged["prev_loan_amount"] - merged["hist_loan_amt_mean"]) / merged["hist_loan_amt_mean"].replace(0.0, np.nan)
    return merged.drop(columns=["first_loan_amt"])


def _compute_repay_behavior_features(spine: pd.DataFrame, rep_df: pd.DataFrame, settled_cnt_series: pd.Series) -> pd.DataFrame:
    """域 2：向量化聚合 order_repay 支付成功/重试/部分还款/代扣特征（严格 < T_order，无流水保留 NaN）。"""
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
    df["_is_withhold"] = (pd.to_numeric(df["repay_withhold_id"], errors="coerce").fillna(0) > 0).astype("int8")
    df["_is_ext"] = (pd.to_numeric(df["repay_extension_id"], errors="coerce").fillna(0) > 0).astype("int8")
    df["_in_30d"] = (df["repay_create_time"] >= df["anchor_time"] - pd.Timedelta(days=30)).astype("int8")
    df["_in_30d_non80"] = ((df["_in_30d"] == 1) & (df["_is_non80"] == 1)).astype("int8")
    df["_pay_type_str"] = df["repay_pay_type"].fillna("__MISSING__").astype(str)
    df["_chan_str"] = df["repay_third_channel"].fillna("__MISSING__").astype(str)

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
        }
    )

    # 若从原生 domain_repay_behavior.sql 抽数未预置 is_prev_order_repay，则自动用 spine.prev_order_id 派生回退
    if "is_prev_order_repay" in df.columns:
        prev_rep = df[df["is_prev_order_repay"] == 1]
    elif "prev_order_id" in spine.columns and "repay_order_id" in df.columns:
        df_prev = df.merge(spine[["order_id", "prev_order_id"]], on="order_id", how="left")
        prev_rep = df_prev[df_prev["repay_order_id"] == df_prev["prev_order_id"]]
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
            }
        )
        agg = agg.merge(prev_agg, on="order_id", how="left")
    else:
        for c in ("prev_repay_attempts_cnt", "prev_repay_non80_cnt", "prev_repay_partial_77_cnt", "prev_repay_pending_71_cnt"):
            agg[c] = np.nan

    res = out[["order_id"]].merge(agg, on="order_id", how="left")
    tot = res["repay_total_rows"].replace(0.0, np.nan)
    res["repay_succ_rate"] = res["repay_succ_80_cnt"] / tot
    res["repay_71_ratio"] = res["repay_pending_71_cnt"] / tot
    res["repay_77_ratio"] = res["repay_partial_77_cnt"] / tot
    res["repay_withhold_ratio"] = res["repay_withhold_cnt"] / tot
    res["repay_avg_attempts_per_settled"] = res["repay_total_rows"] / settled_cnt_series.replace(0.0, np.nan).to_numpy()
    res["cat_last_repay_pay_type"] = res["cat_last_repay_pay_type"].fillna("__MISSING__")
    res["cat_last_repay_channel"] = res["cat_last_repay_channel"].fillna("__MISSING__")
    return res.drop(columns=["repay_withhold_cnt"])


def _compute_credit_trajectory_features(spine: pd.DataFrame, pc_df: pd.DataFrame, prev_loan_amt: pd.Series) -> pd.DataFrame:
    """域 3：向量化聚合 rcp_product_credit 授信额度演变与定价轨迹（严格 <= T_order）。"""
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
    prev_la = prev_loan_amt.to_numpy(dtype=np.float64)
    prev_la_safe = np.where(prev_la > 0.0, prev_la, np.nan)
    res["credit_limit_ratio_last_to_first"] = res["credit_last_limit"] / res["credit_first_limit"].replace(0.0, np.nan)
    res["credit_limit_drawdown_from_max"] = (res["credit_max_limit"] - res["credit_last_limit"]) / res["credit_max_limit"].replace(0.0, np.nan)
    res["credit_last_to_prev_loan_ratio"] = res["credit_last_limit"] / prev_la_safe
    res["prev_amt_utilization_vs_last_limit"] = prev_la / res["credit_last_limit"].replace(0.0, np.nan)
    return res


def _compute_device_netease_features(spine: pd.DataFrame, dev_df: pd.DataFrame, settled_cnt: pd.Series) -> pd.DataFrame:
    """域 5：提取网易设备快照与换机/重装日志特征（严格遵守秒级 -> 小时 / 3600.0；禁用存在性开关）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if dev_df.empty:
        return out

    m = out.merge(dev_df.drop_duplicates("order_id"), on="order_id", how="left")
    anchor_t = pd.to_datetime(m["anchor_time"], errors="coerce")
    nd_t = pd.to_datetime(m.get("nd_create_time"), errors="coerce")
    swap_t = pd.to_datetime(m.get("last_device_swap_time"), errors="coerce")

    # 明确单位：up_time / lock_time 原生单位为秒 -> 统一除以 3600.0 转小时
    m["nd_up_time_hours"] = (pd.to_numeric(m.get("nd_up_time"), errors="coerce") / 3600.0).clip(lower=0.0)
    m["nd_lock_time_hours"] = (pd.to_numeric(m.get("nd_lock_time"), errors="coerce") / 3600.0).clip(lower=0.0)
    m["nd_snapshot_age_days"] = ((anchor_t - nd_t).dt.total_seconds() / 86400.0).clip(lower=0.0)

    for raw_c, out_c in [
        ("nd_risk_level", "nd_risk_level"),
        ("nd_boot_count", "nd_boot_count"),
        ("nd_charge_state", "nd_charge_state"),
        ("nd_mac_random", "nd_mac_random"),
        ("nd_screen_bright", "nd_screen_bright"),
        ("nd_check_adb", "nd_check_adb"),
        ("nd_is_fake_cam", "nd_is_fake_cam"),
        ("nd_has_sim", "nd_has_sim"),
        ("nd_is_share_screen", "nd_is_share_screen"),
        ("nd_battery_level", "nd_battery_level"),
    ]:
        m[out_c] = pd.to_numeric(m.get(raw_c), errors="coerce")

    sc = settled_cnt.replace(0.0, np.nan).to_numpy()
    m["device_swap_cnt"] = pd.to_numeric(m.get("device_swap_cnt"), errors="coerce").fillna(0.0)
    m["device_swap_per_order"] = m["device_swap_cnt"] / sc
    m["between_device_swap_cnt"] = pd.to_numeric(m.get("between_device_swap_cnt"), errors="coerce").fillna(0.0)
    m["days_since_last_device_swap"] = ((anchor_t - swap_t).dt.total_seconds() / 86400.0).clip(lower=0.0)
    m["app_reinstall_cnt"] = pd.to_numeric(m.get("app_reinstall_cnt"), errors="coerce").fillna(0.0)
    m["app_reinstall_per_order"] = m["app_reinstall_cnt"] / sc
    m["between_app_reinstall_cnt"] = pd.to_numeric(m.get("between_app_reinstall_cnt"), errors="coerce").fillna(0.0)
    m["distinct_swap_device_cnt"] = pd.to_numeric(m.get("distinct_swap_device_cnt"), errors="coerce").fillna(0.0)

    for raw_cat, out_cat in [
        ("nd_network_type", "cat_nd_network_type"),
        ("nd_device_type", "cat_nd_device_type"),
        ("nd_phone_brand", "cat_nd_phone_brand"),
        ("cat_nd_os_version" if "cat_nd_os_version" in m.columns else "nd_os_version", "cat_nd_os_version"),
    ]:
        if raw_cat in m.columns:
            m[out_cat] = m[raw_cat].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
        else:
            m[out_cat] = "__MISSING__"

    keep_cols = [
        "order_id",
        "nd_risk_level",
        "nd_boot_count",
        "nd_charge_state",
        "nd_mac_random",
        "nd_screen_bright",
        "nd_check_adb",
        "nd_is_fake_cam",
        "nd_has_sim",
        "nd_is_share_screen",
        "nd_battery_level",
        "nd_up_time_hours",
        "nd_lock_time_hours",
        "nd_snapshot_age_days",
        "device_swap_cnt",
        "device_swap_per_order",
        "between_device_swap_cnt",
        "days_since_last_device_swap",
        "app_reinstall_cnt",
        "app_reinstall_per_order",
        "between_app_reinstall_cnt",
        "distinct_swap_device_cnt",
        "cat_nd_network_type",
        "cat_nd_device_type",
        "cat_nd_phone_brand",
        "cat_nd_os_version",
    ]
    return m[keep_cols]


def _compute_co_debt_features(spine: pd.DataFrame, cd_df: pd.DataFrame) -> pd.DataFrame:
    """域 6a：跨租户 BVN 共债实时压力特征（含截至 T_order 及 (T_settle, T_order] 增量）。"""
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

    df = cd_df.merge(spine[["order_id", "prev_settle_time"]], on="order_id", how="left").copy()
    for col in ("anchor_time", "prev_settle_time", "hist_create_time", "hist_loan_time", "hist_first_must_refund_time", "hist_last_refund_time"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["hist_loan_amount"] = pd.to_numeric(df["hist_loan_amount"], errors="coerce").fillna(0.0)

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


def _parse_dob_series(s: pd.Series) -> pd.Series:
    """多格式日期安全解析出生日期（仅用于年龄衍生）。"""
    return pd.to_datetime(s, errors="coerce", format="mixed")


def _compute_profile_static_features(spine: pd.DataFrame, prof_df: pd.DataFrame, prev_loan_amt: pd.Series) -> pd.DataFrame:
    """域 6b：静态基础档案、归因与历史 CRC 报告元信息（禁用存在性开关）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if prof_df.empty:
        return out

    m = out.merge(prof_df.drop_duplicates("order_id"), on="order_id", how="left")
    anchor_t = pd.to_datetime(m["anchor_time"], errors="coerce")

    kyc_dob = _parse_dob_series(m.get("kyc_birthday", pd.Series(index=m.index, dtype=object)))
    bvn_dob = _parse_dob_series(m.get("bvn_dob", pd.Series(index=m.index, dtype=object)))
    eff_dob = kyc_dob.fillna(bvn_dob)
    age_y = ((anchor_t - eff_dob).dt.total_seconds() / (86400.0 * 365.25)).clip(lower=18.0, upper=90.0)

    def _norm_gender(val: Any) -> float:
        s = str(val or "").strip().lower()
        if s in ("m", "male", "1", "man"):
            return 1.0
        if s in ("f", "female", "2", "0", "woman"):
            return 0.0
        return np.nan

    kyc_g = m.get("kyc_gender", pd.Series(index=m.index, dtype=object)).map(_norm_gender)
    bvn_g = m.get("bvn_sex", pd.Series(index=m.index, dtype=object)).map(_norm_gender)
    eff_g = kyc_g.fillna(bvn_g)

    dob_match = (kyc_dob.notna() & bvn_dob.notna() & (kyc_dob.dt.date == bvn_dob.dt.date)).astype("float64")
    gen_match = (kyc_g.notna() & bvn_g.notna() & (kyc_g == bvn_g)).astype("float64")

    raw_inc = pd.to_numeric(m.get("ui_monthly_income"), errors="coerce")
    # 清洗极端异常申报月收入：<=0 置 NaN，上限截断至 5,000,000 NGN
    inc = raw_inc.where(raw_inc > 0.0).clip(upper=5_000_000.0)
    exp = pd.to_numeric(m.get("ui_monthly_expenses"), errors="coerce")
    reg_t = pd.to_datetime(m.get("user_reg_time"), errors="coerce")
    crc_t = pd.to_datetime(m.get("crc_create_time"), errors="coerce")

    res = pd.DataFrame(
        {
            "order_id": m["order_id"].to_numpy(),
            "user_age_years": age_y.to_numpy(dtype=np.float64),
            "user_gender_code": eff_g.to_numpy(dtype=np.float64),
            "dob_gender_consistent": (dob_match + gen_match).to_numpy(dtype=np.float64),
            "ui_monthly_income": inc.to_numpy(dtype=np.float64),
            "ui_monthly_expenses": exp.to_numpy(dtype=np.float64),
            "ui_expense_to_income_ratio": (exp / inc.replace(0.0, np.nan)).to_numpy(dtype=np.float64),
            "prev_amt_to_monthly_income_ratio": (prev_loan_amt.to_numpy(dtype=np.float64) / inc.replace(0.0, np.nan)).to_numpy(dtype=np.float64),
            "user_reg_tenure_days": ((anchor_t - reg_t).dt.total_seconds() / 86400.0).clip(lower=0.0).to_numpy(dtype=np.float64),
            "uia_has_gclid": pd.to_numeric(m.get("has_gclid"), errors="coerce").to_numpy(dtype=np.float64),
            "uia_quality_score": pd.to_numeric(m.get("uia_quality_score"), errors="coerce").to_numpy(dtype=np.float64),
            "uia_is_fraud_suspected": pd.to_numeric(m.get("uia_is_fraud_suspected"), errors="coerce").to_numpy(dtype=np.float64),
            "uia_decision_seconds": pd.to_numeric(m.get("uia_decision_seconds"), errors="coerce").to_numpy(dtype=np.float64),
            "crc_credit_score": pd.to_numeric(m.get("crc_credit_score"), errors="coerce").to_numpy(dtype=np.float64),
            "crc_report_age_days": ((anchor_t - crc_t).dt.total_seconds() / 86400.0).clip(lower=0.0).to_numpy(dtype=np.float64),
        }
    )

    for raw_c, out_c in [
        ("ui_employment_type", "cat_ui_employment_type"),
        ("ui_industry", "cat_ui_industry"),
        ("register_channel", "cat_register_channel"),
        ("af_channel", "cat_af_channel"),
        ("utm_source", "cat_utm_source"),
    ]:
        if raw_c in m.columns:
            res[out_c] = m[raw_c].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
        else:
            res[out_c] = "__MISSING__"

    return res


def _compute_order_submission_features(
    spine: pd.DataFrame,
    ctx_df: pd.DataFrame,
    merged: pd.DataFrame,
) -> pd.DataFrame:
    """域 0：构造当笔提单与结清->提单实时增量特征（严格基于不可变提单参数）。"""
    sp = spine.copy()
    anchor_t = pd.to_datetime(sp["anchor_time"], errors="coerce")
    prev_settle_t = pd.to_datetime(sp["prev_settle_time"], errors="coerce")

    apply_amt = pd.to_numeric(sp["apply_loan_amount"], errors="coerce")
    apply_fee = pd.to_numeric(sp["apply_fee_amount"], errors="coerce")
    apply_period = pd.to_numeric(sp["apply_product_period"], errors="coerce")
    apply_rate = pd.to_numeric(sp["apply_day_interest_rate"], errors="coerce")

    credit_lim = pd.to_numeric(merged.get("credit_last_limit"), errors="coerce").replace(0.0, np.nan)
    prev_amt = pd.to_numeric(merged.get("prev_loan_amount"), errors="coerce").replace(0.0, np.nan)
    hist_max = pd.to_numeric(merged.get("hist_loan_amt_max"), errors="coerce").replace(0.0, np.nan)
    prev_per = pd.to_numeric(merged.get("prev_product_period"), errors="coerce")
    inc = pd.to_numeric(merged.get("ui_monthly_income"), errors="coerce").replace(0.0, np.nan)

    util_ratio = apply_amt / credit_lim
    cur_bank = pd.to_numeric(sp.get("apply_bank_id"), errors="coerce")
    prv_bank = pd.to_numeric(sp.get("prev_bank_id"), errors="coerce")
    bank_changed = np.where(
        cur_bank.notna() & prv_bank.notna(),
        (cur_bank != prv_bank).astype(np.float64),
        np.nan,
    )

    out = pd.DataFrame(
        {
            "order_id": sp["order_id"].to_numpy(),
            # 物理非负且上限截断 2160h (90天)，对齐复借间隔口径
            "hours_since_last_settle": ((anchor_t - prev_settle_t).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=2160.0).to_numpy(dtype=np.float64),
            "apply_amt_to_credit_limit_ratio": util_ratio.to_numpy(dtype=np.float64),
            "apply_is_full_utilization": np.where(util_ratio.notna(), (util_ratio >= 0.999).astype(np.float64), np.nan),
            "apply_amt_to_prev_loan_ratio": (apply_amt / prev_amt).to_numpy(dtype=np.float64),
            "apply_amt_to_hist_max_ratio": (apply_amt / hist_max).to_numpy(dtype=np.float64),
            "apply_amt_to_monthly_income_ratio": (apply_amt / inc).to_numpy(dtype=np.float64),
            "apply_period": apply_period.to_numpy(dtype=np.float64),
            "apply_period_diff_vs_prev": (apply_period - prev_per).to_numpy(dtype=np.float64),
            "apply_fee_to_loan_ratio": (apply_fee / apply_amt.replace(0.0, np.nan)).to_numpy(dtype=np.float64),
            "apply_day_interest_rate": apply_rate.to_numpy(dtype=np.float64),
            "order_hour": anchor_t.dt.hour.to_numpy(dtype=np.float64),
            "order_is_night": anchor_t.dt.hour.isin([0, 1, 2, 3, 4, 5]).astype(np.float64).to_numpy(),
            "order_dow": anchor_t.dt.dayofweek.to_numpy(dtype=np.float64),
            "apply_bank_changed_vs_prev": bank_changed,
            "cat_apply_bank_name": sp["apply_bank_name"].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"}).to_numpy(),
        }
    )

    if not ctx_df.empty:
        c = out[["order_id"]].merge(ctx_df.drop_duplicates("order_id"), on="order_id", how="left")
        cur_ip = c.get("order_ip_address", pd.Series(index=c.index, dtype=object)).fillna("").astype(str).str.strip()
        prv_ip = c.get("prev_ip_address", pd.Series(index=c.index, dtype=object)).fillna("").astype(str).str.strip()
        ip_both = cur_ip.ne("") & prv_ip.ne("")
        out["apply_ip_changed_vs_prev"] = np.where(ip_both, (cur_ip != prv_ip).astype(np.float64), np.nan)

        cur_wf = c.get("order_wifi_address", pd.Series(index=c.index, dtype=object)).fillna("").astype(str).str.strip()
        prv_wf = c.get("prev_wifi_address", pd.Series(index=c.index, dtype=object)).fillna("").astype(str).str.strip()
        wf_both = cur_wf.ne("") & prv_wf.ne("")
        out["apply_wifi_changed_vs_prev"] = np.where(wf_both, (cur_wf != prv_wf).astype(np.float64), np.nan)
    else:
        out["apply_ip_changed_vs_prev"] = np.nan
        out["apply_wifi_changed_vs_prev"] = np.nan

    return out


def build_ng_t9_b_order_feature_frame(
    dataset_dir: Path,
    order_ids: set[int] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """从 PIT 域表目录构建租户 9 复贷提单准入 B 卡无状态宽表特征帧。

    Returns:
        (feat_df, numeric_cols, cat_cols) — 严格对齐 `spine.parquet` 行顺序。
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
    dev_feats = _compute_device_netease_features(
        spine,
        _load("domain_device_netease"),
        hist_feats["hist_settled_cnt"] if "hist_settled_cnt" in hist_feats.columns else pd.Series(np.nan, index=spine.index),
    )
    cd_feats = _compute_co_debt_features(spine, _load("domain_co_debt"))
    prof_feats = _compute_profile_static_features(
        spine,
        _load("domain_profile_static"),
        hist_feats["prev_loan_amount"] if "prev_loan_amount" in hist_feats.columns else pd.Series(np.nan, index=spine.index),
    )

    merged = (
        spine[["order_id"]]
        .merge(hist_feats, on="order_id", how="left")
        .merge(rep_feats, on="order_id", how="left")
        .merge(cred_feats, on="order_id", how="left")
        .merge(dev_feats, on="order_id", how="left")
        .merge(cd_feats, on="order_id", how="left")
        .merge(prof_feats, on="order_id", how="left")
    )

    order_ctx_feats = _compute_order_submission_features(spine, _load("domain_order_context"), merged)
    merged = merged.merge(order_ctx_feats, on="order_id", how="left")

    # 注册到首笔放款等待天数（严格无状态行级计算）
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


def materialize_modeling_table(dataset_dir: Path | None = None) -> Path:
    """将全量特征与标签合并落盘至 `modeling_table.parquet`。"""
    project_root = Path(__file__).resolve().parents[1]
    ds_dir = (dataset_dir or (project_root / "tmp" / "datasets" / "prod" / "ng_t9_b_order")).resolve()
    spine = pd.read_parquet(ds_dir / "spine.parquet")
    spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
    spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)

    eval_path = ds_dir / "domain_eval_labels.parquet"
    if eval_path.exists():
        eval_df = pd.read_parquet(eval_path)
        extra_cols = [c for c in ("fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
        if extra_cols:
            spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

    feat_df, num_cols, cat_cols = build_ng_t9_b_order_feature_frame(ds_dir)
    dup_cols = [c for c in feat_df.columns if c in spine.columns]
    combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
    out_path = ds_dir / "modeling_table.parquet"
    combined.to_parquet(out_path, index=False)
    print(f"Materialized modeling_table: rows={len(combined)}, num_cols={len(num_cols)}, cat_cols={len(cat_cols)} -> {out_path}")
    return out_path


if __name__ == "__main__":
    materialize_modeling_table()
