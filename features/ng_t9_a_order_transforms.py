"""NG 租户 9 首贷提单审批卡（`ng_t9_a_order`）无状态 PIT 特征转换模块。

职责边界与防泄漏红线：
1. 所有特征严格以 `anchor_time = T_order`（当笔首贷提单时刻 `order_apply.create_time`）为截断锚点，
   严禁读取当笔订单放款后/还款后/机审/人工审核字段（如 `loan_time`、`last_refund_time`、`overdue_days`、
   `machine_review_time`、`personnel_review_time`、`coupon_amount`、`liveness_score`）；
2. 严禁入模 `user_info.score` / `user_info.is_scored`（防与上游授信 A 卡分数刻度耦合），
   严禁引用 `face_compare_record`（+7s 后置落库且信号平坦）、无索引 `user_bvn_bank_check` 与 `loc_*` 采集开关代理；
3. 严禁输出存在性指示开关（`*_has_record`、`crc_report_status` 等）；
4. 每个特征严格逐单无状态计算（零跨行 fit/缩放/全局统计），保证 Gate 2 数值+类别双扰动哨兵 `max_diff == 0.0`；
5. 统一物理清洗口径（离线与线上 ETL 严格对齐）：
   - 所有时间间隔与耗时强制非负 `max(0.0, ...)`；
   - `credit_to_order_hours` 上限截断 `2160.0` 小时；
   - `ui_monthly_income <= 0` 置 `NaN` 且上限截断 `5_000_000.0` NGN；
   - `netease_device_risk_check_result.up_time` / `lock_time` 原生单位为秒，统一 `/ 3600.0` 转小时；
   - `rcp_crc_risk_control_features` / `rcp_crc_report` 字符串数值列安全解析，空串/异常串统一置 `np.nan`。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features.ng_a_v2_transforms import (
    _parse_flex_date_safe,
    _parse_mem_mb,
    _parse_money_safe,
    _parse_sd_gb,
    _safe_div,
)


# 全量候选特征简体中文名称映射（用于诊断报告、特征分解释与上线契约）
FEATURE_CN_NAMES: dict[str, str] = {
    # 域 1：授信与提单行为增量 (<= T_order)
    "credit_to_order_min": "授信至提单间隔(分钟)",
    "log_credit_to_order_min": "授信至提单间隔对数",
    "credit_to_order_hours": "授信至提单间隔(小时)",
    "credit_limit": "最新有效授信额度",
    "credit_basic_rate": "授信基础费率",
    "credit_day_rate": "授信日利率",
    "credit_record_cnt": "截至提单授信记录次数",
    "apply_loan_amount": "当笔申请借款本金",
    "apply_fee_to_loan_ratio": "当笔申请手续费率",
    "apply_day_interest_rate": "当笔申请日利率",
    "order_hour": "当笔提单小时(0-23)",
    "order_hour_dist_to_midnight": "当笔提单距午夜小时距离",
    "order_is_night": "当笔是否凌晨提单(0-5点)",
    "order_dow": "当笔提单星期几(0-6)",
    "is_reapply_first_loan": "是否首申未放后再申放款(is_first=0)",
    "prior_apply_cnt": "首贷放款前历史未放款申请次数",
    "prior_apply_30d_cnt": "首贷放款前30天未放款申请次数",
    "hours_since_last_prior_apply": "距上次未放款申请间隔(小时)",
    # 域 2：活体检测交互日志与收款银行卡 (<= T_order)
    "liveness_attempt_cnt": "提单前活体检测总次数",
    "liveness_fail_cnt": "提单前活体检测失败次数",
    "liveness_cancel_cnt": "提单前活体检测取消次数",
    "liveness_fail_or_cancel_cnt": "提单前活体失败或取消总次数",
    "liveness_succ_cnt": "提单前活体检测成功次数",
    "liveness_succ_dur_sec": "最近一次活体成功耗时(秒)",
    "liveness_succ_to_order_sec": "最近活体成功至提单间隔(秒)",
    "liveness_launch_to_order_sec": "最近发起提单至正式落单间隔(秒)",
    "liveness_first_to_order_min": "首次活体启动至提单总耗时(分钟)",
    "bank_bind_cnt": "提单前绑定收款银行卡次数",
    "bank_distinct_cnt": "提单前绑定不同银行账号数",
    "bank_fail_cnt": "提单前绑卡校验失败次数",
    "bank_bind_to_order_hours": "首次绑卡至提单间隔(小时)",
    "latest_bank_to_order_hours": "最近绑卡至提单间隔(小时)",
    "latest_bank_source": "最近绑卡来源编码",
    "latest_withhold_status": "最近代扣绑定状态编码",
    # 域 3：NG CRC 征信核心特征 (< T_order)
    "crc_credit_score": "CRC特征表信用分",
    "crc_rep_credit_score": "CRC报告原始信用分",
    "crc_rep_viability_score": "CRC报告申请可行性分",
    "crc_rep_search_conf_score": "CRC报告检索置信分",
    "crc_report_age_days": "最近CRC报告距提单天数",
    "crc_application_viability_score": "CRC特征表申请可行性分",
    "crc_search_confidence_score": "CRC特征表检索置信分",
    "crc_ease_id_score": "CRC身份校验分",
    "crc_no_legal_action_accounts": "CRC无诉讼账户数",
    "crc_total_closed_accounts": "CRC已结清账户数",
    "crc_active_accounts": "CRC当前活跃账户数",
    "crc_facilities": "CRC总授信笔数",
    "crc_performing_facilities": "CRC正常履约笔数",
    "crc_non_performing_facilities": "CRC不良授信笔数",
    "crc_performing_facilities_ratio": "CRC正常履约授信占比",
    "crc_single_institution_concentration": "CRC单一机构集中度",
    "crc_max_of_days_in_arrears_cal": "CRC最大逾期天数",
    "crc_sum_of_days_in_arrears_cal": "CRC累计逾期天数",
    "crc_secured_accounts": "CRC有担保账户数",
    "crc_security_coverage_rate": "CRC担保覆盖率",
    "crc_performing_asset_count": "CRC正常资产数",
    "crc_sub_standard_asset_count": "CRC次级资产数",
    "crc_total_asset_count": "CRC总资产数",
    "crc_total_address_changes": "CRC地址变更次数",
    "crc_total_addresses": "CRC登记地址总数",
    "crc_avg_current_balance": "CRC平均当前余额",
    "crc_avg_credit_limit": "CRC平均授信额度",
    "crc_total_credit_limit": "CRC总授信额度",
    "crc_total_amount_overdue": "CRC总逾期金额",
    "crc_total_outstanding_balance": "CRC总未结清余额",
    "crc_credit_usage_rate": "CRC额度使用率",
    "crc_overdue_amount_ratio": "CRC逾期金额占比",
    "crc_total_written_off": "CRC核销账户数",
    "crc_one_month_recent_inquiries": "CRC近1个月查询次数",
    "crc_six_month_recent_inquiries": "CRC近6个月查询次数",
    "crc_total_inquiries": "CRC总查询次数",
    "crc_days_since_latest_inquiry": "CRC距最近一次查询天数",
    "crc_micro_inquiries_ratio": "CRC小贷机构查询占比",
    "crc_bank_inquiries_ratio": "CRC银行查询占比",
    "crc_micro_accounts": "CRC小贷机构账户数",
    "crc_bank_accounts": "CRC银行账户数",
    "crc_mobile_contact_changes": "CRC手机号变更次数",
    "crc_days_since_last_mobile_contact_change": "CRC距最近手机变更天数",
    "crc_days_since_birth": "CRC登记出生至今总天数",
    # 域 7：CRC 查询明细 (idx_report_id, 替代宽表断崖查询列)
    "crc_inq_cnt_1m": "CRC近1个月查询次数",
    "crc_inq_cnt_3m": "CRC近3个月查询次数",
    "crc_inq_cnt_6m": "CRC近6个月查询次数",
    "crc_inq_cnt_total": "CRC历史总查询次数",
    "crc_inq_days_since_latest": "CRC距最近查询天数(无记录为NaN)",
    "crc_inq_1m_to_3m_ratio": "CRC近1月查询占近3月比",
    "crc_inq_3m_to_6m_ratio": "CRC近3月查询占近6月比",
    "crc_inq_distinct_inst_type_cnt": "CRC查询机构类型数",
    # 域 8：CRC 24个月授信账户明细 (idx_report_id)
    "cf24_rep90d_ovd_inst_cnt": "CRC近90天上报在逾去重机构数",
    "cf24_rep90d_ovd_cnt": "CRC近90天上报在逾账户笔数",
    "cf24_rep90d_log_ovd_amt": "CRC近90天上报在逾总金额(log1p)",
    "cf24_rep90d_max_dpd": "CRC近90天上报最大逾期天数",
    "cf24_rep90d_ovd_inst_ratio": "CRC近90天在逾机构占比",
    # CRC 常用衍生比率（与 a_ng_modelv2 / ng_a_credit 同源）
    "feat_no_legal_action_rate": "CRC无诉讼账户比率",
    "feat_closed_to_total_ratio": "CRC结清账户占总资产比",
    "feat_performing_to_facilities_ratio": "CRC正常履约占授信笔数比",
    "feat_arrears_days_spread": "CRC总逾期与最大逾期差值",
    "feat_secured_to_total_ratio": "CRC担保账户占总资产比",
    "exp_healthy_margin": "CRC正常资产与不良授信净差",
    "feat_performing_asset_to_total_ratio": "CRC正常资产占总资产比",
    "feat_secured_to_active_ratio": "CRC担保账户占活跃账户比",
    "exp_address_change_density": "CRC地址变更密度",
    "crc_micro_to_total_acct_ratio": "CRC小贷账户占总资产比",
    # 域 4：网易设备风控快照、换机与重装日志 (<= T_order)
    "nd_risk_level": "网易设备风险等级",
    "nd_boot_count": "设备启动次数",
    "nd_charge_state": "设备充电状态",
    "nd_mac_random": "MAC随机化标识",
    "nd_screen_bright": "屏幕亮度值",
    "nd_check_adb": "是否开启ADB调试",
    "nd_is_fake_cam": "是否伪造摄像头",
    "nd_has_sim": "是否插入SIM卡",
    "nd_is_share_screen": "是否处于投屏状态",
    "nd_battery_level": "设备电量百分比",
    "nd_mem_total_mb": "设备总内存(MB)",
    "nd_sd_total_gb": "设备总存储(GB)",
    "nd_up_time_hours": "设备本次开机运行时长(小时)",
    "nd_log_up_hours": "设备运行时长小时(log1p)",
    "nd_is_wifi_or_unknown": "是否WiFi或未知网络(无状态)",
    "nd_lock_time_hours": "设备累计锁屏时长(小时)",
    "nd_snapshot_age_days": "设备风控快照距提单天数",
    "dev_update_cnt": "截至提单设备变更次数",
    "dev_update_7d_cnt": "近7天设备变更次数",
    "dev_swapped_after_credit": "授信后至提单前是否发生换机",
    "days_since_last_device_swap": "距最近一次换机天数",
    "app_inst_update_cnt": "截至提单App实例重装次数",
    "app_inst_7d_cnt": "近7天App实例重装次数",
    "app_inst_after_credit": "授信后至提单前是否发生App重装",
    "distinct_swap_device_cnt": "重装日志关联独立设备数",
    # 域 5：静态画像与归因 (<= T_order)
    "user_age_years": "用户年龄(岁)",
    "user_gender_code": "用户性别编码",
    "dob_gender_consistent": "KYC与BVN雷达生日性别一致度",
    "ui_monthly_income": "申报月收入(截断500万)",
    "ui_monthly_expenses": "申报月支出",
    "ui_expense_to_income_ratio": "申报收支比",
    "apply_amt_to_monthly_income_ratio": "申请金额占申报月收入比",
    "reg_to_order_hours": "注册至提单间隔(小时)",
    "reg_to_credit_hours": "注册至授信间隔(小时)",
    "uia_has_gclid": "是否有Google广告点击ID",
    "uia_quality_score": "归因质量分",
    "uia_is_fraud_suspected": "归因疑似欺诈标记",
    "uia_decision_seconds": "安装至归因耗时(秒)",
    # 域 6：跨租户 BVN 共债 (< T_order)
    "cd_apply_cnt": "跨租户历史总申请次数",
    "cd_apply_30d_cnt": "近30天跨租户申请次数",
    "cd_loan_cnt": "跨租户历史总放款次数",
    "cd_active_cnt": "提单时刻他平台在贷笔数",
    "cd_overdue_at_anchor_cnt": "提单时刻他平台在贷逾期笔数",
    "cd_settled_cnt": "提单前他平台已结清笔数",
    "cd_distinct_tenants": "跨租户共债涉及平台数",
    "cd_max_overdue_days": "跨租户历史/在贷最大逾期天数",
    "hours_since_last_cd_apply": "距最近跨租户申请间隔(小时)",
    # 离散类别特征 (In-Fold WoE 候选)
    "cat_apply_bank_name": "当笔收款银行名称",
    "cat_nd_network_type": "网易设备网络类型",
    "cat_nd_device_type": "网易设备类型",
    "cat_register_channel": "注册渠道",
    "cat_af_channel": "AppsFlyer渠道",
    "cat_utm_source": "归因UTM来源",
}


# 严格 `<表名>.<字段名>` 血缘字典
FEATURE_LINEAGE: dict[str, str] = {
    "credit_to_order_min": "rcp_product_credit.create_time, order_apply.create_time",
    "log_credit_to_order_min": "rcp_product_credit.create_time, order_apply.create_time",
    "credit_to_order_hours": "rcp_product_credit.create_time, order_apply.create_time",
    "credit_limit": "rcp_product_credit.credit_limit",
    "credit_basic_rate": "rcp_product_credit.credit_basic_rate",
    "credit_day_rate": "rcp_product_credit.credit_day_rate",
    "credit_record_cnt": "rcp_product_credit.id",
    "apply_loan_amount": "order_apply.loan_amount",
    "apply_fee_to_loan_ratio": "order_apply.fee_amount, order_apply.loan_amount",
    "apply_day_interest_rate": "order_apply.day_interest_rate",
    "order_hour": "order_apply.create_time",
    "order_hour_dist_to_midnight": "order_apply.create_time",
    "order_is_night": "order_apply.create_time",
    "order_dow": "order_apply.create_time",
    "is_reapply_first_loan": "order_apply.is_first",
    "prior_apply_cnt": "order_apply.id, order_apply.create_time",
    "prior_apply_30d_cnt": "order_apply.id, order_apply.create_time",
    "hours_since_last_prior_apply": "order_apply.create_time",
    "liveness_attempt_cnt": "user_liveness_log.id",
    "liveness_fail_cnt": "user_liveness_log.liveness_fail_time",
    "liveness_cancel_cnt": "user_liveness_log.liveness_cancel_time",
    "liveness_fail_or_cancel_cnt": "user_liveness_log.liveness_fail_time, user_liveness_log.liveness_cancel_time",
    "liveness_succ_cnt": "user_liveness_log.liveness_success_time",
    "liveness_succ_dur_sec": "user_liveness_log.liveness_start_time, user_liveness_log.liveness_success_time",
    "liveness_succ_to_order_sec": "user_liveness_log.liveness_success_time, order_apply.create_time",
    "liveness_launch_to_order_sec": "user_liveness_log.launch_order_apply_time, order_apply.create_time",
    "liveness_first_to_order_min": "user_liveness_log.liveness_start_time, order_apply.create_time",
    "bank_bind_cnt": "user_bank_info.id",
    "bank_distinct_cnt": "user_bank_info.bank_account",
    "bank_fail_cnt": "user_bank_info.fail_msg",
    "bank_bind_to_order_hours": "user_bank_info.create_time, order_apply.create_time",
    "latest_bank_to_order_hours": "user_bank_info.create_time, order_apply.create_time",
    "latest_bank_source": "user_bank_info.source",
    "latest_withhold_status": "user_bank_info.withhold_status",
    "crc_credit_score": "rcp_crc_risk_control_features.credit_score",
    "crc_rep_credit_score": "rcp_crc_report.credit_score",
    "crc_rep_viability_score": "rcp_crc_report.application_viability_score",
    "crc_rep_search_conf_score": "rcp_crc_report.search_confidence_score",
    "crc_report_age_days": "rcp_crc_report.create_time, order_apply.create_time",
    "crc_inq_cnt_1m": "rcp_crc_inquiry_history_details.inquiry_date, rcp_crc_report.create_time",
    "crc_inq_cnt_3m": "rcp_crc_inquiry_history_details.inquiry_date, rcp_crc_report.create_time",
    "crc_inq_cnt_6m": "rcp_crc_inquiry_history_details.inquiry_date, rcp_crc_report.create_time",
    "crc_inq_cnt_total": "rcp_crc_inquiry_history_details.inquiry_date, rcp_crc_report.create_time",
    "crc_inq_days_since_latest": "rcp_crc_inquiry_history_details.inquiry_date, rcp_crc_report.create_time",
    "crc_inq_1m_to_3m_ratio": "rcp_crc_inquiry_history_details.inquiry_date, rcp_crc_report.create_time",
    "crc_inq_3m_to_6m_ratio": "rcp_crc_inquiry_history_details.inquiry_date, rcp_crc_report.create_time",
    "crc_inq_distinct_inst_type_cnt": "rcp_crc_inquiry_history_details.institution_type",
    "cf24_rep90d_ovd_inst_cnt": "rcp_crc_credit_facility_history24.date_reported, rcp_crc_credit_facility_history24.amount_overdue_cal, rcp_crc_credit_facility_history24.num_of_days_in_arrears_cal, rcp_crc_credit_facility_history24.institution_name",
    "cf24_rep90d_ovd_cnt": "rcp_crc_credit_facility_history24.date_reported, rcp_crc_credit_facility_history24.amount_overdue_cal, rcp_crc_credit_facility_history24.num_of_days_in_arrears_cal",
    "cf24_rep90d_log_ovd_amt": "rcp_crc_credit_facility_history24.date_reported, rcp_crc_credit_facility_history24.amount_overdue_cal",
    "cf24_rep90d_max_dpd": "rcp_crc_credit_facility_history24.date_reported, rcp_crc_credit_facility_history24.num_of_days_in_arrears_cal",
    "cf24_rep90d_ovd_inst_ratio": "rcp_crc_credit_facility_history24.date_reported, rcp_crc_credit_facility_history24.amount_overdue_cal, rcp_crc_credit_facility_history24.num_of_days_in_arrears_cal, rcp_crc_credit_facility_history24.institution_name",
    "nd_mem_total_mb": "netease_device_risk_check_result.mem_total",
    "nd_sd_total_gb": "netease_device_risk_check_result.sd_total",
    "nd_up_time_hours": "netease_device_risk_check_result.up_time",
    "nd_log_up_hours": "netease_device_risk_check_result.up_time",
    "nd_is_wifi_or_unknown": "netease_device_risk_check_result.network_type",
    "nd_lock_time_hours": "netease_device_risk_check_result.lock_time",
    "crc_micro_to_total_acct_ratio": "rcp_crc_risk_control_features.micro_accounts, rcp_crc_risk_control_features.total_asset_count",
    "dev_update_cnt": "user_device_update_log.id",
    "dev_swapped_after_credit": "user_device_update_log.create_time, rcp_product_credit.create_time",
    "app_inst_update_cnt": "user_app_instance_id_update_log.id",
    "app_inst_after_credit": "user_app_instance_id_update_log.create_time, rcp_product_credit.create_time",
    "ui_monthly_income": "user_info.monthly_income",
    "reg_to_order_hours": "user_info.create_time, order_apply.create_time",
    "reg_to_credit_hours": "user_info.create_time, rcp_product_credit.create_time",
    "cd_apply_cnt": "order_apply.bvn_no",
    "cd_overdue_at_anchor_cnt": "order_apply.first_must_refund_time, order_apply.last_refund_time",
    "cat_apply_bank_name": "order_apply.bank_name",
}


def _safe_num(series: pd.Series | Any) -> pd.Series:
    """安全将字符串/Decimal 列转为 float64，空串与非法字符统一转 `NaN`。"""
    return pd.to_numeric(series, errors="coerce").astype("float64")


def _clean_cat(series: pd.Series | Any, default: str = "__MISSING__") -> pd.Series:
    """规范化离散类别列，保留原始文本供折内 WoE 编码。"""
    if series is None:
        return pd.Series(dtype=object)
    s = series.fillna(default).astype(str).str.strip()
    return s.replace({"": default, "None": default, "nan": default, "NULL": default})


def _compute_order_behavior_features(spine: pd.DataFrame, ob_df: pd.DataFrame) -> pd.DataFrame:
    """域 1：计算授信至提单间隔、提单时段与首贷前未放款尝试特征。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    m = spine[
        [
            "order_id",
            "anchor_time",
            "apply_loan_amount",
            "apply_fee_amount",
            "apply_day_interest_rate",
            "apply_bank_name",
            "apply_is_first",
        ]
    ].merge(ob_df.drop_duplicates("order_id"), on="order_id", how="left", suffixes=("", "_ob"))

    anchor_t = pd.to_datetime(m["anchor_time"], errors="coerce")
    credit_t = pd.to_datetime(m.get("credit_create_time"), errors="coerce")
    prior_t = pd.to_datetime(m.get("last_prior_apply_time"), errors="coerce")

    # Step 1: 授信到提单间隔（分钟/小时，物理非负，小时上限截断 2160h）
    lag_min = ((anchor_t - credit_t).dt.total_seconds() / 60.0).clip(lower=0.0)
    out["credit_to_order_min"] = lag_min.to_numpy(dtype=np.float64)
    out["log_credit_to_order_min"] = np.log1p(lag_min).to_numpy(dtype=np.float64)
    out["credit_to_order_hours"] = (lag_min / 60.0).clip(lower=0.0, upper=2160.0).to_numpy(dtype=np.float64)

    # Step 2: 授信额度与提单金额/费率参数
    out["credit_limit"] = _safe_num(m.get("credit_limit")).to_numpy(dtype=np.float64)
    out["credit_basic_rate"] = _safe_num(m.get("credit_basic_rate")).to_numpy(dtype=np.float64)
    out["credit_day_rate"] = _safe_num(m.get("credit_day_rate")).to_numpy(dtype=np.float64)
    out["credit_record_cnt"] = _safe_num(m.get("credit_record_cnt")).fillna(0.0).to_numpy(dtype=np.float64)

    apply_amt = _safe_num(m.get("apply_loan_amount"))
    apply_fee = _safe_num(m.get("apply_fee_amount"))
    out["apply_loan_amount"] = apply_amt.to_numpy(dtype=np.float64)
    out["apply_fee_to_loan_ratio"] = (apply_fee / apply_amt.replace(0.0, np.nan)).to_numpy(dtype=np.float64)
    out["apply_day_interest_rate"] = _safe_num(m.get("apply_day_interest_rate")).to_numpy(dtype=np.float64)

    # Step 3: 提单时段与历史首申被拒再申标识
    out["order_hour"] = anchor_t.dt.hour.astype("float64").to_numpy(dtype=np.float64)
    # 周期化距午夜小时距离 [0, 12]，消除 23 点与 0 点的单调断层
    out["order_hour_dist_to_midnight"] = np.minimum(out["order_hour"], 24.0 - out["order_hour"])
    out["order_is_night"] = anchor_t.dt.hour.between(0, 5).astype("float64").to_numpy(dtype=np.float64)
    out["order_dow"] = anchor_t.dt.dayofweek.astype("float64").to_numpy(dtype=np.float64)
    out["is_reapply_first_loan"] = (_safe_num(m.get("apply_is_first")) == 0.0).astype("float64").to_numpy(dtype=np.float64)

    out["prior_apply_cnt"] = _safe_num(m.get("prior_apply_cnt")).fillna(0.0).to_numpy(dtype=np.float64)
    out["prior_apply_30d_cnt"] = _safe_num(m.get("prior_apply_30d_cnt")).fillna(0.0).to_numpy(dtype=np.float64)
    out["hours_since_last_prior_apply"] = (
        ((anchor_t - prior_t).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=2160.0)
    ).to_numpy(dtype=np.float64)

    out["cat_apply_bank_name"] = _clean_cat(m.get("apply_bank_name")).to_numpy()
    return out


def _compute_liveness_bank_features(spine: pd.DataFrame, lb_df: pd.DataFrame) -> pd.DataFrame:
    """域 2：计算活体交互（字段级 PIT 截断）与收款银行卡绑定特征。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if lb_df.empty:
        return out

    m = spine[["order_id", "anchor_time"]].merge(lb_df.drop_duplicates("order_id"), on="order_id", how="left", suffixes=("", "_lb"))
    anchor_t = pd.to_datetime(m["anchor_time"], errors="coerce")

    att_cnt = _safe_num(m.get("liveness_attempt_cnt")).fillna(0.0)
    fail_cnt = _safe_num(m.get("liveness_fail_cnt")).fillna(0.0)
    cancel_cnt = _safe_num(m.get("liveness_cancel_cnt")).fillna(0.0)
    succ_cnt = _safe_num(m.get("liveness_succ_cnt")).fillna(0.0)

    out["liveness_attempt_cnt"] = att_cnt.to_numpy(dtype=np.float64)
    out["liveness_fail_cnt"] = fail_cnt.to_numpy(dtype=np.float64)
    out["liveness_cancel_cnt"] = cancel_cnt.to_numpy(dtype=np.float64)
    out["liveness_fail_or_cancel_cnt"] = (fail_cnt + cancel_cnt).to_numpy(dtype=np.float64)
    out["liveness_succ_cnt"] = succ_cnt.to_numpy(dtype=np.float64)

    # 活体成功耗时截断上限 3600s 防止跨日残留挂机极值干扰
    out["liveness_succ_dur_sec"] = (
        _safe_num(m.get("latest_succ_dur_sec")).clip(lower=0.0, upper=3600.0).to_numpy(dtype=np.float64)
    )

    first_start_t = pd.to_datetime(m.get("first_liveness_start_time"), errors="coerce")
    succ_t = pd.to_datetime(m.get("latest_liveness_succ_time"), errors="coerce")
    launch_t = pd.to_datetime(m.get("latest_launch_apply_time"), errors="coerce")

    out["liveness_succ_to_order_sec"] = (
        ((anchor_t - succ_t).dt.total_seconds()).clip(lower=0.0, upper=86400.0).to_numpy(dtype=np.float64)
    )
    out["liveness_launch_to_order_sec"] = (
        ((anchor_t - launch_t).dt.total_seconds()).clip(lower=0.0, upper=86400.0).to_numpy(dtype=np.float64)
    )
    out["liveness_first_to_order_min"] = (
        ((anchor_t - first_start_t).dt.total_seconds() / 60.0).clip(lower=0.0, upper=10080.0).to_numpy(dtype=np.float64)
    )

    # 索引化 user_bank_info 绑卡特征
    out["bank_bind_cnt"] = _safe_num(m.get("bank_bind_cnt")).fillna(0.0).to_numpy(dtype=np.float64)
    out["bank_distinct_cnt"] = _safe_num(m.get("bank_distinct_cnt")).fillna(0.0).to_numpy(dtype=np.float64)
    out["bank_fail_cnt"] = _safe_num(m.get("bank_fail_cnt")).fillna(0.0).to_numpy(dtype=np.float64)

    first_bank_t = pd.to_datetime(m.get("first_bank_bind_time"), errors="coerce")
    latest_bank_t = pd.to_datetime(m.get("latest_bank_bind_time"), errors="coerce")
    out["bank_bind_to_order_hours"] = (
        ((anchor_t - first_bank_t).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=2160.0).to_numpy(dtype=np.float64)
    )
    out["latest_bank_to_order_hours"] = (
        ((anchor_t - latest_bank_t).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=2160.0).to_numpy(dtype=np.float64)
    )
    out["latest_bank_source"] = _safe_num(m.get("latest_bank_source")).to_numpy(dtype=np.float64)
    out["latest_withhold_status"] = _safe_num(m.get("latest_withhold_status")).to_numpy(dtype=np.float64)
    return out


def _compute_crc_features(spine: pd.DataFrame, crc_df: pd.DataFrame) -> pd.DataFrame:
    """域 3：解析 NG CRC 征信特征与经典衍生比率（严格 < T_order，不含存在性开关）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if crc_df.empty:
        return out

    m = spine[["order_id", "anchor_time"]].merge(crc_df.drop_duplicates("order_id"), on="order_id", how="left", suffixes=("", "_crc"))
    anchor_t = pd.to_datetime(m["anchor_time"], errors="coerce")
    rep_t = pd.to_datetime(m.get("crc_rep_create_time"), errors="coerce")

    out["crc_rep_credit_score"] = _safe_num(m.get("crc_rep_credit_score")).to_numpy(dtype=np.float64)
    out["crc_rep_viability_score"] = _safe_num(m.get("crc_rep_viability_score")).to_numpy(dtype=np.float64)
    out["crc_rep_search_conf_score"] = _safe_num(m.get("crc_rep_search_conf_score")).to_numpy(dtype=np.float64)
    out["crc_report_age_days"] = (
        ((anchor_t - rep_t).dt.total_seconds() / 86400.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    )

    direct_map = {
        "credit_score": "crc_credit_score",
        "application_viability_score": "crc_application_viability_score",
        "search_confidence_score": "crc_search_confidence_score",
        "crc_ease_id_score": "crc_ease_id_score",
        "no_legal_action_accounts": "crc_no_legal_action_accounts",
        "total_closed_accounts": "crc_total_closed_accounts",
        "active_accounts": "crc_active_accounts",
        "facilities": "crc_facilities",
        "performing_facilities": "crc_performing_facilities",
        "non_performing_facilities": "crc_non_performing_facilities",
        "performing_facilities_ratio": "crc_performing_facilities_ratio",
        "single_institution_concentration": "crc_single_institution_concentration",
        "max_of_days_in_arrears_cal": "crc_max_of_days_in_arrears_cal",
        "sum_of_days_in_arrears_cal": "crc_sum_of_days_in_arrears_cal",
        "secured_accounts": "crc_secured_accounts",
        "security_coverage_rate": "crc_security_coverage_rate",
        "performing_asset_count": "crc_performing_asset_count",
        "sub_standard_asset_count": "crc_sub_standard_asset_count",
        "total_asset_count": "crc_total_asset_count",
        "total_address_changes": "crc_total_address_changes",
        "total_addresses": "crc_total_addresses",
        "avg_current_balance": "crc_avg_current_balance",
        "avg_credit_limit": "crc_avg_credit_limit",
        "total_credit_limit": "crc_total_credit_limit",
        "total_amount_overdue": "crc_total_amount_overdue",
        "total_outstanding_balance": "crc_total_outstanding_balance",
        "credit_usage_rate": "crc_credit_usage_rate",
        "overdue_amount_ratio": "crc_overdue_amount_ratio",
        "total_written_off": "crc_total_written_off",
        "one_month_recent_inquiries": "crc_one_month_recent_inquiries",
        "six_month_recent_inquiries": "crc_six_month_recent_inquiries",
        "total_inquiries": "crc_total_inquiries",
        "days_since_latest_inquiry": "crc_days_since_latest_inquiry",
        "micro_inquiries_ratio": "crc_micro_inquiries_ratio",
        "bank_inquiries_ratio": "crc_bank_inquiries_ratio",
        "micro_accounts": "crc_micro_accounts",
        "bank_accounts": "crc_bank_accounts",
        "mobile_contact_changes": "crc_mobile_contact_changes",
        "days_since_last_mobile_contact_change": "crc_days_since_last_mobile_contact_change",
        "days_since_birth": "crc_days_since_birth",
    }
    for src_col, dst_col in direct_map.items():
        out[dst_col] = _safe_num(m.get(src_col)).to_numpy(dtype=np.float64)

    # 衍生比率（与 a_ng_modelv2 / ng_a_credit 保持同口径，分母 <= 0 保持 NaN）
    total_assets = out["crc_total_asset_count"].replace(0.0, np.nan)
    facilities = out["crc_facilities"].replace(0.0, np.nan)
    active_acc = out["crc_active_accounts"].replace(0.0, np.nan)
    total_addr = out["crc_total_addresses"].replace(0.0, np.nan)

    out["feat_no_legal_action_rate"] = (out["crc_no_legal_action_accounts"] / total_assets).to_numpy(dtype=np.float64)
    out["feat_closed_to_total_ratio"] = (out["crc_total_closed_accounts"] / total_assets).to_numpy(dtype=np.float64)
    out["feat_performing_to_facilities_ratio"] = (out["crc_performing_facilities"] / facilities).to_numpy(dtype=np.float64)
    out["feat_arrears_days_spread"] = (
        out["crc_sum_of_days_in_arrears_cal"] - out["crc_max_of_days_in_arrears_cal"]
    ).to_numpy(dtype=np.float64)
    out["feat_secured_to_total_ratio"] = (out["crc_secured_accounts"] / total_assets).to_numpy(dtype=np.float64)
    out["exp_healthy_margin"] = (
        out["crc_performing_asset_count"] - out["crc_non_performing_facilities"]
    ).to_numpy(dtype=np.float64)
    out["feat_performing_asset_to_total_ratio"] = (out["crc_performing_asset_count"] / total_assets).to_numpy(dtype=np.float64)
    out["feat_secured_to_active_ratio"] = (out["crc_secured_accounts"] / active_acc).to_numpy(dtype=np.float64)
    out["exp_address_change_density"] = (out["crc_total_address_changes"] / total_addr).to_numpy(dtype=np.float64)
    # CRC 小贷账户占总资产比（与 ng_t9_a_credit_v2.1.0 同口径，分母 <= 0 严格保留 NaN）
    out["crc_micro_to_total_acct_ratio"] = _safe_div(out["crc_micro_accounts"], out["crc_total_asset_count"])
    return out


def _compute_crc_inq_features(spine: pd.DataFrame, inq_df: pd.DataFrame) -> pd.DataFrame:
    """域 7：基于 `rcp_crc_inquiry_history_details` 计算无断崖查询计数与间隔特征（不输出存在性开关）。

    参考 `ng_a_v2_transforms.py` 同源逻辑，严格以当笔最新 CRC 报告创建日期为回溯锚点：
    - 无有效查询日期时，`crc_inq_days_since_latest` 严格保留 `NaN`；
    - 增速比列分母非正时返回 `NaN`。
    """
    oids = spine["order_id"].to_numpy()
    n_rows = len(oids)
    inq_agg_map: dict[int, dict[str, float]] = {}

    if not inq_df.empty and "order_id" in inq_df.columns:
        # Step 1: 按 order_id 聚合有效查询日期及机构类型集合
        for oid_val, grp in inq_df.groupby("order_id", sort=False):
            rep_date = (
                _parse_flex_date_safe(grp["crc_report_create_time"].dropna().iloc[0])
                if "crc_report_create_time" in grp.columns and grp["crc_report_create_time"].notna().any()
                else None
            )
            valid_dates = []
            inst_types: set[str] = set()
            for row in grp.itertuples(index=False):
                d = _parse_flex_date_safe(getattr(row, "inquiry_date", None))
                if d is not None:
                    valid_dates.append(d)
                it = str(getattr(row, "institution_type", "") or "").strip().upper()
                if it and it not in ("NONE", "NULL", "NAN"):
                    inst_types.add(it)
            if not valid_dates:
                continue
            ref_d = rep_date or max(valid_dates)
            lags = [max(0, (ref_d - d).days) for d in valid_dates if d <= ref_d]
            if not lags:
                continue
            inq_agg_map[int(oid_val)] = {
                "c1": float(sum(1 for lg in lags if lg <= 30)),
                "c3": float(sum(1 for lg in lags if lg <= 90)),
                "c6": float(sum(1 for lg in lags if lg <= 180)),
                "ctot": float(len(lags)),
                "days_latest": float(min(lags)),
                "inst_cnt": float(len(inst_types)),
            }

    # Step 2: 对齐回 spine 顺序（严禁输出 crc_inq_has_record 等存在性指示开关）
    inq_1m = np.zeros(n_rows, dtype=np.float64)
    inq_3m = np.zeros(n_rows, dtype=np.float64)
    inq_6m = np.zeros(n_rows, dtype=np.float64)
    inq_tot = np.zeros(n_rows, dtype=np.float64)
    inq_days = np.full(n_rows, np.nan, dtype=np.float64)
    inq_inst_cnt = np.zeros(n_rows, dtype=np.float64)
    for i, oid_val in enumerate(oids.tolist()):
        info = inq_agg_map.get(int(oid_val))
        if info is not None:
            inq_1m[i] = info["c1"]
            inq_3m[i] = info["c3"]
            inq_6m[i] = info["c6"]
            inq_tot[i] = info["ctot"]
            inq_days[i] = info["days_latest"]
            inq_inst_cnt[i] = info["inst_cnt"]

    out = pd.DataFrame({"order_id": oids})
    out["crc_inq_cnt_1m"] = inq_1m
    out["crc_inq_cnt_3m"] = inq_3m
    out["crc_inq_cnt_6m"] = inq_6m
    out["crc_inq_cnt_total"] = inq_tot
    out["crc_inq_days_since_latest"] = inq_days
    out["crc_inq_1m_to_3m_ratio"] = _safe_div(inq_1m, inq_3m)
    out["crc_inq_3m_to_6m_ratio"] = _safe_div(inq_3m, inq_6m)
    out["crc_inq_distinct_inst_type_cnt"] = inq_inst_cnt
    return out


def _compute_crc_cf24_features(
    spine: pd.DataFrame,
    cf24_df: pd.DataFrame,
    crc_df: pd.DataFrame,
) -> pd.DataFrame:
    """域 8：基于 `rcp_crc_credit_facility_history24` 计算近 90 天内上报在逾多维压力特征。

    输出特征：
    - `cf24_rep90d_ovd_inst_cnt`：近 90 天上报且当前在逾的去重机构数；
    - `cf24_rep90d_ovd_cnt`：近 90 天上报且当前在逾的账户笔数；
    - `cf24_rep90d_log_ovd_amt`：近 90 天上报在逾总金额 `log1p`；
    - `cf24_rep90d_max_dpd`：近 90 天上报账户最大逾期天数；
    - `cf24_rep90d_ovd_inst_ratio`：近 90 天在逾机构数占同期上报总机构数比（无上报机构为 `NaN`）。

    缺失口径对齐 `ng_a_v2_transforms.py`：
    - 有有效 CRC 报告但明细无近期在逾命中时计数/金额/DPD 填 `0.0`（占比无分母保 `NaN`）；
    - 无 CRC 报告样本严格保持 `NaN`。
    """
    oids = spine["order_id"].to_numpy()
    n_rows = len(oids)
    out = pd.DataFrame({"order_id": oids})
    ovd_inst_cnt = np.full(n_rows, np.nan, dtype=np.float64)
    ovd_cnt = np.full(n_rows, np.nan, dtype=np.float64)
    ovd_log_amt = np.full(n_rows, np.nan, dtype=np.float64)
    ovd_max_dpd = np.full(n_rows, np.nan, dtype=np.float64)
    ovd_inst_ratio = np.full(n_rows, np.nan, dtype=np.float64)

    # Step 1: 识别具备有效 CRC 报告的 order_id 集合
    has_rep_set: set[int] = set()
    if not crc_df.empty and "order_id" in crc_df.columns:
        rep_mask = pd.Series(False, index=crc_df.index)
        if "crc_rep_create_time" in crc_df.columns:
            rep_mask = rep_mask | crc_df["crc_rep_create_time"].notna()
        if "credit_score" in crc_df.columns:
            rep_mask = rep_mask | crc_df["credit_score"].notna()
        has_rep_set = {int(v) for v in crc_df.loc[rep_mask, "order_id"].dropna().tolist()}

    # Step 2: 逐单统计报告前 90 天内上报且当前存在逾期金额或逾期天数的多维指标
    cf24_map: dict[int, tuple[float, float, float, float, float]] = {}
    if not cf24_df.empty and "order_id" in cf24_df.columns:
        for oid_val, grp in cf24_df.groupby("order_id", sort=False):
            ref_d = (
                _parse_flex_date_safe(grp["crc_report_create_time"].dropna().iloc[0])
                if "crc_report_create_time" in grp.columns and grp["crc_report_create_time"].notna().any()
                else None
            )
            if ref_d is None:
                continue
            ovd_insts: set[str] = set()
            rep_insts: set[str] = set()
            c_ovd = 0.0
            sum_amt = 0.0
            max_dpd = 0.0
            for row in grp.itertuples(index=False):
                rep_d = _parse_flex_date_safe(getattr(row, "date_reported", None))
                if rep_d is None or rep_d > ref_d or (ref_d - rep_d).days > 90:
                    continue
                inst = str(getattr(row, "institution_name", "") or "").strip().upper()
                valid_inst = inst if inst and inst not in ("NONE", "NULL", "NAN") else ""
                if valid_inst:
                    rep_insts.add(valid_inst)
                ovd_amt = max(0.0, _parse_money_safe(getattr(row, "amount_overdue_cal", None)))
                dpd_val = max(0.0, _parse_money_safe(getattr(row, "num_of_days_in_arrears_cal", None)))
                if ovd_amt > 0.0 or dpd_val > 0.0:
                    c_ovd += 1.0
                    sum_amt += ovd_amt
                    if dpd_val > max_dpd:
                        max_dpd = dpd_val
                    if valid_inst:
                        ovd_insts.add(valid_inst)
            ratio = (float(len(ovd_insts)) / float(len(rep_insts))) if len(rep_insts) > 0 else np.nan
            cf24_map[int(oid_val)] = (
                float(len(ovd_insts)),
                c_ovd,
                float(np.log1p(sum_amt)),
                max_dpd,
                ratio,
            )

    # Step 3: 对齐回 spine（有报告无命中填 0.0；占比无分母与无报告严格保持 NaN）
    for i, oid_val in enumerate(oids.tolist()):
        k = int(oid_val)
        if k in cf24_map:
            ovd_inst_cnt[i], ovd_cnt[i], ovd_log_amt[i], ovd_max_dpd[i], ovd_inst_ratio[i] = cf24_map[k]
        elif k in has_rep_set:
            ovd_inst_cnt[i] = 0.0
            ovd_cnt[i] = 0.0
            ovd_log_amt[i] = 0.0
            ovd_max_dpd[i] = 0.0

    out["cf24_rep90d_ovd_inst_cnt"] = ovd_inst_cnt
    out["cf24_rep90d_ovd_cnt"] = ovd_cnt
    out["cf24_rep90d_log_ovd_amt"] = ovd_log_amt
    out["cf24_rep90d_max_dpd"] = ovd_max_dpd
    out["cf24_rep90d_ovd_inst_ratio"] = ovd_inst_ratio
    return out


def _compute_device_netease_features(
    spine: pd.DataFrame,
    dev_df: pd.DataFrame,
    credit_create_time: pd.Series,
) -> pd.DataFrame:
    """域 4：网易设备快照与授信后换机/重装风险特征（秒 -> 小时 / 3600.0）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if dev_df.empty:
        return out

    m = spine[["order_id", "anchor_time"]].merge(dev_df.drop_duplicates("order_id"), on="order_id", how="left", suffixes=("", "_dev"))
    anchor_t = pd.to_datetime(m["anchor_time"], errors="coerce")
    nd_t = pd.to_datetime(m.get("nd_create_time"), errors="coerce")
    swap_t = pd.to_datetime(m.get("last_device_swap_time"), errors="coerce")
    app_t = pd.to_datetime(m.get("last_app_inst_time"), errors="coerce")
    cred_t = pd.to_datetime(credit_create_time, errors="coerce")

    out["nd_up_time_hours"] = (_safe_num(m.get("nd_up_time")) / 3600.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    # 运行时长 log1p（非负有效值取对数，负数或缺失保持 NaN）
    up_h = out["nd_up_time_hours"].to_numpy(dtype=np.float64)
    log_up = np.full(len(up_h), np.nan, dtype=np.float64)
    valid_up = np.isfinite(up_h) & (up_h >= 0.0)
    log_up[valid_up] = np.log1p(up_h[valid_up])
    out["nd_log_up_hours"] = log_up
    out["nd_lock_time_hours"] = (_safe_num(m.get("nd_lock_time")) / 3600.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    out["nd_snapshot_age_days"] = ((anchor_t - nd_t).dt.total_seconds() / 86400.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    # 物理单位严格换算：mem_total 原生 Bytes -> MB；sd_total 原生 KB -> GB
    if "nd_mem_total" in m.columns:
        out["nd_mem_total_mb"] = m["nd_mem_total"].map(_parse_mem_mb).to_numpy(dtype=np.float64)
    else:
        out["nd_mem_total_mb"] = np.nan
    if "nd_sd_total" in m.columns:
        out["nd_sd_total_gb"] = m["nd_sd_total"].map(_parse_sd_gb).to_numpy(dtype=np.float64)
    else:
        out["nd_sd_total_gb"] = np.nan

    for col in (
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
    ):
        out[col] = _safe_num(m.get(col)).to_numpy(dtype=np.float64)

    out["dev_update_cnt"] = _safe_num(m.get("dev_update_cnt")).fillna(0.0).to_numpy(dtype=np.float64)
    out["dev_update_7d_cnt"] = _safe_num(m.get("dev_update_7d_cnt")).fillna(0.0).to_numpy(dtype=np.float64)
    out["dev_swapped_after_credit"] = (
        (swap_t.notna() & cred_t.notna() & (swap_t > cred_t)).astype("float64").to_numpy(dtype=np.float64)
    )
    out["days_since_last_device_swap"] = (
        ((anchor_t - swap_t).dt.total_seconds() / 86400.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    )

    out["app_inst_update_cnt"] = _safe_num(m.get("app_inst_update_cnt")).fillna(0.0).to_numpy(dtype=np.float64)
    out["app_inst_7d_cnt"] = _safe_num(m.get("app_inst_7d_cnt")).fillna(0.0).to_numpy(dtype=np.float64)
    out["app_inst_after_credit"] = (
        (app_t.notna() & cred_t.notna() & (app_t > cred_t)).astype("float64").to_numpy(dtype=np.float64)
    )
    out["distinct_swap_device_cnt"] = _safe_num(m.get("distinct_swap_device_cnt")).fillna(0.0).to_numpy(dtype=np.float64)

    out["cat_nd_network_type"] = _clean_cat(m.get("nd_network_type")).to_numpy()
    # 无状态二值化网络类型（对齐 ng_t9_a_credit_v2.1.0，零 WoE 字典依赖）
    out["nd_is_wifi_or_unknown"] = (
        pd.Series(out["cat_nd_network_type"]).isin(["1", "1.0", "__MISSING__", "-1", "-1.0"]).astype("float64").to_numpy()
    )
    out["cat_nd_device_type"] = _clean_cat(m.get("nd_device_type")).to_numpy()
    return out


def _compute_profile_static_features(
    spine: pd.DataFrame,
    prof_df: pd.DataFrame,
    credit_create_time: pd.Series,
) -> pd.DataFrame:
    """域 5：提取静态基础档案、注册至授信/提单时长与归因特征。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    if prof_df.empty:
        return out

    m = spine[["order_id", "anchor_time", "apply_loan_amount"]].merge(
        prof_df.drop_duplicates("order_id"), on="order_id", how="left", suffixes=("", "_prof")
    )
    anchor_t = pd.to_datetime(m["anchor_time"], errors="coerce")
    reg_t = pd.to_datetime(m.get("user_reg_time"), errors="coerce")
    cred_t = pd.to_datetime(credit_create_time, errors="coerce")

    kyc_dob = pd.to_datetime(m.get("kyc_birthday"), errors="coerce", format="mixed")
    bvn_dob = pd.to_datetime(m.get("bvn_dob"), errors="coerce", format="mixed")
    dob_use = kyc_dob.fillna(bvn_dob)
    age = ((anchor_t - dob_use).dt.days / 365.25).where(dob_use.notna(), np.nan)
    age = age.where((age >= 18.0) & (age <= 80.0), np.nan)
    out["user_age_years"] = age.to_numpy(dtype=np.float64)

    # 性别编码兼容数字与文本
    gender_raw = m.get("kyc_gender")
    gender_s = gender_raw.astype(str).str.strip().str.upper() if gender_raw is not None else pd.Series("", index=m.index)
    gender_code = np.where(
        gender_s.isin(["1", "M", "MALE"]),
        1.0,
        np.where(gender_s.isin(["2", "0", "F", "FEMALE"]), 0.0, np.nan),
    )
    out["user_gender_code"] = gender_code

    bvn_sex = m.get("bvn_sex").astype(str).str.strip().str.upper() if m.get("bvn_sex") is not None else pd.Series("", index=m.index)
    bvn_gender_code = np.where(
        bvn_sex.isin(["1", "M", "MALE"]),
        1.0,
        np.where(bvn_sex.isin(["2", "0", "F", "FEMALE"]), 0.0, np.nan),
    )
    dob_match = np.where(kyc_dob.notna() & bvn_dob.notna(), (kyc_dob.dt.date == bvn_dob.dt.date).astype(float), np.nan)
    sex_match = np.where(
        ~np.isnan(gender_code) & ~np.isnan(bvn_gender_code),
        (gender_code == bvn_gender_code).astype(float),
        np.nan,
    )
    # 避免两侧全 NaN 时触发 RuntimeWarning: Mean of empty slice
    both_mat = np.vstack([dob_match, sex_match])
    valid_cnt = np.sum(~np.isnan(both_mat), axis=0)
    sum_mat = np.nansum(both_mat, axis=0)
    out["dob_gender_consistent"] = np.where(valid_cnt > 0, sum_mat / np.maximum(valid_cnt, 1), np.nan)

    # 收入截断与申请收入比
    inc = _safe_num(m.get("ui_monthly_income"))
    inc = inc.where(inc > 0.0, np.nan).clip(upper=5_000_000.0)
    exp = _safe_num(m.get("ui_monthly_expenses")).where(lambda s: s >= 0.0, np.nan).clip(upper=5_000_000.0)
    out["ui_monthly_income"] = inc.to_numpy(dtype=np.float64)
    out["ui_monthly_expenses"] = exp.to_numpy(dtype=np.float64)
    out["ui_expense_to_income_ratio"] = (exp / inc).clip(lower=0.0, upper=10.0).to_numpy(dtype=np.float64)
    out["apply_amt_to_monthly_income_ratio"] = (
        _safe_num(m.get("apply_loan_amount")) / inc
    ).clip(lower=0.0, upper=10.0).to_numpy(dtype=np.float64)

    out["reg_to_order_hours"] = (
        ((anchor_t - reg_t).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=2160.0).to_numpy(dtype=np.float64)
    )
    out["reg_to_credit_hours"] = (
        ((cred_t - reg_t).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=2160.0).to_numpy(dtype=np.float64)
    )

    out["uia_has_gclid"] = _safe_num(m.get("has_gclid")).fillna(0.0).to_numpy(dtype=np.float64)
    out["uia_quality_score"] = _safe_num(m.get("uia_quality_score")).to_numpy(dtype=np.float64)
    out["uia_is_fraud_suspected"] = _safe_num(m.get("uia_is_fraud_suspected")).to_numpy(dtype=np.float64)
    out["uia_decision_seconds"] = _safe_num(m.get("uia_decision_seconds")).clip(lower=0.0).to_numpy(dtype=np.float64)

    # 已永久移除存在 96.74% 贷后回填泄漏的 user_info.employment_type / user_info.industry 类别提取
    for raw_c, dst_c in [
        ("register_channel", "cat_register_channel"),
        ("af_channel", "cat_af_channel"),
        ("utm_source", "cat_utm_source"),
    ]:
        out[dst_c] = _clean_cat(m.get(raw_c)).to_numpy()
    return out


def _compute_co_debt_features(spine: pd.DataFrame, cd_df: pd.DataFrame) -> pd.DataFrame:
    """域 6：跨租户 BVN 共债压力特征（1:1 聚合表直转）。"""
    out = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})
    zero_cols = [
        "cd_apply_cnt",
        "cd_apply_30d_cnt",
        "cd_loan_cnt",
        "cd_active_cnt",
        "cd_overdue_at_anchor_cnt",
        "cd_settled_cnt",
        "cd_distinct_tenants",
    ]
    if cd_df.empty:
        for c in zero_cols:
            out[c] = 0.0
        out["cd_max_overdue_days"] = np.nan
        out["hours_since_last_cd_apply"] = np.nan
        return out

    m = spine[["order_id", "anchor_time"]].merge(cd_df.drop_duplicates("order_id"), on="order_id", how="left", suffixes=("", "_cd"))
    anchor_t = pd.to_datetime(m["anchor_time"], errors="coerce")
    last_cd_t = pd.to_datetime(m.get("cd_last_apply_time"), errors="coerce")

    for c in zero_cols:
        out[c] = _safe_num(m.get(c)).fillna(0.0).to_numpy(dtype=np.float64)
    out["cd_max_overdue_days"] = _safe_num(m.get("cd_max_overdue_days")).clip(lower=0.0).to_numpy(dtype=np.float64)
    out["hours_since_last_cd_apply"] = (
        ((anchor_t - last_cd_t).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=2160.0).to_numpy(dtype=np.float64)
    )
    return out


def build_ng_t9_a_order_feature_frame(
    dataset_dir: Path,
    order_ids: list[Any] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """无状态构建 NG 租户 9 首贷提单审批卡全量特征矩阵。

    Args:
        dataset_dir: 多域 Parquet 数据集目录（含 `spine.parquet` 及各 `domain_*.parquet`）。
        order_ids: 可选子集订单 ID 列表（用于 Gate 2 扰动哨兵与局部抽样）。

    Returns:
        `(merged_df, numeric_cols, categorical_cols)`，按 `spine` 排序对齐且含 `order_id`。
    """
    ds_dir = Path(dataset_dir)
    spine = pd.read_parquet(ds_dir / "spine.parquet")
    spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
    spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)
    if order_ids is not None:
        oid_set = set(order_ids)
        spine = spine[spine["order_id"].isin(oid_set)].reset_index(drop=True)

    oid_filter = set(spine["order_id"].tolist())

    def _load(name: str) -> pd.DataFrame:
        p = ds_dir / f"{name}.parquet"
        if not p.exists():
            return pd.DataFrame(columns=["order_id"])
        df = pd.read_parquet(p)
        if "order_id" in df.columns and order_ids is not None:
            df = df[df["order_id"].isin(oid_filter)].copy()
        return df

    ob_raw = _load("domain_order_behavior")
    ob_feats = _compute_order_behavior_features(spine, ob_raw)

    # 提取 credit_create_time 与 spine 行对齐，供设备与注册间隔计算
    cred_aligned = spine[["order_id"]].merge(
        ob_raw[["order_id", "credit_create_time"]].drop_duplicates("order_id")
        if not ob_raw.empty and "credit_create_time" in ob_raw.columns
        else pd.DataFrame({"order_id": spine["order_id"], "credit_create_time": pd.NaT}),
        on="order_id",
        how="left",
    )["credit_create_time"]

    lb_feats = _compute_liveness_bank_features(spine, _load("domain_liveness_bank"))
    crc_raw = _load("domain_crc")
    crc_feats = _compute_crc_features(spine, crc_raw)
    crc_inq_feats = _compute_crc_inq_features(spine, _load("domain_crc_inq"))
    crc_cf24_feats = _compute_crc_cf24_features(spine, _load("domain_crc_cf24"), crc_raw)
    dev_feats = _compute_device_netease_features(spine, _load("domain_device_netease"), cred_aligned)
    prof_feats = _compute_profile_static_features(spine, _load("domain_profile_static"), cred_aligned)
    cd_feats = _compute_co_debt_features(spine, _load("domain_co_debt"))

    merged = (
        spine[["order_id"]]
        .merge(ob_feats, on="order_id", how="left")
        .merge(lb_feats, on="order_id", how="left")
        .merge(crc_feats, on="order_id", how="left")
        .merge(crc_inq_feats, on="order_id", how="left")
        .merge(crc_cf24_feats, on="order_id", how="left")
        .merge(dev_feats, on="order_id", how="left")
        .merge(prof_feats, on="order_id", how="left")
        .merge(cd_feats, on="order_id", how="left")
    )

    cat_cols = [c for c in merged.columns if str(c).startswith("cat_")]
    num_cols = [c for c in merged.columns if c != "order_id" and c not in cat_cols]
    for c in num_cols:
        merged[c] = pd.to_numeric(merged[c], errors="coerce").astype("float64")
    for c in cat_cols:
        merged[c] = merged[c].fillna("__MISSING__").astype(str)

    return merged, num_cols, cat_cols


def materialize_modeling_table(dataset_dir: Path | None = None) -> Path:
    """将全量特征与评估标签合并落盘至 `modeling_table.parquet`。"""
    project_root = Path(__file__).resolve().parents[1]
    ds_dir = (dataset_dir or (project_root / "tmp" / "datasets" / "prod" / "ng_t9_a_order")).resolve()
    spine = pd.read_parquet(ds_dir / "spine.parquet")
    spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
    spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)

    eval_path = ds_dir / "domain_eval_labels.parquet"
    if eval_path.exists():
        eval_df = pd.read_parquet(eval_path)
        extra_cols = [c for c in ("fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
        if extra_cols:
            spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

    feat_df, num_cols, cat_cols = build_ng_t9_a_order_feature_frame(ds_dir)
    dup_cols = [c for c in feat_df.columns if c in spine.columns]
    combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
    out_path = ds_dir / "modeling_table.parquet"
    combined.to_parquet(out_path, index=False)
    print(f"Materialized modeling_table: rows={len(combined)}, num_cols={len(num_cols)}, cat_cols={len(cat_cols)} -> {out_path}")
    return out_path


if __name__ == "__main__":
    materialize_modeling_table()
