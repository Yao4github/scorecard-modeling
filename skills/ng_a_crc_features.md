# Skill: 尼日利亚首贷 A 卡（NG A-Card）特征工程范式

## 1. 适用范围与现役基线
- 对应契约：`profiles/ng_a_card.yaml`（`order_apply.tenant_id = 9`、`order_apply.is_first = 1`）。
- 现役冠军 `a_ng_modelv2`（20 维）已覆盖的核心特征：
  - 基础账户结构：`feat_no_legal_action_rate`、`feat_closed_to_total_ratio`、`feat_performing_to_facilities_ratio`、`feat_secured_to_total_ratio`、`feat_secured_to_active_ratio`、`feat_performing_asset_to_total_ratio`、`exp_healthy_margin`
  - 逾期与额度：`crc_avg_current_balance`、`crc_max_of_days_in_arrears_cal`、`feat_arrears_days_spread`、`crc_avg_credit_limit`、`crc_total_credit_limit`、`crc_security_coverage_rate`、`crc_performing_facilities_ratio`、`crc_non_performing_facilities`
  - 集中度与稳定性：`crc_single_institution_concentration`、`exp_address_change_density`、`crc_total_address_changes`、`age`、`gender`

## 2. Tier-1 高潜力挖掘方向（基于现役表剩余 40+ 字段，零后端改动）
1. **共债查询饥渴度（Inquiry Velocity）**
   - 原生源：`rcp_crc_risk_control_features.one_month_recent_inquiries`、`six_month_recent_inquiries`、`total_inquiries`、`days_since_latest_inquiry`、`micro_inquiries_ratio`、`bank_inquiries_ratio`
   - 构造假设：近 1 个月查询占比（激增率）、单位时间查询密度、微金融 vs 银行查询剪刀差。
2. **授信压榨与余额负荷（Utilization & Overdue Pressure）**
   - 原生源：`rcp_crc_risk_control_features.total_outstanding_balance`、`total_credit_limit`、`total_amount_overdue`、`credit_usage_rate`、`overdue_amount_ratio`、`total_written_off`
   - 构造假设：逾期金额占总授信比、未偿余额/平均额度杠杆、核销额存在指示与占比。
3. **小贷多头结构（Institution Mix）**
   - 原生源：`rcp_crc_risk_control_features.micro_accounts`、`bank_accounts`、`micro_accounts_ratio`、`bank_accounts_ratio`、`total_six_mon_accounts`、`product_type_concentration`
   - 构造假设：近 6 个月新增账户占总活跃账户比、小贷账户相对银行账户比。
4. **联系方式漂移与报告命中状态（Stability & Hit Quality）**
   - 原生源：`rcp_crc_risk_control_features.mobile_contact_changes`、`days_since_last_mobile_contact_change`、`email_contact_changes`、`rcp_crc_report.report_status`、`application_viability_score`、`search_confidence_score`
   - 构造假设：近 90 天手机/地址双重变更交互、CRC 命中状态（`1` 命中 / `2` No-Hit）与评分缺失协同。

## 3. 工程红线
- 必须严格保留 `np.nan` 缺失值语义，严禁擅自用 `0` 掩盖真缺失（如 No-Hit 用户的 `days_since_latest_inquiry`）。
- 除法分母统一加平滑项或使用安全除零掩码并返回 `np.nan` / 有限值，严禁产生 `Inf`。
- 禁止引用 `rcp_crc_risk_control_features.user_label`、`user_info.score` 与 `order_apply.history_repay_count`。
