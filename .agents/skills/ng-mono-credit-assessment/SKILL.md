---
name: ng-mono-credit-assessment
description: >-
  Use when inspecting Nigeria (NG) Mono Open Banking statements on the production
  read-only replica, diagnosing bvn_match_status (MONO_EMPTY vs MATCH), or
  evaluating Mono credit limits for NG cash-loan users.
---

# NG Mono 流水核验与授信评估指南

## 1. 生产只读查询与脱敏规范

1. 通过 `load_profile("ng_mono_review")` + `resolve_db_config(profile, env="prod")` 连接生产只读从库，大表查询统一加 `/*+ MAX_EXECUTION_TIME(8000) */`，严禁任何写入/DDL。
2. 严禁输出或落盘原始 PII：密码、完整 `bvn` / `bvn_no`、手机号、银行账号、`customer_email`、真实姓名、以及未脱敏的 `user_bank_statement_transaction.narration` 原文（仅输出规则标签与汇总计数/金额）。
3. 常用表字段坑位校验：
   - `rcp_product_credit` **无 `update_time` 列**，可用列为 `id, product_id, status, credit_limit, original_achievable_credit_limit, activation_status, activation_finish_reason, activation_time, create_time`；
   - `user_bvn_bank_check` 的卡号列名为 **`user_bvn_bank_check.bank_account`**（非 `account_number`），`status IN (1, 3)` 表示校验通过；
   - `user_mono_account.auth_status = 3`（`UNLINKED`）配合 `user_mono_account.data_status = 'AVAILABLE'` 及 `user_bank_statement_task.status = 3` 时，属于 `XYCLoan` 在 `TASK_SUCCESS` 后主动调用 `asyncUnlinkAccount` 省费的**正常完成态**，不得误判为用户异常解绑。

## 2. `MONO_EMPTY` 身份核验 4 级口径

当 `user_bank_statement_task.bvn_match_status = 'MONO_EMPTY'` 且 `user_mono_account.mono_bvn_suffix` 为空时，按以下优先级核验账户归属：

1. **L1（已验卡比对）**：用 `user_mono_account.account_number`（后 10 位 NUBAN）+ `user_mono_account.bank_code` 匹配同 `user_id` 下已通过的 `user_bvn_bank_check.bank_account`（`status IN (1, 3)`）。
2. **L2（官方 BVN 户名 Token 匹配）**：仅使用 `user_mono_account.account_name` 对比 **`user_info.third_party_first_name` / `third_party_middle_name` / `third_party_sur_name`**（为空时回退 `radar_bvn_info_v2`），**严禁使用用户手填 `user_info.first_name` / `sur_name`**：
   - 转大写、去标点、剔除称谓（`MR`, `MRS`, `MISS`, `MS`, `ALHAJI`, `CHIEF`, `DR` 等）后按空格拆 Token 去重；
   - **放行**：命中 `>= 2` 个独立 Token，且 `exact_overlap == min(mono_cnt, bvn_cnt)` 或同时命中 `first_name` 与 `sur_name`（允许词序颠倒、省略 Middle Name、单字符拼写误差 `<= 1`）；
   - **拦截**：重合 `0` 或 `1` 个 Token（防范同姓亲属代授权）；
   - **灰区**：进入 L3。
3. **L3（收费外部核验）**：灰区高价值用户调用 `MonnifyHandler` BVN-Account Match 接口核验底层归属。
4. **L4（降级限额标记）**：仅靠 L2 户名兜底放行时，保留 `MONO_EMPTY_NAME_PASS` 标记并对首笔提额给保守档。

## 3. 尼日利亚“月光”客群 Mono 流水定额框架

1. **禁止以低余额/低留存率硬拒**：NG 现金贷客群普遍发薪即花、月末缺钱借款，期末余额 `< 500 NGN` 为常态，不得作为主要否决条件。
2. **重点评估 4 个维度**：
   - **收入连续性（核心）**：按 `YYYY-MM` 拆解，核查近 3–4 个自然月是否**每月稳定有有效进账**（建议准入参考：近 3 个自然月至少 `2` 个月有效入账 `>= 30,000 NGN`、总入账笔数 `>= 6`、活跃天数 `>= 15`），识别“前 2 个月零交易休眠、近期突击过账”的副卡/养流水账户；
   - **有效月流入下限**：剔除内部理财自转（OWealth/SafeBox 等）、POS 商户过账、竞品放款入账与 24h 快进快出资金后，按稳定月份的中位数或次低值（而非单月峰值）锚定首贷额度（通常 `10%–15%`）；
   - **出账与多头压力**：排查博彩出账/博彩 App（`device_app_feature.gambling_app_cnt`）、竞品借入未还（FairMoney/PalmCredit/Branch 等）及 NSF/退票；
   - **CRC 还款意愿底线**：流水只证明“还款能力”，不证明“还款意愿”。需交叉检查 `rcp_crc_risk_control_features` 存量不良与逾期（`non_performing_facilities`、`max_of_days_in_arrears_cal`、`total_amount_overdue`）及跨租户 `order_apply` 履约记录。
