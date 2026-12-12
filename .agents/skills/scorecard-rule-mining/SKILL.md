---
name: scorecard-rule-mining
description: >-
  Use when running companion reject/rescue rule mining alongside a scorecard via
  `sc-model rule-mine`, auditing rules in `critic-check --rules-path`, or exporting
  declarative `rulebook_oot.json` / `rule_parity_golden.json` in `release-oot --rules-path`.
---

# 伴生规则挖掘与联合漏斗交付协议（`sc-model rule-mine`）

本技能定义新卡默认 Agent Loop 中 **`model-loop → rule-mine → critic-check → release-oot`** 的规则挖掘标准操作流程（纯评分卡热修时可省略 `--rules-path` 保持向后兼容）。

---

## 1. 挖掘前置检查（严禁跳过）

1. **先审计 `XYCLoan` 现役规则去重与执行顺位**：
   - 核查对应租户/场景在 `XYCLoan` 中已落地的静态规则及 `sort` 顺位，确认未重复挖掘已有强拦截，明确规则在付费三方征信（如 CRC）前还是后执行。
2. **严守表名字段点号连接与国家/锚点隔离**：
   - `RuleSpec.source_columns` 一律使用 `<表名>.<字段名>`（严禁 `_` 拼接），不得触碰当前 Profile 的 `forbidden_tables` / `forbidden_feature_columns` 及贷后回填列。
3. **核对 Profile 规则挖掘阈值（可选）**：
   - 如需调整覆盖率断崖门槛（默认 `30pp`）、最小命中样本、Lift/Bad-Rate 阈值或 Jaccard 去重阈值，在对应 `profiles/<card>.yaml` 的 `rule_mining:` 节覆写（对应 `CardProfile.rule_mining_config`）。

---

## 2. 标准执行链路（Dev-Only → Critic → Locked OOT）

### Step 1：Dev-Only 规则挖掘（严禁触碰 Locked OOT）

```bash
uv run sc-model rule-mine \
  --profile <card> \
  --meta-path <model_meta.json> \
  --dataset-dir <dataset_dir> \
  --mode both \
  [--candidates-in <custom_candidates.json>] \
  [--run-id <run_id>]
```

- 框架自动加载 `tmp/oot_vault/<card_id>_oot_indices.json` 物理剔除 OOT 样本，并在 `tmp/traces/<card_id>_trace.jsonl` 记录 `oot_accessed: false`；
- 如需融合业务/反欺诈专家假设，通过 `--candidates-in` 注入外部候选规则与三轨自动挖掘结果统一走 3 折时间稳定性与贪心 Jaccard 去重；
- 产出 `rulebook_dev.json` 与 `rule_mine_report.json`。

### Step 2：Critic 联合红旗门禁与独立审阅

```bash
uv run sc-model critic-check \
  --profile <card> \
  --meta-path <model_meta.json> \
  --run-id <run_id> \
  --dataset-dir <dataset_dir> \
  --rules-path <rulebook_dev.json>
```

- 自动追加 3 项规则确定性审计并写入 `critic_packet.json` 的 `rules_audit`：
  1. `rule_leakage_and_cliff`（禁表/禁列 + 月度非空覆盖率断崖 `> 30pp` 阻断，防范外部渠道切量断流）；
  2. `rule_fail_closed_safety`（逐列全 `NaN` 缺失注入验证，非 `is_null` 条件误触发直接 `BLOCK`）；
  3. `rule_funnel_marginal_gain`（Hard-Reject-First 联合漏斗对比纯评分卡，`non_negative_gain` 为假直接 `BLOCK`）。
- 若 verdict 为 `APPROVE_PENDING_VISUAL`，按 `.agents/skills/scorecard-critic/SKILL.md` 启动独立只读子代理完成审图与 `rules_audit` 复核，取得 `FINAL_VERDICT: APPROVE`。

### Step 3：Locked OOT 一次性联合解封与声明式投产包导出

```bash
uv run sc-model release-oot \
  --profile <card> \
  --dataset-dir <dataset_dir> \
  --version <new_ver> \
  --rules-path <rulebook_dev.json>
```

- 与评分卡共享**同一次** Locked OOT 解封，按 `PASS / CONDITIONAL / REJECT` 裁决每条规则；
- 额外导出声明式生产产物：
  - `rulebook_oot.json`（含 OOT 裁决结果与生产生效规则定义，无代码生成维护负担）；
  - `rule_parity_golden.json`（供线上 `scorecard-ng` 做跨仓一致性比对）；
  - `release_report.json` 中的 `rules_oot_summary`（干净聚合摘要，严禁混入运行期对象或自嵌套键）。

---

## 3. 真实数据集隔离 E2E 冒烟与产物校验清单

改动规则模块或首次接入新卡时，除 `pytest` 单元测试外，**必须**在隔离输出目录下跑一次真实数据集 E2E 校验并在验收后清理临时目录：

```bash
SC_MODEL_OUTPUT_ROOT=tmp/rule_mine_e2e_verify uv run sc-model rule-mine --profile <card> ...
SC_MODEL_OUTPUT_ROOT=tmp/rule_mine_e2e_verify uv run sc-model critic-check --profile <card> ... --rules-path ...
```

逐项核验落盘 JSON（禁止仅看退出码 `0`）：

1. `rule_mine_report.json`：`oot_accessed == false`、`oot_excluded_count > 0`；
2. `critic_packet.json`：`rules_audit` 下 3 项检查状态明确，关键数值（如 `non_negative_gain`、`conflict_rate`）不为 `null`，存在 `WARN/BLOCK` 时明细数组非空；
3. 若验证 `release-oot`（仅在允许解封或测试孤立 OOT 时）：`release_report.json` 中 `rules_oot_summary` 不包含 `rulebook_oot_obj` 或自嵌套的 `rules_oot_summary` 键；
4. 验收完成后删除 `tmp/rule_mine_e2e_verify`，确保正式 `tmp/` 与 `runs/` 零污染。

---

## 4. 负增益纯评分卡退出准则与基线对照列防污染

1. **允许 0 规则退出准则（严禁为凑规则强行叠加负收益规则）**：
   - 对高区分度评分卡（如 Dev `KS > 0.40`），若候选专家规则与自动规则在评分卡放行残差池内的边际坏账率仍低于评分卡截断线，导致 `rule_mine_report.json` 中 `non_negative_gain == false`（联合漏斗在 Pass 70%/75%/80%/85% 均劣于纯评分卡）：
   - 严禁带病传 `--rules-path` 进入 `release-oot`；经独立穷举核验与 Critic 复核确认后，**果断采纳纯评分卡口径发版**（`critic-check` 与 `release-oot` 均不传 `--rules-path`），并在交付报告专节如实归档 `rule-mine` 负增益审计结论。
2. **基线对照分数列防污染**：
   - 当主宽表（`modeling_table.parquet`）附带同源对比用的外部/历史基线模型分列（如 `base_ug_adjust_v1_prob`、`base_*`）时，审核 `rulebook_dev.json` 与 `rule_mine_report.json` 必须核查并人工剔除任何由 `base_*` 对照列衍生的规则（避免将其误当业务特征入规或生成错误血缘）。
