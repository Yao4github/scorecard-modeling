# `scorecard-modeling` 离线评分卡建模工作台规范

本工程是独立于在线推理服务（`../scorecard-ng/`）的离线评分卡建模工作台，**零 LLM SDK 依赖**，采用 **Loop Engineering 四层护栏 + 分阶段三环（Feature Loop / Modeling Loop / Monitoring Loop）** 架构，由外部 Coding Agent（Maker / Critic 分离）通过标准 CLI 驱动执行。

---

## 1. 工程定位与硬性红线

1. **零 LLM SDK 约束**：`pyproject.toml` 严禁引入任何 LLM API SDK；推理大脑由宿主 Agent 担任，本工程仅提供确定性数据管道、护栏门禁、评估裁判、诊断绘图与产物打包。
2. **表名与字段名连接规范**：所有文档、SQL、YAML 契约与特征注册表中引用数据库表和字段时，必须统一使用 **`.`** 连接（`<表名>.<字段名>`，如 `order_apply.create_time`、`rcp_crc_risk_control_features.credit_usage_rate`），严禁将 `.` 替换为 `_`。
3. **跨国与卡种物理隔离**：
   - **NG（尼日利亚）**：`NGN` / `BVN` / `rcp_crc_*` / `user_mono_account` / `user_bank_statement_transaction` / `order_apply.tenant_id in (8, 9, 200)`；严禁引用 `radar_dt_phill_customer.*`、`user_wallet_account.*`、`risk_all_result_kyc.*`。
   - **UG（乌干达）**：`UGX` / `NIN` / `radar_dt_phill_customer` / `user_wallet_account` / `order_apply.tenant_id in (85, 89, 90, 91, 92)`；严禁引用 `rcp_crc_*`、`rcp_fcr_*`、`user_mono_account.*`、`order_apply.bvn_no`。
   - **双锚点隔离（Anchor Gate）**：`credit_granting`（`ng_a_card` / `ug_a_card`）严禁引用 `user_liveness_log.*`、`face_compare_record.*`、`order_apply.liveness_score` 及 `ORDER_SUCCESS`；仅 `order_approval`（`ng_order_card`）可用。
4. **统一目标极性（严禁符号反转）**：
   - 所有在本工作台新建的模型统一锁定 **`target_polarity: "bad_is_1"`**（`y = 1` 表示违约坏客 `DPD >= 7`）；
   - 现役冠军 `a_ng_modelv2` 为历史 `good_is_1`（`y = 1` 表示正常好客），评估对比时由 Oracle 自动取 `p_bad = 1.0 - p_good`，严禁与新模型极性混算。
   - 调用 `a_ng_modelv2`（`../scorecard-ng/app/algorithm/a_ng_modelv2/model_meta.json`）推理前，必须按其特征契约完成 `crc_*` 前缀及 `feat_*`/`exp_*` 衍生特征对齐并断言非空特征数 `> 0`，严禁直接传入 `rcp_crc_risk_control_features` 裸列名（否则全 `NaN` 将静默输出常数 `p_bad = 0.78478` / PDO `506.7`）。
5. **两级特征开发分层**：
   - **Tier-1（优先自动循环）**：仅依赖现役 `rcp_crc_risk_control_features` / `rcp_crc_report` / `user_info` 已落库列，可在 Python `etl.py` 内存实时计算的特征（零后端改动直发）；
   - **Tier-2（审批队列）**：需改动 `XYCLoan` Java ETL 或新增库表字段的底层特征，仅登记需求不阻塞 Tier-1 循环。
6. **只读保护与临时目录**：对 `../scorecard-ng/` 仅做只读引用（一致性门禁加载 `PurePythonTreePredictor` 与冠军 `model_meta.json`）；临时脚本、样本 Parquet 与诊断图一律放入 `./tmp/`，严禁使用内联 `python -c`。
7. **产物目录租户前缀隔离**：所有运行时模型结果目录（`tmp/{artifacts,diagnostics,eda,release}/`）必须通过 `CardProfile.scoped_dir_name(...)` 统一注入租户 ID 前缀（单租户 `t9_*`、多租户 `t8_9_200_*` / `t85_89_90_91_92_*`），严禁裸目录跨租户混存。
8. **测试与自检输出零污染**：`pytest` 通过 `tests/conftest.py` 设置 `SC_MODEL_OUTPUT_ROOT` 全程隔离至 `tmp_path`；独立 `sc-model score-harness` 输出隔离至 `tmp/harness_runs/`；严禁把合成测试数据写入正式 `tmp/` 或 `runs/`。
9. **模型进展与 A/B 台账索引**：全量模型版本演进、Locked OOT 指标、Shadow/Canary 灰度与线上监控进展统一记录于 [model-progress-and-ab-testing.md](../scorecard-ng/docs/model-progress-and-ab-testing.md)；每次 `release-oot` 发版或 `monitor-daily` / `monitor-vintage` 巡检后须同步更新。
10. **新版本模型命名强校验门禁**：`sc-model release-oot` 在解封 OOT 与校验 Trace 之前强制校验 `--version` 符合 `<country>_<tenant_tag>_<card>_<scene>_v<major>.<minor>.<patch>`（总长度 `<= 48`，国别、`tenant_tag` 严格升序及 `anchor_type` 与 Profile 完全匹配，如 `ng_t9_a_credit_v2.0.0`、`ng_t9_fraud_pre_v1.0.0`）；不合规一律阻断发版（[version_naming.py](./src/sc_modeling/release/version_naming.py)）。
11. **跨模块字典契约显式校验与真实产物断言红线**：跨模块消费结构化字典（如 `audit_rulebook` → `critic_gate`、`evaluate_rulebook_on_oot` → `oot_release`）严禁凭记忆使用 `.get(key, [])` / `.get(key)` 静默兜底未对齐键名（否则会将 `WARN/BLOCK` 吞成空列表或产出 `null` 字段）；修改链路或新增子命令后，除合成单测外必须在 `SC_MODEL_OUTPUT_ROOT=tmp/<isolated>` 隔离目录执行真实数据 E2E 冒烟并逐键核验落盘 JSON（关键指标非 `null`、告警详情非空、无运行期对象或自嵌套冗余键），验证完毕清理临时目录。
12. **PIT 时间分辨率、稳态起点与跨表 `1267` 避坑指引**：编写/排查 `*_transforms.py`、`spine.sql` 或监控取数时，遵循 [scorecard-pit-engineering](./.agents/skills/scorecard-pit-engineering/SKILL.md)（禁 `astype("int64") // 1e9` 改用 `total_seconds()`、遇早期埋点断崖须在 `spine.sql` 锚定稳态起点、跨表 `bvn_no` 监控查库采用分表读取 + 内存 PIT 二分匹配）。
13. **已知线上业务结构变更（NG 租户 9 关闭 OPay）**：NG 租户 `9`（E4moni）已彻底关闭 **OPay** 收款/放款渠道，线上新进件 `order_apply.bank_name` 不再出现 OPay 渠道；由此引起的 `order_apply.bank_name` WoE 特征（如 `ng_t9_a_order` 的 `woe_cat_apply_bank_name`、`ng_t9_c_collect` 的 `woe_cat_bank_name`）局部高 `shap_psi` 与 `SCORE_PSI_YELLOW` 属已知业务渠道切换（`TRAFFIC_MIX_SHIFT`），不得误判为 ETL 故障或全盘模型老化；后续重训须处理跨关闭前后窗口的银行分布断层（详见 [scorecard-monitor-critic](./.agents/skills/scorecard-monitor-critic/SKILL.md) 与 [scorecard-pit-engineering](./.agents/skills/scorecard-pit-engineering/SKILL.md)）。

---

## 2. 6 条标准确定性 CLI（Agent 交互接口）

所有命令均输出结构化 JSON 到 `stdout` 并返回确定性退出码（`0` = PASS / KEEP，`1` = FAIL / DROP）：

1. `uv run sc-model schema-sync --profile <card>`
   - **全栈语义同步（只读）**：从 `../XYCLoan` Java Entity 与 `../app-android` Kotlin 采集器解析 `<表名>.<字段名>`、30 键手势 JSON 与设备字典结构，生成 `profiles/catalog_<card>_enriched.json` 与 `skills/<card>_multidomain_schema.md`。
2. `uv run sc-model extract --profile <card> [--env test|prod] --domains all`
   - **分域 PIT 只读抽数**：先强制过 Gate 1 AST 检查，若传入 `--env test|prod` 则严格读取 `./tmp/.env.<env>` 并输出到 `./tmp/datasets/<env>/<card_id>/`（彻底隔离测试与生产样本）。
3. `uv run sc-model eda --profile <card> [--dataset-dir <dir>] [--slice-by all|dim1,dim2]`
   - **多域自动数据剖析**：统计各域月度 PIT 覆盖率、JSON 键覆盖率、单变量 IV/KS/PSI 排行并生成挖掘假设清单；若存在 `domain_slices.parquet` 同步输出 13 维切片分析。
4. `uv run sc-model slice-mine --profile <card> [--dataset-dir <dir>] [--slice-by all]`
   - **13 维 Cohort 分类挖掘与贷后归因**：输出分群坏账率概览、切片特征 IV 异质性矩阵、贷前优×贷后劣误放归因 Top 特征及 `sliced_iv_heatmap.png`（严格禁止 `post_loan_rating` / `in_loan_rating` / 内部旧评级进入训练特征）。
5. `uv run sc-model mine-loop --profile <card> [--domains crc,device,fcr,location]`
   - **多域自动化特征挖掘 Agent Loop**：按“CRC → 设备 App/手势/环境/图谱 → FCR → 定位 → Fold WoE”批队列自动跑通 Gate 2/3/4/5，产出累积最优 `model_meta.json` 与 Tier-1/Tier-2 上线清单。
6. `uv run sc-model auto-fe --profile <card> [--dataset-dir <dir>] [--recipe <yaml>] [--max-final-features 35]`
   - **全生命周期声明式特征自动提取 Loop（v0.5）**：基于 6 大时间安全原语（`event_window`、`funnel_transition`、`co_debt_graph`、`cross_verify`、`mono_tx_miner`、`ug_wallet_panel`）执行 YAML 配方，强制过 Country/Anchor 门禁、稀疏域双轨 `KEEP_CONDITIONAL`（如 NG Mono）及 TreeSHAP 后向剪枝与 Gate 5 线上一致性校验。
7. `uv run sc-model model-loop --profile <card> [--dataset-dir <dir>] [--recipe <yaml>] [--ablate-labels fpd15,fpd7,fpd1]`
   - **通用多模型族建模 Loop**：解耦特征变换模块，内置 Gate 2 数值+类别双扰动哨兵、Gate 3 跨期方向稳定性、5 模型族对比（`lgbm_gam` / `lgbm_depth2` / `lgbm_depth3` / `woe_lr` / `blend` + 单调约束）、多标签消融、PDO 600/50 校准与 Gate 5 一致性校验（实战防泄漏反模式见 `skills/anti_leakage_lessons.md`）。
   - **新卡默认 Agent Loop 闭环**：新卡上线默认沿 `model-loop → rule-mine → critic-check → release-oot` 推进（对纯评分卡热修场景，`critic-check` 与 `release-oot` 的 `--rules-path` 保持可选不阻断）。
8. `uv run sc-model rule-mine --profile <card> --meta-path <path> [--dataset-dir <dir>] [--mode both|reject|rescue] [--candidates-in <path>]`
   - **Dev-Only 联合规则挖掘与护栏审计（Hard-Reject-First）**：物理剔除 Locked OOT（`oot_accessed: false`），基于现役/候选模型预测分执行拒绝/灰区捞回三轨挖掘与 `--candidates-in` 外部候选合并，内置黑名单防泄漏校验、**月度覆盖率断崖门禁（Coverage Cliff Gate）**、**Fail-Closed 缺失注入自检**与 Dev 联合漏斗评估，输出声明式 `rulebook_dev.json` 与 `rule_mine_report.json`（完整操作闭环与隔离 E2E 校验清单见 `.agents/skills/scorecard-rule-mining/SKILL.md`）。
9. `uv run sc-model pit-lint --profile <card> [--domains all]`
   - **Gate 1（PIT SQL 静态 AST 校验）**：检查表白名单、禁用黑名单（含 `order_apply.history_repay_count` / `rcp_crc_risk_control_features.user_label` / `ORDER_SUCCESS`）、明细时间 `< order_apply.create_time` 约束。
10. `uv run sc-model gate-check --profile <card> [--candidates f1,f2]`
    - **Gate 2 + Gate 3（防泄漏哨兵 + 特征质量门控）**：验证时间与实体折间零重叠、Fit/Transform 扰动哨兵不变性、缺失率/方差/共线性/IV/跨月 PSI。
11. `uv run sc-model evaluate --profile <card> [--candidates f1,f2]`
    - **Gate 4（Time-CV Keep/Drop 裁判）**：复现现役 Champion 基线，在 3 折 Expanding Time-Split 上评估候选特征，输出 `KEEP` / `DROP` 并追加写入 `runs/experiment_ledger.jsonl`。
12. `uv run sc-model diagnose --profile <card> [--dataset-dir <dir>] [--recipe <yaml>] [--run-id <id>]`
    - **Layer 3（多模态诊断绘图）**：生成 5 张诊断图（分月 KS/AUC、Top-20 贡献度、分箱单调性、PDO 校准曲线、Swap-Set 矩阵或无 Champion 降级 Lift/ROI 图）及 `diagnostics_summary.json` 供独立 Critic 审图。
13. `uv run sc-model critic-check --profile <card> --meta-path <path> --run-id <id> [--rules-path <rulebook_dev.json>]`
    - **Layer 3（独立 Critic 红旗门禁与审图包）**：执行 7 项确定性红旗检查与 Gate 5 Parity，传入可选 `--rules-path` 时额外执行 3 项规则确定性审计（黑名单/覆盖率断崖、Fail-Closed 缺失安全、拒/捞冲突与联合漏斗非负收益）并写入 `rules_audit`，导出 `critic_packet.json` 后按 `.agents/skills/scorecard-critic/SKILL.md` 移交独立只读子代理审图（未获 `APPROVE` 禁止解封 OOT）。
14. `uv run sc-model score-harness [--traps-only]`
    - **Layer 4（Harness 自身综合打分）**：运行 15 条防泄漏/极性/稳定性陷阱（`harness/score_harness.py`）+ 3 组 Macro E2E 基准任务 + CLI 轨迹纪律断言，输出 `tmp/harness_runs/harness_scorecard.json`。
15. `uv run sc-model verify-parity --profile <card> [--meta-path <path>]`
    - **Gate 5（跨仓线上一致性门禁）**：直连 `../scorecard-ng/app/algorithm/risk_score_predictor.py` 的 `PurePythonTreePredictor`，验证 `max(|p_online - p_offline|) < 1e-6`、PDO 600/50 加法恒等式与高危降分极性方向。
16. `uv run sc-model release-oot --profile <card> [--dataset-dir <dir>] --version <new_ver> [--canary-ratio 20] [--rules-path <rulebook_dev.json>] [--skip-trace-gate]`
    - **Stage 5（Locked OOT 一次性解封验收与 `scorecard-ng` 投产包导出，v1.0）**：解封前默认强制校验真实 `tmp/traces/<card_id>_trace.jsonl`（须有 `pit-lint` PASS、目标 `meta_path` 的最新 `critic-check` PASS 且开发期零 OOT 访问；紧急排查需显式传 `--skip-trace-gate`），随后评估物理隔离的 OOT 集，导出 `model_meta.json`、`parity_golden.json`、`release_report.json`、`monitor_baseline.json`、`online_transforms.py`、`online_sql_contract.{json,md}`、`canary_routing_patch.json`、`lineage_delta.md`（仅 NG Mono 额外附带 `ddl/user_mono_feature_snapshot.sql`；传入可选 `--rules-path` 时在同一次 OOT 解封中同步验收并导出声明式 `rulebook_oot.json`、`rule_parity_golden.json` 及 `release_report.json` 中的 `rules_oot_summary`），并校验导入版纯函数特征与 `PurePythonTreePredictor` 差异 `< 1e-6`。
17. `uv run sc-model monitor-baseline --profile <card> --version <ver> [--dataset <file> | --dataset-dir <dir>]`
    - **Monitoring Loop 基线补建**：为已发布版本回填生成 `monitor_baseline.json`（固定 OOT 10 分箱边界、特征 CSI 基线与中文特征分基线，新版本在 `release-oot` 时自动导出）。
18. `uv run sc-model monitor-daily --profile <card> --version <ver> --env <test|prod> [--since <dt>] [--window-days 7] [--parity-samples 100]`
    - **Monitoring Loop（T+1 无标签巡检）**：只读核查 `rcp_risk_score_shadow_log` 写入覆盖率、P99 延迟、空值/常数输出、Score PSI、中文特征分贡献 PSI、抽样 CRC Online Parity 与原始特征 CSI；返回退出码 `0=GREEN / 1=YELLOW / 2=RED` 并追加入账 `runs/<scoped_card_id>_monitor_ledger.jsonl`。
19. `uv run sc-model monitor-vintage --profile <card> --version <ver> --env <test|prod> [--since <dt>] [--horizons 1,7,15]`
    - **Monitoring Loop（成熟放款表现与灰度晋级裁判）**：严格按 `first_must_refund_time + horizon < 当前日期` 过滤成熟订单，同源评估主/影 `KS / AUC / 5 分箱单调性 / 校准偏差 / Swap-Set`，并结合近 7 日 `monitor-daily` 输出确定性放量裁判（`HOLD_*` / `PROMOTE_TO_CANARY_20*` / `REJECT_PROMOTE` / `BLOCK_BY_DAILY_RED`），仅输出建议补丁，严禁自动切流。
20. `uv run sc-model monitor-diagnose --profile <card> --version <ver> --run-id <id>`
    - **Monitoring Loop（异常归因与 Critic 审图包）**：`YELLOW/RED` 时生成 4 张非交互诊断图并做根因三分类（`ENGINEERING_INCIDENT` / `TRAFFIC_MIX_SHIFT` / `MODEL_DECAY`），按 `.agents/skills/scorecard-monitor-critic/SKILL.md` 移交独立只读子代理审图，仅 `MODEL_DECAY` 允许输出 `retrain_brief.json`。

---

## 4. 5 大投产级卡种 Profile 矩阵（v1.0）

- **NG 首贷授信 A 卡**：`ng_a_credit`（租户 `9`, `credit_granting`, 禁用 Mono/活体/人脸）
- **NG Mono 增信复核卡**：`ng_mono_review`（租户 `9`, `mono_review`, 启用 Mono + 条件增益门控，禁用活体/人脸）
- **NG 复贷提单 B 卡**：`ng_order_b`（租户 `8,9,200`, `is_new=0`, `order_approval`, 启用历史借还/共债/Mono/活体人脸）
- **UG 首贷授信 A 卡**：`ug_a_credit`（租户 `85,89,90,91,92`, `credit_granting`, 启用 NIN/MoMo 钱包，禁用 Mono/CRC/FCR/BVN）
- **UG 复贷提单 B 卡**：`ug_order_b`（租户 `85,89,90,91,92`, `is_new=0`, `order_approval`, 启用历史借还/UG 钱包/活体人脸，禁用 Mono/CRC/FCR/BVN）

---

## 5. 多环境数据库路由规则（`test` vs `prod`）

- **凭据物理隔离（均放 `./tmp/`，禁止入 Git）**：
  - `./tmp/.env.test`：测试库（如 `SC_DB_NAME=merge`）
  - `./tmp/.env.prod`：生产只读从库（如 `SC_DB_NAME=uganda_db`）
  - 执行 `extract --env <env>` 时框架直接加载对应 `./tmp/.env.<env>`（不继承旧 Shell 变量），并强制分目录输出至 `./tmp/datasets/<env>/<card_id>/`。
- **AI 自动路由铁律**：
  1. **查表结构 / 字段核对 / SQL 调试 / 验证代码逻辑**：默认走 **`test`**（`mcp:mysql-aliyun-test-cn` 或 `--env test`）；
  2. **用户明确要求连接「生产 / prod / 线上真实数据 / 正式抽数 / 正式建模」**：走 **`--env prod`** 只读从库（严禁写入/DDL，先单域探查再全抽）；
  3. **需求未指明环境但需拉取真实业务数据**：严禁私自盲连 `prod`，必须先向用户确认走 `test` 还是 `prod`。
  4. **时间口径铁律（禁止擅自跨时区换算）**：用户指定的所有查询/评估时间点或区间（如 `2026-12-09 15:43` 以后），**默认均为数据库字段中的原生业务时间**，直接用于 `create_time` / `update_time` 等 SQL 条件过滤，**严禁擅自按北京时间（UTC+8）加减时区偏移**；仅当用户明确标注“北京时间 / CST / 本地时间”时才执行换算。

---

## 3. 双环迭代与熔断规则

- **Maker / Critic 隔离**：Maker 仅可操作 `Dev-Train/Val` 与 `Meta-Val` 探针，**严禁偷看 `tmp/oot_vault/` 下的 Locked OOT 索引**；Critic 在独立上下文中审计代理泄漏与 5 张诊断图。
- **单轮粒度**：每轮 Feature Loop 仅验证 **1–3 个同族金融假设特征**，保证因果可归因；未达 `KEEP` 门槛必须回滚工作区变更。
- **硬性熔断上限**：
  - Feature Loop $\le 25$ 轮；Modeling Loop $\le 15$ 轮；
  - 早停耐心值（Patience）$= 5$ 轮；
  - 同一报错签名连续出现 $3$ 次立即中止并转人工排查。
