# `scorecard-modeling` 离线评分卡建模工作台

`scorecard-modeling` 是独立于在线推理服务（`../scorecard-ng/`）的离线确定性评分卡建模与全生命周期监控工作台。工程本身**零 LLM SDK 依赖**，采用 **Loop Engineering 四层护栏 + Maker / Critic 角色分离 + 分阶段三环闭环（Feature Loop / Modeling Loop / Monitoring Loop）** 架构，由外部 Coding Agent 通过确定性 `sc-model` CLI 驱动执行。

```mermaid
flowchart LR
    A["1. 契约同步与只读抽数<br/>(schema-sync / pit-lint / extract)"] --> B["2. 探索与切片分析<br/>(eda / slice-mine)"]
    B --> C["3. 特征与建模循环<br/>(mine-loop / auto-fe / model-loop)"]
    C --> D["4. 多模态诊断与独立审核<br/>(diagnose / critic-check)"]
    D -->|"APPROVE + Trace 门禁"| E["5. Locked OOT 解封与投产包<br/>(verify-parity / release-oot)"]
    E --> F["6. 线上监控与灰度晋级闭环<br/>(monitor-daily / monitor-vintage / monitor-diagnose)"]
    D -->|"REJECT 回退"| C
    F -->|"MODEL_DECAY 重训"| C
```

---

## 1. 快速开始与环境配置

### 1.1 环境安装

* Python 版本要求：`>=3.11, <3.13`
* 依赖管理工具：`uv`

```bash
cd scorecard-modeling
uv sync
```

### 1.2 多环境数据库凭据隔离（`test` vs `prod`）

所有数据库凭据统一放置于 `./tmp/` 下（不纳入 Git 版本控制），执行 `extract --env <test|prod>` 时框架自动加载对应配置文件（不继承旧 Shell 变量）并分目录落盘至 `./tmp/datasets/<env>/<card_id>/`：

* `./tmp/.env.test`：测试环境数据库（如 `SC_DB_NAME=merge`）
* `./tmp/.env.prod`：生产只读从库（**仅允许只读 SELECT，严禁任何写入或 DDL**）

配置字段（源自 `src/sc_modeling/data/extractor.py`）：

```ini
SC_DB_HOST=127.0.0.1
SC_DB_PORT=3306
SC_DB_USER=readonly_user
SC_DB_PASSWORD=your_password
SC_DB_NAME=merge
SC_DB_READ_TIMEOUT=120
```

> **时间口径约定**：所有评估与抽数 SQL 中的时间过滤默认直接采用数据库原生业务时间字段（如 `order_apply.create_time`），不私自加减 UTC+8 偏移（除非显式指定北京时间）。

### 1.3 零数据库冒烟验证

无需连接线上或测试数据库，即可用合成数据进行本地全链路验证：

```bash
# 生成合成样本到 ./tmp/datasets/
uv run sc-model demo-data --profile ng_a_card

# 运行单元测试（pytest 通过 tests/conftest.py 自动隔离输出至 tmp_path）
uv run pytest -q

# 运行 Layer 4 护栏陷阱自测（15 条泄漏/极性/稳定性陷阱）
uv run sc-model score-harness --traps-only

# 代码静态检查
uv run ruff check src features tests
```

---

## 2. 卡种 Profile 矩阵

所有卡种契约定义在 `profiles/*.yaml`，内置国别表白名单/黑名单、时间锚点（Anchor Gate）、自然人去重键与标签 `dpd_threshold`。以下为核心投产级与专题 Profile：

| Profile (`card_id`) | 适用租户 | 新老客 (`is_new`) | 业务锚点 (`anchor_type`) | 目标标签 | 允许与禁用数据源隔离 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`ng_a_credit`** | NG `9` | `1`（首贷） | `credit_granting` | `DPD >= 7` | 允许 CRC / FCR / 设备 / 定位 / 归因；**禁用** `user_mono_account.*`、`user_bank_statement_transaction.*`、`user_liveness_log.*`、`face_compare_record.*` 及所有 UG 表 |
| **`ng_pre_fraud`** | NG `9` | `1`（首贷） | `credit_granting`（调 CRC 前） | `DPD >= 15` | 仅允许注册与 KYC 阶段安装归因、设备风险、定位、变更日志及 BVN 基础校验；**严禁**在调付费征信前引用 `rcp_crc_*`、`rcp_fcr_*`、Mono、活体人脸及审后状态字段 |
| **`ng_mono_review`** | NG `9` | `1`（首贷） | `mono_review` | `DPD >= 7` | 在 `ng_a_credit` 基础上启用 `user_mono_account.*`、`user_bank_statement_transaction.*`；**禁用**活体/人脸及 UG 表 |
| **`ng_order_b`** | NG `8, 9, 200` | `0`（复贷） | `order_approval` | `DPD >= 7` | 允许历史借还、`order_extra.*`、设备、Mono 及 `user_liveness_log.*` / `face_compare_record.*`；**禁用**所有 UG 表 |
| **`ug_a_credit`** | UG `85, 89, 90, 91, 92` | `1`（首贷） | `credit_granting` | `DPD >= 7` | 允许 `radar_dt_phill_customer.*`、`user_wallet_account.*`、`risk_all_result_kyc.*`、设备与归因；**禁用**所有 NG CRC/FCR/Mono/BVN 表及活体人脸 |
| **`ug_order_b`** | UG `85, 89, 90, 91, 92` | `0`（复贷） | `order_approval` | `DPD >= 7` | 允许 UG 历史借还、`user_wallet_account.*`、`radar_dt_phill_customer.*`、设备与活体人脸；**禁用** NG CRC/FCR/Mono/BVN 表 |

> 其余配套调试与兼容 Profile 还包括：`ng_a_card.yaml`、`ng_order_card.yaml`、`ug_a_card.yaml`。

---

## 3. 标准工作流与 `sc-model` CLI 速查

所有 CLI 命令均向 `stdout` 输出结构化 JSON，并返回确定性退出码（常规命令 `0 = PASS / KEEP`、`1 = FAIL / DROP`；`monitor-daily` 为 `0 = GREEN`、`1 = YELLOW`、`2 = RED`）。

### 3.1 全量 20 条子命令一览

| 阶段 | 命令 | 核心职责 |
| :--- | :--- | :--- |
| **准备与抽数** | `sc-model demo-data --profile <card>` | 生成本地合成多域测试数据集到 `./tmp/datasets/` |
| | `sc-model schema-sync --profile <card>` | 只读扫描 `../XYCLoan` 与 `../app-android` 同步字段目录与契约文档 |
| | `sc-model pit-lint --profile <card> [--domains all]` | **Gate 1**：静态 AST 校验 PIT SQL 白名单、黑名单与时间 `< order_apply.create_time` |
| | `sc-model extract --profile <card> [--env test\|prod] --domains all` | 先过 Gate 1，再按环境只读抽取各域 PIT Parquet 到 `./tmp/datasets/<env>/<card_id>/` |
| **分析与挖掘** | `sc-model eda --profile <card> [--dataset-dir <dir>] [--slice-by all]` | 多域覆盖率、JSON 键覆盖率、单变量 IV/KS/PSI 与 13 维切片探索 |
| | `sc-model slice-mine --profile <card> [--dataset-dir <dir>] [--slice-by all]` | 13 维 Cohort 切片坏账率、IV 异质性及贷后误放归因热力图（禁把内部评级接入训练） |
| | `sc-model mine-loop --profile <card> [--domains ...]` | 按多域批队列执行特征挖掘 Loop（CRC → 设备 → FCR → 定位 → Fold WoE） |
| | `sc-model auto-fe --profile <card> --recipe <yaml>` | 声明式 6 大原语自动特征提取、稀疏域 `KEEP_CONDITIONAL` 与 TreeSHAP 剪枝 |
| **建模与门禁** | `sc-model model-loop --profile <card> --recipe <yaml>` | 解耦特征变换 + Gate 2 双扰动 + 5 模型族对比（`lgbm_*` / `woe_lr` / `blend`）+ PDO 600/50 校准 |
| | `sc-model gate-check --profile <card> [--candidates f1,f2]` | **Gate 2 + Gate 3**：折间实体零重叠、扰动哨兵不变性、缺失率/共线性/IV/跨月 PSI |
| | `sc-model evaluate --profile <card> [--candidates f1,f2]` | **Gate 4**：3 折 Expanding Time-CV 评估，输出 `KEEP` / `DROP` 并追加实验账本 |
| | `sc-model score-harness [--traps-only]` | **Layer 4**：运行 15 条陷阱测试 + 3 组 E2E 基准 + Trace 纪律断言 |
| **诊断与发版** | `sc-model diagnose --profile <card> --recipe <yaml> --run-id <id>` | **Layer 3**：输出 5 张诊断图与 `diagnostics_summary.json` |
| | `sc-model critic-check --profile <card> --meta-path <path> --run-id <id>` | **Layer 3**：基于 `oos_eval_preds.parquet` 执行 7 项红旗检查，生成 `critic_packet.json` |
| | `sc-model verify-parity --profile <card> --meta-path <path>` | **Gate 5**：直连 `../scorecard-ng` 的 `PurePythonTreePredictor` 校验 `max_prob_diff < 1e-6` |
| | `sc-model release-oot --profile <card> --version <ver>` | **Stage 5**：强校验真实 CLI Trace 后一次性解封 Locked OOT，导出 `scorecard-ng` 投产包 |
| **线上监控闭环** | `sc-model monitor-baseline --profile <card> --version <ver>` | 为已上线版本生成/补建 `monitor_baseline.json`（OOT 10 分箱与 CSI 基线） |
| | `sc-model monitor-daily --profile <card> --version <ver> --env <test\|prod>` | **T+1 无标签巡检**：`rcp_risk_score_shadow_log` 覆盖率/延迟/PSI/抽样 Parity/CSI |
| | `sc-model monitor-vintage --profile <card> --version <ver> --env <test\|prod>` | **成熟订单裁决**：按 `first_must_refund_time + horizon < 当前日期` 计算 KS/AUC/Swap-Set 与晋级建议 |
| | `sc-model monitor-diagnose --profile <card> --version <ver> --run-id <id>` | 异常根因三分类（工程事故 / 流量漂移 / 模型衰减）与 Critic 诊断审图包 |

### 3.2 典型建模与发版指令流（以 `ng_a_credit` 为例）

```bash
# 1. PIT SQL 静态门禁 + 生产只读分域抽数
uv run sc-model pit-lint --profile ng_a_credit --domains all
uv run sc-model extract --profile ng_a_credit --env prod --domains all

# 2. 自动化特征提取 + 多模型族建模对比
uv run sc-model auto-fe --profile ng_a_credit \
  --dataset-dir ./tmp/datasets/prod/ng_a_credit \
  --recipe features/recipes/ng_a_credit_track_a_crc.yaml
uv run sc-model model-loop --profile ng_a_credit \
  --dataset-dir ./tmp/datasets/prod/ng_a_credit \
  --recipe features/recipes/ng_a_credit_track_a_crc.yaml \
  --ablate-labels fpd15,fpd7,fpd1

# 3. 诊断绘图 + 独立 Critic 审核包 + 线上一致性门禁
uv run sc-model diagnose --profile ng_a_credit \
  --dataset-dir ./tmp/datasets/prod/ng_a_credit \
  --recipe features/recipes/ng_a_credit_track_a_crc.yaml \
  --run-id run_crc_01
uv run sc-model critic-check --profile ng_a_credit \
  --meta-path ./tmp/artifacts/t9_ng_a_credit/model_meta.json \
  --run-id run_crc_01 \
  --dataset-dir ./tmp/datasets/prod/ng_a_credit
uv run sc-model verify-parity --profile ng_a_credit \
  --meta-path ./tmp/artifacts/t9_ng_a_credit/model_meta.json

# 4. 独立 Critic 子代理返回 APPROVE 后，解封 Locked OOT 并导出投产包
uv run sc-model release-oot --profile ng_a_credit \
  --dataset-dir ./tmp/datasets/prod/ng_a_credit \
  --version ng_t9_a_credit_v2.0.0 \
  --canary-ratio 20
```

---

## 4. 四层护栏与核心工程红线

1. **5 道自动化门禁（Gates 1–5）**：
   * **Gate 1（PIT AST）**：`sqlglot` 静态解析所有 PIT SQL，阻断跨国表、禁止列（如 `order_apply.history_repay_count`、`rcp_crc_risk_control_features.user_label`）与未来时间引用；
   * **Gate 2（防泄漏哨兵）**：强制验证折叠间实体零重合，并用数值与类别双扰动验证 Fit/Transform 无未来信息渗透；
   * **Gate 3（特征质量）**：检查缺失率、零方差、共线性、最小 IV 与跨月 PSI；
   * **Gate 4（Time-CV Oracle）**：基于 3 折 Expanding Time-Split 裁决 `KEEP` / `DROP`，结果追加入账 `runs/*.jsonl`；
   * **Gate 5（跨仓一致性）**：直连 `../scorecard-ng/app/algorithm/risk_score_predictor.py` 的 `PurePythonTreePredictor`，强制要求 `max(|p_online - p_offline|) < 1e-6` 与 PDO 600/50 单调方向一致。
2. **Locked OOT 与真实 CLI Trace 强门禁**：
   * 开发与 Maker 调优阶段严禁访问 `tmp/oot_vault/` 锁定集；
   * `release-oot` 解封前强制核查 `tmp/traces/<card_id>_trace.jsonl` 中存在先行的 `pit-lint` PASS、目标 `meta_path` 最新 `critic-check` PASS（且 `critic-check` 必须基于 `oos_eval_preds.parquet` 而非样本内评估）及开发期零 OOT 访问记录。
3. **统一目标极性与首贷口径真源**：
   * 所有本工作台产出的新模型锁定 **`target_polarity: "bad_is_1"`**（`y = 1` 代表坏客；若对比 `good_is_1` 历史冠军 `a_ng_modelv2`，评估器自动取 `p_bad = 1.0 - p_good`）；
   * 首复贷客群过滤**一律以 `order_apply.is_usernew`（`1` 首贷 / `2` 复贷）为准**，严禁用 `order_apply.is_first` 替代（首申被拒后次笔首放订单 `is_first = 0` 但 `is_usernew = 1`）。
4. **租户前缀隔离与测试零污染**：
   * 所有运行时模型产物目录（`tmp/{artifacts,diagnostics,eda,release}/`）通过 `CardProfile.scoped_dir_name(...)` 自动挂载租户前缀（如 `t9_ng_a_credit`、`t8_9_200_ng_order_b`），防止多租户混用；
   * 单测通过 `SC_MODEL_OUTPUT_ROOT` 全程隔离至 pytest `tmp_path`，`score-harness` 隔离至 `tmp/harness_runs/`。
5. **新版本模型命名强校验门禁**：
   * `release-oot` 前置强校验 `--version` 必须满足 `<country>_<tenant_tag>_<card>_<scene>_v<major>.<minor>.<patch>`（总长 `<= 48`、三段 SemVer 且国别/租户/`anchor_type` 与 Profile 一致，如 `ng_t9_a_credit_v2.0.0`、`ng_t9_fraud_pre_v1.0.0`），存量已上线模型冻结不改名（详情见 [model-progress-and-ab-testing.md](../scorecard-ng/docs/model-progress-and-ab-testing.md)）。

---

## 5. 目录结构总览

```text
scorecard-modeling/
├── AGENTS.md                  # 工作台工程红线与规范总纲
├── pyproject.toml             # uv / hatchling 配置与 sc-model CLI 入口
├── src/sc_modeling/           # 确定性核心引擎源码
│   ├── cli.py                 # sc-model CLI 主入口（20 个子命令）
│   ├── config.py              # Profile 加载与租户前缀目录解析
│   ├── pit/                   # Gate 1: PIT SQL AST 静态门禁
│   ├── data/                  # 多环境 DB 路由与分域只读抽数
│   ├── primitives/            # 6 大时间安全特征原语与 YAML 配方引擎
│   ├── miners/                # CRC / 设备 JSON / FCR / 定位 / 图谱 / Fold 编码挖掘器
│   ├── slicing/               # 13 维 Cohort 切片与贷后归因分析
│   ├── eda/                   # 多域自动化 EDA 剖析
│   ├── gates/                 # Gate 2~5 护栏与 Keep/Drop Oracle
│   ├── loop/                  # Feature Loop / Auto-FE / Model Loop 编排
│   ├── critic/                # 诊断绘图、Critic 红旗检查与 Locked OOT 释放
│   ├── release/               # 投产包导出（model_meta / parity_golden / online_transforms / 路由补丁）
│   ├── monitor/               # Daily 无标签巡检 / Vintage 成熟裁决 / Monitor 诊断
│   ├── harness/               # CLI Trace 真实轨迹记录器
│   └── catalog/               # 只读同步 XYCLoan / app-android 跨端字段目录
├── profiles/                  # 9 份卡种 Profile YAML 与 enriched 字典 JSON
├── data/
│   ├── pit_sql/               # 按卡种分域的 PIT SQL（ng_a / ng_b / ng_pre_fraud / ug_a / ug_b）
│   └── analysis_sql/          # 单元经济与转化/LTV 分析 SQL
├── features/                  # 特征注册表、变换函数与 YAML 建模配方（recipes/）
├── harness/                   # Layer 4 陷阱库与评估脚本（score_harness.py / eval_scorecard.py）
├── skills/                    # 领域知识与实战避坑库（含 anti_leakage_lessons.md）
├── .agents/skills/            # Critic 独立审图与 Mono 评估 Skill
├── runs/                      # 实验与监控 JSONL 审计账本
├── tests/                     # 单元测试套件（含 conftest.py 输出隔离）
└── tmp/                       # 环境凭据 (.env.test/.env.prod)、数据集、产物、诊断图与 Trace（不入 Git）
```

---

## 6. 上下游协同与延伸阅读

### 6.1 跨仓职责边界

* **`../scorecard-ng/`**（在线推理服务）：`release-oot` 产出的 `model_meta.json`、`online_transforms.py`（逻辑同步至 `app/core/etl.py`）与 `canary_routing_patch.json` 部署至该服务；本工程以只读方式引用其 `PurePythonTreePredictor` 执行 Gate 5 一致性门禁。
* **`../XYCLoan/`**（Java 风控与额度策略后端）：新模型投产时，配合 `rcp_credit_adjust_strategy.model_version` 配置模型专属分档策略，并对照服务端 DTO / Entity 保持 `<表名>.<字段名>` 语义一致。
* **`../specs/lineage/feature-data-dictionary.md`**：跨端字段与入模特征血缘单一事实来源（SSOT）。

### 6.2 必读参考文档

* 工程规范与全部 CLI 红线：[AGENTS.md](./AGENTS.md)
* 实战防泄漏与常见踩坑清单：[skills/anti_leakage_lessons.md](./skills/anti_leakage_lessons.md)
* 建模期独立 Critic 审图流：[scorecard-critic/SKILL.md](./.agents/skills/scorecard-critic/SKILL.md)
* 线上监控 Critic 审图流：[scorecard-monitor-critic/SKILL.md](./.agents/skills/scorecard-monitor-critic/SKILL.md)
* PDO 分数与 LightGBM 校准规范：[skills/scorecard_lgb_pdo.md](./skills/scorecard_lgb_pdo.md)
* 各版本模型进展与 A/B 测试台账（SSOT）：[model-progress-and-ab-testing.md](../scorecard-ng/docs/model-progress-and-ab-testing.md)
* How Google engineers build production AI agent loops: https://x.com/GoogleCloudTech/status/2129999268446400616
