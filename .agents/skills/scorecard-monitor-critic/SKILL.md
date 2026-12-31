---
name: scorecard-monitor-critic
description: >-
  Use when `sc-model monitor-daily` or `sc-model monitor-vintage` exits with YELLOW (1)
  or RED (2) to run `sc-model monitor-diagnose`, review the 4 monitoring plots in an
  isolated read-only subagent, and classify root cause into ENGINEERING_INCIDENT,
  TRAFFIC_MIX_SHIFT, or MODEL_DECAY.
---

# Monitoring Loop 独立 Critic 诊断与分流协议

本技能规范 `scorecard-modeling` 投产监控第 3 环（Monitoring Loop）触发 `YELLOW (1)` 或 `RED (2)` 后的自动化诊断与人工审批边界，严防用盲目重训掩盖线上工程故障，且严禁 Agent 自动修改线上分流与阈值。

---

## 1. 触发时机与前置诊断
1. 每日巡检（`uv run sc-model monitor-daily`）或成熟样本评估（`uv run sc-model monitor-vintage`）返回退出码 `0`（`GREEN`）时：**仅追加账本 `runs/<scoped_card_id>_monitor_ledger.jsonl`，静默结束**；若 `monitor-vintage` 返回 `PROMOTE_TO_CANARY_20*`，呈报 `canary_action_patch` 待人工确认生效。
2. 当返回退出码 **`1`（`YELLOW`）或 `2`（`RED`）** 时，立即执行诊断图与 Critic 包生成：
   ```bash
   uv run sc-model monitor-diagnose --profile <card> --version <version> --run-id <run_id>
   ```

---

## 2. 独立只读子代理审图（上下文隔离）
1. **禁止在主会话直接用 `read_file` 打开 4 张监控 PNG 诊断图**；
2. 宿主 Agent 必须通过 `invoke_subagent` 启动只读子代理（如 `research`），仅传入：
   - `monitor_critic_packet.json` 路径；
   - `visual_review_checklist` 中的 4 张 PNG 路径；
   - 当前卡种 Profile 业务背景（如 `ng_a_credit`, 租户 `9`, `credit_granting`）。
3. **4 张图核查要点**：
   - 图 1（`01_score_psi_trend.png`）：核对 `Score PSI` 是否呈渐进式爬坡还是阶跃突刺，以及 `rcp_risk_score_shadow_log` 写入覆盖率是否掉崖；
   - 图 2（`02_feature_drift_csi_shap.png`）：核对漂移是否集中于个别征信附表衍生字段（暗示上游 ETL 断流或取数口径变化），还是全特征同步分布迁移；
   - 图 3（`03_vintage_monotonicity_swap.png`）：核对主模型与影子模型 5 分箱坏账率单调性是否反转、各分箱样本量之和是否严格等于 `mature_count`（`sum(bin.n) == mature_count`）、5 分箱趋势与全局 `KS / AUC` 是否数学自洽，以及 `Swap-Out` 坏账率是否高于 `Swap-In`；
   - 图 4（`04_channel_slice_heterogeneity.png`）：核对是否由单个 `user_install_attribution.gad_source` 买量渠道坏账飙升拉低大盘，还是各渠道一致老化。

---

## 3. 根因三分类判决与处置红线
独立子代理仅输出 **纯文本结构化判决**（不返回图片）：
- `ROOT_CAUSE_VERDICT`: `ENGINEERING_INCIDENT` / `TRAFFIC_MIX_SHIFT` / `MODEL_DECAY`
- `PLOT_FINDINGS`: 4 张图逐图一句话事实核查
- `RECOMMENDED_ACTION`:
  - **`ENGINEERING_INCIDENT`**（Parity 偏差、Shadow 覆盖率 `< 95%`、常数/空值输出、延迟飙升）：**`allow_retrain = false`**，立即输出排障清单核查 `scorecard-ng` ETL 与 `rcp_risk_score_shadow_log` 写库；
  - **`TRAFFIC_MIX_SHIFT`**（单一渠道占比/坏账突刺而主渠道稳定）：**`allow_retrain = false`**，提交运营/策略侧排查对应 `gad_source` 投放渠道或调整准入规则；
  - **`MODEL_DECAY`**（全渠道一致区分度衰减或持续 `Score PSI >= 0.25`）：**`allow_retrain = true`**，附上 `retrain_brief.json` 路径，**经人工审批确认后**方可执行 `extract --env prod` → `auto-fe` → `model-loop`。
- **空流量 / 空 PSI 防误判硬兜底**：若 `daily_report.json` 含 `NO_TRAFFIC`、`primary_unique_entities == 0`、`score_psi is None` 或 4 张诊断图均无有效数据点，即使 `monitor_critic_packet.json` 自动归类为 `MODEL_DECAY` / `allow_retrain = true`，独立 Critic 必须**强制纠偏为 `ENGINEERING_INCIDENT` 并作废 `retrain_brief.json`（`allow_retrain = false`）**，严禁在无主路基线或冷启动极小样本下触发重训。
- **分箱样本丢失 / 指标数学矛盾防误判硬兜底**：若 `vintage_report.json` 或图 3 出现 `sum(bin.n) < mature_count`，或全局 `KS / AUC` 正常（与 OOT 基线持平）但 5 分箱却严重倒挂，即使 `monitor_critic_packet.json` 默认兜底为 `MODEL_DECAY` / `allow_retrain = true`，独立 Critic 必须**强制纠偏为 `ENGINEERING_INCIDENT` 并作废 `retrain_brief.json`（`allow_retrain = false`）**，优先排查评估脚本索引对齐与分箱计算逻辑，严禁据此否决模型或触发重训。

> **绝对红线**：任何监控结论与 Critic 判决均**严禁自动修改** `scorecard-ng` 环境变量、`TRAFFIC_EXPERIMENT_CONFIG` 或 Nacos 阈值配置；只允许输出配置补丁与重训提案待人工拍板。

---

## 4. 定时自动化（`/automation`）无人值守运行契约
- **双节奏拆分**：每日运行 `monitor-daily --env prod --window-days 7`（无标签快检，遇 `YELLOW/RED` 联动 `monitor-diagnose`）；每周运行 `monitor-vintage --env prod --since <Shadow上线日> --horizons 1,7,15`（成熟放款评估与 Canary 晋级裁判）。
- **最小精确权限授权**：无人值守运行 `sc-model` 时，必须同时授予工作区读写权限、`.venv/bin/sc-model` 与 `uv run sc-model` 精确子命令前缀，以及跨仓只读权限 `read_file(<work-loan>/scorecard-ng)`（用于只读加载 `PurePythonTreePredictor` 与模型元数据），严禁使用通配符授权。
- **未部署/空表保护**：若 `./tmp/.env.prod` 缺失、从库不可达或 `rcp_risk_score_shadow_log` 尚未建表/无数据，直接如实汇报缺失原因并停止，严禁回退 `--env test` 或伪造监控数据。
- **多租户与非 NG A 卡建监控前置契约**：为 B 卡或 UG 卡种（如 `ug_b_adjust`）配置 `/automation` 前，必须先核对对应 `profiles/<card>.yaml` 已声明完整 `monitor:` 块：`monitor_tenant_ids`、`online_primary_model`（如 `b_ug_modelv1`）、`entity_key`（`user_id` vs `bvn_no`）、`shadow_is_new_values`（兼容 `[0, 2]`）、`order_is_usernew`（复借为 `2`）及 `rollout_env_prefix` / `rollout_salt`。
- **训练目录前缀与线上监控租户解耦**：新增零样本放量监控租户（如将 `85` 纳入 `89/90/91` 监控）时，**严禁改动 Profile 顶层 `tenant_ids`**（以免改变 `scoped_dir_name()` 路径前缀而找不到已冻结的 `monitor_baseline.json`），必须配置于 `monitor.monitor_tenant_ids`。
- **UG/B 卡物理隔离与复合实体键去重**：`UG` 或 `entity_key: user_id` 场景严禁触发 `rcp_crc_*` Online Parity 回查及引用 `order_apply.bvn_no`；多租户 `rcp_risk_score_shadow_log` 与 `rcp_risk_score` 覆盖率必须按 `(tenant_id, user_id)` 复合键去重，防止跨租户同 ID 碰撞。
- **跨工程老模型 `rcp_risk_score.model` 为空与稀疏 `primary_prob` 前置核查**：当老模型位于外部旧工程且不回传模型版本（如 `scorecard-ug` `/predict` 致 `rcp_risk_score.model IS NULL`）或大量用户走无老分短路（`primary_model='*_no_data'`、`primary_prob IS NULL`）时，启用每日/每周监控前必须核对 `rcp_risk_score.model` 真实落库值与 `monitor.online_primary_model` 口径，并警惕 `monitor-daily` 持续误报 `NO_TRAFFIC` 及 `monitor-vintage` 按 `primary_prob NOT NULL` 过滤漏掉无老分客群。
- **NG 非 CRC / 无主路场景显式隔离门禁**：为 NG 非 CRC 场景（如 `routing_scene: ng_pre_fraud`）或无现役主模型场景（`online_primary_model: none`）建监控前，必须在 `profiles/<card>.yaml` 的 `monitor:` 显式配置 `enable_ng_crc_replay: false` 与 `online_primary_model: none`（禁止沿用 `country == "NG" and is_new == 1` 默认回查 `rcp_crc_*`）；同时冷启动首日极小样本（如 `shadow_rows` 刚过 10 条的稀疏分箱）触发虚高 `SCORE_PSI_RED` 时，须按第 3 节兜底规则纠偏为 `ENGINEERING_INCIDENT`（`allow_retrain = false`）。
- **多模型定时巡检成对创建与 10 分钟错峰排班**：为新上线 Shadow 模型配置 `/automation` 时，必须先扫描 `~/.gemini/config/sidecars/` 既有排班，默认成对创建 `*-shadow-monitor-daily`（每日）与 `*-shadow-monitor-vintage`（每周一），并按 10 分钟步长顺延错峰（如当前每日已占 `09:00 / 09:10 / 09:20 / 09:30 / 09:40`，周一 Vintage 已占 `09:30 / 09:40 / 09:50 / 10:00 / 10:10`），严禁多模型同分钟并发拉起挤占只读从库与本地内存。
- **无策略干预（纯跑分）老模型作 Champion 基线的前置验真**：即使现役老模型未接入 `rcp_credit_adjust_strategy`（无拒绝偏差），在将其作为新模型对比基准或 Swap-Set 对照前，必须先实测核验其线上覆盖率、`Score PSI`、预测均值与实际坏账率校准偏差及 5 分箱单调性。实测基线：`b_ug_modelv1` 稳定单调（`PSI=0.017`，`FPD15 KS=0.177 / AUC=0.611`，Q1→Q5 单调）可作 UG 新 B 卡有效对照（但须警惕近 30 天复贷覆盖率仅 `51%–67.5%`）；`b_ng_modelv1` 租户 `9` 零覆盖且在租户 `8/200` 已重度漂移倒挂（`PSI=0.381`、`FPD7 AUC=0.490`、Q5 最高分坏账率 `35.97%`），**严禁作为 NG 新 B 卡的有效效果标尺或阈值参考**。
- **全量独立锚点迁移后 `online_primary_model` 口径同步**：当挑战者从主模型 inline 旁路迁入 `SHADOW_DISPATCH_REGISTRY` 独立全量锚点（如 `ug_b_adjust` 迁入 `CREDIT_FINISHED` 覆盖全量复贷结清客群，含无 `b_ug_modelv1` 主分的客群）时，必须同步将 `profiles/<card>.yaml` 的 `monitor.online_primary_model` 置为 `none`（并补充 `default_challenger_version`），同时确认 `scorecard-ng` 已关闭旧 inline 旁路开关，防止监控漏统无主分客群或与主路重复写库。
- **退化模型禁带病放量与 V2 同锚点原地换代**：线上巡检证实模型存在量级错位或区分度严重失效（如 `Score PSI > 0.5` 且成熟样本 `AUC ~ 0.50`）时，**严禁提请晋级 Canary**；必须先在离线修复根因并锚定稳态样本发布 V2，再于 `scorecard-ng` 的 `SHADOW_DISPATCH_REGISTRY` 同锚点原地替换为 V2 并下线旧版活跃旁路，避免同锚点重复查库写入 `rcp_risk_score_shadow_log`。
- **NG `bvn_no` 路径 Vintage 查询排序规则隔离**：`monitor-vintage` 在 `entity_key: bvn_no` 路径（如 `rcp_risk_score_shadow_log.bvn_no` 对接 `order_apply.bvn_no`）禁止直接跨表 `JOIN` 触发 MySQL `1267`，必须沿用两段单表只读查询 + 内存 PIT 二分匹配。
- **NG 租户 `9`（E4moni）彻底关闭 OPay 渠道的已知结构性漂移归因**：记录租户 `9` 已彻底关闭 OPay 渠道，导致 `order_apply.bank_name` 构成发生永久性变化；依赖该字段折内 WoE 的现役租户 `9` 模型（如 `ng_t9_a_order_v1.1.0` 的 `woe_cat_apply_bank_name`、`ng_t9_c_collect_v1.0.0` 的 `woe_cat_bank_name`）出现单峰局部漂移（如 `shap_psi ~ 0.43–0.44`）及 `SCORE_PSI_YELLOW` 且其余征信/设备特征稳定时，Critic 必须识别为已知业务渠道变动引发的 **`TRAFFIC_MIX_SHIFT`**（`allow_retrain = false`），严禁误判为 `scorecard-ng` 银行名称清洗/ETL 故障或盲目触发重训；待新银行结构稳态且成熟 Vintage 样本达标后，再评估是否重训或调整 `order_apply.bank_name` 特征。
- **定位新旧表严禁混表评估与切表漂移归因**：旧表 `user_location_record`（NG 租户 `9` 覆盖率约 `68%`）与新表 `device_risk_record`（`device_risk_record.location_status = 'OK'` 覆盖率达 `88%–92.5%`）采集口径不可直接混评或混训。基于旧表训练的存量模型在线上切入新表或横跨断流/修复双阶段时（如 `ng_t9_fraud_pre_v1.0.0`），定位特征 `shap_psi` 越线（如 `d6_has_pre_credit_loc`、`d6_loc_distinct_city_cnt`）不得直接按普通模型老化处理，必须隔离在纯新表窗口独立评估或等待 V2 基于纯新表稳态窗口重训；同时预警 UG 现役含定位特征模型（`ug_t89_90_91_a_credit_v2.0.0`、`ug_t89_90_91_a_order_v1.0.0`），待 UG 正式由 `user_location_record` 切至 `device_risk_record` 后同样严禁新旧表混评。
- **12 月节假日季节性波动防误判重训**：12 月中下旬（圣诞/新年季）存在阶段性放款件均变动与节假日还款延迟波动；单凭 12 月账期 FPD 坏账率上扬或校准缺口扩大，**严禁**据此直接判定模型永久性校准老化，亦不得仅用纯节假日样本急于重训或重校准。Critic 必须结合节前历史表现与同窗主模型对照综合判断，待节后正常账期样本成熟后再复核校准水位与重训必要性。
