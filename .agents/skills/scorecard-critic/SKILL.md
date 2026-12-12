---
name: scorecard-critic
description: >-
  Use in Layer 3 independent Critic review after `sc-model model-loop` or `evaluate`
  and before `sc-model release-oot` to eliminate Author Bias and inspect diagnostic plots
  in an isolated context.
---

# Layer 3 独立多模态 Critic 审查协议

本技能强制落实 **Maker / Checker（生成与审查解耦）** 规则，防止同一个模型在主上下文中既当运动员又当裁判（Author Bias），并避免在长主会话直接加载 PNG 诊断图造成推理缓存失效。

---

## 1. 触发时机与前置门禁
- 任何模型在调用 `uv run sc-model release-oot` 解封 Locked OOT 之前，**必须先运行**：
  ```bash
  uv run sc-model critic-check --profile <card> --meta-path <model_meta.json> --run-id <run_id> [--dataset-dir <dir> | --dataset <file>] [--report-path <model_loop_report.json>] [--rules-path <rulebook_dev.json>]
  ```
- `critic-check` 默认强校验 `oos_eval_preds.parquet`（`evaluation_mode = out_of_sample_oof_mv`）；缺失并回退样本内评估时将直接触发 `BLOCK`。
- 若同时传入可选 `--rules-path <rulebook_dev.json>`，`critic-check` 会额外执行 **3 项规则确定性检查**并将结果写入 `critic_packet.json` 的 `rules_audit` 字段：
  1. `rule_leakage_and_cliff`：核查 `source_columns` 是否触碰禁表/禁字段及依赖特征相邻月非空覆盖率是否骤降超过阈值（默认 `> 30pp`，防范渠道切换导致的字段断崖），命中泄漏或断崖直接 `BLOCK`，存在轻微波动给 `WARN`；
  2. `rule_fail_closed_safety`：对每条规则的每个依赖特征列执行全 `NaN` 缺失注入测试，非 `is_null` 条件若仍误触发则直接 `BLOCK`，显式依赖 `is_null` 谓词给 `WARN` 提示；
  3. `rule_funnel_marginal_gain`：在 **Hard-Reject-First** 顺序下评估 Dev 联合漏斗（硬拒 → 灰区捞回/快通 → 评分卡）相对纯评分卡的边际收益与拒/捞冲突率，联合漏斗出现净负收益直接 `BLOCK`，高冲突率给 `WARN`。
- 若 `critic_packet.json` 返回 `"verdict": "REJECT"`（`blocking_flags` 非空），**禁止拉起发版**：必须先根据阻塞项回到 Maker 修复特征/参数或规则后重跑 `model-loop` / `rule-mine` 与 `critic-check`。

---

## 2. 独立只读子代理审图流程（隔离上下文）
当 `critic_packet.json` 返回 `"verdict": "APPROVE_PENDING_VISUAL"` 时：
1. **禁止在主会话直接用 `read_file` 打开 5 张 PNG 诊断图**；
2. 宿主 Agent 必须通过 `invoke_subagent` 启动一个全新只读子代理（如 `research` 或独立审图角色），仅向其传入：
   - `critic_packet.json` 路径；
   - `visual_review_checklist` 中的 5 张 PNG 路径；
   - 当前卡种 Profile 的业务锚点与核心特征清单（**严禁传入任何 `tmp/oot_vault/` 索引或 OOT 数据**）。
3. **子代理逐图审阅要求**：
   - 图 1（`01_monthly_ks_auc.png`）：核查分月 KS/AUC 是否连续稳定，无某月异常飙升（暗示样本时间泄漏）或跌破阈值；
   - 图 2（`02_feature_contrib_top20.png`）：核查贡献度是否分布均衡，警惕单一疑似代理字段吞掉 `> 40%` 份额；
   - 图 3（`03_bin_monotonicity.png`）：核查横轴区间是否按数值真序严格升序、Top-6 物理量级是否合理（如小时/金额未数量级错位），及曲线形态是否与金融直觉和 `monotone_constraints`（含 `0` 非单调特征）一致；
   - 图 4（`04_pdo_calibration.png`）：核查 PDO 分数分布分离度及校准曲线对角线贴合度；
   - 图 5（`05_swap_set_matrix.png` 或 `05_decile_lift_roi.png`）：核查头部高危拦截组的坏账率 Lift 与剩余安全客群坏账降幅，并结合对应卡种单元经济（`data/analysis_sql/`）判断各 Cutoff 组是否跨越盈亏平衡坏账率。
   - 规则审查要点（仅当 `critic_packet.json` 包含 `rules_audit` 时必查）：
     - **覆盖率断崖核查**：确认所有规则依赖列在最近月份无断崖式缺失（避免如外部 KYC/BVN 渠道切换造成规则线上失效）；
     - **Fail-Closed 缺失安全核查**：确认不存在依赖字段为空却误触发通过/捞回的漏洞，并谨慎复核所有 `is_null` 类拒绝规则的防误杀边界；
     - **拒/捞冲突与联合漏斗非负收益**：确认硬拒优先级严格高于捞回/快通（Hard-Reject-First）、拒/捞冲突率处于可控区间，且联合漏斗在主流工作点（Pass 70%/75%/80%/85%）具备非负净收益，未绕过下游征信/核身防线。

---

## 3. 判决格式与回灌规则
独立 Critic 子代理仅返回 **纯文本结构化判决**（不带图片回主会话）：
- `FINAL_VERDICT`: `APPROVE` 或 `REJECT`
- `PLOT_FINDINGS`: 5 张图逐图一句话事实核对结论
- `FIX_INSTRUCTIONS`（仅 `REJECT` 时必填）：明确给出需回退给 Maker 修改的具体特征、单调约束或正则调整项，修复后必须重跑 `model-loop` 与 `critic-check`。
- `release-oot`（含 CLI 与 Python API）内置真实 CLI Trace 强门禁：解封 OOT 前自动核验 `tmp/traces/<card_id>_trace.jsonl` 存在先行的 `pit-lint` PASS、**目标 `meta_path` 最新 `critic-check` PASS（审核后未被重训覆写）** 及开发期零 OOT 访问；只有收到 `FINAL_VERDICT: APPROVE` 后，才允许人工确认执行 `sc-model release-oot`（紧急人工覆盖需显式传 `--skip-trace-gate`）。
