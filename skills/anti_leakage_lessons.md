# Skill: 风控离线建模防泄漏与稳定性反模式知识库

本知识库沉淀自生产实战踩坑教训，所有新建或迭代的评分卡/反欺诈模型在特征提取与训练阶段必须对照自检。涉及表名与字段名时，一律使用 `<表名>.<字段名>` 点号连接。

---

## 1. 就地覆盖表（In-Place UPDATE Overwrite）泄漏
- **反模式表现**：仅按 `create_time < oa.create_time` 过滤主表，但该表业务代码中存在 `updateById()` 覆盖整行记录的行为。
- **典型受害案例**：
  - `user_phone_device`：复借好人在后续订单会覆盖同一行的 `user_phone_device.device_time`、`user_phone_device.app_version_name`，导致伪造出“老版本/新上报”的虚假高区分度；
  - `user_extra.last_login_*`（如 `user_extra.last_login_device`、`user_extra.last_login_ip`、`user_extra.last_login_wifi_address`）：仅存最后一次登录状态；
  - `user_info.modify_count`、`user_info.selfie_status`、`user_info.pic_status`、`user_info.*_review_status`、`user_info.score`。
- **硬规矩**：抽数与审查前必须核对 `../XYCLoan/` 写入逻辑；凡非 Append-Only 流水表或存在 `UPDATE` 覆写的列，一律加入 `forbidden_tables` / `forbidden_feature_columns`，改用严格不可变快照（如 `netease_device_risk_check_result.*`、`user_extra.reg_*`、`user_device_update_log.*`）。

## 2. 类别列全局频次/WoE 编码泄漏
- **反模式表现**：对全量样本先统计类别频次、折叠稀有类（`min_count`）或拟合 WoE，再做时序交叉验证；或者只对数值列做了 Gate 2 扰动，忽略了 `object` / `string` / `category` 类别列。
- **硬规矩**：
  - 所有类别频次统计、稀有类折叠（`__RARE__`）与平滑 WoE 映射**必须严格在每个训练折（In-Fold）内 fit**，验证折未见类别回退 `__RARE__` 或 `0.0`；
  - 必须通过 `run_fit_transform_sentinel(..., perturb_categorical=True)` 数值+类别双扰动测试（训练输出 `max_diff == 0.0`）。

## 3. 连续分箱评估离散 WoE 造成假 PSI 警报
- **反模式表现**：对多折 OOF 拼接后的 WoE 浮点值直接用等频 10 分箱计算连续 PSI，不同折之间的微小 WoE 映射差异导致分箱边界漂移，产生 `PSI = 0.5 ~ 7.8` 的误报。
- **硬规矩**：WoE 特征的时间稳定性必须回到**原始离散类别列**上使用 `compute_categorical_psi`（由参考期冻结稀有类折叠字典后计算离散分布 PSI）进行检验。

## 4. 低信噪比场景下的全量盲搜与方向反转伪特征
- **反模式表现**：在单特征 IV `< 0.05` 的反欺诈/冷启动场景直接把 `40+` 候选特征一次性丢入树模型，单折噪声导致选出跨期方向反转的伪特征（例如 7–8 月正相关、9–10 月负相关的 `radar_bvn_info_v2.dob`、`user_loan_info.monthly_income`、`netease_device_risk_check_result.screen_bright`）。
- **硬规矩**：
  - 候选特征入模前必须通过 `check_cross_period_stability`（Early vs Recent 秩相关符号一致且无高 PSI）；
  - 优先采用浅层结构（`LGBM_GAM_Depth1` + `monotone_constraints` / 强正则 `WoE_LR_L2`）与 `10–25` 维精简常青特征集。

## 5. 目标极性（`target_polarity`）混用与空特征契约
- **反模式表现**：将现役 `a_ng_modelv2`（`good_is_1`）与工作台新建模型（`bad_is_1`）混算，或未对 `rcp_crc_risk_control_features` 进行 `crc_*` 契约对齐即直接推理，导致全 `NaN` 静默输出常数分。
- **硬规矩**：新建模型一律锁定 `target_polarity: "bad_is_1"`，导出时带齐 `feature_meta` 与 `score_scaling`（PDO `600/50`），并通过 `verify_model_parity`（`max_prob_diff < 1e-6` + 高危分显著低于低危分 + 真实坏客预测概率高于好客）门禁。

## 6. 短周期标签（`fpd1`）噪声误导训练
- **反模式表现**：直接用 `order_apply.overdue_days >= 1` 作为训练标签，引入大量 `1–14` 天支付失败/遗忘但会自愈的噪声样本，导致概率校准偏移与模型学歪。
- **硬规矩**：多标签场景下应跑 `ablate_labels`（如 `fpd15`、`fpd7`、`fpd1`）交叉评估矩阵；通常以 `fpd15` 作为主训练标签能同步在 `FPD1+` / `FPD7+` / `FPD15+` 上获得最优泛化与校准。

## 7. 首复贷建模客群误用 `order_apply.is_first` 漏掉高危首贷样本
- **反模式表现**：在 SQL `WHERE` 条件中用 `order_apply.is_first = 1` 定义首贷（或 `is_first = 0` 定义复贷）。`order_apply.is_first` 实际标记首次**提交申请**（`order_count == 0`）；若用户首笔申请被拒或放弃后再次申请并放款，该首笔放款单 `is_first = 0`、但 `is_usernew = 1`。租户 9 生产库实测该漏掉人群占比 `7.01%`（`n=830`），且风险显著高于常规首申首放（`FPD15 = 51.21%` vs `46.71%`）。
- **硬规矩**：
  - 全工作台首复贷样本划分**一律以 `order_apply.is_usernew` 为唯一真源**：首贷过滤 `order_apply.is_usernew = 1`，复贷过滤 `order_apply.is_usernew = 2`；
  - 新增卡种或分析 SQL 前必须在 `../XYCLoan/` 核实业务赋值逻辑，禁止凭列名字面猜测业务口径。

## 8. 诊断图样本内虚高、字典序分箱错乱、单调耦合与毫秒/秒单位误判
- **反模式表现**：
  1. `diagnose` / `critic-check` 缺乏 OOS 预测文件时退化为在 `Dev+Meta` 全量上评估，造成图 1/图 4/图 5 虚高；
  2. 分箱区间标签按字符串排序导致 `"-0.01"` 排在 `"-0.59"` 之前、`"100000"` 排在 `"5000"` 之前，误导单调性判断；
  3. 将特征报告方向 `risk_direction` 直接等价于树模型 `monotone_constraints`（`d3_credit_hour` 等钟形非单调特征强行加单调约束反而损效）；
  4. 把秒级字段当毫秒换算：如 `netease_device_risk_check_result.up_time` / `lock_time` 原生单位为**秒**，误按 `/ 3600000.0` 转小时导致分裂阈值全部缩成 `0.009 ~ 0.30` 小时。
- **硬规矩**：
  - `model-loop` 必须导出 `oos_eval_preds.parquet`（Expanding Fold OOF + Meta-Val），`critic-check` 默认禁止 `in_sample_warning`；
  - 诊断分箱严格按区间数值左边界升序排列；Recipe 中 `monotone_constraint`（`-1/0/1`）与展示用 `risk_direction` 解耦，非单调特征显式配 `0`；
  - 所有单位换算必须抽查生产库真实分布与 `online_transforms.py` 树阈值量级是否一致（`netease_device_risk_check_result.up_time` / `lock_time` 转小时统一 `/ 3600.0`）。

## 9. 生产从库跨表 `BVN` Collation 冲突与慢查询索引避坑
- **反模式表现**：
  1. `rcp_crc_report.bvn_number`（`utf8mb4_0900_ai_ci`）直接关联 `user_info.bvn_no`（`utf8mb4_general_ci`）或 `order_apply.bvn_no`（`utf8_general_ci`），触发 `MySQL Error 1267: Illegal mix of collations`；
  2. 在过滤条件中对索引列包函数（如 `DATE_ADD(order_apply.first_must_refund_time, INTERVAL 15 DAY) < CURRENT_DATE()`）或在 `rcp_product_credit` 批查中写 `WHERE tenant_id = 9 AND user_id IN (...)` 导致放弃 `user_id` 高选择性索引、查询超时。
- **硬规矩**：
  - 跨表 `BVN` 关联显式指定被驱动表同序校验：`crc.bvn_number = cu.bvn_no COLLATE utf8mb4_0900_ai_ci`，既消 Error 1267 又保留 `idx_bvn_number` 索引可下推（Sargable）；
  - 到期成熟过滤改写为常量侧算术 `order_apply.first_must_refund_time < DATE_SUB(CURDATE(), INTERVAL 15 DAY)`；批查 `rcp_product_credit` 优先直接 `WHERE user_id IN (...)`（命中主索引后再于内存或外层按 `tenant_id` 过滤）；
  - 探查生产从库表结构与索引时，**严禁**跨十余张业务大表全局扫描 `INFORMATION_SCHEMA.STATISTICS`（易触发 60s 超时）；一律改为逐表执行轻量 `SHOW COLUMNS` / `SHOW INDEX`。

## 10. 跨仓只读动态加载在线推理模块的依赖隔离与缓存残留陷阱
- **反模式表现**：`sc_modeling.gates.parity_gate.load_online_predictor_module()` 通过 `exec_module` 加载 `../scorecard-ng/app/algorithm/risk_score_predictor.py` 时，在线仓新增顶层 ORM 依赖（如 `from sqlmodel import text`）会导致离线建模环境抛出 `ModuleNotFoundError`；若未在异常路径清理 `sys.modules[module_name]`，还会残留半初始化模块，导致同进程后续所有用例误报 `AttributeError: ... has no attribute 'PurePythonTreePredictor'`。
- **硬规矩**：
  - 严禁为兼容在线顶层导入向 `scorecard-modeling/pyproject.toml` 膨胀引入在线 Web/ORM 依赖；加载期缺失纯在线顶层模块时，须在 `exec_module` 期间临时注入最小 stub 并于 `finally` 还原；
  - `exec_module` 异常路径必须立即执行 `sys.modules.pop(module_name, None)`，且缓存命中必须校验目标符号（`PurePythonTreePredictor`）存在。

## 11. 线上 Shadow 日志监控的极性二次翻转、中文键名与静默丢单陷阱
- **反模式表现**：
  1. 因历史冠军 `a_ng_modelv2` 的 `model_meta.json` 为 `good_is_1`，监控层误对 `rcp_risk_score_shadow_log.primary_prob` 再次执行 `1 - p` 翻转（线上写入前已完成 `risk_prob = 1.0 - good_prob`，`primary_prob` 与 `shadow_prob` 均为违约概率 $P_{\text{bad}}$，二次翻转会导致冠军 KS/AUC/Swap-Set 彻底反转）；
  2. 直接按英文特征名读取 `rcp_risk_score_shadow_log.shadow_feature_scores` JSON（线上实际落库键名为 `model_meta.json["feature_meta"][feat]["name_cn"]` 中文名，直查英文名会静默全 `NaN`）；
  3. 仅查 `rcp_risk_score_shadow_log` 单表判断线上健康度（因 `_run_and_log_ng_a_shadow` 为零污染主路会静默吞异常并 rollback，单表无法暴露旁路大面积丢单）。
- **硬规矩**：
  - 监控读取 `rcp_risk_score_shadow_log.primary_prob` 与 `rcp_risk_score_shadow_log.shadow_prob` 一律直按 $P_{\text{bad}}$ 对比，严禁二次翻转；
  - 解析 `shadow_feature_scores` 必须通过 `monitor_baseline.json` 的 `feature_name_map` 双向兼容中/英文键名；
  - 每日巡检必须以 `rcp_risk_score` 主路去重 BVN 为分母核算 Shadow 写入覆盖率（`< 95%` 触发 `RED / LOW_SHADOW_COVERAGE` 并阻断重训与放量）。

## 12. 复借 B 卡辛普森悖论、采集开关伪信号与缺失/极值口径守恒
- **反模式表现**：
  1. **梯队混叠触发辛普森悖论**：复借队列中结清笔数越多风险天然越低（如租户 9 `order_apply.is_usernew = 2`：`1` 笔 FPD15 `39.91%` vs `7+` 笔 `17.18%`），导致 `credit_demotion_cnt`、`hist_dpd3_plus_cnt` 等累计逾期/降额计数在全局呈负相关，但在结清梯队内部（`1`/`2~3`/`4~6`/`7+`）仍或反转为正相关；
  2. **时序采集开关伪装单调特征**：`loc_cnt_90d` 等随系统上线阶段变化的采集特征在 `NaN` 缺失期违约率（`~24.0%`）显著低于非空期（`37.8%`），非空桶呈 U 型，却靠 `default_left=true` 骗过 `mono=+1`；
  3. **极值未截断与低覆盖分类凑数**：`user_info.monthly_income`（高至 `500,000,000 NGN`）或超长复借间隔（`> 90 天`）引发尾箱畸变；低覆盖类别 WoE（`12%` 覆盖）或 `0.00%` TreeSHAP 贡献的 WoE 特征平白引入线上字典维护成本；
  4. **线上无流水错填 `0` 破坏离线缺失分支**：离线提取时 `order_repay` 无最近结清单匹配行时 `prev_repay_partial_77_cnt` 为 `NaN`，线上 `COUNT(*)` / `sum` 若未区分空结果直接填 `0`，会把样本误推入有流水的 `0` 值分箱。
- **硬规矩**：
  - 复借 B 卡筛选特征必须在 4 结清梯队（`1`/`2~3`/`4~6`/`7+`）内逐一做 Spearman 方向体检，因果违背者直接剔除，梯队内显正相关的逾期占比/趋势锁 `mono=+1`；
  - 严禁保留 `loc_*` 采集期敏感列及纯存在性指示开关（`nd_has_record`、`repay_has_records`、`crc_has_pit_report`、`crc_report_status`）；高偏态收入（`<=0` 置 `NaN`、设合理上限如 `5,000,000`）与复借间隔（上限截断 `2160.0` 小时）必须在离线变换与线上 ETL 双端同步截断；
  - 类别特征门槛 `coverage >= 60%`，若 `lgbm_depth3` 实际 TreeSHAP 占比近 `0%` 应果断精简为纯数值配方以消除线上 WoE 字典依赖；
  - 线上特征抽取器（如 `scorecard-ng` `extract_ng_b_t9_adjust_v1_features`）遇到子表无匹配流水行（`len(rows) == 0`）时必须保持 `np.nan`，严禁默认补 `0`。

## 13. B 卡 OOT 冷启动对照窗 PSI 虚高与监控 `is_new` 口径错配
- **反模式表现**：
  1. **冷启动早期窗对比稳态 OOT 导致 PSI 假报警**：`oot_release` 探针取 `Dev` 最早前 500 笔冷启动样本（`2024-04 ~ 2026-01`，首笔结清客群占比 `71.0%`、均风险 `0.3913`）对比末期稳态 OOT（`2026-10 ~ 2026-11`，首笔仅占 `28.98%`、均风险 `0.3311`），算出 `oot_prob_psi = 0.50834` 误触发漂移警报，而稳态相邻窗真实 PSI 仅 `0.01367`（`Meta-Val vs OOT`）与 `0.02090`（`Dev 尾 3000 vs OOT`）；
  2. **无冠军 B 卡线上 `is_new` 编码差异与分母缺失**：`ng_t9_b_adjust.yaml` 配置 `is_new: 0`（对外 B 卡语义），但业务表 `order_apply.is_usernew = 2` 且 `XYCLoan` 旁路传参 `is_new = 2`，使 `rcp_risk_score_shadow_log.is_new` 落库为 `2`，且该客群无现役 `rcp_risk_score` 冠军记录。
- **硬规矩**：
  - 评审 B 卡 `release-oot` 的 `oot_prob_psi` 时，若与特征 PSI / `ECE` 相悖，必须补充核算 `Meta-Val vs OOT` 与 `Dev 尾窗 vs OOT` 分数 PSI 进行交叉印证；
  - 接入/启用无冠军 B 卡的 `monitor-daily` / `monitor-vintage` 前，必须核对监控查询对 `rcp_risk_score_shadow_log.is_new` 与 `order_apply.is_usernew` 是否兼容 `in (0, 2)`，以及无冠军场景下覆盖率分母的统计口径。

## 14. UG 结清调额 B 卡实战陷阱：负用款天数、0 占位入网日、停投老客租户泛化与钱包双键索引
- **反模式表现**：
  1. **负数用款天数与到期 U 型特征强加单调约束**：`order_apply.last_refund_time - order_apply.loan_time` 因极少数时钟回拨/提前入账出现负值（低至 `-2.6` 天），且 `prev_hold_days` 实测呈“临近 7 天到期风险最低、过早闪电借还与逾期晚还均偏高”的 U 型分布，强配 `monotone_constraint: +1` 被 Critic `03_bin_monotonicity.png` 驳回；
  2. **日期整数列用 `0` 作缺失占位混入老号分箱**：`radar_dt_phill_customer_202411.gsm_nrd` 为 `YYYYMMDD` 整数，线上存在 `0` 占位符；若不清洗为 `NaN`，树模型会将其归入“极老号段（远早于 2007 年）”最左侧低危叶子，污染单调方向；
  3. **停投新客的小体量高复借租户误判为不可共用或直接照搬拦截百分比**：如 UG 租户 `85`（长期停投首贷、`Tier 7+` 占 `86.9%`）表面整盘坏账率仅 `5.8%–6.9%` 看似异质，实测同梯队违约率与 `89/90/91` 同源且零样本 `AUC = 0.90 / KS = 0.74`，但直接套用 `89/90/91` 的“Top10% 分数线 `<= 625.8`”实际仅拦截 `2.37%`；
  4. **未命中优先键时全量拉取 `radar_dt_phill_customer_202411.kyc_id_num` 触发断连**：对大量 `NIN` 直接 `IN (136+)` 批量查询极易触发 `Lost connection (2013)`。
- **硬规矩**：
  - 实际用款天数（`prev_hold_days` 等时间差特征）离线与线上双端强制执行物理非负清洗 `max(0.0, ...)`；非单调 U 型特征在 Recipe 中必须配 `monotone_constraint: 0`；
  - `radar_dt_phill_customer_202411.gsm_nrd` 等 `YYYYMMDD` 整型日期在离线变换与线上 ETL 中一律增加下界清洗（`< 19800101.0` 含 `0` 置 `np.nan`）；
  - 停投新客小体量老客租户推荐执行 **“剔除训练（防样本权重污染）+ Out-of-Tenant 零样本验效 + 线上复用主模型 + 策略按绝对 PDO 分数/违约概率设限（禁止按固定拒单比例强行对齐）”**；
  - 离线拉取 `radar_dt_phill_customer_202411` 必须先批量走 `kyc_msisdn` 主索引，**仅对未命中手机的剩余极少数 `NIN`** 按 `chunk_size <= 20`（或 `350` 配 `MAX_EXECUTION_TIME` + 断连重连 + 缓存）查 `kyc_id_num`。

## 15. 生产只读库低带宽与 `rcp_risk_score` 无二级索引的 SQL 侧 PIT 聚合范式
- **反模式表现**：
  1. **明细流式回传触发跨区带宽瓶颈**：生产只读从库（`tmp/.env.prod`）本地执行 `GROUP BY` / `JOIN` 极快（`0.4–4s`），但跨区网络行回传速率仅 `~8–10 KB/s`；将上万条 `rcp_risk_score` 或 `order_apply` 明细拉回本机再做 `pandas.merge_asof` 极易超过 `120s` 超时；
  2. **`rcp_risk_score` 倒序扫主键卡死**：`rcp_risk_score` 仅有 `PRIMARY(id)`、无 `model` / `create_time` 二级索引，执行 `WHERE model = ... ORDER BY id DESC LIMIT 500` 会诱导优化器倒序全表扫描；
  3. **隐式类型错配**：`rcp_risk_score.tenant_id` 存储为 `VARCHAR`（如 `'200'`），而 `order_apply.tenant_id` 为整型，直接关联易引发隐式转换或内存拼接类型不匹配；
  4. **大 JSON 过量抽样**：一次拉取 `500` 条 `rcp_risk_score.feature_scores`（约 `250 KB+`）在低带宽下耗时超 `25s`。
- **硬规矩**：
  - 对生产只读库做线上模型健康度/Vintage 评估时，**优先在 MySQL 8 服务端完成 PIT-safe 关联与聚合**：使用 `WITH` CTE + `ROW_NUMBER() OVER (PARTITION BY oa.id ORDER BY rs.create_time DESC, rs.id DESC) = 1` 取下单前最新打分，按 `(tenant_id, ym, ROUND(risk_probability, 2), FLOOR(total_score / 5) * 5)` 精细分桶聚合后仅回传 `< 1,000` 行给 Python 加权计算精确 AUC/KS，5 分箱单调性直接由 SQL `NTILE(5)` 回传 `5` 行；
  - `rcp_risk_score` 与 `order_apply` 联表时显式对齐类型：`oa.tenant_id = CAST(rs.tenant_id AS UNSIGNED)` 且优先走 `order_apply.idx_uid(user_id)`；
  - 抽查 `rcp_risk_score.feature_scores` 严禁写 `WHERE model = ... ORDER BY id DESC LIMIT N`，改为先 `SELECT MAX(id)`（`< 0.5s`）再按 `id >= max_id - 30000 LIMIT 100` 控制在 `<= 100` 条以内。

## 16. 提单 B 卡（`order_approval`）还款覆写列、`sql_lint` 别名映射与 `qcut` 二值塌缩陷阱
- **反模式表现**：
  1. **将还款覆写列当作不可变申请参数**：在提单锚点 `T_order = order_apply.create_time` 直接读取 `order_apply.coupon_amount` 等参数，但 `XYCLoan` `OrderServiceImpl` 会在用户后续还款/核销时就地改写该列，造成未来信息泄漏；
  2. **跨别名禁列与 SQL/Transform 列不一致**：`sql_lint.py` 会把所有别名（`oa` / `hist` / `prev`）还原为 `order_apply.<col>` 并按 `forbidden_feature_columns` 强拦截；若 SQL 因禁列裁剪了非核心历史辅助列（如 `order_apply.reduce_amount`），而 `features/*_transforms.py` 仍直接 `df["hist_reduce_amount"]`，在脱离自定义 `tmp/` 抽数脚本、直接用原生 PIT SQL 抽取时会触发 `KeyError`；
  3. **`pd.qcut` 塌缩强预测二值/高度集中特征**：对满额借款标识 `apply_is_full_utilization`、间隔被拒次数 `between_settle_order_rejected_cnt` 等稀疏或二值特征直接调用 `pd.qcut(q=5, duplicates="drop")` 会塌缩成 `1` 箱，算出伪 `IV = 0.0` 并将其漏选（实测 `apply_is_full_utilization` 真实 `iv_dev = 0.1133`，OOT SHAP 居首达 `17.24%`）。
- **硬规矩**：
  - 凡 `order_approval` 提单特征建模前必须核查 `XYCLoan` 还款更新代码，将 `order_apply.coupon_amount` 列入 `forbidden_feature_columns`；
  - `features/*_transforms.py` 对非 Spine 必填的辅助列与衍生标志位一律加 `col in df.columns` 判空/派生回退，确保既能兼容高速 `tmp/` 抽数缓存，也能无报错直跑 `data/pit_sql/<card>/` 原生 SQL；
  - 特征筛选脚本对 `nunique <= 10` 的低基数数值特征一律跳过 `pd.qcut`，直接按离散原生取值计算分箱 IV。

## 17. BVN 双渠道列漂移、缓存残留禁列与「规则 + 评分卡」联合挖掘反模式
- **反模式表现**：
  1. **将渠道切换写列差异误判为上游断流**：NG BVN 老渠道 `EASE_ID`（`EaseIdHandler`）双写 `radar_bvn_info_v2.mobile` 与 `phone_number/phone_number2`，而新渠道 `YOU_VERIFY`（`YouverifyHandler`）仅写 `radar_bvn_info_v2.mobile`；离线 SQL 若仅抽 `phone_number` 会在切量后暴跌至 `< 2%` 并误杀有效特征/规则（实际 `radar_bvn_info_v2.mobile` 与 `user_info.bvn_phone` 稳定 `99.6%`）；线上若漏查覆盖 `81%+` 的 `radar_bvn_info_v2.middle_name` 会导致姓名 Jaccard 规则彻底失配；
  2. **`user_info` 职业/支出复贷回填泄漏与缓存 Parquet 残留禁列**：`user_info.employment_type / monthly_expenses / industry / years_of_employment` 存在首贷结清后复贷原地回填泄漏（严格 PIT 的 `user_loan_info.*` 仅覆个位数，而 `user_info.*` 任意取值 FPD15 异常低至 `~21%`）；历史落盘的 `domain_device_legacy.parquet` 仍物理残留 30 个 `user_phone_device.*`（`upd_*`）禁列，直读 Parquet 会绕过 SQL Gate 1；
  3. **未做 Swap-Set 边际评估与 OOT 裁决直接全集叠加规则**：Dev 盲筛全集（11 拒 + 7 捞）直接叠加在 OOT 反致坏账恶化 `+39.7 ~ +56.3 bps`；硬拒与捞回冲突单实测 OOT FPD15 达 `66.7%`；未审计上游现役规则排序（如 `rule_set_id = 40` `sort 101~131` 排在付费 CRC 之后）易重复挖掘或低估全量进件触发率。
- **硬规矩**：
  - 凡 NG 离线 PIT SQL 与特征契约读取 BVN 官方手机号，一律使用 `COALESCE(NULLIF(radar_bvn_info_v2.mobile, ''), radar_bvn_info_v2.phone_number) AS bvn_radar_phone`（或等价读取 `user_info.bvn_phone`），排查覆盖骤降时优先核对 `XYCLoan` 新老渠道 Handler 落库代码；
  - 严禁读取 `user_info.employment_type / monthly_expenses / industry / years_of_employment` 作为首贷特征；读取历史缓存 Parquet 时必须强制按表/列白名单剔除 `upd_*` 等禁用残留列；
  - 规则挖掘必须遵循 **“先审计 `XYCLoan` 现役规则去重 → Dev 算叠加现役评分卡的 Swap-Set 边际净增量 → 通过/捞回规则逐列缺失注入 Fail-Closed 单测 + 严禁绕过硬拒 → Locked OOT 一次性裁决”** 闭环。

## 18. 复贷提单 B 卡展期子单污染、`order_extra` 覆写黑名单与新 Profile 路由/配方对齐
- **反模式表现**：
  1. **展期子单混入提单建模与共债计数**：UG 复贷队列中 `order_apply.loan_type = 'EXTENSION'` 展期子单占比约 `10.5%`（`89/90/91` 实测 `3,531` 笔、`85` `56` 笔）且复用母单 `order_extra` 记录，直接纳入会扭曲提单样本密度与共债指标；
  2. **仅拉黑 `order_apply.coupon_amount` 漏掉其余机人审/贷后覆写列**：`XYCLoan` 在机审及贷后核销/催收分单阶段会原地覆写 `order_apply.reduce_amount / sign_amount / repay_*_discount / head_photo_path / third_photo_path / liveness_result / liveness_score / fr_result / fr_similarity / loan_type` 及 `order_extra.approve_dispatch_status / approve_id / approve_name / approve_dispatch_time / machine_check_status / delayed_payment / last_lending_id / contract_path`；
  3. **新生产 Profile 遗漏路由注册或未回写最终 `recipe_path`**：未在 `model_loop.py` / `oot_release.py` 注册新 `card_id` 分支导致回退到 `load_multidomain_bundle`，或迭代至 `v2_1` 后仍让 `profiles/<card>.yaml` 的 `candidate.recipe_path` 指向初版 `v1` 配方。
- **硬规矩**：
  - 复贷提单 B 卡的离线 Spine、历史借还/跨租户共债 PIT SQL、线上 `scorecard-ng` ETL 与 `XYCLoan` Shadow 路由（`excludeLoanTypes: ["EXTENSION"]`）必须全链路统一排除 `COALESCE(order_apply.loan_type, 'NORMAL') = 'EXTENSION'`；
  - `order_extra` 仅 `order_extra.ip_address / wifi_address / order_devicetoken / app_package` 为不可变提单环境快照，上述机审/贷后覆写列必须全量加入 `forbidden_feature_columns`；
  - 新建生产 Profile 须同步检查并补齐 `src/sc_modeling/loop/model_loop.py`（`_load_loop_frame`）与 `src/sc_modeling/critic/oot_release.py`（`uses_loop_transforms`）的对称分支；多轮配方收敛定稿后、运行 `critic-check` / `release-oot` 前，必须同步更新 `profiles/<card>.yaml` 的 `candidate.recipe_path` 并复跑 `pit-lint`。

## 19. UG 授信前置实证禁表/口径清单与并发抽数 SQL 契约对齐红线（`ug_t89_90_91_fraud_pre_v1.0.0`）
- **反模式表现**：
  1. **误用 `order_apply.is_first = 1` 替代 `order_apply.is_usernew = 1`**：UG 租户 `89/90/91` 存在大量首申被拒后重申放款订单（`is_usernew = 1 AND is_first = 0`），直接用 `is_first = 1` 会遗漏真实首贷样本；
  2. **盲目复用 NG 埋点表或凭经验直觉接入授信后表/黑产标签**：`device_risk_record` / `device_risk_detail` / `device_app_feature` 在 UG 全租户当前为 `0` 行；`user_emergent_contact_info`（`< anchor_time` 仅 `0.4%–1.4%`）与 `user_wallet_account`（同秒竞态 `4.6%–7.2%`）属授信后/竞态落库；`user_wallet_acgetmsisdnkycinfo` 已于 `2025-12-27` 停更淘汰；`user_extra.reg_device` 是终端类型枚举（`4`=Android 占 `99.98%`）而非设备 ID；`user_device_update_log` / `user_app_instance_id_update_log` 自 `2026-03` 起新客首绑会插 1 条记录；`netease_device_risk_check_result.hit_infos` 中 `adb调试`/`通用Root`/`wifi代理` 坏账率低于均值；
  3. **并发加速抽数脚本与原生 `data/pit_sql/*.sql` 输出列脱节**：临时加速脚本多派生的关键列（如 `other_has_overdue`、`pit_has_settled_repay`、`wallet_match_source`）未回写原生 SQL，导致标准 `sc-model extract` 走 `_select_allowlist` 补 `NaN` 后 `fillna(0.0)` 静默清零核心特征与规则。
- **硬规矩**：
  - UG 首贷主干 Spine 必须严格采用 `order_apply.is_usernew = 1`（禁用 `order_apply.is_first = 1`）；
  - UG `credit_granting` V1 严禁引用 `device_risk_record*`、`user_emergent_contact_info`、`user_wallet_account`、`user_wallet_acgetmsisdnkycinfo`；换机/重装必须以记录数 `>= 2` 判定；`hit_infos` 仅 `未插入SIM卡`/`开启VPN`/`改机工具`/`开发者模式` 实证呈正向风险，严禁凭经验盲拒；
  - 凡使用并发/分表脚本加速抽数，额外派生的全部列必须同步补全至 `data/pit_sql/<card>/*.sql` 并在单元测试中验证“原生 PIT SQL 字段结构 → `*_transforms.py` 输出”完全一致。

## 20. 跨折 OOF WoE 辛普森悖论 U 型倒挂与无状态编码优先原则
- **反模式表现**：`woe_cat_nd_network_type`（来源 `netease_device_risk_check_result.network_type`）单折 3 折 AUC 全部 `> 0.51`、早晚离散 `PSI = 0.001`，但在全量扩展窗口 OOF 拼接后，`03_bin_monotonicity.png` 出现 **`+9.0pp` U 型倒挂**（最低 WoE 箱 `[-0.24, -0.045]`，`n=981` 坏账率 `49.2%` vs 第 2 箱 `40.2%`）。拆解发现第 1 箱 `75%` 样本来自坏账率更高的 `2026-10`（主类别 `4.0` 在 Fold 1 拿到的 OOF WoE 略低于 `2026-11/12`），属跨折基准坏账率漂移引发的辛普森悖论，且诱使树模型在窄区间 `-0.045 ~ -0.032` 学入折间噪声。
- **硬规矩**：
  - 遇到 `woe_cat_*` 出现 U 型倒挂但单折指标稳定时，必须先在 Dev-Only 内按「月份 × 原始类别」拆解 OOF 分箱，区分真实跨月反转与跨折基准漂移假倒挂；
  - 对基数小、物理语义清晰且早晚排序稳健的类别列（如 `netease_device_risk_check_result.network_type` 中 `3G/4G` 蜂窝 vs `WiFi/UNKNOWN`），优先用**无状态二元/数值特征**（如 `nd_is_wifi_or_unknown`）替代折内 WoE，从根源消除辛普森悖论与线上 WoE 字典维护成本。
