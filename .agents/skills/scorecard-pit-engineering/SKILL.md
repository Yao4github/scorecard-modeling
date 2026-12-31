---
name: scorecard-pit-engineering
description: >-
  Use when authoring or debugging PIT SQL spines, Parquet/SQL timestamp transforms,
  entity graph aggregations, or cross-table monitoring queries in scorecard-modeling to
  avoid Pandas 2.0 datetime64[us] thousand-second skew, early coverage cliffs, MySQL 1267
  errors, multi-tenant user_id graph dilution, NetEase storage unit skew, unindexed lookups,
  UG YoPayment status=77 multi-part settlement skew, and user_location_record -> device_risk_record migration cliffs.
---

# PIT 特征工程与跨表查询避坑指南

本技能沉淀离线特征提取（`features/*_transforms.py` / `data/pit_sql/`）与监控取数（`src/sc_modeling/monitor/`）的高频数据工程红线。凡引用库表字段统一使用 `<表名>.<字段名>`。

---

## 1. Pandas 2.0 时间分辨率与 `_ts_to_sec` 转换红线

- **缺陷机制**：Pandas 2.0 读取 Parquet 默认可能采用微秒分辨率 `datetime64[us]`（或 `s/ms/ns`），直接写 `pd.to_datetime(series).astype("int64") // 1_000_000_000` 会把时间差缩小 `1000` 倍，导致离线树分裂阈值与线上真秒评估严重错位。
- **唯一合规写法**：统一通过分辨率无关的 Timedelta 计算：
  1. 先 `ts = pd.to_datetime(series, errors="coerce")`；
  2. 若 `getattr(ts.dt, "tz", None) is not None`，先 `ts.dt.tz_convert("UTC").dt.tz_localize(None)` 归一到 UTC naive；
  3. 使用 `(ts - pd.Timestamp("1970-01-01")).dt.total_seconds()` 转为秒级数组（NaT 自动保持 `NaN` 或显式掩码处理）。
- **回归基准**：新增或修改时间差计算逻辑时，必须参照 [test_ts_to_sec_unit.py](../../../tests/test_ts_to_sec_unit.py) 覆盖 `s` / `ms` / `us` / `ns`、`tz-aware` 与 PIT 图谱滑窗单测。

---

## 2. 早期埋点覆盖断崖的稳态起点锚定

- **缺陷机制**：`data/pit_sql/<card>/spine.sql` 机械使用大跨度滚动窗口（如 `INTERVAL 365 DAY`）时，会把早期埋点未全量上线阶段的缺数样本混入训练集，引发特征覆盖阶跃与跨期方向反转伪信号。
- **操作准则**：
  1. 执行 `sc-model eda` 发现 D1/D2/D4 等关键域在早期月份覆盖率存在显著断崖时，严禁保留断崖期样本强行拟合；
  2. 将 `spine.sql` 的 `order_apply.create_time` 起点锚定至稳态起始日（如 `AND oa.create_time >= '2026-04-01'`）；
  3. 同步更新 `features/recipes/<recipe>.yaml` 与 `profiles/<card>.yaml` 中 `candidate.recipe_path` 并复跑 `sc-model pit-lint --profile <card> --domains all`。

---

## 3. 跨表 `BVN` Collation 冲突（MySQL Error 1267）分表内存二分范式

- **缺陷机制**：`rcp_risk_score_shadow_log.bvn_no` 与 `order_apply.bvn_no` / `rcp_crc_report.bvn_number` 等表存在字符集排序规则差异，直接跨表 `JOIN` 会触发 MySQL `1267` 错误；而强行包裹函数转化又可能使索引失效。
- **唯一合规写法**：在监控/评估取数层（参考 [data_loader.py](../../../src/sc_modeling/monitor/data_loader.py) `fetch_shadow_vintage_bundle`）拆分为**两段单表只读查询**（各自命中单表索引），回到 Python 内存按实体键执行基于时间序的 **PIT 二分匹配**（并附带对应单测，参考 [test_monitor_bvn_vintage.py](../../../tests/test_monitor_bvn_vintage.py)）。

---

## 4. 多马甲租户集群设备/实体图谱必须按自然人去重

- **缺陷机制**：UG 马甲集群（`tenant_id in (85, 89, 90, 91, 92)`）或 NG 多租户下，同一自然人跨租户会生成多个 `user_id`。若设备图谱仅按 `other.user_id <> current.user_id` 计数，会将“同人跨租户复借好客”与“一机多 NIN/BVN 黑产母机”混在一起，在下游多号规则切点后严重稀释 Lift 并引发跨月方向不稳定。
- **唯一合规写法**：
  1. 设备/实体关联图谱统一按**自然人证件号**严格 PIT 聚合：`COUNT(DISTINCT other_nin)`（排除当前 `order_apply.id_card` / `bvn_no`，无证件回退 `CONCAT('UID_', other.user_id)`，严格 `other.create_time < anchor_time`）；
  2. 将“同设备同自然人多账号数”与“同设备不同自然人历史在逾数（`other_has_overdue`）”拆为独立特征列，避免误杀跨租户良客。

---

## 5. NetEase 物理存储单位核验红线（防 1024x Train-Serve Skew）

- **缺陷机制**：生产库 `netease_device_risk_check_result.mem_total` 原生单位为 **Bytes**（`/ 1024^2` 得 MB），而 `netease_device_risk_check_result.sd_total` 原生单位为 **KB**（`/ 1024^2` 得 **GB**，`4.7~937 GB`），`netease_device_risk_check_result.up_time` 为 **秒**（`/ 3600` 得小时）。若共用统一 `_parse_storage_mb` 转换函数，会将 GB 级数值误标为 `_mb`，引发下游 `scorecard-ng` 1024 倍特征漂移。
- **唯一合规写法**：解析新数值字段前必须抽检生产样本分位数确认原生量级，拆分为独立单位函数（`_parse_mem_mb` / `_parse_sd_gb`），确保特征后缀（`_mb` / `_gb` / `_hours` / `_sec`）与实际物理单位 100% 一致并配单元测试。

---

## 6. 线上图谱/关联查询索引前置门禁与占位表剥离

- **缺陷机制**：离线高 IV 图谱列若在线上缺少二级索引（如生产 `user_extra` 114 万行中 `user_extra.gaid` 与 `user_extra.reg_device_token` 均无索引，`EXPLAIN type=ALL` 单点查询 `> 10s`），上线即引发超时雪崩；而 `netease_device_risk_check_result.device_id` 已有 `idx_device_id`（`< 2ms`）且覆盖绝大多数团伙母机。
- **操作准则**：
  1. 任何拟入模的跨行/跨账号关联查询，进入特征工程前必须先在生产只读库执行 `SHOW INDEX` + `EXPLAIN` 实测：有索引直查列归 **Tier-1**，无索引列一律归 **Tier-2**（须先在 `XYCLoan/db/scripts/` 补建幂等二级索引后才允许线上启用）；
  2. `release-oot` 通用模板生成的 `online_sql_contract.json` 与 `lineage_delta.md` 对未显式映射的域可能回落写出占位表（如 UG 中 `device_risk_record`、`user_wallet_acgetmsisdnkycinfo`），对接 `scorecard-ng` 与登记血缘时必须以 `data/pit_sql/<card>/*.sql` 实际消费表为唯一真源并剔除占位表。

---

## 7. 乌干达（UG / YoPayment）分笔累加结清双通道口径红线

- **缺陷机制**：UG 生产库存在大量 YoPayment 分笔还款结清订单（P0-4 UG S1 C 卡探查实测 **`681` 笔 / `6.8%`** 结清单靠多笔 `order_repay.status = 77` 累计金额达到 `>= order_apply.loan_amount` 结清，而全程无 `order_repay.status = 80` 终态行）。若离线 PIT SQL（`spine.sql` 候选与 `unpaid_7d` / 历史还款特征）或在线特征与候选过滤仅判断 `order_repay.status = 80`，会系统性漏计约 `7%` 已结清订单，造成假未回款/假逾期标签与 Train-Serve Skew。
- **唯一合规写法**：
  1. UG 结清判定与还清金额累计必须统一采用**双通道结清口径**：存在 `order_repay.status = 80` 终态行 **OR** 截断时刻前累计 `SUM(CASE WHEN order_repay.status = 77 THEN order_repay.repay_amount ELSE 0 END) >= order_apply.loan_amount`（与订单终态一致性实测达 **`99.98%`**）；
  2. 离线 `data/pit_sql/ug_*/` 与在线 `scorecard-ng/app/core/etl.py`（及批量候选池筛选）的 UG 还款判断必须保持 100% 同源，且查 `order_repay` 统一按 `order_repay.order_no IN (...)` 走 `idx_order_no` 索引，严禁按无索引 `order_id` 关联或向 NG 逻辑混入 `status = 77`。

---

## 8. 千万级巨表 `radar_dt_phill_customer_202411` 防全表扫描与只读会话超时红线

- **缺陷机制**：
  1. 生产表 `radar_dt_phill_customer_202411`（约 `2,770` 万行 / `44.7 GB`，Buffer Pool 仅 `1 GB`）上执行 `WHERE (rdp2.kyc_msisdn = ... OR rdp2.kyc_id_num = ...)` 或在索引列 `radar_dt_phill_customer.kyc_msisdn` 套用 `RIGHT(rdp2.kyc_msisdn, 9)` 时，MySQL 优化器会放弃索引并退化为 `DEPENDENT SUBQUERY + type = ALL` 全表扫描；
  2. 客户端仅配 `pymysql` `read_timeout` 时，网络断连不会通知 MySQL 服务端中止查询，导致 `executing` 长查询在只读库上空转数天（`max_execution_time = 0`）并阻塞 Undo Purge 与 Grafana 看板。
- **唯一合规写法**：
  1. **拆分 `COALESCE` 双单列索引子查询**：将主匹配 `radar_dt_phill_customer_202411.kyc_msisdn = CONCAT('256', RIGHT(oa.user_phone, 9))` 与兜底 `radar_dt_phill_customer_202411.kyc_id_num = oa.id_card` 拆分为 `COALESCE((SELECT ... WHERE kyc_msisdn = ... LIMIT 1), (SELECT ... WHERE kyc_id_num = ... LIMIT 1))`，严禁对大表索引列套用 `RIGHT()` 等函数（由 [sql_lint.py](../../../src/sc_modeling/pit/sql_lint.py) Gate 1 规则 `UNINDEXED_LARGE_TABLE_OR` / `FUNCTION_ON_INDEXED_COLUMN` 自动拦截）；
  2. **强制注入服务端会话超时**：所有只读连接（[extractor.py](../../../src/sc_modeling/data/extractor.py) 与 [data_loader.py](../../../src/sc_modeling/monitor/data_loader.py)）建立时必须下发 `init_command="SET SESSION max_execution_time = <ms>"`（默认对齐 `read_timeout * 1000`，支持 `SC_DB_MAX_EXECUTION_TIME_MS` 显式配置）。

---

## 9. NG 租户 9（E4moni）彻底关闭 OPay 渠道后的 `order_apply.bank_name` 结构断层

- **业务变更机制**：租户 `9`（E4moni）已彻底关闭 **OPay** 收款/放款渠道，历史样本中 `order_apply.bank_name` 含大量 OPay 记录，而当前及未来线上客群已完全无 OPay 通道，形成跨期分布断崖与 WoE 映射偏移。
- **建模与特征工程准则**：
  1. 后续新建或重训租户 `9` 提单/贷后模型（如 `ng_t9_a_order` V2、`ng_t9_b_order`、`ng_t9_c_collect` V2）涉及 `order_apply.bank_name` 时，严禁不加区分地将关闭 OPay 前的历史银行 WoE 直接外推至无 OPay 的线上客群；
  2. 须在关闭后的稳态窗口重新评估 `order_apply.bank_name` 有效信息量与月度覆盖/PSI 稳定性，或通过消融决定降权/剔除银行名称类别特征。

---

## 10. 定位数据由 `user_location_record` 迁至 `device_risk_record` 的口径隔离与兼容红线

- **业务迁移事实（2026-11 起）**：`XYCLoan` 新上报接口 `POST /device/uploadDeviceRiskData` 统一落表 `device_risk_record`（主表含标量与定位 JSON）与 `device_risk_detail`（大 JSON 附表）。NG 租户 `9` 自 `2026-11-20 14:32:49` 起彻底停止向 `user_location_record` 写库（租户 `8` / `200` 同步骤降 `99.7%–99.9%`，`2026-12` 全月仅 `16` / `86` 条）；UG 租户 `85 / 89 / 90 / 91` 亦已于 `2026-12` 启动测试写入（生产实测 `2026-12` 全月 `device_risk_record` 仅 `5` 条测试数据、`user_location_record` 仍正常写入 `12,987` 条，UG 尚未切表）。仅查旧表 `user_location_record` 会导致新客定位特征（如 `d6_has_pre_credit_loc`、`d6_loc_distinct_city_cnt`）与定位规则（`REJ_11` / `REJ_08`）全面失效。
- **离线评估与训练口径红线（严禁新旧表混评/混训）**：
  1. 两表存在结构性覆盖断层（NG 租户 `9` 旧表 `user_location_record` 覆盖率约 `68%` vs 新表 `device_risk_record` 在 `device_risk_record.location_status = 'OK'` 下覆盖率达 `88%–92.5%`），且采集触发时机与 `locality` 密度不同；**严禁将旧表与新表通过 `UNION ALL` 合并进同一离线训练、OOT 或监控评估窗口**（尤其对 `d6_has_pre_credit_loc`、`d6_loc_distinct_city_cnt`、`d7_loc_record_cnt` 等覆盖率/频次敏感特征）；
  2. 后续新建/重训涉及 `data/pit_sql/<card>/domain_*location.sql`（含 `data/pit_sql/ng_pre_fraud/domain_location.sql`）须按以下两条路线拆分：
     - **路线 A（推荐，用于启用新表定位特征的 V2 模型）**：将 `spine.sql` 与 `domain_location.sql` 锚定在切表后的**纯 `device_risk_record` 稳态起点**（NG 租户 `9` 为 `device_risk_record.create_time >= '2026-11-20'`），仅查新表独立建模与评估，不拼接旧表 `user_location_record`；
     - **路线 B（用于仍需跨切表前长窗口训练的模型）**：直接剔除对覆盖率/频次敏感的定位特征，不依赖跨表 `UNION ALL` 口径做离线定位特征评估；
  3. **新表字段解析口径**：`device_risk_record.tenant_id = oa.tenant_id` 且 `device_risk_record.location_status = 'OK'`，主键防冲突可用 `-drr.id AS location_record_id`；`locality` 取 `NULLIF(NULLIF(TRIM(JSON_UNQUOTE(JSON_EXTRACT(drr.location_data_json, '$.result.locality'))), ''), 'null')`，`admin_area` 取 `$.result.adminArea`，`country_name` 取 `$.result.countryName`，`gps_provider_type` 取 `$.provider`，`mock_location_flag` 综合 `device_risk_record.is_mock_settings_on = 1` 与 `LOWER(COALESCE(JSON_UNQUOTE(JSON_EXTRACT(drr.location_data_json, '$.isMock')), '')) = 'true'`，`device_risk_record.h3_index` / `device_risk_record.parent_h3_index` / `device_risk_record.gps_accuracy_meters` / `device_risk_record.grid_distance_meters` 直取标量列；
  4. **严禁在 SQL 字符串字面量中出现 `'ORDER_SUCCESS'`**（防止触发 Gate 1 `FORBIDDEN_DEVICE_RISK_STEP`），统一依赖严格 PIT 时间截断（`device_risk_record.create_time < / <= anchor_time` 且在 30/90 天窗口内）隔离授信/提单后记录；
  5. **线上兼容定位与 UG 切表预警**：`scorecard-ng` 线上 `user_location_record UNION ALL device_risk_record` 双源查询仅作为**存量旧模型过渡期的防断流兜底**，不等价于离线可混表评估；UG 现役含定位特征模型（`ug_t89_90_91_a_credit_v2.0.0`、`ug_t89_90_91_a_order_v1.0.0`）目前运行在纯旧表稳态期，未来 UG 正式切表后须同样严守新旧表隔离红线，不得混评。

---

## 11. 多源字段空串阻断 `.fillna()` 回退与无状态类别值整/浮双形态兼容红线

- **缺陷机制**：
  1. **空字符串 `""` 阻断 Pandas `.fillna()` 回退**：`rcp_crc_report.gender` 与 `rcp_crc_risk_control_features.gender` 在生产库中存在空字符串 `""`（非 `NULL`），直接链式 `.fillna(user_info.gender)` 会被 `""` 拦住，下游 `build_baseline_20_features` 将其编码为 `0.0`；在 `gender [mono=-1]` 下，`0.0` 会被误判为最高风险分；
  2. **无状态类别字符串整/浮双形态不一致**：Pandas 浮点列序列化产生的 `"3.0"` 与线上整数/字符串 `"3"` 经 `_clean_cat` 归一化后形态不同，白名单若仅写 `("3.0", "4.0")` 会静默漏匹配 `"3"` / `"4"`。
- **唯一合规写法**：
  1. 多源列按优先级回退合并前，统一先将空串、纯空白及 `"nan"`/`"NaN"`/`"None"`/`"none"`/`"null"` 转为 `np.nan`，再链式 `.fillna()`；并对残余 `gender == 0` 等异常占位显式置 `np.nan`（双端 ETL 同源对齐）；
  2. 无状态数值编码类别的白名单集合必须同时兼容整数与 `.0` 浮点字符串形态（如 `("3", "3.0", "4", "4.0")`），并在单元测试中同时传入 `"3"` 与 `"4.0"` 验证。

---

## 12. Pandas 稀疏索引与位置型 `ndarray` 隐式对齐丢样/错配红线

- **缺陷机制**：对布尔过滤后的 `pd.DataFrame`（如 `sub = df[mature_mask].copy()`，保留原始非连续稀疏行索引）直接抽取 `pd.Series`（如 `sub["p_sha"]`），再与按位置索引生成的 `np.ndarray`（如 `y`）通过 `pd.DataFrame({"x": series, "y": pd.Series(y)}).dropna()` 合并时，Pandas 会按行索引隐式对齐：所有原始索引 `>= len(y)` 的记录因 `y=NaN` 被静默丢弃（如 `ng_b_t9_adjust_v1.0.0` FPD7 实测 `510 → 479`、FPD1 `1084 → 1044`），原始索引 `< len(y)` 的记录因前置穿插未成熟行而错位配对，人为制造出 5 分箱倒挂假象。
- **唯一合规写法**：
  1. 在特征分箱、单调性校验或评估函数中合并 `pd.Series` 与 `np.ndarray` / 异源序列前，统一通过 `pd.Series(...).reset_index(drop=True)` 对齐为 `0..N-1` 位置索引（参考 [plot_diagnostics.py](../../../src/sc_modeling/critic/plot_diagnostics.py) `compute_ordered_bin_rates`）；
  2. 显式校验两列长度一致（不等长立即抛 `ValueError`），严禁依赖 `.dropna()` 静默吞掉索引错位产生的 `NaN`；
  3. 布尔筛选并 `.dropna()` 后的工作副本 `sub` 须立即执行 `sub = sub.reset_index(drop=True)`（参考 [vintage_monitor.py](../../../src/sc_modeling/monitor/vintage_monitor.py) `_evaluate_single_horizon`）；
  4. 新增或修改相关评估逻辑时，必须补充覆盖“前置/穿插无效行导致有效样本原始索引大于总数”的稀疏索引回归单测（参考 [test_phase_b_critic_scorecard.py](../../../tests/test_phase_b_critic_scorecard.py) 与 [test_monitor_ng_t9_b_adjust.py](../../../tests/test_monitor_ng_t9_b_adjust.py)）。
