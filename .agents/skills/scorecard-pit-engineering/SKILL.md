---
name: scorecard-pit-engineering
description: >-
  Use when authoring or debugging PIT SQL spines, Parquet/SQL timestamp transforms,
  or cross-table monitoring queries in scorecard-modeling to avoid Pandas 2.0
  datetime64[us] thousand-second skew, early coverage cliffs, and MySQL 1267 errors.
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
