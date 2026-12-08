# Skill: LightGBM 评分卡单调约束与 PDO 600/50 刻度规范

## 1. 统一建模与目标口径
- 统一采用 **`y = 1` = Bad（违约）**，`objective = "binary"`。
- 控制复杂度防过拟合：建议 `max_depth` ∈ `[3, 5]`、`num_leaves` ∈ `[8, 24]`、`min_child_samples` ∈ `[30, 100]`、高 L2 正则（`reg_lambda` ∈ `[3.0, 15.0]`）、开启 `colsample_bytree`（`0.5~0.8`）。
- 入模维度控制在 **15~25 维**，优先剔除冗余高相关特征（$|r| > 0.95$）与高漂移特征（月度 PSI $> 0.25$）。

## 2. 单调性约束（Monotone Constraints）
对具备清晰金融因果的连续特征施加单调约束（`+1` 表示值越大违约概率越高，`-1` 表示值越大违约概率越低，`0` 不约束）：
- 正向风险（`+1`）：最大逾期天数、近 1 月查询次数、逾期金额占比、不良授信笔数、微金融账户占比；
- 负向缓释（`-1`）：正常履约账户占比、无诉讼账户率、担保覆盖率、最近逾期距今天数。

## 3. PDO 线性刻度与线上契约导出
- 标准刻度参数：`BaseScore = 600`，`PDO = 50`，`Factor = 50 / ln(2)`，截断区间 `[300, 850]`。
- 在 `target_polarity = "bad_is_1"` 下，线上 `PurePythonTreePredictor` 推理公式：
  - `base_points = round(600.0 - Factor * base_value_bad, 2)`
  - `feature_points[f] = round(-shap_bad[f] * Factor, 2)`
  - `total_score = round(base_points + sum(feature_points.values()), 2)`
- 导出 `model_meta.json` 时必须包含 `target_polarity`、`features`、`feature_meta`（含 `name_cn`）、`score_scaling`、`cutoffs`、`score_cutoffs` 与 `tree_structure_dump`，并通过 Gate 5（`verify-parity`）误差 `< 1e-6` 校验。
