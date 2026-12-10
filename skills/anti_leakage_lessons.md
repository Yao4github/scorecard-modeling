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
