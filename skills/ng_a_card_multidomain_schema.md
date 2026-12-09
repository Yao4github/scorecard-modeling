# `ng_a_card` 跨仓多域数据语义图谱（自动同步）

> 由 `uv run sc-model schema-sync` 从 `../XYCLoan` 与 `../app-android` 只读源码自动生成；字段引用严格遵循 `<表名>.<字段名>`。

## 1. 后端库表实体汇总

| 表名 | 字段数 | 来源职责 |
| :--- | :---: | :--- |
| `device_risk_record` | 104 | 设备风控主记录实体 |
| `device_risk_detail` | 16 | 设备风控详情附表实体 |
| `device_app_dict` | 17 | 设备 App 包名归类标准字典表实体 |
| `device_app_feature` | 26 | 设备上报 App 风控衍生特征快照表实体 |
| `user_phone_device` | 27 |  |
| `user_location_record` | 26 | 用户定位记录表 |
| `rcp_fcr_credit_report` | 6 | FirstCentral征信报告主表 |
| `rcp_fcr_credit_account_summary` | 7 | 信用账户摘要表 |
| `rcp_fcr_guarantor_count` | 7 | FirstCentral担保人数量表 |
| `user_install_attribution` | 17 | Google Install Referrer归因数据表 |
| `user_device_update_log` | 7 |  |
| `user_app_instance_id_update_log` | 8 |  |
| `user_mono_account` | 18 |  |
| `user_bank_statement_transaction` | 17 |  |

## 2. C 端 `GestureRecorder.summary()` 精确键名（共 30 键）

`downCount`, `xStd`, `yStd`, `pressureAvg`, `pressureStd`, `sizeAvg`, `sizeStd`, `touchMajorAvg`, `touchMajorStd`, `tapDurAvg`, `tapDurStd`, `intervalAvg`, `intervalStd`, `swipeCount`, `curvatureAvg`, `swipeSpeedAvg`, `typed`, `pasteLike`, `typingIntervalAvg`, `typingIntervalStd`, `nonFingerTool`, `virtualDevice`, `obscured`, `fullObscured`, `partialObscured`, `deviceIdNeg1`, `deviceIdZero`, `nonTouchSource`, `unverifiedTouch`, `inputDevices`

## 3. 分域抽取契约（PIT 约束）

- **`spine`** (`Tier-1`, `one_to_one`): First-loan mature sample spine (order_apply + label_bad)
- **`crc`** (`Tier-1`, `one_to_one`): CRC bureau aggregated features & report status
- **`device`** (`Tier-2`, `one_to_one`): Pre-order device risk scalars, JSON payloads (app_list, gesture, wifi, hooks), app features, legacy phone device
- **`fcr`** (`Tier-2`, `one_to_one`): FirstCentral credit report, account summary & guarantor counts
- **`location`** (`Tier-2`, `one_to_many`): Pre-order user_location_record GPS & H3 history
- **`attribution`** (`Tier-2`, `one_to_one`): App install attribution, GCLID/UTM & ad channel quality before anchor
- **`kyc_verify`** (`Tier-2`, `one_to_one`): KYC submission, BVN/bank cross-verification, modify sequence & emergent contact
- **`co_debt`** (`Tier-1`, `one_to_many`): Cross-tenant natural-person co-debt history strictly before anchor_time
- **`device_history`** (`Tier-2`, `one_to_many`): Device change & app_instance_id reinstall logs strictly before anchor_time
- **`mono`** (`Tier-2-Sparse`, `one_to_many`): NG user-authorized Mono Open Banking account & cashflow transactions (strictly NG)
- **`slices`** (`Analysis-Only`, `one_to_one`): 13-dimension cohort slicing & post-loan attribution frame (NEVER enter training features)
