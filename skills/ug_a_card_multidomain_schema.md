# `ug_a_card` 跨仓多域数据语义图谱（自动同步）

> 由 `uv run sc-model schema-sync` 从 `../XYCLoan` 与 `../app-android` 只读源码自动生成；字段引用严格遵循 `<表名>.<字段名>`。

## 1. 后端库表实体汇总

| 表名 | 字段数 | 来源职责 |
| :--- | :---: | :--- |
| `radar_dt_phill_customer_202411` | 151 | MTN Kyc数据表 |
| `risk_all_result_kyc` | 17 | kyc验证个人信息数据 |
| `user_wallet_acgetmsisdnkycinfo` | 38 | 获取用户钱的acgetmsisdnkycinfo |
| `user_install_attribution` | 17 | Google Install Referrer归因数据表 |
| `user_device_update_log` | 7 |  |
| `user_app_instance_id_update_log` | 8 |  |
| `device_risk_record` | 104 | 设备风控主记录实体 |
| `device_risk_detail` | 16 | 设备风控详情附表实体 |
| `device_app_feature` | 26 | 设备上报 App 风控衍生特征快照表实体 |

## 2. C 端 `GestureRecorder.summary()` 精确键名（共 30 键）

`downCount`, `xStd`, `yStd`, `pressureAvg`, `pressureStd`, `sizeAvg`, `sizeStd`, `touchMajorAvg`, `touchMajorStd`, `tapDurAvg`, `tapDurStd`, `intervalAvg`, `intervalStd`, `swipeCount`, `curvatureAvg`, `swipeSpeedAvg`, `typed`, `pasteLike`, `typingIntervalAvg`, `typingIntervalStd`, `nonFingerTool`, `virtualDevice`, `obscured`, `fullObscured`, `partialObscured`, `deviceIdNeg1`, `deviceIdZero`, `nonTouchSource`, `unverifiedTouch`, `inputDevices`

## 3. 分域抽取契约（PIT 约束）

- **`spine`** (`Tier-1`, `one_to_one`): Uganda First-Loan mature sample spine (NIN natural person key)
- **`attribution`** (`Tier-2`, `one_to_one`): UG app install attribution & ad channel before anchor
- **`device`** (`Tier-2`, `one_to_one`): UG pre-order REGISTER/KYC device risk & app features
- **`kyc_verify`** (`Tier-2`, `one_to_one`): UG NIN KYC (risk_all_result_kyc) & MoMo wallet KYC cross-verification
- **`co_debt`** (`Tier-1`, `one_to_many`): UG cross-tenant co-debt history on same NIN & phone
- **`device_history`** (`Tier-2`, `one_to_many`): UG device swap & app_instance_id reinstall logs
- **`ug_wallet`** (`Tier-1`, `one_to_one`): UG mobile wallet panel (radar_dt_phill_customer & user_wallet_account, strictly UG)
