"""UG 首贷提单审批 A 卡（`ug_a_order`）无状态特征变换单元测试。

验证覆盖：
1. 逐单无状态与 Gate 2 子集/全量数值扰动一致性（`max_diff == 0.0`）；
2. NetEase 物理单位换算精确性（`mem_total` Bytes->MB、`sd_total` KB->GB、`up_time` 秒->小时）；
3. 静态 MoMo/钱包/KYC 手机号-NIN-姓名三要素交叉核验边界条件与缺失无告警；
4. 设备传染图谱跨自然人 NIN 去重、`< anchor_time` 截断与缺失指纹 Fail-Closed；
5. 严格 UG 国别物理隔离与禁止 MoMo 连续流水/禁表字段血缘检查。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features.ug_a_order_transforms import (
    FEATURE_CN_NAMES,
    FEATURE_LINEAGE,
    WOE_CAT_COLS,
    build_ug_a_order_feature_frame,
    materialize_modeling_table,
)


def _write_synthetic_dataset(ds_dir: Path) -> None:
    """在临时目录构造涵盖典型正向/欺诈冲突/缺失指纹样本的 11 域 Parquet 数据集。"""
    ds_dir.mkdir(parents=True, exist_ok=True)
    t1 = pd.Timestamp("2026-06-01 10:00:00")
    t2 = pd.Timestamp("2026-06-02 14:30:00")
    t3 = pd.Timestamp("2026-06-03 02:15:00")

    spine = pd.DataFrame(
        {
            "order_id": [101, 102, 103],
            "tenant_id": [89, 90, 91],
            "user_id": [1001, 1002, 1003],
            "order_no": ["ORD101", "ORD102", "ORD103"],
            "nin_number": ["CM90000001AAAA", "CM90000002BBBB", "CM90000003CCCC"],
            "user_phone": ["0771000101", "256702000102", "0783000103"],
            "anchor_time": [t1, t2, t3],
            "due_date": [t1 + pd.Timedelta(days=8), t2 + pd.Timedelta(days=8), t3 + pd.Timedelta(days=8)],
            "product_id": [1, 1, 1],
            "apply_loan_amount": [100000.0, 200000.0, 80000.0],
            "apply_day_interest_rate": [0.02, 0.02, 0.02],
            "apply_device_id": ["DEV_A", "DEV_B", "DEV_C"],
            "apply_channel_source": ["APP", "APP", "APP"],
            "label_bad": [0, 1, 0],
        }
    )
    spine.to_parquet(ds_dir / "spine.parquet", index=False)

    pd.DataFrame(
        {
            "order_id": [101, 102, 103],
            "overdue_days": [0, 20, 0],
            "fpd1": [0, 1, 0],
            "fpd7": [0, 1, 0],
            "fpd15": [0, 1, 0],
            "fpd30": [0, 0, 0],
        }
    ).to_parquet(ds_dir / "domain_eval_labels.parquet", index=False)

    pd.DataFrame(
        {
            "order_id": [101, 102, 103],
            "anchor_time": [t1, t2, t3],
            "credit_id": [1, 2, 3],
            "credit_limit": [100000.0, 200000.0, 100000.0],
            "credit_basic_rate": [0.1, 0.1, 0.1],
            "credit_day_rate": [0.02, 0.02, 0.02],
            "credit_status": [1, 1, 1],
            "credit_create_time": [t1 - pd.Timedelta(hours=2), t2 - pd.Timedelta(minutes=10), t3 - pd.Timedelta(minutes=30)],
            "credit_record_cnt": [1, 1, 2],
            "order_ip_address": ["1.1.1.1", "2.2.2.2", None],
            "order_wifi_address": ["aa:bb", "cc:dd", None],
            "order_app_name": ["Yeloan", "Yeloan", "Yeloan"],
            "order_app_package": ["com.yeloan", "com.yeloan", "com.yeloan"],
            "prior_in_tenant_apply_cnt": [0, 2, 0],
            "prior_in_tenant_apply_30d_cnt": [0, 2, 0],
            "last_prior_apply_time": [pd.NaT, t2 - pd.Timedelta(days=1), pd.NaT],
        }
    ).to_parquet(ds_dir / "domain_order_behavior.parquet", index=False)

    pd.DataFrame(
        {
            "order_id": [101, 102, 103],
            "anchor_time": [t1, t2, t3],
            "liveness_attempt_cnt": [1, 3, 1],
            "liveness_fail_cnt": [0, 1, 0],
            "liveness_cancel_cnt": [0, 1, 0],
            "liveness_succ_cnt": [1, 1, 1],
            "first_liveness_start_time": [t1 - pd.Timedelta(minutes=3), t2 - pd.Timedelta(minutes=5), t3 - pd.Timedelta(minutes=2)],
            "latest_liveness_start_time": [t1 - pd.Timedelta(seconds=40), t2 - pd.Timedelta(seconds=60), t3 - pd.Timedelta(seconds=30)],
            "latest_liveness_succ_time": [t1 - pd.Timedelta(seconds=20), t2 - pd.Timedelta(seconds=15), t3 - pd.Timedelta(seconds=10)],
            "latest_succ_dur_sec": [20.0, 45.0, 20.0],
            "wallet_cnt": [1, 1, 1],
            "first_wallet_bind_time": [t1 - pd.Timedelta(days=2), t2 - pd.Timedelta(minutes=3), t3 - pd.Timedelta(hours=1)],
            "latest_wallet_bind_time": [t1 - pd.Timedelta(days=2), t2 - pd.Timedelta(minutes=3), t3 - pd.Timedelta(hours=1)],
            "wallet_account_no": ["256771000101", "256702999999", "0783000103"],
            "wallet_network": [1, 2, 1],
            "wallet_holder_name": ["JOHN MUKASA", "PETER OKELLO", "MARY NAMUKASA"],
            "wallet_state": [1, 1, 1],
            "ec_cnt": [2, 2, 1],
            "ec_distinct_phone_cnt": [2, 1, 1],
            "ec_has_family_cnt": [2, 0, 1],
            "first_ec_create_time": [t1 - pd.Timedelta(days=2), t2 - pd.Timedelta(hours=1), t3 - pd.Timedelta(hours=2)],
            "latest_ec_create_time": [t1 - pd.Timedelta(days=2), t2 - pd.Timedelta(hours=1), t3 - pd.Timedelta(hours=2)],
        }
    ).to_parquet(ds_dir / "domain_liveness_wallet_contact.parquet", index=False)

    pd.DataFrame(
        {
            "order_id": [101, 102, 103],
            "anchor_time": [t1, t2, t3],
            "wallet_match_source": ["both", "msisdn", "none"],
            "momo_date_key": ["2025-05-01", "2025-05-01", None],
            "momo_hit_by_msisdn": [1, 1, 0],
            "momo_hit_by_nin": [1, 0, 0],
            "momo_msisdn_kyc_id_num": ["CM90000001AAAA", "CM99999999ZZZZ", None],
            "momo_nin_kyc_msisdn": ["256771000101", None, None],
            "momo_kyc_first_name": ["JOHN", "OTHER", None],
            "momo_kyc_last_name": ["MUKASA", "PERSON", None],
            "momo_kyc_gender": ["M", "F", None],
            "momo_kyc_dob": ["1990-05-10", "1985-01-01", None],
        }
    ).to_parquet(ds_dir / "domain_momo_cross_verify.parquet", index=False)

    # 101 正常 NetEase；102 高风险 VPN + 设备；103 缺失 NetEase
    pd.DataFrame(
        {
            "order_id": [101, 102, 103],
            "anchor_time": [t1, t2, t3],
            "nd_id": [501, 502, np.nan],
            "nd_create_time": [t1 - pd.Timedelta(hours=3), t2 - pd.Timedelta(minutes=2), pd.NaT],
            "nd_device_id": ["ND_101", "ND_SHARED", None],
            "nd_risk_level": [0, 3, np.nan],
            "nd_hit_infos": ["", '["开启VPN","开发者模式"]', None],
            "nd_screen_info": ["1080*2400", "720x1600", None],
            "nd_app_version": ["1.0.0", "1.0.0", None],
            "nd_boot_count": [10, 1, np.nan],
            "nd_charge_state": [0, 1, np.nan],
            "nd_mac_random": [0, 1, np.nan],
            "nd_screen_bright": [120, 20, np.nan],
            "nd_check_adb": [0, 1, np.nan],
            "nd_up_time": [7200.0, 360.0, np.nan],
            "nd_os_version": ["13", "11", None],
            "nd_lock_time": [3600.0, 0.0, np.nan],
            "nd_is_fake_cam": [0, 0, np.nan],
            "nd_phone_brand": ["TECNO", "M-KOPA", None],
            "nd_has_sim": [1, 0, np.nan],
            "nd_model": ["SPARK 10", "X1", None],
            "nd_is_share_screen": [0, 0, np.nan],
            "nd_network_type": [4, 2, np.nan],
            "nd_battery_level": [85, 25, np.nan],
            "nd_sd_total": [1024.0 * 1024.0 * 64.0, 1024.0 * 1024.0 * 32.0, np.nan],
            "nd_mem_total": [1024.0 * 1024.0 * 4096.0, 1024.0 * 1024.0 * 2048.0, np.nan],
        }
    ).to_parquet(ds_dir / "domain_netease_device.parquet", index=False)

    # 设备图谱：102 共享给不同 NIN 在逾账号，也混有同 NIN 马甲账号与未来噪声行
    pd.DataFrame(
        {
            "order_id": [102, 102, 102],
            "user_id": [1002, 1002, 1002],
            "nin_number": ["CM90000002BBBB", "CM90000002BBBB", "CM90000002BBBB"],
            "anchor_time": [t2, t2, t2],
            "nd_device_id": ["ND_SHARED", "ND_SHARED", "ND_SHARED"],
            "other_user_id": [2001, 2002, 2003],
            "other_nd_create_time": [t2 - pd.Timedelta(days=5), t2 - pd.Timedelta(days=2), t2 + pd.Timedelta(minutes=1)],
            "other_tenant_id": [91, 89, 91],
            "other_nin_number": ["CM99990000XXXX", "CM90000002BBBB", "CM88880000YYYY"],
            "other_has_funded": [1, 1, 1],
            "other_has_settled": [0, 1, 0],
            "other_has_overdue": [1, 0, 1],
        }
    ).to_parquet(ds_dir / "domain_device_graph.parquet", index=False)

    pd.DataFrame(
        {
            "order_id": [101, 102, 103],
            "anchor_time": [t1, t2, t3],
            "device_swap_cnt": [1, 3, 1],
            "device_swap_7d_cnt": [0, 2, 0],
            "device_swap_after_credit_cnt": [0, 1, 0],
            "last_device_swap_time": [t1 - pd.Timedelta(days=1), t2 - pd.Timedelta(minutes=5), pd.NaT],
            "distinct_swap_new_device_cnt": [1, 3, 1],
            "app_reinstall_cnt": [1, 2, 1],
            "distinct_reinstall_device_cnt": [1, 2, 1],
            "reg_device": ["DEV_A", "DEV_OTHER", "DEV_C"],
            "reg_wifi_address": ["aa:bb", "11:22", None],
            "reg_ip_address": ["1.1.1.1", "9.9.9.9", None],
            "ue_gaid": ["11111111-1111-1111-1111-111111111111", "00000000-0000-0000-0000-000000000000", None],
        }
    ).to_parquet(ds_dir / "domain_device_history.parquet", index=False)

    pd.DataFrame(
        {
            "order_id": [101, 102, 103],
            "anchor_time": [t1, t2, t3],
            "kyc_first_name": ["JOHN", "ALICE", "MARY"],
            "kyc_middle_name": ["", "", ""],
            "kyc_sur_name": ["MUKASA", "KATO", "NAMUKASA"],
            "kyc_birthday": ["1990-05-10", "2003-01-01", "1995-07-07"],
            "kyc_gender": [1, 1, 2],
            "kyc_phone": ["0771000101", "0702000102", "0783000103"],
            "kyc_email": ["john.mukasa@gmail.com", "x123456@yahoo.com", ""],
            "ui_loan_amount": [100000.0, 200000.0, 80000.0],
            "ui_monthly_income": [1000000.0, 500000.0, 800000.0],
            "user_reg_time": [t1 - pd.Timedelta(days=1), t2 - pd.Timedelta(minutes=12), t3 - pd.Timedelta(hours=4)],
            "register_channel": ["google-play", "fb", "google-play"],
            "reg_channel": ["gp", "fb", "gp"],
            "register_terminal": [1, 1, 1],
            "inviter_user_id": [np.nan, np.nan, 999],
            "uli_loan_amount": [100000.0, 200000.0, 80000.0],
            "uli_monthly_income": [1000000.0, 500000.0, 800000.0],
            "uli_monthly_expenses": [300000.0, 200000.0, 200000.0],
            "uli_employment_type": [1, 2, 1],
            "uli_years_of_employment": [4, 1, 3],
            "uli_industry": ["RETAIL", "TECH", "AGRICULTURE"],
            "gad_source": [1, 0, np.nan],
            "utm_source": ["google-play", "facebook", "google-play"],
            "utm_medium": ["organic", "cpc", "organic"],
            "click_timestamp": [1770000000, 1770000000, np.nan],
            "install_timestamp": [1770000050, 1770000120, np.nan],
            "decision_seconds": [50, 120, np.nan],
            "quality_score": [1, 0, np.nan],
            "is_fraud_suspected": [0, 1, np.nan],
            "has_gclid": [1, 0, 0],
            "has_gbraid": [0, 0, 0],
            "reg_app_from": ["gp", "apk", "gp"],
            "reg_app_name": ["Yeloan", "Yeloan", "Yeloan"],
            "af_channel": ["Organic", "Facebook", "Organic"],
            "af_status": ["Organic", "Non-organic", "Organic"],
            "has_appsflyer_id": [1, 1, 0],
        }
    ).to_parquet(ds_dir / "domain_kyc_attribution.parquet", index=False)

    pd.DataFrame(
        {
            "order_id": [101, 101, 102],
            "anchor_time": [t1, t1, t2],
            "loc_create_time": [t1 - pd.Timedelta(hours=1), t1 - pd.Timedelta(minutes=10), t2 - pd.Timedelta(minutes=5)],
            "h3_index": ["h3_1", "h3_1", "h3_2"],
            "locality": ["Kampala", "Kampala", None],
            "admin_area": ["Central", "Central", "Central"],
            "gps_accuracy_meters": [12.0, 16.0, 50.0],
            "mock_location_flag": [0, 0, 1],
            "grid_distance_meters": [0.0, 5.0, 500.0],
        }
    ).to_parquet(ds_dir / "domain_location.parquet", index=False)

    pd.DataFrame(
        {
            "order_id": [101, 102],
            "anchor_time": [t1, t2],
            "hist_order_id": [51, 52],
            "hist_tenant_id": [90, 89],
            "hist_loan_amount": [100000.0, 150000.0],
            "hist_create_time": [t1 - pd.Timedelta(days=30), t2 - pd.Timedelta(days=20)],
            "hist_loan_time": [t1 - pd.Timedelta(days=30), t2 - pd.Timedelta(days=20)],
            "hist_first_must_refund_time": [t1 - pd.Timedelta(days=22), t2 - pd.Timedelta(days=12)],
            "pit_has_settled_repay": [1, 0],
        }
    ).to_parquet(ds_dir / "domain_co_debt.parquet", index=False)


def test_stateless_subset_parity_and_units(tmp_path: Path) -> None:
    """验证逐单无状态与子集扰动一致性（max_diff == 0.0）及物理单位换算精度。"""
    ds_dir = tmp_path / "ug_a_order_synth"
    _write_synthetic_dataset(ds_dir)

    full_df, num_cols, cat_cols = build_ug_a_order_feature_frame(ds_dir)
    sub_df, _, _ = build_ug_a_order_feature_frame(ds_dir, order_ids=[102, 103])

    assert len(full_df) == 3
    assert len(sub_df) == 2

    sub_aligned = full_df[full_df["order_id"].isin([102, 103])].reset_index(drop=True)
    for col in num_cols:
        np.testing.assert_allclose(
            pd.to_numeric(sub_df[col], errors="coerce").to_numpy(),
            pd.to_numeric(sub_aligned[col], errors="coerce").to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )
    for col in cat_cols:
        assert sub_df[col].tolist() == sub_aligned[col].tolist()

    # 物理单位检验：order 101 mem=4096 MB, sd=64 GB, up_time=2.0h
    row101 = full_df.loc[full_df["order_id"] == 101].iloc[0]
    assert np.isclose(row101["d1_nd_mem_total_mb"], 4096.0)
    assert np.isclose(row101["d1_nd_sd_total_gb"], 64.0)
    assert np.isclose(row101["d1_nd_up_time_hours"], 2.0)


def test_three_factor_cross_verify_and_graph_fail_closed(tmp_path: Path) -> None:
    """验证三要素交叉核验正反向冲突、设备图谱按 NIN 去重与缺失指纹 Fail-Closed。"""
    ds_dir = tmp_path / "ug_a_order_xv"
    _write_synthetic_dataset(ds_dir)

    feat_df, _, _ = build_ug_a_order_feature_frame(ds_dir)
    r101 = feat_df.loc[feat_df["order_id"] == 101].iloc[0]
    r102 = feat_df.loc[feat_df["order_id"] == 102].iloc[0]
    r103 = feat_df.loc[feat_df["order_id"] == 103].iloc[0]

    # 101 三要素完全一致
    assert r101["d6m_has_momo_pit"] == 1.0
    assert r101["xv_momo_hit_both_phone_nin"] == 1.0
    assert r101["xv_momo_phone_nin_consistent"] == 1.0
    assert r101["xv_momo_nin_phone_consistent"] == 1.0
    assert r101["xv_momo_identity_conflict"] == 0.0
    assert np.isclose(r101["xv_momo_name_kyc_jacc"], 1.0)
    assert r101["xv_momo_gender_match"] == 1.0
    assert r101["xv_momo_dob_match"] == 1.0

    # 102 手机号反查 NIN 冲突 + 姓名不匹配 + 钱包手机不一致
    assert r102["xv_momo_phone_nin_consistent"] == 0.0
    assert r102["xv_momo_identity_conflict"] == 1.0
    assert r102["xv_momo_name_mismatch"] == 1.0
    assert r102["wallet_phone_eq_user_phone"] == 0.0
    # 102 设备图谱过滤掉同 NIN(2002) 与未来噪声行(2003)，仅保留 1 个不同 NIN 在逾账号(2001)
    assert r102["d1g_nd_dev_prior_diff_nin_cnt"] == 1.0
    assert r102["d1g_nd_dev_prior_diff_nin_overdue_cnt"] == 1.0
    assert r102["d1g_nd_dev_prior_same_nin_user_cnt"] == 1.0

    # 103 无 NetEase 且无 MoMo：图谱 Fail-Closed 为 NaN，MoMo 核验为 NaN
    assert r103["d1_nd_missing"] == 1.0
    assert np.isnan(r103["d1g_nd_dev_prior_diff_nin_cnt"])
    assert r103["d6m_has_momo_pit"] == 0.0
    assert np.isnan(r103["xv_momo_identity_conflict"])


def test_ug_isolation_and_materialize_lineage(tmp_path: Path) -> None:
    """验证 UG 物理隔离、零 MoMo 连续流水列名及 `materialize_modeling_table` 落盘一致性。"""
    ds_dir = tmp_path / "ug_a_order_mat"
    _write_synthetic_dataset(ds_dir)
    out_pq = materialize_modeling_table(ds_dir)
    assert out_pq.exists()
    mt = pd.read_parquet(out_pq)
    assert len(mt) == 3

    forbidden_substrings = ("bvn", "rcp_crc", "rcp_fcr", "user_mono", "mom_deposit", "mom_withdrawal", "gsm_nta")
    for fname, lin in FEATURE_LINEAGE.items():
        assert fname in FEATURE_CN_NAMES, f"缺少中文名映射: {fname}"
        low_lin = lin.lower()
        for bad in forbidden_substrings:
            assert bad not in low_lin, f"血缘违规引用禁止词 {bad}: {fname} -> {lin}"
        for part in lin.split(","):
            assert "." in part.strip(), f"血缘必须使用表名.字段名点号连接: {fname} -> {lin}"

    for c in WOE_CAT_COLS:
        assert f"woe_{c}" in FEATURE_CN_NAMES
        assert f"woe_{c}" in FEATURE_LINEAGE
