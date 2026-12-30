"""NG 租户 9 首贷授信 A 卡 V2 特征变换模块（`features/ng_a_v2_transforms.py`）单元测试。

覆盖要点：
1. `_ts_to_sec` 在 `datetime64[s]` / `[ms]` / `[us]` / `[ns]` 与 `tz-aware` 下精度误差 `< 1e-6`；
2. `_parse_mem_mb`（Bytes→MB）与 `_parse_sd_gb`（KB→GB）物理单位换算正确性；
3. `crc_inq_days_since_latest` 无查询记录时严格返回 `NaN` 且 `crc_inq_has_record == 0`，
   当日真实查询时返回 `0.0` 且 `crc_inq_has_record == 1`；
4. `nd_device_diff_bvn_hist_cnt` 严格 PIT（不统计同人重复或未来订单）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features.ng_a_v2_transforms import (
    _parse_mem_mb,
    _parse_sd_gb,
    _ts_to_sec,
    build_ng_a_v2_feature_frame,
)


def test_ts_to_sec_all_resolutions_and_tz() -> None:
    """验证 `_ts_to_sec` 跨时间分辨率与时区均无 Pandas 2.0 千秒偏移。"""
    base_strs = ["2026-10-01 12:00:00", "2026-10-02 12:00:00"]
    ref = _ts_to_sec(pd.Series(pd.to_datetime(base_strs)))
    assert abs((ref[1] - ref[0]) - 86400.0) < 1e-6

    for unit in ("s", "ms", "us", "ns"):
        s = pd.to_datetime(base_strs).astype(f"datetime64[{unit}]")
        got = _ts_to_sec(pd.Series(s))
        assert np.allclose(got, ref, atol=1e-6), f"unit={unit} mismatch: {got} vs {ref}"

    s_tz = pd.Series(pd.to_datetime(base_strs, utc=True)).dt.tz_convert("Africa/Lagos")
    got_tz = _ts_to_sec(s_tz)
    assert np.allclose(got_tz, ref, atol=1e-6)


def test_netease_storage_units_mb_and_gb() -> None:
    """验证 `netease_device_risk_check_result.mem_total` (Bytes→MB) 与 `sd_total` (KB→GB) 单位。"""
    # 8 GiB 内存 = 8 * 1024^3 Bytes -> 8192 MB
    assert abs(_parse_mem_mb(8 * 1024 * 1024 * 1024) - 8192.0) < 1e-6
    # 128 GiB 存储 = 128 * 1024^2 KB -> 128 GB
    assert abs(_parse_sd_gb(128 * 1024 * 1024) - 128.0) < 1e-6
    assert np.isnan(_parse_mem_mb(-1))
    assert np.isnan(_parse_sd_gb("null"))


def test_inquiry_missing_as_nan_and_device_graph_pit(tmp_path: Path) -> None:
    """验证无查询记录返回 `NaN`（不混同 0 天）且同设备异 BVN 图谱严格 PIT。"""
    spine = pd.DataFrame(
        {
            "order_id": [1, 2, 3],
            "user_id": [101, 102, 103],
            "bvn_number": ["BVN_A", "BVN_B", "BVN_C"],
            "oa_create_time": pd.to_datetime(["2026-10-01 10:00:00", "2026-10-02 10:00:00", "2026-10-03 10:00:00"]),
            "anchor_time": pd.to_datetime(["2026-10-01 09:50:00", "2026-10-02 09:50:00", "2026-10-03 09:50:00"]),
            "due_date": pd.to_datetime(["2026-10-15", "2026-10-16", "2026-10-17"]),
            "label_bad": [0, 1, 0],
        }
    )
    spine.to_parquet(tmp_path / "spine.parquet", index=False)

    # 订单 1：无查询记录 -> NaN；订单 2：当日查询 -> 0.0；订单 3：5 天前查询 -> 5.0
    inq = pd.DataFrame(
        {
            "order_id": [2, 3],
            "crc_report_create_time": pd.to_datetime(["2026-10-02 09:55:00", "2026-10-03 09:55:00"]),
            "inquiry_date": ["02-Oct-2026", "28-Sep-2026"],
            "institution_type": ["MFB", "BANK"],
            "facility_type": ["Loan", "Loan"],
        }
    )
    inq.to_parquet(tmp_path / "domain_crc_inq.parquet", index=False)

    # 订单 1/2/3 共用同一设备 DEV_X -> 历史异 BVN 数应严格为 [0, 1, 2]
    nd = pd.DataFrame(
        {
            "order_id": [1, 2, 3],
            "nd_id": [10, 20, 30],
            "nd_device_id": ["DEV_X", "DEV_X", "DEV_X"],
            "nd_mem_total": [4 * 1024**3, 6 * 1024**3, 8 * 1024**3],
            "nd_sd_total": [64 * 1024**2, 128 * 1024**2, 256 * 1024**2],
            "nd_up_time": [3600, 7200, 0],
        }
    )
    nd.to_parquet(tmp_path / "domain_netease_device.parquet", index=False)

    feat_df, _, _ = build_ng_a_v2_feature_frame(tmp_path)
    assert feat_df["crc_inq_has_record"].tolist() == [0.0, 1.0, 1.0]
    assert np.isnan(feat_df.loc[0, "crc_inq_days_since_latest"])
    assert feat_df.loc[1, "crc_inq_days_since_latest"] == 0.0
    assert feat_df.loc[2, "crc_inq_days_since_latest"] == 5.0
    assert feat_df["nd_device_diff_bvn_hist_cnt"].tolist() == [0.0, 1.0, 2.0]
    assert np.allclose(feat_df["nd_mem_mb"].tolist(), [4096.0, 6144.0, 8192.0])
    assert np.allclose(feat_df["nd_sd_gb"].tolist(), [64.0, 128.0, 256.0])


def test_ng_a_v2_13_features_online_sql_contract() -> None:
    """验证 NG A 卡 V2.1 13 特征纯评分卡精确映射 5 个 Tier-A 索引域，排除冗余/禁用表。"""
    from sc_modeling.config import load_profile
    from sc_modeling.release.bundle_exporter import build_online_sql_contract

    v2_13_features = [
        "feat_performing_to_facilities_ratio",
        "feat_closed_to_total_ratio",
        "crc_micro_to_total_acct_ratio",
        "crc_credit_usage_rate",
        "feat_arrears_days_spread",
        "crc_single_institution_concentration",
        "crc_avg_current_balance",
        "crc_inq_cnt_1m",
        "nd_log_up_hours",
        "cd_hist_loan_cnt",
        "gender",
        "nd_is_wifi_or_unknown",
        "cf24_rep90d_ovd_inst_cnt",
    ]
    contract = build_online_sql_contract(load_profile("ng_a_credit"), v2_13_features)
    assert contract["needs_mono_snapshot_ddl"] is False
    assert contract["tier_b_preaggregated_snapshot"] == []

    # Step 1: 精确校验命中的 5 个 Tier-A 域（含新索引 crc_cf24）
    active_domains = {entry["domain"] for entry in contract["tier_a_point_lookup"]}
    assert active_domains == {"crc", "crc_inq", "crc_cf24", "netease_device", "co_debt"}

    # Step 2: 校验表集合排除已剪枝/断崖/跨国禁用表，且 netease_device 含 network_type
    all_tables = {t for entry in contract["tier_a_point_lookup"] for t in entry["tables"]}
    for excluded_tbl in (
        "user_app_instance_id_update_log",
        "device_risk_record",
        "user_mono_account",
    ):
        assert excluded_tbl not in all_tables

    nd_entry = next(e for e in contract["tier_a_point_lookup"] if e["domain"] == "netease_device")
    assert "netease_device_risk_check_result.network_type" in nd_entry["canonical_columns"]
    assert "nd.network_type" in nd_entry["online_sql"]


def test_cf24_rep90d_ovd_inst_cnt_boundaries(tmp_path: Path) -> None:
    """验证 `cf24_rep90d_ovd_inst_cnt` 的 90 天窗口、未来日期过滤、机构去重及无报告置 NaN。"""
    spine = pd.DataFrame(
        {
            "order_id": [1, 2, 3],
            "user_id": [301, 302, 303],
            "bvn_number": ["C1", "C2", "C3"],
            "oa_create_time": pd.to_datetime(["2026-11-01 10:00:00"] * 3),
            "anchor_time": pd.to_datetime(["2026-11-01 09:50:00"] * 3),
            "due_date": pd.to_datetime(["2026-11-15"] * 3),
            "label_bad": [1, 0, 0],
        }
    )
    spine.to_parquet(tmp_path / "spine.parquet", index=False)

    # 订单 1/2 有有效 CRC 报告，订单 3 无报告 -> NaN
    crc = pd.DataFrame({"order_id": [1, 2], "crc_report_id": [1001, 1002]})
    crc.to_parquet(tmp_path / "domain_crc.parquet", index=False)

    cf24 = pd.DataFrame(
        {
            "order_id": [1, 1, 1, 1, 1, 2],
            "crc_report_create_time": pd.to_datetime(["2026-11-01 09:55:00"] * 6),
            "date_reported": [
                "2026-10-15",  # 17天前，BankA 在逾 -> 计入
                "2026-10-01",  # 31天前，BankA 重复在逾 -> 去重
                "2026-08-03",  # 恰好90天前，BankB dpd>0 -> 计入
                "2026-08-02",  # 91天前，超窗 -> 排除
                "2026-11-02",  # 未来日期 -> 排除
                "2026-10-20",  # 订单 2 有近期上报但无逾期 -> 0.0
            ],
            "amount_overdue_cal": ["5,000", "2,000", "0", "9,999", "9,999", "0"],
            "num_of_days_in_arrears_cal": ["0", "10", "30", "60", "15", "0"],
            "institution_name": ["BankA", "banka ", "BankB", "BankC", "BankD", "BankE"],
        }
    )
    cf24.to_parquet(tmp_path / "domain_crc_cf24.parquet", index=False)

    feat_df, _, _ = build_ng_a_v2_feature_frame(tmp_path)
    assert feat_df.loc[0, "cf24_rep90d_ovd_inst_cnt"] == 2.0
    assert feat_df.loc[1, "cf24_rep90d_ovd_inst_cnt"] == 0.0
    assert np.isnan(feat_df.loc[2, "cf24_rep90d_ovd_inst_cnt"])


def test_gender_blank_fallback_and_stateless_network_type(tmp_path: Path) -> None:
    """验证 `gender` 空串可回退 `user_gender`、异常 `0` 置 `NaN`，且 `nd_is_wifi_or_unknown` 无状态映射正确。"""
    spine = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "user_id": [201, 202, 203, 204],
            "bvn_number": ["B1", "B2", "B3", "B4"],
            "oa_create_time": pd.to_datetime(["2026-10-01 10:00:00"] * 4),
            "anchor_time": pd.to_datetime(["2026-10-01 09:50:00"] * 4),
            "due_date": pd.to_datetime(["2026-10-15"] * 4),
            "label_bad": [0, 1, 0, 1],
        }
    )
    spine.to_parquet(tmp_path / "spine.parquet", index=False)

    # 订单 1/2：crc 空串回退 user_gender(1/2)；订单 3：全空/0 -> NaN；订单 4：crc_rep_gender=2 优先保留
    crc = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "crc_rep_gender": ["", "  ", "", "2"],
            "crc_gender": ["", "", "0", "1"],
            "user_gender": [1, 2, 0, 1],
        }
    )
    crc.to_parquet(tmp_path / "domain_crc.parquet", index=False)

    # 3G/4G -> 0.0；WiFi(1.0)/UNKNOWN/缺失 -> 1.0
    nd = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "nd_id": [1, 2, 3, 4],
            "nd_network_type": ["3", "4.0", "1", None],
        }
    )
    nd.to_parquet(tmp_path / "domain_netease_device.parquet", index=False)

    feat_df, _, _ = build_ng_a_v2_feature_frame(tmp_path)
    assert feat_df.loc[0, "gender"] == 1.0
    assert feat_df.loc[1, "gender"] == 2.0
    assert np.isnan(feat_df.loc[2, "gender"])
    assert feat_df.loc[3, "gender"] == 2.0
    assert feat_df["nd_is_wifi_or_unknown"].tolist() == [0.0, 0.0, 1.0, 1.0]
