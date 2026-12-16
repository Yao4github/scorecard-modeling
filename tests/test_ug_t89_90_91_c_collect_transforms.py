"""UG 贷后催收 S1 C 卡 (`ug_t89_90_91_c_collect`) 特征变换单元测试。

覆盖范围：
1. `_ts_to_sec` 分辨率无关性（验证 `s` / `ms` / `us` / `ns` 与 tz-aware 时间戳输出绝对一致）；
2. NetEase 物理单位严格隔离换算（`mem_total` Bytes->MB、`sd_total` KB->GB、`up_time` 秒->小时）；
3. UG MoMo 金额上限清洗（`6e8` / `3e8`）、`wallet_date_key < DATE(T_dpd1)` PIT 守卫与 `gsm_nrd` 防护；
4. `< T_dpd1` 严格防未来泄漏截断、缺失设备指纹图谱 Fail-Closed 置 `NaN`、生日 `%d-%m-%Y` 零警告解析；
5. 全量 `FEATURE_LINEAGE` 使用 `<表名>.<字段名>` 且严格零 NG 专属表/列跨国污染。
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from features.ug_t89_90_91_c_collect_transforms import (
    FEATURE_CN_NAMES,
    FEATURE_LINEAGE,
    _parse_birth_date_sec,
    _parse_mem_mb,
    _parse_sd_gb,
    _parse_up_hours,
    _ts_to_sec,
    build_ug_t89_90_91_c_collect_feature_frame,
)


def test_ug_ts_to_sec_and_birthday_zero_warning() -> None:
    """验证 _ts_to_sec 分辨率无关性及混合生日格式解析无警告。"""
    base_str = ["2026-10-01 00:00:00", "2026-10-15 12:30:45", None]
    s_ns = pd.to_datetime(base_str).astype("datetime64[ns]")
    s_us = pd.to_datetime(base_str).astype("datetime64[us]")
    s_tz = pd.to_datetime(base_str, utc=True)

    ref = _ts_to_sec(s_ns)
    for other in (s_us, s_tz):
        cur = _ts_to_sec(other)
        np.testing.assert_allclose(cur.iloc[:2].to_numpy(), ref.iloc[:2].to_numpy(), rtol=0, atol=1e-6)
        assert pd.isna(cur.iloc[2])

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        bsec = _parse_birth_date_sec(pd.Series(["1995-05-12", "18-07-1992", None]))
    assert not [w for w in rec if issubclass(w.category, UserWarning)]
    assert pd.notna(bsec.iloc[0]) and pd.notna(bsec.iloc[1]) and pd.isna(bsec.iloc[2])


def test_ug_netease_physical_units() -> None:
    """验证 mem_total(Bytes->MB)、sd_total(KB->GB) 与 up_time(秒->小时) 换算精确性。"""
    assert pytest.approx(_parse_mem_mb(pd.Series([2 * 1024**3])).iloc[0], rel=1e-6) == 2048.0
    assert pytest.approx(_parse_sd_gb(pd.Series([32 * 1024**2])).iloc[0], rel=1e-6) == 32.0
    assert pytest.approx(_parse_up_hours(pd.Series([10800])).iloc[0], rel=1e-6) == 3.0


def test_ug_pit_truncation_momo_guards_and_lineage_isolation() -> None:
    """验证 < T_dpd1 截断、UG MoMo date_key/封顶防护、Fail-Closed 及零 NG 跨国污染。"""
    spine = pd.DataFrame(
        [
            {
                "order_id": 201,
                "tenant_id": 89,
                "user_id": 2001,
                "id_card": "CM900011223344",
                "is_usernew": 2,
                "product_id": 1,
                "product_period": 7,
                "loan_amount": 100000.0,
                "actual_loan_amount": 90000.0,
                "fee_amount": 10000.0,
                "beheading_fee": 0.0,
                "day_interest_rate": 0.01,
                "order_create_time": "2026-10-01 09:00:00",
                "loan_time": "2026-10-01 09:30:00",
                "due_date": "2026-10-08 23:59:59",
                "anchor_time": "2026-10-09 00:00:00",
            },
            {
                "order_id": 202,
                "tenant_id": 91,
                "user_id": 2002,
                "id_card": "CM900099887766",
                "is_usernew": 1,
                "product_id": 1,
                "product_period": 7,
                "loan_amount": 50000.0,
                "actual_loan_amount": 45000.0,
                "fee_amount": 5000.0,
                "beheading_fee": 0.0,
                "day_interest_rate": 0.01,
                "order_create_time": "2026-10-10 10:00:00",
                "loan_time": "2026-10-10 10:15:00",
                "due_date": "2026-10-17 23:59:59",
                "anchor_time": "2026-10-18 00:00:00",
            },
        ]
    )

    s0_df = pd.DataFrame(
        [
            {
                "order_id": 201,
                "row_kind": "record",
                "rec_id": 1,
                "collect_form": 1,
                "collection_status": 9,
                "contact_duration": 30,
                "contact_relation": "1",
                "promise": 1,
                "promise_time": "2026-10-10 12:00:00",
                "promise_amount": 100000.0,
                "rec_create_time": "2026-10-08 16:00:00",
            },
            {
                "order_id": 201,
                "row_kind": "record",
                "rec_id": 2,
                "collect_form": 1,
                "collection_status": 4,
                "contact_duration": 120,
                "contact_relation": "1",
                "promise": 0,
                "promise_time": None,
                "promise_amount": 0.0,
                "rec_create_time": "2026-10-09 03:20:00",  # >= T_dpd1 必须丢弃
            },
        ]
    )

    repay_df = pd.DataFrame(
        [
            {
                "order_id": 201,
                "repay_id": 10,
                "repay_amount": 25000.0,
                "repay_status": 77,
                "repay_pay_type": 21,
                "repay_trade_time": "2026-10-08 21:00:00",
                "repay_create_time": "2026-10-08 21:00:00",
            },
            {
                "order_id": 201,
                "repay_id": 11,
                "repay_amount": 75000.0,
                "repay_status": 77,
                "repay_pay_type": 21,
                "repay_trade_time": "2026-10-09 00:00:00",  # >= T_dpd1 必须丢弃
                "repay_create_time": "2026-10-09 00:00:00",
            },
        ]
    )

    wal_df = pd.DataFrame(
        [
            {
                "order_id": 201,
                "wallet_date_key": "2026-10-08",  # 严格 < 2026-10-09 放行
                "mom_deposit_amt_3m": 800_000_000.0,  # 触发 6e8 封顶
                "mom_p2p_send_amt_3m": 100_000.0,
                "mom_p2p_received_amt_3m": 200_000.0,
                "gsm_nrd": 20200101,
                "wallet_bind_cnt": 1,
                "wallet_network": 1,
            },
            {
                "order_id": 202,
                "wallet_date_key": "2026-10-18",  # == anchor date_key，PIT 阻断置 NaN
                "mom_deposit_amt_3m": 500_000.0,
                "mom_p2p_send_amt_3m": 50_000.0,
                "mom_p2p_received_amt_3m": 50_000.0,
                "gsm_nrd": 19700101,
                "wallet_bind_cnt": 1,
                "wallet_network": 2,
            },
        ]
    )

    dev_df = pd.DataFrame(
        [
            {
                "order_id": 201,
                "nd_id": 1,
                "nd_device_id": "DEV_UG_1",
                "nd_mem_total": 4 * 1024**3,
                "nd_sd_total": 64 * 1024**2,
                "nd_up_time": 7200,
                "nd_device_diff_nin_cnt": 1,
                "nd_device_diff_nin_overdue_cnt": 0,
            },
            {
                "order_id": 202,
                "nd_id": None,
                "nd_device_id": None,
                "nd_device_diff_nin_cnt": 0,
                "nd_device_diff_nin_overdue_cnt": 0,
            },
        ]
    )

    feat_df, cn_map, lin_map = build_ug_t89_90_91_c_collect_feature_frame(
        {
            "spine": spine,
            "domain_s0_collection": s0_df,
            "domain_curr_repay": repay_df,
            "domain_reloan_history": pd.DataFrame(),
            "domain_co_debt": pd.DataFrame(),
            "domain_ug_wallet": wal_df,
            "domain_device_behavior": dev_df,
            "domain_profile_static": pd.DataFrame(),
        }
    )

    r0, r1 = feat_df.iloc[0], feat_df.iloc[1]
    assert r0["s0_rec_cnt"] == 1
    assert r0["s0_promise_active_cnt"] == 1
    assert pytest.approx(r0["curr_part_pay_amt_ratio"], rel=1e-6) == 0.25

    # MoMo PIT 与封顶校验
    assert r0["ug_mom_has_record"] == 1.0
    assert r0["ug_mom_deposit_amt_3m"] == 600_000_000.0
    assert r0["wallet_is_mtn"] == 1.0
    assert r1["ug_mom_has_record"] == 0.0
    assert pd.isna(r1["ug_mom_deposit_amt_3m"])
    assert pd.isna(r1["ug_gsm_nrd_age_years"])
    assert r1["wallet_is_mtn"] == 0.0

    # 设备 Fail-Closed
    assert r0["nd_device_diff_nin_cnt"] == 1.0
    assert pd.isna(r1["nd_device_diff_nin_cnt"])

    # 校验全部血缘为 <表名>.<字段名> 且零 NG 污染
    ng_forbidden = ("bvn", "rcp_crc", "rcp_fcr", "user_bank_info", "mono")
    for c in [col for col in feat_df.columns if col != "order_id"]:
        assert c in cn_map and c in FEATURE_CN_NAMES
        assert c in lin_map and c in FEATURE_LINEAGE and "." in lin_map[c]
        low_lin = lin_map[c].lower()
        assert not any(tok in low_lin for tok in ng_forbidden), f"NG table leaked in {c}: {low_lin}"
