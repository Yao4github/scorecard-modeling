"""NG 贷后催收 S1 C 卡 (`ng_t9_c_collect`) 特征变换单元测试。

覆盖范围：
1. `_ts_to_sec` 分辨率无关性（验证 `s` / `ms` / `us` / `ns` 与 tz-aware 时间戳输出绝对一致）；
2. NetEase 物理单位严格隔离换算（`mem_total` Bytes->MB、`sd_total` KB->GB、`up_time` 秒->小时）；
3. `< T_dpd1` 严格防未来泄漏截断（含 `>= T_dpd1` 的 S0 催记、入催后还款、未来历史结清与未来放款清空）；
4. 历史未结清订单不得泄漏终态逾期天数与未来字段；缺失设备指纹时图谱特征 Fail-Closed 置 `NaN`。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features.ng_t9_c_collect_transforms import (
    FEATURE_CN_NAMES,
    FEATURE_LINEAGE,
    _parse_mem_mb,
    _parse_sd_gb,
    _parse_up_hours,
    _ts_to_sec,
    build_ng_t9_c_collect_feature_frame,
)


def test_ts_to_sec_resolution_invariance() -> None:
    """验证 _ts_to_sec 在 s / ms / us / ns 与 UTC tz-aware 输入下结果完全一致。"""
    base_str = ["2026-10-01 00:00:00", "2026-10-15 12:30:45", None]
    s_ns = pd.to_datetime(base_str).astype("datetime64[ns]")
    s_us = pd.to_datetime(base_str).astype("datetime64[us]")
    s_ms = pd.to_datetime(base_str).astype("datetime64[ms]")
    s_s = pd.to_datetime(base_str).astype("datetime64[s]")
    s_tz = pd.to_datetime(base_str, utc=True)

    ref = _ts_to_sec(s_ns)
    for other in (s_us, s_ms, s_s, s_tz):
        cur = _ts_to_sec(other)
        np.testing.assert_allclose(cur.iloc[:2].to_numpy(), ref.iloc[:2].to_numpy(), rtol=0, atol=1e-6)
        assert pd.isna(cur.iloc[2])


def test_netease_physical_unit_parsers() -> None:
    """验证 mem_total(Bytes->MB)、sd_total(KB->GB) 与 up_time(秒->小时) 物理换算精确性。"""
    mem_mb = _parse_mem_mb(pd.Series([4 * 1024 * 1024 * 1024, 0, -1]))
    assert pytest.approx(mem_mb.iloc[0], rel=1e-6) == 4096.0
    assert pd.isna(mem_mb.iloc[1]) and pd.isna(mem_mb.iloc[2])

    sd_gb = _parse_sd_gb(pd.Series([64 * 1024 * 1024, 0, None]))
    assert pytest.approx(sd_gb.iloc[0], rel=1e-6) == 64.0
    assert pd.isna(sd_gb.iloc[1]) and pd.isna(sd_gb.iloc[2])

    up_h = _parse_up_hours(pd.Series([7200, -5]))
    assert pytest.approx(up_h.iloc[0], rel=1e-6) == 2.0
    assert pd.isna(up_h.iloc[1])


def test_pit_truncation_and_fail_closed_in_memory() -> None:
    """验证 < T_dpd1 严格截断、未结清历史订单防穿越及缺失设备 Fail-Closed 行为。"""
    spine = pd.DataFrame(
        [
            {
                "order_id": 101,
                "tenant_id": 9,
                "user_id": 1001,
                "bvn_number": "BVN_1",
                "is_usernew": 2,
                "product_id": 1,
                "product_period": 7,
                "loan_amount": 20000.0,
                "actual_loan_amount": 18000.0,
                "fee_amount": 1500.0,
                "beheading_fee": 500.0,
                "day_interest_rate": 0.01,
                "bank_id": 1,
                "bank_name": "ACCESS BANK",
                "order_create_time": "2026-10-01 09:00:00",
                "loan_time": "2026-10-01 09:30:00",
                "due_date": "2026-10-08 23:59:59",
                "anchor_time": "2026-10-09 00:00:00",
            },
            {
                "order_id": 102,
                "tenant_id": 9,
                "user_id": 1002,
                "bvn_number": "BVN_2",
                "is_usernew": 1,
                "product_id": 1,
                "product_period": 7,
                "loan_amount": 10000.0,
                "actual_loan_amount": 9000.0,
                "fee_amount": 1000.0,
                "beheading_fee": 0.0,
                "day_interest_rate": 0.01,
                "bank_id": 2,
                "bank_name": "OPAY",
                "order_create_time": "2026-10-10 10:00:00",
                "loan_time": "2026-10-10 10:15:00",
                "due_date": "2026-10-17 23:59:59",
                "anchor_time": "2026-10-18 00:00:00",
            },
        ]
    )

    # 故意混入 >= T_dpd1 的未来 S0 催记与未来部分还款，验证必须被丢弃
    s0_df = pd.DataFrame(
        [
            {
                "order_id": 101,
                "row_kind": "record",
                "rec_id": 1,
                "collect_form": 1,
                "collection_status": 9,
                "contact_duration": 45,
                "contact_relation": "1",
                "promise": 1,
                "promise_time": "2026-10-10 12:00:00",
                "promise_amount": 20000.0,
                "rec_create_time": "2026-10-08 14:00:00",
            },
            {
                "order_id": 101,
                "row_kind": "record",
                "rec_id": 2,
                "collect_form": 1,
                "collection_status": 4,
                "contact_duration": 999,
                "contact_relation": "1",
                "promise": 0,
                "promise_time": None,
                "promise_amount": 0.0,
                "rec_create_time": "2026-10-09 00:00:00",  # 踩点 >= anchor_time，必须被排除
            },
        ]
    )

    repay_df = pd.DataFrame(
        [
            {
                "order_id": 101,
                "repay_id": 10,
                "repay_amount": 5000.0,
                "repay_status": 77,
                "repay_pay_type": 51,
                "repay_trade_time": "2026-10-08 20:00:00",
                "repay_create_time": "2026-10-08 20:00:00",
            },
            {
                "order_id": 101,
                "repay_id": 11,
                "repay_amount": 15000.0,
                "repay_status": 80,
                "repay_pay_type": 51,
                "repay_trade_time": "2026-10-10 10:00:00",  # 未来结清，必须被排除
                "repay_create_time": "2026-10-10 10:00:00",
            },
        ]
    )

    # 历史订单 90 为已结清(提前1天)，订单 91 故意带未来结清时间(>= anchor_time) 验证被清空不计入已结清
    reloan_df = pd.DataFrame(
        [
            {
                "order_id": 101,
                "hist_order_id": 90,
                "hist_loan_amount": 10000.0,
                "hist_product_period": 7,
                "hist_create_time": "2026-09-01 10:00:00",
                "hist_loan_time": "2026-09-01 10:10:00",
                "hist_first_must_refund_time": "2026-09-08 23:59:59",
                "hist_last_refund_time": "2026-09-07 15:00:00",
                "hist_loan_type": "NORMAL",
                "hist_coll_rec_cnt": 1,
                "hist_reduce_cnt": 0,
            },
            {
                "order_id": 101,
                "hist_order_id": 91,
                "hist_loan_amount": 15000.0,
                "hist_product_period": 7,
                "hist_create_time": "2026-09-20 10:00:00",
                "hist_loan_time": "2026-09-20 10:10:00",
                "hist_first_must_refund_time": "2026-09-27 23:59:59",
                "hist_last_refund_time": "2026-10-12 12:00:00",  # 未来结清，不可视作已结清
                "hist_loan_type": "NORMAL",
                "hist_coll_rec_cnt": 2,
                "hist_reduce_cnt": 0,
            },
        ]
    )

    dev_df = pd.DataFrame(
        [
            {
                "order_id": 101,
                "nd_id": 500,
                "nd_device_id": "DEV_A",
                "nd_risk_level": 0,
                "nd_boot_count": 3,
                "nd_check_adb": 0,
                "nd_has_sim": 1,
                "nd_up_time": 36000,
                "nd_mem_total": 4 * 1024 * 1024 * 1024,
                "nd_sd_total": 64 * 1024 * 1024,
                "nd_device_diff_bvn_cnt": 2,
                "nd_device_diff_bvn_overdue_cnt": 1,
                "post_loan_device_swap_cnt": 1,
                "post_loan_app_reinstall_cnt": 0,
            },
            {
                # order 102 缺失 nd_device_id，图谱特征必须 Fail-Closed 置 NaN
                "order_id": 102,
                "nd_id": None,
                "nd_device_id": None,
                "nd_device_diff_bvn_cnt": 0,
                "nd_device_diff_bvn_overdue_cnt": 0,
            },
        ]
    )

    feat_df, cn_map, lin_map = build_ng_t9_c_collect_feature_frame(
        {
            "spine": spine,
            "domain_s0_collection": s0_df,
            "domain_curr_repay": repay_df,
            "domain_reloan_history": reloan_df,
            "domain_co_debt": pd.DataFrame(),
            "domain_device_behavior": dev_df,
            "domain_profile_static": pd.DataFrame(),
        }
    )

    assert len(feat_df) == 2
    row0 = feat_df.iloc[0]
    row1 = feat_df.iloc[1]

    # S0 催记仅计入 rec_id=1（rec_id=2 未来行已剔除）
    assert row0["s0_rec_cnt"] == 1
    assert row0["s0_total_duration_sec"] == 45.0
    assert row0["s0_promise_active_cnt"] == 1

    # 当笔部分还款仅计入 5000（未来 status=80 已剔除）
    assert row0["curr_repay_attempt_cnt"] == 1
    assert row0["curr_part_pay_cnt"] == 1
    assert pytest.approx(row0["curr_part_pay_amt_ratio"], rel=1e-6) == 0.25

    # 历史订单 90 已结清，91 未来结清不计入 settled_cnt，但 91 计入曾进入 S1 未回款
    assert row0["hist_loan_cnt"] == 2
    assert row0["hist_settled_cnt"] == 1
    assert row0["hist_s1_cnt"] == 1
    assert row0["hist_s1_paid_7d_rate"] == 0.0

    # NetEase 物理单位与 Fail-Closed 验证
    assert pytest.approx(row0["nd_mem_mb"], rel=1e-6) == 4096.0
    assert pytest.approx(row0["nd_sd_gb"], rel=1e-6) == 64.0
    assert pytest.approx(row0["nd_up_time_hours"], rel=1e-6) == 10.0
    assert row0["nd_device_diff_bvn_cnt"] == 2.0
    assert pd.isna(row1["nd_device_diff_bvn_cnt"])
    assert pd.isna(row1["nd_device_diff_bvn_overdue_cnt"])

    # 校验全部输出特征均登记中文名与点号血缘
    feat_cols = [c for c in feat_df.columns if c != "order_id"]
    for c in feat_cols:
        assert c in cn_map and c in FEATURE_CN_NAMES, f"Missing CN name for {c}"
        assert c in lin_map and c in FEATURE_LINEAGE and "." in lin_map[c], f"Missing dot lineage for {c}"
