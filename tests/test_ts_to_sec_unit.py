"""
时间精度无关 Unix 秒级时间戳转换单元测试（Pandas 2.0 `datetime64[s/ms/us/ns]` 兼容性回归）。

覆盖范围：
1. `ug_a_prod_transforms._ts_to_sec` 与 `ng_pre_fraud_transforms._ts_to_sec` 对 s/ms/us/ns、ISO 字符串及 UTC 时区序列产出一致真秒；
2. `NaT` / `None` / 空 Series 安全返回 `NaN`（或空数组）而不抛异常；
3. `pit_graph_miner.mine_pit_graph_features` 在 `datetime64[us]` 下精确按 7 天窗口计数并排除 10 天前历史样本。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features.ng_pre_fraud_transforms import _ts_to_sec as ng_ts_to_sec
from features.ug_a_prod_transforms import _ts_to_sec as ug_ts_to_sec
from sc_modeling.miners.pit_graph_miner import mine_pit_graph_features

EXPECTED_EPOCH_SEC = 1_780_272_000.0  # 2026-06-01 00:00:00 UTC


@pytest.mark.parametrize("ts_to_sec_fn", [ug_ts_to_sec, ng_ts_to_sec])
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_ts_to_sec_consistent_across_datetime_resolutions(ts_to_sec_fn, unit: str) -> None:
    """验证不同时间分辨率（尤其 Parquet 默认 datetime64[us]）均输出一致真秒，不退化为千秒。"""
    s = pd.Series(["2026-06-01 00:00:00", "2026-06-02 12:30:00"]).astype(f"datetime64[{unit}]")
    got = ts_to_sec_fn(s)
    assert got.dtype == np.float64
    assert got[0] == pytest.approx(EXPECTED_EPOCH_SEC, abs=1e-6)
    assert got[1] == pytest.approx(EXPECTED_EPOCH_SEC + 86400.0 + 12 * 3600 + 30 * 60, abs=1e-6)


@pytest.mark.parametrize("ts_to_sec_fn", [ug_ts_to_sec, ng_ts_to_sec])
def test_ts_to_sec_handles_strings_tz_nat_and_empty(ts_to_sec_fn) -> None:
    """验证 ISO 字符串、UTC 时区、缺失值与空序列均安全返回预期秒级数组。"""
    # 1. 字符串与缺失值混合
    s_mix = pd.Series(["2026-06-01 00:00:00", None, "not-a-date", pd.NaT])
    got_mix = ts_to_sec_fn(s_mix)
    assert got_mix[0] == pytest.approx(EXPECTED_EPOCH_SEC, abs=1e-6)
    assert np.all(np.isnan(got_mix[1:]))

    # 2. UTC 时区序列
    s_tz = pd.Series(pd.to_datetime(["2026-06-01 00:00:00+00:00"], utc=True))
    got_tz = ts_to_sec_fn(s_tz)
    assert got_tz[0] == pytest.approx(EXPECTED_EPOCH_SEC, abs=1e-6)

    # 3. 空序列
    empty_got = ts_to_sec_fn(pd.Series([], dtype="object"))
    assert empty_got.shape == (0,)
    assert empty_got.dtype == np.float64


def test_pit_graph_miner_window_accurate_on_datetime64_us() -> None:
    """验证 anchor_time 为 datetime64[us] 时 7 天窗口精确截断，10 天前样本不被误纳入。"""
    train_df = pd.DataFrame(
        {
            "anchor_time": pd.Series(
                [
                    "2026-06-01 10:00:00",  # t0: u1 共享设备
                    "2026-06-09 10:00:00",  # t0 + 8d: u2 超出 u1 的 7d 窗 -> 应见 0.0
                    "2026-06-11 10:00:00",  # t0 + 10d: u3 仅见 2d 前的 u2，不见 10d 前的 u1 -> 应见 1.0
                ]
            ).astype("datetime64[us]"),
            "user_id": ["u1", "u2", "u3"],
            "user_uniq_id": ["dev_A", "dev_A", "dev_A"],
            "dev_wifi_bssid": ["wifi_1", "wifi_1", "wifi_1"],
            "h3_index": ["h3_1", "h3_1", "h3_1"],
        }
    )

    out_df, val_out = mine_pit_graph_features(train_df, val_df=None, window_days=7)
    assert val_out is None
    # 若存在 // 1e9 千秒 Bug，7 天窗口会被放大到 7000 天导致结果误为 [0.0, 1.0, 2.0]；修复后应严格等于 [0.0, 0.0, 1.0]
    assert out_df["dev_same_uniq_id_user_cnt_7d"].tolist() == [0.0, 0.0, 1.0]
    assert out_df["dev_same_wifi_bssid_user_cnt_7d"].tolist() == [0.0, 0.0, 1.0]
    assert out_df["loc_same_h3_user_cnt_7d"].tolist() == [0.0, 0.0, 1.0]
