"""跨国监控时区与跨表时差对齐单元测试模块。

覆盖范围：
1. `fetch_shadow_daily_bundle`（NG）：
   - 滚动窗口使用 `Africa/Lagos`（WAT, UTC+1），查 `rcp_risk_score_shadow_log` 自动 `+2h` 换算为 `shadow_since` / `shadow_until`（UTC+3）；
   - 显式传 `since` / `until` 时，业务表保留原值，影子表精确 `+2h`；
2. `fetch_shadow_daily_bundle`（UG）：
   - 滚动窗口使用 `Africa/Kampala`（EAT, UTC+3），影子表与业务表共用 `since` / `until`（0 偏移）；
3. `fetch_shadow_vintage_bundle`（NG `bvn_no` 路径）：
   - 传入 `until="2026-12-20 00:00:00"` 时，授信卡影子查询 `until == "2026-12-20 02:00:00"`，
     提单审批卡额外叠加 `order_approval_after_tolerance_sec=600` 得 `"2026-12-20 02:10:00"`，确保窗尾订单不丢匹配；
4. `fetch_shadow_vintage_bundle`（NG C 卡 `post_loan_collect`）：
   - `since` / `until`（业务时间 WAT）查 `sl.create_time` 自动 `+2h`；
5. `evaluate_vintage_monitor_frame` 跨非洲午夜防提前成熟：
   - 固定 UTC `2026-12-27 22:30:00`（北京 `12-28 06:30`、NG `12-27 23:30`、UG `12-28 01:30`），
     验证 NG `as_of_date == "2026-12-27"`（到期日 `12-20` 的 `FPD7` 不提前成熟），UG `as_of_date == "2026-12-28"`（正常成熟）。
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd

from sc_modeling.config import load_profile
from sc_modeling.monitor import build_monitor_baseline, evaluate_vintage_monitor_frame
from sc_modeling.monitor.data_loader import (
    fetch_shadow_daily_bundle,
    fetch_shadow_vintage_bundle,
    now_in_country_tz,
    today_in_country_tz,
)


class _TzRecordingCursor:
    """只读模拟游标：记录全部 SQL 与绑定参数并按需返回预设结果。"""

    def __init__(self, canned: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self._canned = canned or {}
        self._last_rows: list[dict[str, Any]] = []

    def __enter__(self) -> _TzRecordingCursor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
        self.queries.append((sql, dict(params or {})))
        if "FROM order_repay" in sql:
            self._last_rows = self._canned.get("repay", [])
        elif "FROM rcp_risk_score_shadow_log" in sql and "INNER JOIN" not in sql:
            self._last_rows = self._canned.get("shadow", [])
        elif "FROM order_apply" in sql and "INNER JOIN" not in sql:
            self._last_rows = self._canned.get("orders", [])
        else:
            self._last_rows = []

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._last_rows)


class _TzRecordingConn:
    """配合 `_TzRecordingCursor` 的假只读连接。"""

    def __init__(self, cursor: _TzRecordingCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _TzRecordingCursor:
        return self._cursor

    def close(self) -> None:
        return None


class _FixedUtcDatetime(datetime):
    """测试辅助：固定 `datetime.now(UTC)` 返回值，避免依赖宿主机时钟。"""

    _fixed_utc = datetime(2026, 12, 27, 22, 30, 0, tzinfo=UTC)

    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return cls._fixed_utc.replace(tzinfo=None)
        return cls._fixed_utc.astimezone(tz)


def test_country_tz_helpers() -> None:
    """验证 NG (UTC+1) 与 UG (UTC+3) 跨日界线时刻与日期推导。"""
    with patch("sc_modeling.monitor.data_loader.datetime", _FixedUtcDatetime):
        assert now_in_country_tz("NG") == datetime(2026, 12, 27, 23, 30, 0)
        assert today_in_country_tz("NG") == date(2026, 12, 27)
        assert now_in_country_tz("UG") == datetime(2026, 12, 28, 1, 30, 0)
        assert today_in_country_tz("UG") == date(2026, 12, 28)


def test_daily_bundle_ng_rolling_and_explicit_window_tz_shift() -> None:
    """验证 NG `fetch_shadow_daily_bundle` 滚动窗口用 WAT 且影子表精确 +2h。"""
    profile = load_profile("ng_a_credit")

    # 1. 滚动窗口（window_days=7）
    cur_roll = _TzRecordingCursor()
    with patch("sc_modeling.monitor.data_loader.datetime", _FixedUtcDatetime):
        fetch_shadow_daily_bundle(
            profile=profile,
            version="ng_a_credit_track_a_v1",
            env="prod",
            window_days=7,
            parity_samples=0,
            conn=_TzRecordingConn(cur_roll),
        )
    shadow_sql, shadow_params = cur_roll.queries[0]
    primary_sql, primary_params = cur_roll.queries[1]
    assert "create_time >= %(shadow_since)s" in shadow_sql
    assert shadow_params["since"] == "2026-12-20 23:30:00"
    assert shadow_params["shadow_since"] == "2026-12-21 01:30:00"
    assert "create_time >= %(since)s" in primary_sql
    assert primary_params["since"] == "2026-12-20 23:30:00"

    # 2. 显式 since / until
    cur_exp = _TzRecordingCursor()
    fetch_shadow_daily_bundle(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        env="prod",
        since="2026-12-15 00:00:00",
        until="2026-12-22 00:00:00",
        parity_samples=0,
        conn=_TzRecordingConn(cur_exp),
    )
    s_sql, s_params = cur_exp.queries[0]
    p_sql, p_params = cur_exp.queries[1]
    assert "create_time >= %(shadow_since)s AND create_time < %(shadow_until)s" in s_sql
    assert s_params["shadow_since"] == "2026-12-15 02:00:00"
    assert s_params["shadow_until"] == "2026-12-22 02:00:00"
    assert "create_time >= %(since)s AND create_time < %(until)s" in p_sql
    assert p_params["since"] == "2026-12-15 00:00:00"
    assert p_params["until"] == "2026-12-22 00:00:00"


def test_daily_bundle_ug_rolling_window_uses_eat_zero_offset() -> None:
    """验证 UG `fetch_shadow_daily_bundle` 滚动窗口使用 EAT (UTC+3) 且影子表零偏移。"""
    profile = load_profile("ug_a_prod")
    cur = _TzRecordingCursor()
    with patch("sc_modeling.monitor.data_loader.datetime", _FixedUtcDatetime):
        fetch_shadow_daily_bundle(
            profile=profile,
            version="ug_t89_90_91_a_credit_v2.0.0",
            env="prod",
            window_days=7,
            parity_samples=0,
            conn=_TzRecordingConn(cur),
        )
    shadow_sql, shadow_params = cur.queries[0]
    assert "shadow_since" not in shadow_params
    assert "create_time >= %(since)s" in shadow_sql
    assert shadow_params["since"] == "2026-12-21 01:30:00"


def test_vintage_bvn_until_applies_ng_tz_shift_and_order_tolerance() -> None:
    """验证 NG `bvn_no` 路径 `until` 在影子查询上补 +2h（提单审批卡额外 +600s 容差），防止窗尾丢单。"""
    # 1. 授信 A 卡（credit_granting）：+2h
    prof_credit = load_profile("ng_a_credit")
    cur_credit = _TzRecordingCursor(
        canned={
            "shadow": [
                {
                    "id": 1,
                    "tenant_id": 9,
                    "user_id": 11,
                    "order_id": None,
                    "bvn_no": "22200011122",
                    "primary_model": "a_ng_modelv2",
                    "primary_score": 600.0,
                    "primary_prob": 0.45,
                    "shadow_model": "ng_a_credit_track_a_v1",
                    "shadow_score": 610.0,
                    "shadow_prob": 0.43,
                    "create_time": datetime(2026, 12, 20, 1, 30, 0),  # UTC+3 01:30 = NG WAT 12-19 23:30
                }
            ],
            "orders": [
                {
                    "order_id": 9001,
                    "tenant_id": 9,
                    "user_id": 11,
                    "bvn_no": "22200011122",
                    "order_create_time": datetime(2026, 12, 19, 23, 45, 0),
                    "machine_review_time": None,
                    "loan_time": datetime(2026, 12, 19, 23, 50, 0),
                    "first_must_refund_time": datetime(2026, 12, 26, 23, 59, 59),
                    "overdue_days": 0,
                    "gad_source": "organic",
                }
            ],
        }
    )
    df = fetch_shadow_vintage_bundle(
        profile=prof_credit,
        version="ng_a_credit_track_a_v1",
        env="prod",
        since="2026-12-15 00:00:00",
        until="2026-12-20 00:00:00",
        conn=_TzRecordingConn(cur_credit),
    )
    assert cur_credit.queries[0][1]["until"] == "2026-12-20 02:00:00"
    assert cur_credit.queries[1][1]["until"] == "2026-12-20 00:00:00"
    assert len(df) == 1

    # 2. 提单审批 A 卡（order_approval）：+2h + 600s 机审容差
    prof_order = load_profile("ng_t9_a_order")
    cur_order = _TzRecordingCursor(canned={"shadow": []})
    fetch_shadow_vintage_bundle(
        profile=prof_order,
        version="ng_t9_a_order_v1.1.0",
        env="prod",
        since="2026-12-15 00:00:00",
        until="2026-12-20 00:00:00",
        conn=_TzRecordingConn(cur_order),
    )
    assert cur_order.queries[0][1]["until"] == "2026-12-20 02:10:00"


def test_vintage_c_collect_ng_shifts_since_and_until() -> None:
    """验证 NG C 卡 Vintage `since`/`until`（业务时间 WAT）在 SQL 中自动 +2h 查影子表。"""
    profile = load_profile("ng_t9_c_collect")
    cur = _TzRecordingCursor(canned={"shadow": []})
    fetch_shadow_vintage_bundle(
        profile=profile,
        version="ng_t9_c_collect_v1.0.0",
        env="prod",
        since="2026-12-16 08:15:00",
        until="2026-12-27 00:00:00",
        conn=_TzRecordingConn(cur),
    )
    _sql, params = cur.queries[0]
    assert params["since"] == "2026-12-16 10:15:00"
    assert params["until"] == "2026-12-27 02:00:00"


def _minimal_baseline(profile, version: str, tmp_dir: Path) -> dict[str, Any]:
    """构建最小可用基线供 `as_of_date` 边界单测使用。"""
    meta_path = (
        profile.project_root / "../scorecard-ng/app/algorithm" / version / "model_meta.json"
    ).resolve()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(1)
    x_df = pd.DataFrame({f: rng.normal(0.0, 1.0, 40) for f in meta["features"]})
    y = (rng.uniform(0.0, 1.0, 40) < 0.3).astype(np.int64)
    return build_monitor_baseline(
        profile=profile,
        version=version,
        meta_path=meta_path,
        x_ref=x_df,
        y_ref=y,
        release_dir=tmp_dir,
    )


def test_vintage_default_as_of_date_respects_country_midnight(tmp_path: Path) -> None:
    """验证跨非洲午夜（UTC `12-27 22:30` = NG `12-27 23:30` / UG `12-28 01:30`）不提前判成熟。"""
    due_dt = datetime(2026, 12, 20, 23, 59, 59)  # +7d = 2026-12-27（严格 < 2026-12-28 才成熟）
    df = pd.DataFrame(
        {
            "order_id": [1, 2],
            "tenant_id": [9, 9],
            "user_id": [101, 102],
            "first_must_refund_time": [due_dt, due_dt],
            "overdue_days": [0, 8],
            "primary_prob": [0.4, 0.6],
            "shadow_prob": [0.4, 0.6],
            "gad_source": ["organic", "organic"],
        }
    )

    with patch("sc_modeling.monitor.data_loader.datetime", _FixedUtcDatetime):
        # NG 当地仍在 2026-12-27，FPD7 未满成熟条件
        ng_prof = load_profile("ng_a_credit")
        ng_base = _minimal_baseline(ng_prof, "ng_a_credit_track_a_v1", tmp_path / "ng")
        ng_rep = evaluate_vintage_monitor_frame(
            profile=ng_prof,
            version="ng_a_credit_track_a_v1",
            baseline=ng_base,
            joined_df=df,
            write_artifacts=False,
            write_ledger=False,
        )
        assert ng_rep["as_of_date"] == "2026-12-27"
        assert ng_rep["horizons"]["fpd7"]["mature_count"] == 0

        # UG 当地已过午夜进入 2026-12-28，FPD7 正常成熟
        ug_prof = load_profile("ug_a_prod")
        ug_base = _minimal_baseline(ug_prof, "ug_t89_90_91_a_credit_v2.0.0", tmp_path / "ug")
        ug_df = df.copy()
        ug_df["tenant_id"] = [89, 89]
        ug_rep = evaluate_vintage_monitor_frame(
            profile=ug_prof,
            version="ug_t89_90_91_a_credit_v2.0.0",
            baseline=ug_base,
            joined_df=ug_df,
            write_artifacts=False,
            write_ledger=False,
        )
        assert ug_rep["as_of_date"] == "2026-12-28"
        assert ug_rep["horizons"]["fpd7"]["mature_count"] == 2
