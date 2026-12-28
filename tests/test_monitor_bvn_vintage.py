"""NG `bvn_no` 路径下 `fetch_shadow_vintage_bundle` 两段式防排序冲突查询与 PIT 匹配单测。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sc_modeling.config import load_profile
from sc_modeling.monitor.data_loader import fetch_shadow_vintage_bundle


class _TwoStepCursor:
    """模拟依次返回 shadow_logs 与 order_rows 的只读游标。"""

    def __init__(
        self,
        shadow_rows: list[dict[str, Any]],
        order_rows: list[dict[str, Any]],
    ) -> None:
        self._shadow_rows = shadow_rows
        self._order_rows = order_rows
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self._current: list[dict[str, Any]] = []

    def __enter__(self) -> _TwoStepCursor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
        self.queries.append((sql, dict(params or {})))
        if len(self.queries) == 1:
            self._current = list(self._shadow_rows)
        elif len(self.queries) == 2:
            self._current = list(self._order_rows)
        else:
            self._current = []

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._current)


class _FakeConn:
    """轻量假数据库连接。"""

    def __init__(self, cursor: _TwoStepCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _TwoStepCursor:
        return self._cursor


def test_bvn_vintage_avoids_collation_join_and_applies_strict_pit() -> None:
    """校验 NG BVN 路径零 SQL bvn 关联，按 -2h 对齐后严格匹配 <= order_create_time 最新影子打分。"""
    profile = load_profile("ng_a_credit")
    shadow_rows = [
        {
            "id": 10,
            "tenant_id": 9,
            "user_id": 101,
            "order_id": None,
            "bvn_no": "22211119999",
            "primary_model": "a_ng_modelv2",
            "primary_score": 580.0,
            "primary_prob": 0.45,
            "shadow_model": "ng_a_credit_track_a_v1",
            "shadow_score": 610.0,
            "shadow_prob": 0.35,
            # UTC+3 10:00 -> 对齐 UTC+1 08:00
            "create_time": datetime(2026, 12, 11, 10, 0, 0),
        },
        {
            "id": 20,
            "tenant_id": 9,
            "user_id": 101,
            "order_id": None,
            "bvn_no": "22211119999",
            "primary_model": "a_ng_modelv2",
            "primary_score": 590.0,
            "primary_prob": 0.42,
            "shadow_model": "ng_a_credit_track_a_v1",
            "shadow_score": 625.0,
            "shadow_prob": 0.31,
            # UTC+3 14:00 -> 对齐 UTC+1 12:00（授信后 30 分钟提单，对齐前会被 +2h 误过滤）
            "create_time": datetime(2026, 12, 11, 14, 0, 0),
        },
        {
            "id": 30,
            "tenant_id": 9,
            "user_id": 101,
            "order_id": None,
            "bvn_no": "22211119999",
            "primary_model": "a_ng_modelv2",
            "primary_score": 650.0,
            "primary_prob": 0.25,
            "shadow_model": "ng_a_credit_track_a_v1",
            "shadow_score": 660.0,
            "shadow_prob": 0.22,
            # 未来打分：UTC+3 14:31 -> 对齐 UTC+1 12:31 > order_create_time(12:30)，严禁泄漏匹配
            "create_time": datetime(2026, 12, 11, 14, 31, 0),
        },
    ]
    order_rows = [
        {
            "order_id": 5001,
            "tenant_id": 9,
            "user_id": 101,
            "bvn_no": "22211119999",
            "order_create_time": datetime(2026, 12, 11, 12, 30, 0),
            "machine_review_time": datetime(2026, 12, 11, 12, 30, 10),
            "loan_time": datetime(2026, 12, 11, 12, 35, 0),
            "first_must_refund_time": datetime(2026, 12, 25, 23, 59, 59),
            "overdue_days": 0,
            "gad_source": "google",
        },
        {
            "order_id": 5002,
            "tenant_id": 9,
            "user_id": 102,
            "bvn_no": "22200000000",  # 无命中 shadow
            "order_create_time": datetime(2026, 12, 11, 13, 0, 0),
            "machine_review_time": datetime(2026, 12, 11, 13, 0, 10),
            "loan_time": datetime(2026, 12, 11, 13, 5, 0),
            "first_must_refund_time": datetime(2026, 12, 25, 23, 59, 59),
            "overdue_days": 0,
            "gad_source": "organic",
        },
    ]

    cur = _TwoStepCursor(shadow_rows=shadow_rows, order_rows=order_rows)
    df = fetch_shadow_vintage_bundle(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        env="prod",
        since="2026-12-10 00:00:00",
        conn=_FakeConn(cur),
    )

    assert len(cur.queries) == 2
    for sql, _ in cur.queries:
        assert "s2.bvn_no = oa.bvn_no" not in sql
        assert "JOIN rcp_risk_score_shadow_log" not in sql
    # ng_a_credit 未声明 order_is_first，不应追加 oa.is_first 过滤；但已显式排除 EXTENSION 展期子单
    assert "oa.is_first" not in cur.queries[1][0]
    assert "COALESCE(UPPER(oa.loan_type), 'NORMAL') NOT IN (%(excl_lt_0)s)" in cur.queries[1][0]
    assert cur.queries[1][1]["excl_lt_0"] == "EXTENSION"

    assert cur.queries[1][1]["effective_since"] == "2026-12-11 08:00:00"
    assert len(df) == 1
    row = df.iloc[0]
    assert int(row["order_id"]) == 5001
    assert float(row["shadow_score"]) == 625.0
    assert float(row["shadow_prob"]) == 0.31
    assert "bvn_no" not in df.columns
    assert row["bvn_masked"] == "222****9999"


def test_bvn_vintage_empty_shadow_skips_order_query() -> None:
    """无影子打分记录时跳过 order_apply 查询并直接返回空帧。"""
    profile = load_profile("ng_t9_a_order")
    cur = _TwoStepCursor(shadow_rows=[], order_rows=[])
    df = fetch_shadow_vintage_bundle(
        profile=profile,
        version="ng_t9_a_order_v1.1.0",
        env="prod",
        conn=_FakeConn(cur),
    )

    assert df.empty
    assert len(cur.queries) == 1


def test_ng_t9_a_order_vintage_filters_order_is_first() -> None:
    """校验 ng_t9_a_order Vintage 过滤 is_first=1、排除 EXTENSION，且生产 +2h 机审时间可精确命中。"""
    profile = load_profile("ng_t9_a_order")
    shadow_rows = [
        {
            "id": 100,
            "tenant_id": 9,
            "user_id": 201,
            "order_id": None,
            "bvn_no": "22288881111",
            "primary_model": "none",
            "primary_score": None,
            "primary_prob": None,
            "shadow_model": "ng_t9_a_order_v1.1.0",
            "shadow_score": 612.0,
            "shadow_prob": 0.45,
            # 生产真实口径：Africa/Kampala UTC+3 19:12:43 -> 对齐 UTC+1 17:12:43（与机审时间完全一致）
            "create_time": datetime(2026, 12, 27, 19, 12, 43),
        }
    ]
    order_rows = [
        {
            "order_id": 9001,
            "tenant_id": 9,
            "user_id": 201,
            "bvn_no": "22288881111",
            "order_create_time": datetime(2026, 12, 27, 17, 12, 36),
            "machine_review_time": datetime(2026, 12, 27, 17, 12, 43),
            "loan_time": datetime(2026, 12, 27, 17, 15, 0),
            "first_must_refund_time": datetime(2027, 1, 3, 23, 59, 59),
            "overdue_days": 0,
            "gad_source": "google",
        }
    ]
    cur = _TwoStepCursor(shadow_rows=shadow_rows, order_rows=order_rows)
    df = fetch_shadow_vintage_bundle(
        profile=profile,
        version="ng_t9_a_order_v1.1.0",
        env="prod",
        conn=_FakeConn(cur),
    )

    assert len(cur.queries) == 2
    order_sql, order_params = cur.queries[1]
    assert "AND oa.is_first = %(order_is_first)s" in order_sql
    assert order_params["order_is_first"] == 1
    assert "COALESCE(UPPER(oa.loan_type), 'NORMAL') NOT IN (%(excl_lt_0)s)" in order_sql
    assert order_params["excl_lt_0"] == "EXTENSION"
    assert order_params["effective_since"] == "2026-12-27 17:02:43"
    assert len(df) == 1
    assert int(df.iloc[0]["order_id"]) == 9001
    assert float(df.iloc[0]["shadow_score"]) == 612.0


def test_ng_t9_a_order_vintage_prefers_exact_order_id_match() -> None:
    """校验提单审批卡存在 shadow_log.order_id 时优先按 (tenant_id, order_id) 精确 1:1 关联。"""
    profile = load_profile("ng_t9_a_order")
    shadow_rows = [
        {
            "id": 201,
            "tenant_id": 9,
            "user_id": 301,
            "order_id": 9002,
            "bvn_no": None,
            "primary_model": "none",
            "primary_score": None,
            "primary_prob": None,
            "shadow_model": "ng_t9_a_order_v1.1.0",
            "shadow_score": 555.0,
            "shadow_prob": 0.62,
            # 即使时间戳超出容差窗口且无 BVN，精确 order_id 仍须优先命中
            "create_time": datetime(2026, 12, 27, 23, 0, 0),
        },
        {
            "id": 202,
            "tenant_id": 9,
            "user_id": 301,
            "order_id": None,
            "bvn_no": "22266667777",
            "primary_model": "none",
            "primary_score": None,
            "primary_prob": None,
            "shadow_model": "ng_t9_a_order_v1.1.0",
            "shadow_score": 700.0,
            "shadow_prob": 0.15,
            "create_time": datetime(2026, 12, 27, 19, 0, 5),
        },
    ]
    order_rows = [
        {
            "order_id": 9002,
            "tenant_id": 9,
            "user_id": 301,
            "bvn_no": "22266667777",
            "order_create_time": datetime(2026, 12, 27, 17, 0, 0),
            "machine_review_time": datetime(2026, 12, 27, 17, 0, 5),
            "loan_time": datetime(2026, 12, 27, 17, 3, 0),
            "first_must_refund_time": datetime(2027, 1, 3, 23, 59, 59),
            "overdue_days": 0,
            "gad_source": "organic",
        }
    ]
    cur = _TwoStepCursor(shadow_rows=shadow_rows, order_rows=order_rows)
    df = fetch_shadow_vintage_bundle(
        profile=profile,
        version="ng_t9_a_order_v1.1.0",
        env="prod",
        conn=_FakeConn(cur),
    )

    assert len(df) == 1
    assert int(df.iloc[0]["order_id"]) == 9002
    assert float(df.iloc[0]["shadow_score"]) == 555.0
    assert df.iloc[0]["bvn_masked"] == "222****7777"


def test_ng_t9_a_order_vintage_rejects_out_of_window_fallback() -> None:
    """校验无 order_id 历史回退时严格拒绝超出 [oa_ct - tol, max(oa_ct, mr_ct) + tol] 窗口的日志。"""
    profile = load_profile("ng_t9_a_order")
    shadow_rows = [
        {
            "id": 301,
            "tenant_id": 9,
            "user_id": 401,
            "order_id": None,
            "bvn_no": "22255554444",
            "primary_model": "none",
            "primary_score": None,
            "primary_prob": None,
            "shadow_model": "ng_t9_a_order_v1.1.0",
            "shadow_score": 590.0,
            "shadow_prob": 0.50,
            # UTC+3 17:00 -> 对齐 UTC+1 15:00（早于 17:00 超过 600s）
            "create_time": datetime(2026, 12, 27, 17, 0, 0),
        },
        {
            "id": 302,
            "tenant_id": 9,
            "user_id": 401,
            "order_id": None,
            "bvn_no": "22255554444",
            "primary_model": "none",
            "primary_score": None,
            "primary_prob": None,
            "shadow_model": "ng_t9_a_order_v1.1.0",
            "shadow_score": 605.0,
            "shadow_prob": 0.48,
            # UTC+3 20:00 -> 对齐 UTC+1 18:00（晚于 machine_review_time 17:01 超过 600s）
            "create_time": datetime(2026, 12, 27, 20, 0, 0),
        },
    ]
    order_rows = [
        {
            "order_id": 9003,
            "tenant_id": 9,
            "user_id": 401,
            "bvn_no": "22255554444",
            "order_create_time": datetime(2026, 12, 27, 17, 0, 0),
            "machine_review_time": datetime(2026, 12, 27, 17, 1, 0),
            "loan_time": datetime(2026, 12, 27, 17, 5, 0),
            "first_must_refund_time": datetime(2027, 1, 3, 23, 59, 59),
            "overdue_days": 0,
            "gad_source": "google",
        }
    ]
    cur = _TwoStepCursor(shadow_rows=shadow_rows, order_rows=order_rows)
    df = fetch_shadow_vintage_bundle(
        profile=profile,
        version="ng_t9_a_order_v1.1.0",
        env="prod",
        conn=_FakeConn(cur),
    )

    assert df.empty


def test_ng_t9_b_order_vintage_uses_order_id_priority_and_ng_tz_shift() -> None:
    """校验 ng_t9_b_order（user_id 路径 + order_approval）生成 order_id 优先与 -7200s 时区对齐 SQL。"""
    profile = load_profile("ng_t9_b_order")
    cur = _TwoStepCursor(shadow_rows=[], order_rows=[])
    df = fetch_shadow_vintage_bundle(
        profile=profile,
        version="ng_t9_b_order_v1.0.0",
        env="prod",
        since="2026-12-13 00:00:00",
        conn=_FakeConn(cur),
    )

    assert df.empty
    assert len(cur.queries) == 1
    sql, params = cur.queries[0]
    assert "s2.order_id = oa.id" in sql
    assert "oa.machine_review_time" in sql
    assert "DATE_ADD(s2.create_time, INTERVAL %(shadow_tz_shift_sec)s SECOND)" in sql
    assert params["shadow_tz_shift_sec"] == -7200
    assert params["order_tol_sec"] == 600
