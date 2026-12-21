"""UG 首贷多域 A 卡（`ug_a_prod`：`a_ug_modelv1`）监控兼容单元测试模块。

覆盖范围：
1. `fetch_shadow_daily_bundle` 与 `fetch_shadow_vintage_bundle`：
   - 验证租户 `IN (89, 90, 91)`、`is_new IN (1)`、`user_id` 关联与零 `rcp_crc_*` / `bvn_no` 引用；
   - 验证开启 `primary_model_allow_null: true` 与 `primary_time_fallback_by_id: true` 后，
     先查询 `SELECT MIN(id) AS min_id` 锚定起始 ID，再在主路 `rcp_risk_score` 查询中兼容
     `(model = %(primary_model)s OR model IS NULL OR model = '')` 与 `create_time IS NULL AND id >= %(anchor_min_id)s`；
2. 空锚点防泄漏：
   - 当 `MIN(id)` 锚点查询返回 `None`（含兜底全表也无记录）时，验证 `primary_sql` 严禁放行 `create_time IS NULL`；
3. `evaluate_daily_monitor_frames`：
   - 验证主路 `model` 混合 `None` / `""` / `"ug_momo_v1"`、且旁路含 `ug_momo_v1_no_data`（`primary_prob=None`）时，
     按 `(tenant_id, user_id)` 准确核算覆盖率 `1.0` 且不误报 `NO_TRAFFIC` / `LOW_SHADOW_COVERAGE`；
4. 默认严格口径回归：
   - 验证未开启上述开关的卡种（如 `ug_b_adjust`）仍仅执行 3 条 SQL，无 `MIN(id)` 查询且严格执行 `AND model = %(primary_model)s`。
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sc_modeling.config import load_profile
from sc_modeling.monitor import build_monitor_baseline, evaluate_daily_monitor_frames
from sc_modeling.monitor.data_loader import (
    fetch_shadow_daily_bundle,
    fetch_shadow_vintage_bundle,
)


class _RecordingCursor:
    """只读模拟游标：记录执行的 SQL 与绑定参数，并支持返回预设自增锚点 `min_id`。"""

    def __init__(self, anchor_min_id: int | None = None) -> None:
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self._anchor_min_id = anchor_min_id
        self._last_rows: list[dict[str, Any]] = []

    def __enter__(self) -> _RecordingCursor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
        """记录 SQL 与参数化字典，对 `MIN(id)` 查询返回预设锚点结果集。"""
        self.queries.append((sql, dict(params or {})))
        if "SELECT MIN(id) AS min_id" in sql:
            self._last_rows = [{"min_id": self._anchor_min_id}]
        else:
            self._last_rows = []

    def fetchall(self) -> list[dict[str, Any]]:
        """返回最近一次模拟执行的结果集。"""
        return list(self._last_rows)


class _RecordingConn:
    """配合 `_RecordingCursor` 的假只读数据库连接。"""

    def __init__(self, cursor: _RecordingCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _RecordingCursor:
        return self._cursor

    def close(self) -> None:
        return None


def _load_real_ug_a_meta_path(profile) -> Path:
    """只读定位 `../scorecard-ng/app/algorithm/a_ug_modelv1/model_meta.json`。"""
    meta_path = (
        profile.project_root
        / "../scorecard-ng/app/algorithm/a_ug_modelv1/model_meta.json"
    ).resolve()
    assert meta_path.exists(), f"Missing model_meta.json: {meta_path}"
    return meta_path


def _build_synthetic_ug_a_baseline(profile, meta: dict[str, Any]) -> dict[str, Any]:
    """基于 `a_ug_modelv1` 特征列表构造最小合法监控基线（供纯内存单测使用）。"""
    rng = np.random.default_rng(17)
    n = 200
    features = list(meta["features"])
    y = (rng.uniform(0.0, 1.0, n) < 0.25).astype(np.int64)
    x_df = pd.DataFrame({feat: rng.uniform(0.0, 1.0, n) for feat in features})
    return build_monitor_baseline(
        profile=profile,
        version="a_ug_modelv1",
        meta_path=_load_real_ug_a_meta_path(profile),
        x_ref=x_df[features],
        y_ref=y,
    )


def test_fetch_ug_a_daily_primary_allows_null_model_and_isolates_ug() -> None:
    """验证 `ug_a_prod` 开启空模型与 ID 锚点兼容后的 Daily/Vintage SQL 口径与 UG 物理隔离。"""
    profile = load_profile("ug_a_prod")

    daily_cur = _RecordingCursor(anchor_min_id=500000)
    bundle = fetch_shadow_daily_bundle(
        profile=profile,
        version="a_ug_modelv1",
        env="prod",
        since="2026-12-11 00:00:00",
        conn=_RecordingConn(daily_cur),
    )
    assert bundle["replay_features_df"].empty
    # shadow、anchor_min_id(scoped)、primary、credit 共 4 条 SQL
    assert len(daily_cur.queries) == 4

    all_daily_sql = "\n".join(sql for sql, _ in daily_cur.queries)
    assert "rcp_crc_" not in all_daily_sql.lower()
    assert "user_info" not in all_daily_sql.lower()
    assert "user_features" not in all_daily_sql.lower()

    # Step 1: 校验影子日志表 SQL 参数与租户/新老客过滤
    shadow_sql, shadow_params = daily_cur.queries[0]
    assert "tenant_id IN (" in shadow_sql
    assert "is_new IN (" in shadow_sql
    assert [shadow_params[f"tid_{i}"] for i in range(3)] == [89, 90, 91]
    assert [shadow_params["isnew_0"]] == [1]
    assert shadow_params["shadow_model"] == "a_ug_modelv1"

    # Step 2: 校验同租户自增锚点查询
    anchor_sql, _ = daily_cur.queries[1]
    assert "SELECT MIN(id) AS min_id FROM rcp_risk_score" in anchor_sql
    assert "tenant_id IN (" in anchor_sql

    # Step 3: 校验主路 rcp_risk_score 同时兼容 NULL/空串 model 与自增 ID 时间锚点
    primary_sql, primary_params = daily_cur.queries[2]
    assert "(model = %(primary_model)s OR model IS NULL OR model = '')" in primary_sql
    assert "(create_time >= %(since)s OR (create_time IS NULL AND id >= %(anchor_min_id)s))" in primary_sql
    assert primary_params["primary_model"] == "ug_momo_v1"
    assert primary_params["anchor_min_id"] == 500000

    # Step 4: 校验 Vintage SQL 按 user_id 关联且零 bvn_no 引用
    vintage_cur = _RecordingCursor()
    fetch_shadow_vintage_bundle(
        profile=profile,
        version="a_ug_modelv1",
        env="prod",
        since="2026-12-11 00:00:00",
        conn=_RecordingConn(vintage_cur),
    )
    assert len(vintage_cur.queries) == 1
    v_sql, v_params = vintage_cur.queries[0]
    assert "oa.bvn_no" not in v_sql
    assert "s2.bvn_no" not in v_sql
    assert "s2.user_id = oa.user_id" in v_sql
    assert "oa.tenant_id IN (" in v_sql
    assert v_params["order_is_usernew"] == 1
    assert [v_params[f"tid_{i}"] for i in range(3)] == [89, 90, 91]


def test_ug_a_anchor_min_id_none_does_not_leak_null_rows() -> None:
    """验证当 `MIN(id)` 锚点（含全表兜底）均返回 None 时，主路 SQL 严禁放行 `create_time IS NULL` 历史行。"""
    profile = load_profile("ug_a_prod")
    daily_cur = _RecordingCursor(anchor_min_id=None)

    fetch_shadow_daily_bundle(
        profile=profile,
        version="a_ug_modelv1",
        env="prod",
        since="2026-12-11 00:00:00",
        conn=_RecordingConn(daily_cur),
    )
    # shadow、anchor_scoped、anchor_fallback、primary、credit 共 5 条 SQL
    assert len(daily_cur.queries) == 5
    primary_sql, primary_params = daily_cur.queries[3]
    assert "create_time IS NULL" not in primary_sql
    assert "anchor_min_id" not in primary_params
    assert "AND create_time >= %(since)s" in primary_sql


def test_ug_a_daily_coverage_with_null_primary_model_and_no_data_shadow() -> None:
    """验证主路 model 含 NULL/空串且旁路含 `ug_momo_v1_no_data` 时，覆盖率统计准确且无 NO_TRAFFIC 误报。"""
    profile = load_profile("ug_a_prod")
    meta = json.loads(_load_real_ug_a_meta_path(profile).read_text(encoding="utf-8"))
    baseline = _build_synthetic_ug_a_baseline(profile, meta)

    # 构造 60 个覆盖 89/90/91 的主路首贷实体，model 字段混合 None、""、"ug_momo_v1"
    n_pri = 60
    tids_pri = [89 if i < 20 else (90 if i < 40 else 91) for i in range(n_pri)]
    uids_pri = [10000 + i for i in range(n_pri)]
    models_pri = [None if i % 3 == 0 else ("" if i % 3 == 1 else "ug_momo_v1") for i in range(n_pri)]
    probs_pri = np.linspace(0.15, 0.55, n_pri)
    scores_pri = np.round(600.0 - (50.0 / np.log(2.0)) * np.log(probs_pri / (1.0 - probs_pri)), 2)

    primary_df = pd.DataFrame(
        {
            "tenant_id": tids_pri,
            "user_id": uids_pri,
            "bvn_no": [None] * n_pri,
            "is_new": [1] * n_pri,
            "model": models_pri,
            "total_score": scores_pri,
            "risk_probability": probs_pri,
        }
    )

    # 旁路包含全部 60 个主路实体 + 额外 15 个老模型无 MoMo 数据客群（ug_momo_v1_no_data）
    n_nodata = 15
    tids_nd = [89 if i < 5 else (90 if i < 10 else 91) for i in range(n_nodata)]
    uids_nd = [20000 + i for i in range(n_nodata)]
    probs_nd = np.linspace(0.20, 0.50, n_nodata)
    scores_nd = np.round(600.0 - (50.0 / np.log(2.0)) * np.log(probs_nd / (1.0 - probs_nd)), 2)

    shadow_df = pd.DataFrame(
        {
            "tenant_id": tids_pri + tids_nd,
            "user_id": uids_pri + uids_nd,
            "bvn_no": [None] * (n_pri + n_nodata),
            "is_new": [1] * (n_pri + n_nodata),
            "primary_model": ["ug_momo_v1"] * n_pri + ["ug_momo_v1_no_data"] * n_nodata,
            "primary_score": list(scores_pri) + [-1] * n_nodata,
            "primary_prob": list(probs_pri) + [None] * n_nodata,
            "shadow_model": ["a_ug_modelv1"] * (n_pri + n_nodata),
            "shadow_score": list(scores_pri) + list(scores_nd),
            "shadow_prob": list(probs_pri) + list(probs_nd),
            "shadow_feature_scores": ["{}"] * (n_pri + n_nodata),
            "latency_ms": [20.0] * (n_pri + n_nodata),
        }
    )

    rep = evaluate_daily_monitor_frames(
        profile=profile,
        version="a_ug_modelv1",
        baseline=baseline,
        meta=meta,
        shadow_df=shadow_df,
        primary_score_df=primary_df,
        write_artifacts=False,
        write_ledger=False,
    )
    alert_codes = {a["code"] for a in rep["alerts"]}
    assert rep["champion_version"] == "ug_momo_v1"
    assert rep["traffic"]["entity_key"] == "user_id"
    assert rep["traffic"]["primary_unique_entities"] == 60
    assert rep["traffic"]["shadow_unique_entities"] == 75
    assert rep["traffic"]["shadow_coverage_ratio"] == 1.0
    assert "NO_TRAFFIC" not in alert_codes
    assert "LOW_SHADOW_COVERAGE" not in alert_codes


def test_default_primary_model_filter_remains_strict() -> None:
    """验证未开启兼容开关且存在现役主模型的 UG Profile 仍仅执行 3 条 SQL 且严格过滤 `model = %(primary_model)s`。"""
    base_profile = load_profile("ug_b_adjust")
    # 因 ug_b_adjust 已迁入 CREDIT_FINISHED（online_primary_model: none），仅在测试副本上恢复主模型名以验证默认严格过滤契约
    raw_copy = deepcopy(base_profile.raw)
    raw_copy.setdefault("monitor", {})["online_primary_model"] = "b_ug_modelv1"
    profile = replace(base_profile, raw=raw_copy)
    b_cur = _RecordingCursor(anchor_min_id=12345)
    fetch_shadow_daily_bundle(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
        env="prod",
        since="2026-12-11 00:00:00",
        conn=_RecordingConn(b_cur),
    )
    assert len(b_cur.queries) == 3
    primary_sql, _ = b_cur.queries[1]
    assert "AND model = %(primary_model)s" in primary_sql
    assert "OR model IS NULL" not in primary_sql
    assert "create_time IS NULL" not in primary_sql


def test_ug_a_shadow_launch_time_clamps_rolling_window_floor() -> None:
    """验证未显式传 `since` 时，`shadow_launch_time` 将滚动窗口下限截断至版本实际切换起点。"""
    profile = load_profile("ug_a_prod")
    daily_cur = _RecordingCursor(anchor_min_id=156228)

    # 传入极大 window_days=3650，确保原始 window_start 必然早于 2026-12-13 15:13:37
    fetch_shadow_daily_bundle(
        profile=profile,
        version="ug_t89_90_91_a_credit_v2.0.0",
        env="prod",
        since=None,
        window_days=3650,
        conn=_RecordingConn(daily_cur),
    )
    assert len(daily_cur.queries) == 4
    expected_since = "2026-12-13 15:13:37"
    for _sql, params in daily_cur.queries:
        assert params["since"] == expected_since


def test_ug_a_explicit_since_and_other_version_not_clamped() -> None:
    """验证显式传入 `since` 与未在 `shadow_launch_time` 映射中的版本均不被截断。"""
    profile = load_profile("ug_a_prod")

    # 1. 同一版本显式传入 since 时，严格保留用户指定的起点
    explicit_cur = _RecordingCursor(anchor_min_id=155647)
    explicit_since = "2026-12-11 00:00:00"
    fetch_shadow_daily_bundle(
        profile=profile,
        version="ug_t89_90_91_a_credit_v2.0.0",
        env="prod",
        since=explicit_since,
        window_days=7,
        conn=_RecordingConn(explicit_cur),
    )
    for _sql, params in explicit_cur.queries:
        assert params["since"] == explicit_since

    # 2. 未在 shadow_launch_time 映射中的旧版本（如 a_ug_modelv1），不应用 V2 切换时间截断
    other_cur = _RecordingCursor(anchor_min_id=110000)
    fetch_shadow_daily_bundle(
        profile=profile,
        version="a_ug_modelv1",
        env="prod",
        since=None,
        window_days=3650,
        conn=_RecordingConn(other_cur),
    )
    for _sql, params in other_cur.queries:
        assert params["since"] < "2026-12-13 15:13:37"


def test_shadow_launch_time_string_datetime_and_past_floor() -> None:
    """验证 `shadow_launch_time` 支持单字符串与 `datetime` 对象、早于窗口起点时保留窗口起点，且非法格式抛 ValueError。"""
    base_profile = load_profile("ug_a_prod")

    # 1. 早于 window_days=1 窗口起点的字符串下限：保留更晚的 window_start
    past_str_profile = deepcopy(base_profile)
    past_str_profile.raw["monitor"]["shadow_launch_time"] = "2020-01-01 00:00:00"
    cur_str = _RecordingCursor(anchor_min_id=160000)
    fetch_shadow_daily_bundle(
        profile=past_str_profile,
        version="ug_t89_90_91_a_credit_v2.0.0",
        env="prod",
        since=None,
        window_days=1,
        conn=_RecordingConn(cur_str),
    )
    assert cur_str.queries[0][1]["since"] > "2020-01-01 00:00:00"

    # 2. datetime 对象（如 PyYAML 未加引号自动解析）同样可正确格式化并比较
    past_dt_profile = deepcopy(base_profile)
    past_dt_profile.raw["monitor"]["shadow_launch_time"] = datetime(2020, 1, 1, 0, 0, 0)
    cur_dt = _RecordingCursor(anchor_min_id=160000)
    fetch_shadow_daily_bundle(
        profile=past_dt_profile,
        version="ug_t89_90_91_a_credit_v2.0.0",
        env="prod",
        since=None,
        window_days=1,
        conn=_RecordingConn(cur_dt),
    )
    assert cur_dt.queries[0][1]["since"] > "2020-01-01 00:00:00"

    # 3. 非法时间格式字符串立即抛出 ValueError，避免静默忽略配置错误
    bad_profile = deepcopy(base_profile)
    bad_profile.raw["monitor"]["shadow_launch_time"] = "not-a-timestamp"
    with pytest.raises(ValueError):
        fetch_shadow_daily_bundle(
            profile=bad_profile,
            version="ug_t89_90_91_a_credit_v2.0.0",
            env="prod",
            since=None,
            window_days=7,
            conn=_RecordingConn(_RecordingCursor(anchor_min_id=160000)),
        )
