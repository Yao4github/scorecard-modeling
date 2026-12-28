"""UG B 卡（`ug_b_adjust`：`b_ug_adjust_v1.0.0`）监控兼容单元测试模块。

覆盖范围：
1. `fetch_shadow_daily_bundle`：对齐 `CREDIT_FINISHED` 独立锚点（`online_primary_model: none`），
   多租户 `IN (85, 89, 90, 91)`、`is_new IN (0, 2)`，仅查 `rcp_risk_score_shadow_log` 与
   `rcp_product_credit`，且零 `rcp_risk_score` / `rcp_crc_*` / `user_info.bvn_no` 查询；
2. `fetch_shadow_vintage_bundle`：按 `s2.user_id = oa.user_id` 关联、`oa.is_usernew = 2` 且零 `oa.bvn_no` 引用；
3. `evaluate_daily_monitor_frames`：
   - 验证真实 `ug_b_adjust`（`online_primary_model: none`）返回 `champion_version == "none"`、`shadow_coverage_ratio is None` 且不误报 `NO_TRAFFIC`；
   - 在有主模型测试副本上验证 `bvn_no` 全 `None` 场景下按 `(tenant_id, user_id)` 精确核算覆盖率（100% GREEN 与 <95% RED）；
4. `evaluate_vintage_monitor_frame`（独立挑战者模式）：
   - 混合 `primary_prob`（含大量 `None` 与租户 `85`）时完整保留全部成熟样本，不混算旧主分对照，达标时输出 `UG_B_CARD_*` 环境变量补丁；
   - 覆盖退化/倒挂 `REJECT_PROMOTE`、校准超限或区分度观察期 `HOLD_OBSERVE`；
5. `run_monitor_diagnose`：验证 `swap_set_primary is None` 时 4 张诊断图与 Critic 包正常生成。
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sc_modeling.config import load_profile
from sc_modeling.monitor import (
    build_monitor_baseline,
    evaluate_daily_monitor_frames,
    evaluate_vintage_monitor_frame,
    run_monitor_diagnose,
)
from sc_modeling.monitor.data_loader import (
    fetch_shadow_daily_bundle,
    fetch_shadow_vintage_bundle,
)


class _RecordingCursor:
    """只读模拟游标：记录执行的 SQL 与绑定参数并按标签返回预设结果集。"""

    def __init__(self, canned: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self._canned = canned or {}
        self._last_rows: list[dict[str, Any]] = []

    def __enter__(self) -> _RecordingCursor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
        p = dict(params or {})
        self.queries.append((sql, p))
        if "FROM rcp_risk_score_shadow_log" in sql and "INNER JOIN" not in sql:
            self._last_rows = self._canned.get("shadow", [])
        elif "FROM rcp_risk_score " in sql:
            self._last_rows = self._canned.get("primary", [])
        elif "FROM rcp_product_credit" in sql:
            self._last_rows = self._canned.get("credit", [])
        else:
            self._last_rows = self._canned.get("vintage", [])

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._last_rows)


class _RecordingConn:
    """配合 `_RecordingCursor` 的假只读数据库连接。"""

    def __init__(self, cursor: _RecordingCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _RecordingCursor:
        return self._cursor

    def close(self) -> None:
        return None


def _load_real_ug_meta_path(profile) -> Path:
    """只读定位 `../scorecard-ng/app/algorithm/b_ug_adjust_v1.0.0/model_meta.json`。"""
    meta_path = (
        profile.project_root
        / "../scorecard-ng/app/algorithm/b_ug_adjust_v1.0.0/model_meta.json"
    ).resolve()
    assert meta_path.exists(), f"Missing model_meta.json: {meta_path}"
    return meta_path


def _build_synthetic_ug_baseline(profile, meta: dict[str, Any]) -> dict[str, Any]:
    """构建最小合法 UG B 卡监控基线（供纯内存单测使用）。"""
    rng = np.random.default_rng(7)
    n = 200
    features = list(meta["features"])
    y = (rng.uniform(0.0, 1.0, n) < 0.2).astype(np.int64)
    x_df = pd.DataFrame(
        {
            "hist_settled_cnt": rng.integers(1, 20, n).astype(float),
            "prev_hold_days": rng.uniform(1.0, 14.0, n),
            "ug_mom_deposit_amt_6m": rng.uniform(100_000.0, 20_000_000.0, n),
            "hist_avg_reborrow_interval_hours": rng.uniform(1.0, 720.0, n),
            "user_age_years": rng.uniform(22.0, 55.0, n),
            "ug_mom_p2p_send_amt_3m": rng.uniform(10_000.0, 5_000_000.0, n),
            "hist_recent3_avg_overdue_days": rng.uniform(0.0, 5.0, n),
            "ug_gsm_nrd": rng.choice([20150101.0, 20190510.0, 20220301.0], size=n),
            "prev_amt_surge_vs_avg": rng.uniform(-0.2, 0.5, n),
        }
    )
    assert set(features).issubset(x_df.columns)
    return build_monitor_baseline(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
        meta_path=_load_real_ug_meta_path(profile),
        x_ref=x_df[features],
        y_ref=y,
    )


def test_fetch_ug_daily_and_vintage_sql_isolation() -> None:
    """验证 UG 监控抽数 SQL 正确注入多租户 IN (85,89,90,91)、is_new IN (0,2)、无主路跳过 rcp_risk_score 与零 CRC/BVN 泄漏。"""
    profile = load_profile("ug_b_adjust")

    daily_cur = _RecordingCursor()
    bundle = fetch_shadow_daily_bundle(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
        env="prod",
        since="2026-12-11 00:00:00",
        conn=_RecordingConn(daily_cur),
    )
    assert bundle["primary_df"].empty
    assert bundle["replay_features_df"].empty
    # online_primary_model: none 且非 NG CRC 场景，仅查 shadow_log 与 product_credit
    assert len(daily_cur.queries) == 2

    all_daily_sql = "\n".join(sql for sql, _ in daily_cur.queries)
    assert "FROM rcp_risk_score " not in all_daily_sql
    assert "rcp_crc_" not in all_daily_sql.lower()
    assert "user_info" not in all_daily_sql.lower()
    assert "user_features" not in all_daily_sql.lower()

    shadow_sql, shadow_params = daily_cur.queries[0]
    assert "tenant_id IN (" in shadow_sql
    assert "is_new IN (" in shadow_sql
    assert [shadow_params[f"tid_{i}"] for i in range(4)] == [85, 89, 90, 91]
    assert [shadow_params[f"isnew_{i}"] for i in range(2)] == [0, 2]
    assert shadow_params["shadow_model"] == "b_ug_adjust_v1.0.0"
    assert "FROM rcp_product_credit" in daily_cur.queries[1][0]

    vintage_cur = _RecordingCursor()
    fetch_shadow_vintage_bundle(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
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
    assert v_params["order_is_usernew"] == 2
    assert [v_params[f"tid_{i}"] for i in range(4)] == [85, 89, 90, 91]
    # ug_b_adjust 未声明 exclude_loan_types，不应追加 loan_type 排除条件
    assert "loan_type" not in v_sql


def test_ug_b_order_vintage_excludes_extension_loan_type() -> None:
    """验证 ug_b_order Vintage 查询显式排除 EXTENSION 展期子单且保持 user_id 路径与零 BVN 泄漏。"""
    profile = load_profile("ug_b_order")
    vintage_cur = _RecordingCursor()
    fetch_shadow_vintage_bundle(
        profile=profile,
        version="ug_t89_90_91_b_order_v1.0.0",
        env="prod",
        since="2026-12-12 00:00:00",
        conn=_RecordingConn(vintage_cur),
    )
    assert len(vintage_cur.queries) == 1
    v_sql, v_params = vintage_cur.queries[0]
    assert "oa.bvn_no" not in v_sql
    assert "s2.bvn_no" not in v_sql
    assert "s2.user_id = oa.user_id" in v_sql
    assert "s2.order_id = oa.id" in v_sql
    assert "oa.machine_review_time" in v_sql
    assert v_params["shadow_tz_shift_sec"] == 0
    assert v_params["order_is_usernew"] == 2
    assert [v_params[f"tid_{i}"] for i in range(4)] == [85, 89, 90, 91]
    assert "COALESCE(UPPER(oa.loan_type), 'NORMAL') NOT IN (%(excl_lt_0)s)" in v_sql
    assert v_params["excl_lt_0"] == "EXTENSION"


def test_ug_daily_coverage_by_tenant_user_id() -> None:
    """验证 UG 真实无主模型口径不误报 NO_TRAFFIC，并在有主模型副本上验证 (tenant_id, user_id) 复合键覆盖率核算。"""
    profile = load_profile("ug_b_adjust")
    meta = json.loads(_load_real_ug_meta_path(profile).read_text(encoding="utf-8"))
    baseline = _build_synthetic_ug_baseline(profile, meta)

    n = 60
    tids = [85 if i < 10 else (89 if i < 30 else (90 if i < 45 else 91)) for i in range(n)]
    uids = [1000 + (i % 15) for i in range(n)]  # 故意含跨租户同 user_id（如 89:1000 与 91:1000）
    probs = np.linspace(0.05, 0.45, n)
    scores = np.round(600.0 - (50.0 / np.log(2.0)) * np.log(probs / (1.0 - probs)), 2)

    primary_df = pd.DataFrame(
        {
            "tenant_id": tids,
            "user_id": uids,
            "bvn_no": [None] * n,
            "is_new": [2] * n,
            "model": ["b_ug_modelv1"] * n,
            "total_score": scores,
            "risk_probability": probs,
        }
    )
    shadow_df = pd.DataFrame(
        {
            "tenant_id": tids,
            "user_id": uids,
            "bvn_no": [None] * n,
            "is_new": [2] * n,
            "primary_model": ["b_ug_modelv1"] * n,
            "primary_score": scores,
            "primary_prob": probs,
            "shadow_model": ["b_ug_adjust_v1.0.0"] * n,
            "shadow_score": scores,
            "shadow_prob": probs,
            "shadow_feature_scores": ["{}"] * n,
            "latency_ms": [25.0] * n,
        }
    )

    # Step 1: 验证真实 ug_b_adjust（online_primary_model: none）不计算主路覆盖率且不误报 NO_TRAFFIC
    rep_none = evaluate_daily_monitor_frames(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
        baseline=baseline,
        meta=meta,
        shadow_df=shadow_df,
        primary_score_df=pd.DataFrame(),
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_none["champion_version"] == "none"
    assert rep_none["traffic"]["entity_key"] == "user_id"
    assert rep_none["traffic"]["shadow_coverage_ratio"] is None
    assert "NO_TRAFFIC" not in {a["code"] for a in rep_none["alerts"]}

    # Step 2: 在恢复主模型的测试副本上验证复合键 (tenant_id, user_id) 覆盖率 100% GREEN 与 <95% RED
    raw_copy = deepcopy(profile.raw)
    raw_copy.setdefault("monitor", {})["online_primary_model"] = "b_ug_modelv1"
    profile_with_primary = replace(profile, raw=raw_copy)

    rep_ok = evaluate_daily_monitor_frames(
        profile=profile_with_primary,
        version="b_ug_adjust_v1.0.0",
        baseline=baseline,
        meta=meta,
        shadow_df=shadow_df,
        primary_score_df=primary_df,
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_ok["champion_version"] == "b_ug_modelv1"
    assert rep_ok["traffic"]["entity_key"] == "user_id"
    assert rep_ok["traffic"]["shadow_coverage_ratio"] == 1.0
    assert rep_ok["traffic"]["primary_unique_entities"] == rep_ok["traffic"]["shadow_unique_entities"]
    assert "LOW_SHADOW_COVERAGE" not in {a["code"] for a in rep_ok["alerts"]}

    # 丢弃部分影子用户（覆盖率 < 95%）应精确触发 LOW_SHADOW_COVERAGE RED
    partial_shadow = shadow_df.iloc[:40].copy()
    rep_drop = evaluate_daily_monitor_frames(
        profile=profile_with_primary,
        version="b_ug_adjust_v1.0.0",
        baseline=baseline,
        meta=meta,
        shadow_df=partial_shadow,
        primary_score_df=primary_df,
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_drop["status"] == "RED"
    assert rep_drop["exit_code"] == 2
    assert "LOW_SHADOW_COVERAGE" in {a["code"] for a in rep_drop["alerts"]}


def test_ug_vintage_outputs_ug_env_patch() -> None:
    """验证 UG B 卡独立挑战者模式完整保留 primary_prob=NULL 样本并在达标时输出 UG_B_CARD_* 补丁。"""
    profile = load_profile("ug_b_adjust")
    meta = json.loads(_load_real_ug_meta_path(profile).read_text(encoding="utf-8"))
    baseline = _build_synthetic_ug_baseline(profile, meta)

    rng = np.random.default_rng(123)
    n = 400
    y = (rng.uniform(0.0, 1.0, n) < 0.22).astype(int)
    # 模拟真实迁移期混合数据：前 60 条含旧主分，后 340 条为 CREDIT_FINISHED（primary_prob=None，含租户 85）
    p_pri: list[float | None] = list(np.clip(0.22 + rng.normal(0.0, 0.05, 60), 0.02, 0.85)) + [None] * 340
    tids = [89] * 60 + [85] * 20 + [89] * 120 + [90] * 80 + [91] * 120
    p_sha = np.clip(np.where(y == 1, 0.42, 0.14) + rng.normal(0.0, 0.08, n), 0.02, 0.90)
    as_of = date(2026, 12, 31)
    due = as_of - timedelta(days=20)

    joined = pd.DataFrame(
        {
            "order_id": list(range(1, n + 1)),
            "tenant_id": tids,
            "user_id": list(range(5000, 5000 + n)),
            "first_must_refund_time": [due] * n,
            "overdue_days": np.where(y == 1, 20.0, 0.0),
            "primary_prob": p_pri,
            "shadow_prob": p_sha,
            "gad_source": ["google"] * n,
        }
    )

    rep = evaluate_vintage_monitor_frame(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
        baseline=baseline,
        joined_df=joined,
        recent_daily_records=[],
        horizons=(1, 7, 15),
        as_of_date=as_of,
        write_artifacts=False,
        write_ledger=False,
    )
    fpd15 = rep["horizons"]["fpd15"]
    assert rep["champion_version"] == "none"
    assert fpd15["mature_count"] == 400
    assert fpd15["metrics_champion"] is None
    assert fpd15["ks_lift_vs_champion"] is None
    assert fpd15["swap_set_primary"] is None
    assert rep["ready_to_promote"] is True
    assert rep["rollout_decision"] == "PROMOTE_TO_CANARY_20"
    assert rep["canary_action_patch"]["env_patch"] == {
        "UG_B_CARD_ROLLOUT_MODE": "canary",
        "UG_B_CARD_CANARY_PCT": 20,
        "UG_B_CARD_SALT": "ug_b_adjust_salt_2026",
    }


def test_ug_vintage_standalone_reject_on_degraded_or_inverted() -> None:
    """验证无主模型独立挑战者区分度退化或 5 分箱严重倒挂时触发 REJECT_PROMOTE（RED, exit_code=2）。"""
    profile = load_profile("ug_b_adjust")
    meta = json.loads(_load_real_ug_meta_path(profile).read_text(encoding="utf-8"))
    baseline = _build_synthetic_ug_baseline(profile, meta)

    rng = np.random.default_rng(2026)
    n = 400
    y = (rng.uniform(0.0, 1.0, n) < 0.25).astype(int)
    as_of = date(2026, 12, 31)
    due = as_of - timedelta(days=20)

    # 场景 1：完全反向预测触发 5 分箱严重倒挂
    p_inv = np.clip(np.where(y == 1, 0.15, 0.40) + rng.normal(0.0, 0.06, n), 0.02, 0.90)
    df_inv = pd.DataFrame(
        {
            "order_id": list(range(1, n + 1)),
            "tenant_id": [89] * n,
            "user_id": list(range(6000, 6000 + n)),
            "first_must_refund_time": [due] * n,
            "overdue_days": np.where(y == 1, 20.0, 0.0),
            "primary_prob": [None] * n,
            "shadow_prob": p_inv,
            "gad_source": ["organic"] * n,
        }
    )
    rep_inv = evaluate_vintage_monitor_frame(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
        baseline=baseline,
        joined_df=df_inv,
        recent_daily_records=[],
        horizons=(1, 7, 15),
        as_of_date=as_of,
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_inv["rollout_decision"] == "REJECT_PROMOTE"
    assert rep_inv["status"] == "RED"
    assert rep_inv["exit_code"] == 2
    assert rep_inv["ready_to_promote"] is False

    # 场景 2：纯随机噪声导致区分度低于退化红线（AUC < 0.53 / KS < 0.05）
    p_noise = np.full(n, 0.25)
    df_noise = df_inv.copy()
    df_noise["shadow_prob"] = p_noise
    rep_noise = evaluate_vintage_monitor_frame(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
        baseline=baseline,
        joined_df=df_noise,
        recent_daily_records=[],
        horizons=(1, 7, 15),
        as_of_date=as_of,
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_noise["rollout_decision"] == "REJECT_PROMOTE"
    assert rep_noise["status"] == "RED"
    assert rep_noise["exit_code"] == 2


def test_ug_vintage_standalone_hold_observe_on_calibration_gap() -> None:
    """验证无主模型区分度达标但校准偏差超限（>0.08）时触发 HOLD_OBSERVE（YELLOW, exit_code=1）。"""
    profile = load_profile("ug_b_adjust")
    meta = json.loads(_load_real_ug_meta_path(profile).read_text(encoding="utf-8"))
    baseline = _build_synthetic_ug_baseline(profile, meta)

    rng = np.random.default_rng(77)
    n = 400
    y = (rng.uniform(0.0, 1.0, n) < 0.22).astype(int)
    # 强排序信号保证 KS/AUC 远超门槛且单调，但整体系统性高估约 +0.25 触发校准偏差超限
    p_miscalib = np.clip(np.where(y == 1, 0.65, 0.40) + rng.normal(0.0, 0.05, n), 0.02, 0.98)
    as_of = date(2026, 12, 31)
    due = as_of - timedelta(days=20)

    joined = pd.DataFrame(
        {
            "order_id": list(range(1, n + 1)),
            "tenant_id": [91] * n,
            "user_id": list(range(7000, 7000 + n)),
            "first_must_refund_time": [due] * n,
            "overdue_days": np.where(y == 1, 20.0, 0.0),
            "primary_prob": [None] * n,
            "shadow_prob": p_miscalib,
            "gad_source": ["google"] * n,
        }
    )
    rep = evaluate_vintage_monitor_frame(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
        baseline=baseline,
        joined_df=joined,
        recent_daily_records=[],
        horizons=(1, 7, 15),
        as_of_date=as_of,
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep["horizons"]["fpd15"]["mature_count"] == 400
    assert rep["rollout_decision"] == "HOLD_OBSERVE"
    assert rep["status"] == "YELLOW"
    assert rep["exit_code"] == 1
    assert rep["ready_to_promote"] is False
    assert any("校准偏差" in r for r in rep["decision_reasons"])


def test_ug_vintage_standalone_diagnose_renders_without_swap_set() -> None:
    """验证 swap_set_primary 为 None 时 `run_monitor_diagnose` 仍能正常渲染 4 张 PNG 与 Critic 包。"""
    profile = load_profile("ug_b_adjust")
    meta = json.loads(_load_real_ug_meta_path(profile).read_text(encoding="utf-8"))
    baseline = _build_synthetic_ug_baseline(profile, meta)

    rng = np.random.default_rng(99)
    n = 360
    y = (rng.uniform(0.0, 1.0, n) < 0.22).astype(int)
    p_miscalib = np.clip(np.where(y == 1, 0.65, 0.40) + rng.normal(0.0, 0.05, n), 0.02, 0.98)
    as_of = date(2026, 12, 31)
    due = as_of - timedelta(days=20)

    joined = pd.DataFrame(
        {
            "order_id": list(range(1, n + 1)),
            "tenant_id": [89] * n,
            "user_id": list(range(8000, 8000 + n)),
            "first_must_refund_time": [due] * n,
            "overdue_days": np.where(y == 1, 20.0, 0.0),
            "primary_prob": [None] * n,
            "shadow_prob": p_miscalib,
            "gad_source": ["google" if i % 2 == 0 else "tiktok" for i in range(n)],
        }
    )
    rep = evaluate_vintage_monitor_frame(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
        baseline=baseline,
        joined_df=joined,
        recent_daily_records=[],
        horizons=(1, 7, 15),
        as_of_date=as_of,
        run_id="ug_standalone_diag_test",
        write_artifacts=True,
        write_ledger=False,
    )
    assert rep["horizons"]["fpd15"]["swap_set_primary"] is None

    packet = run_monitor_diagnose(
        profile=profile,
        version="b_ug_adjust_v1.0.0",
        run_id=rep["run_id"],
    )
    assert packet["passed"] is True
    assert Path(packet["packet_path"]).exists()
    assert len(packet["visual_review_checklist"]) == 4
    for item in packet["visual_review_checklist"]:
        plot_file = Path(item["path"])
        assert plot_file.exists() and plot_file.stat().st_size > 0
