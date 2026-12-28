"""NG/UG 贷后催收 S1 C 卡（`post_loan_collect`）监控适配单元测试模块。

覆盖范围：
1. `fetch_shadow_daily_bundle`（NG & UG）：校验 SQL 含 `order_id`、`is_new IN (1, 2)`，
   跳过 `rcp_risk_score` / `rcp_crc_*` / `rcp_product_credit`，且不污染 `entity_key == "order_id"`；
2. `fetch_shadow_vintage_bundle`（NG & UG）：校验按 `oa.id = sl.order_id` 精确关联且零
   `sl.create_time <= oa.create_time`、排除 `EXTENSION`、`is_usernew IN (1, 2)`；
   同时验证 **UG `order_repay.status=77` 分笔累加 >= `loan_amount` 结清** 与 **NG 仅认 `status=80`**；
3. `evaluate_daily_monitor_frames`：校验 `entity_key == "order_id"`、`shadow_unique_entities` 计数、
   无主模型时不误报 `NO_TRAFFIC` 且落盘快照不含明文 `bvn_no` / `nin`；
4. `evaluate_vintage_monitor_frame`：校验 `unpaid_3d/7d/14d` 成熟偏移（`due_date + 1 + h < as_of_date`）、
   `HOLD_INSUFFICIENT_SAMPLE`、`PROMOTE_TO_CANARY_20`（补丁前缀校验）、`REJECT_PROMOTE` 与 `BLOCK_BY_DAILY_RED`；
5. `run_monitor_diagnose`：校验 `unpaid_7d` 绘图与 `channel_slices`（`label_unpaid_7d` / `mature_unpaid_7d`）无报错；
6. `cli`：校验未传 `--horizons` 时自动读取 Profile 的 `[3, 7, 14]`。
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd

from sc_modeling import cli
from sc_modeling.config import load_profile
from sc_modeling.monitor import (
    build_monitor_baseline,
    evaluate_daily_monitor_frames,
    evaluate_vintage_monitor_frame,
    run_monitor_diagnose,
)
from sc_modeling.monitor.data_loader import (
    _compute_collect_settled_time,
    fetch_shadow_daily_bundle,
    fetch_shadow_vintage_bundle,
)


class _CollectRecordingCursor:
    """只读模拟游标：按 SQL 关键词返回预设结果集并记录全量 SQL 与参数。"""

    def __init__(self, canned: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self._canned = canned or {}
        self._last_rows: list[dict[str, Any]] = []

    def __enter__(self) -> _CollectRecordingCursor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
        self.queries.append((sql, dict(params or {})))
        if "FROM order_repay" in sql:
            self._last_rows = self._canned.get("repay", [])
        elif "INNER JOIN order_apply" in sql:
            self._last_rows = self._canned.get("vintage", [])
        elif "FROM rcp_risk_score_shadow_log" in sql:
            self._last_rows = self._canned.get("shadow", [])
        else:
            self._last_rows = []

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._last_rows)


class _CollectRecordingConn:
    """配合 `_CollectRecordingCursor` 的假只读连接。"""

    def __init__(self, cursor: _CollectRecordingCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _CollectRecordingCursor:
        return self._cursor

    def close(self) -> None:
        return None


def _build_synthetic_collect_baseline(profile, version: str, release_dir: Path | None = None) -> dict[str, Any]:
    """加载真实封版 `model_meta.json` 并生成最小合法监控基线（纯内存合成样本）。"""
    meta_path = (
        profile.project_root / "../scorecard-ng/app/algorithm" / version / "model_meta.json"
    ).resolve()
    assert meta_path.exists(), f"Missing model_meta.json: {meta_path}"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    features = list(meta["features"])
    rng = np.random.default_rng(42)
    n = 120
    x_df = pd.DataFrame({f: rng.normal(0.0, 1.0, n) for f in features})
    y = (rng.uniform(0.0, 1.0, n) < 0.78).astype(np.int64)
    return build_monitor_baseline(
        profile=profile,
        version=version,
        meta_path=meta_path,
        x_ref=x_df,
        y_ref=y,
        release_dir=release_dir,
    )


def test_collect_settled_time_ng_vs_ug() -> None:
    """验证 NG 仅认 `status=80`，而 UG 覆盖 `status=77` 分笔累加 >= `loan_amount` 结清口径。"""
    t1 = datetime(2026, 12, 18, 9, 0, 0)
    t2 = datetime(2026, 12, 20, 12, 0, 0)
    t3 = datetime(2026, 12, 22, 15, 0, 0)
    rows_partial = [
        {"status": 77, "repay_amount": 60000, "repay_time": t1},
        {"status": 77, "repay_amount": 40000, "repay_time": t2},
    ]
    # NG 仅认 status=80，分笔 77 不算结清
    assert _compute_collect_settled_time(rows_partial, 100000, "NG") is None
    # UG 分笔累计 100000 >= loan_amount 100000，应返回第二笔时刻 t2
    assert _compute_collect_settled_time(rows_partial, 100000, "UG") == t2
    # 未满额不结清
    assert _compute_collect_settled_time(rows_partial, 120000, "UG") is None
    # 存在 status=80 时 NG 与 UG 均返回 status=80 时刻
    rows_80 = rows_partial[:1] + [{"status": 80, "repay_amount": 40000, "repay_time": t3}]
    assert _compute_collect_settled_time(rows_80, 100000, "NG") == t3
    assert _compute_collect_settled_time(rows_80, 100000, "UG") == t3
    # loan_amount 为空或 0 时回退 1.0（与 COALESCE(oa.loan_amount, 1) 同源）
    assert _compute_collect_settled_time(rows_partial[:1], None, "UG") == t1


def test_fetch_daily_bundle_c_collect_ng_and_ug() -> None:
    """验证 NG/UG C 卡 `fetch_shadow_daily_bundle` 查 `order_id`、跳过 `rcp_risk_score` / `rcp_product_credit` / `rcp_crc_*`。"""
    for card_id, version, exp_tids in (
        ("ng_t9_c_collect", "ng_t9_c_collect_v1.0.0", [9]),
        ("ug_t89_90_91_c_collect", "ug_t89_90_91_c_collect_v1.0.0", [89, 90, 91]),
    ):
        profile = load_profile(card_id)
        cur = _CollectRecordingCursor(canned={"shadow": []})
        bundle = fetch_shadow_daily_bundle(
            profile=profile,
            version=version,
            env="prod",
            conn=_CollectRecordingConn(cur),
        )
        assert bundle["primary_df"].empty
        assert bundle["credit_df"].empty
        assert bundle["replay_features_df"].empty
        assert len(cur.queries) == 1
        sql, params = cur.queries[0]
        assert "order_id" in sql
        assert "rcp_risk_score_shadow_log" in sql
        assert "rcp_product_credit" not in sql
        assert "rcp_crc_" not in sql
        assert "is_new IN" in sql
        assert sorted(v for k, v in params.items() if k.startswith("isnew_")) == [1, 2]
        assert sorted(v for k, v in params.items() if k.startswith("tid_")) == exp_tids
        # NG 业务时间 08:15:00 (WAT) 自动 +2h 换算为 shadow_since >= 10:15:00 (EAT)；UG 零偏移保持 since >= 10:15:00
        if card_id == "ng_t9_c_collect":
            assert params["since"] >= "2026-12-16 08:15:00"
            assert params["shadow_since"] >= "2026-12-16 10:15:00"
            assert "create_time >= %(shadow_since)s" in sql
        else:
            assert params["since"] >= "2026-12-16 10:15:00"
            assert "shadow_since" not in params


def test_fetch_vintage_bundle_c_collect_join_and_repay() -> None:
    """验证 C 卡 Vintage 关联按 `oa.id = sl.order_id`、零 `sl.create_time <= oa.create_time`、排除 `EXTENSION`。"""
    profile = load_profile("ug_t89_90_91_c_collect")
    t_pay1 = datetime(2026, 12, 18, 10, 0, 0)
    t_pay2 = datetime(2026, 12, 19, 10, 0, 0)
    cur = _CollectRecordingCursor(
        canned={
            "vintage": [
                {
                    "order_id": 1001,
                    "tenant_id": 89,
                    "user_id": 501,
                    "is_usernew": 1,
                    "loan_amount": 100000,
                    "order_create_time": datetime(2026, 12, 1, 8, 0, 0),
                    "loan_time": datetime(2026, 12, 1, 9, 0, 0),
                    "first_must_refund_time": datetime(2026, 12, 15, 23, 59, 59),
                    "overdue_days": 0,
                    "primary_model": "none",
                    "primary_score": None,
                    "primary_prob": None,
                    "shadow_model": "ug_t89_90_91_c_collect_v1.0.0",
                    "shadow_score": 480.0,
                    "shadow_prob": 0.80,
                    "shadow_score_time": datetime(2026, 12, 16, 10, 20, 0),
                    "gad_source": "organic",
                },
                {
                    "order_id": 1002,
                    "tenant_id": 91,
                    "user_id": 502,
                    "is_usernew": 2,
                    "loan_amount": 150000,
                    "order_create_time": datetime(2026, 12, 1, 8, 0, 0),
                    "loan_time": datetime(2026, 12, 1, 9, 0, 0),
                    "first_must_refund_time": datetime(2026, 12, 15, 23, 59, 59),
                    "overdue_days": 12,
                    "primary_model": "none",
                    "primary_score": None,
                    "primary_prob": None,
                    "shadow_model": "ug_t89_90_91_c_collect_v1.0.0",
                    "shadow_score": 430.0,
                    "shadow_prob": 0.90,
                    "shadow_score_time": datetime(2026, 12, 16, 10, 20, 0),
                    "gad_source": "gads",
                },
            ],
            "repay": [
                {"order_id": 1001, "status": 77, "repay_amount": 50000, "repay_time": t_pay1},
                {"order_id": 1001, "status": 77, "repay_amount": 50000, "repay_time": t_pay2},
            ],
        }
    )
    df = fetch_shadow_vintage_bundle(
        profile=profile,
        version="ug_t89_90_91_c_collect_v1.0.0",
        env="prod",
        conn=_CollectRecordingConn(cur),
    )
    assert len(df) == 2
    assert len(cur.queries) == 2
    join_sql, join_params = cur.queries[0]
    repay_sql, _repay_params = cur.queries[1]
    assert "oa.id = sl.order_id" in join_sql
    assert "sl.create_time <= oa.create_time" not in join_sql
    assert "oa.bvn_no" not in join_sql
    assert "NOT IN" in join_sql
    assert "EXTENSION" in join_params.values()
    assert sorted(v for k, v in join_params.items() if k.startswith("usernew_")) == [1, 2]
    assert "FROM order_repay" in repay_sql
    assert "status IN (77, 80)" in repay_sql

    # order 1001 经 UG status=77 分笔累加结清，order 1002 未结清
    row_1001 = df[df["order_id"] == 1001].iloc[0]
    row_1002 = df[df["order_id"] == 1002].iloc[0]
    assert pd.Timestamp(row_1001["settled_time"]) == pd.Timestamp(t_pay2)
    assert pd.isna(row_1002["settled_time"])


def test_evaluate_daily_monitor_c_collect_entity_key_and_redaction(tmp_path: Path) -> None:
    """验证 C 卡 Daily 按 `order_id` 去重、不误报 `NO_TRAFFIC` 且落盘快照剔除 `bvn_no`/`nin`。"""
    profile = load_profile("ng_t9_c_collect")
    version = "ng_t9_c_collect_v1.0.0"
    meta = json.loads(
        (profile.project_root / "../scorecard-ng/app/algorithm" / version / "model_meta.json").read_text(encoding="utf-8")
    )
    baseline = _build_synthetic_collect_baseline(profile, version, release_dir=tmp_path / "rel")
    rng = np.random.default_rng(1)
    n = 30
    shadow_df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "tenant_id": 9,
            "user_id": 100,  # 同用户多单验证 order_id 去重
            "order_id": np.arange(2001, 2001 + n),
            "bvn_no": [f"222333444{i:02d}" for i in range(n)],
            "nin": [f"NIN{i:08d}" for i in range(n)],
            "primary_model": "none",
            "primary_score": None,
            "primary_prob": None,
            "shadow_model": version,
            "shadow_score": rng.uniform(430, 560, n),
            "shadow_prob": rng.uniform(0.55, 0.90, n),
            "shadow_feature_scores": ["{}"] * n,
            "latency_ms": rng.uniform(10, 40, n),
        }
    )
    rep = evaluate_daily_monitor_frames(
        profile=profile,
        version=version,
        baseline=baseline,
        meta=meta,
        shadow_df=shadow_df,
        primary_score_df=pd.DataFrame(),
        write_artifacts=True,
        write_ledger=False,
    )
    assert rep["traffic"]["entity_key"] == "order_id"
    assert rep["traffic"]["shadow_unique_entities"] == n
    assert rep["traffic"]["shadow_coverage_ratio"] is None
    assert "NO_TRAFFIC" not in [a["code"] for a in rep["alerts"]]
    snap_path = Path(rep["report_path"]).parent / "daily_snapshot.parquet"
    snap_df = pd.read_parquet(snap_path)
    assert "bvn_no" not in snap_df.columns
    assert "nin" not in snap_df.columns
    assert "bvn_masked" in snap_df.columns


def _make_collect_vintage_df(n: int, strong: bool, ref_date: date) -> pd.DataFrame:
    """构造 C 卡成熟评估数据帧（验证 unpaid_3d/7d/14d 与 settled_time 判定）。"""
    rng = np.random.default_rng(123 if strong else 456)
    due = ref_date - timedelta(days=20)
    probs = rng.uniform(0.45, 0.95, n)
    if strong:
        # 强区分度 + 与预测均值接近校准（bad_rate ≈ mean(probs)）
        bad_flags = (rng.uniform(0.0, 1.0, n) < probs).astype(int)
    else:
        # 严重反转：高风险分反而全结清
        bad_flags = (probs < np.median(probs)).astype(int)
    settled_times = [
        None if b == 1 else datetime.combine(due + timedelta(days=3), datetime.min.time())
        for b in bad_flags
    ]
    return pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "tenant_id": 9,
            "user_id": np.arange(1000, 1000 + n),
            "is_usernew": np.where(np.arange(n) % 2 == 0, 1, 2),
            "loan_amount": 50000.0,
            "first_must_refund_time": [datetime.combine(due, datetime.min.time())] * n,
            "overdue_days": np.where(bad_flags == 1, 15, 0),
            "settled_time": settled_times,
            "primary_model": "none",
            "primary_score": None,
            "primary_prob": None,
            "shadow_model": "ng_t9_c_collect_v1.0.0",
            "shadow_score": 600.0 - 50.0 * np.log2(probs / (1.0 - probs)),
            "shadow_prob": probs,
            "gad_source": np.where(np.arange(n) % 3 == 0, "gads", "organic"),
        }
    )


def test_evaluate_vintage_c_collect_decisions_and_diagnose(tmp_path: Path) -> None:
    """验证 C 卡 `unpaid_3d/7d/14d` 成熟边界、全状态裁判及 `monitor-diagnose` 兼容绘图。"""
    profile = load_profile("ng_t9_c_collect")
    version = "ng_t9_c_collect_v1.0.0"
    baseline = _build_synthetic_collect_baseline(profile, version, release_dir=tmp_path / "rel")
    ref_date = date(2026, 12, 28)

    # 1. 成熟边界校验：due_date = ref_date - 8 天 -> T_dpd1 = ref_date - 7 天，+ 7d = ref_date（未严格 < ref_date，不成熟）
    border_df = _make_collect_vintage_df(10, strong=True, ref_date=ref_date)
    border_df["first_must_refund_time"] = datetime.combine(ref_date - timedelta(days=8), datetime.min.time())
    r_border = evaluate_vintage_monitor_frame(
        profile=profile,
        version=version,
        baseline=baseline,
        joined_df=border_df,
        horizons=[3, 7, 14],
        as_of_date=ref_date,
        write_artifacts=False,
        write_ledger=False,
    )
    assert r_border["horizons"]["unpaid_3d"]["mature_count"] == 10
    assert r_border["horizons"]["unpaid_7d"]["mature_count"] == 0
    assert r_border["horizons"]["unpaid_14d"]["mature_count"] == 0
    assert r_border["rollout_decision"] == "HOLD_INSUFFICIENT_SAMPLE"

    # 2. 达标晋级 PROMOTE_TO_CANARY_20 且输出 NG_T9_C_COLLECT_* 补丁
    df_strong = _make_collect_vintage_df(600, strong=True, ref_date=ref_date)
    r_pass = evaluate_vintage_monitor_frame(
        profile=profile,
        version=version,
        baseline=baseline,
        joined_df=df_strong,
        horizons=[3, 7, 14],
        as_of_date=ref_date,
        write_artifacts=True,
        write_ledger=False,
    )
    assert r_pass["rollout_decision"] == "PROMOTE_TO_CANARY_20"
    assert r_pass["ready_to_promote"] is True
    assert "NG_T9_C_COLLECT_ROLLOUT_MODE" in r_pass["canary_action_patch"]["env_patch"]

    # 3. 验证 monitor-diagnose 正常识别 unpaid_7d 与 channel_slices（mature_unpaid_7d / label_unpaid_7d）
    diag = run_monitor_diagnose(
        profile=profile,
        version=version,
        run_id=r_pass["run_id"],
        vintage_report_path=Path(r_pass["report_path"]),
    )
    assert len(diag["visual_review_checklist"]) == 4
    for item in diag["visual_review_checklist"]:
        assert Path(item["path"]).exists()
    assert len(diag["channel_slices"]) >= 2
    assert all(ch["mature_count"] > 0 and ch["bad_rate"] is not None for ch in diag["channel_slices"])

    # 4. 严重倒挂 -> REJECT_PROMOTE
    df_bad = _make_collect_vintage_df(400, strong=False, ref_date=ref_date)
    r_rej = evaluate_vintage_monitor_frame(
        profile=profile,
        version=version,
        baseline=baseline,
        joined_df=df_bad,
        horizons=[3, 7, 14],
        as_of_date=ref_date,
        write_artifacts=False,
        write_ledger=False,
    )
    assert r_rej["rollout_decision"] == "REJECT_PROMOTE"
    assert r_rej["status"] == "RED"

    # 5. 近 7 天存在 daily RED -> BLOCK_BY_DAILY_RED
    r_blk = evaluate_vintage_monitor_frame(
        profile=profile,
        version=version,
        baseline=baseline,
        joined_df=df_strong,
        recent_daily_records=[
            {
                "command": "monitor-daily",
                "run_id": "daily_red_1",
                "status": "RED",
                "timestamp": datetime.now().isoformat(),
            }
        ],
        horizons=[3, 7, 14],
        as_of_date=ref_date,
        write_artifacts=False,
        write_ledger=False,
    )
    assert r_blk["rollout_decision"] == "BLOCK_BY_DAILY_RED"
    assert r_blk["status"] == "RED"


def test_cli_monitor_vintage_uses_profile_horizons_default() -> None:
    """验证 CLI 未显式传入 `--horizons` 时自动采用 Profile 的 `[3, 7, 14]`。"""
    captured: dict[str, Any] = {}

    def _fake_run(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"status": "GREEN", "exit_code": 0, "run_id": "r1", "rollout_decision": "HOLD_INSUFFICIENT_SAMPLE"}

    with patch("sc_modeling.cli.run_vintage_monitor", side_effect=_fake_run):
        rc = cli.main(
            [
                "monitor-vintage",
                "--profile",
                "ng_t9_c_collect",
                "--version",
                "ng_t9_c_collect_v1.0.0",
                "--env",
                "prod",
            ]
        )
    assert rc == 0
    assert captured["horizons"] == [3, 7, 14]
