"""NG 租户 9 结清调额 B 卡（`ng_t9_b_adjust`：`ng_b_t9_adjust_v1.0.0`）监控契约单元测试。

覆盖范围：
1. `load_profile("ng_t9_b_adjust").monitor_config`：校验无主路 B 卡监控配置字段完整；
2. `fetch_shadow_daily_bundle`：校验 `online_primary_model: none` 且 `enable_ng_crc_replay: false` 时仅查询
   `rcp_risk_score_shadow_log` 与 `rcp_product_credit`（跳过主路 `rcp_risk_score` 与全部 `rcp_crc_*` 表），
   且绑定 `tenant_id IN (9)` 与 `is_new IN (0, 2)`；
3. `evaluate_daily_monitor_frames`：校验无现役主模型场景有 Shadow 流量时不误报 `NO_TRAFFIC`（返回 `GREEN`），
   仅在 Shadow 为空时触发 `NO_TRAFFIC`（`YELLOW`）；
4. `run_monitor_diagnose`：校验 `NO_TRAFFIC` 告警归类为 `ENGINEERING_INCIDENT`，且 `allow_retrain is False`、
   `retrain_brief_path is None`。
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sc_modeling.config import load_profile
from sc_modeling.gates.parity_gate import load_online_predictor_module, score_with_online_engine
from sc_modeling.monitor import (
    build_monitor_baseline,
    evaluate_daily_monitor_frames,
    run_monitor_diagnose,
)
from sc_modeling.monitor.data_loader import fetch_shadow_daily_bundle
from sc_modeling.monitor.vintage_monitor import _evaluate_single_horizon


class _RecordingCursor:
    """只读模拟游标：记录执行的 SQL 与绑定参数并返回预设记录。"""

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
        if "FROM rcp_risk_score_shadow_log" in sql:
            self._last_rows = self._canned.get("shadow", [])
        elif "FROM rcp_product_credit" in sql:
            self._last_rows = self._canned.get("credit", [])
        else:
            self._last_rows = []

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._last_rows)


class _RecordingConn:
    """配合 `_RecordingCursor` 使用的只读数据库连接替身。"""

    def __init__(self, cursor: _RecordingCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _RecordingCursor:
        return self._cursor

    def close(self) -> None:
        return None


def _load_real_ng_t9_b_adjust_meta_path(profile) -> Path:
    """只读定位 `../scorecard-ng/app/algorithm/ng_b_t9_adjust_v1.0.0/model_meta.json`。"""
    meta_path = (
        profile.project_root
        / "../scorecard-ng/app/algorithm/ng_b_t9_adjust_v1.0.0/model_meta.json"
    ).resolve()
    assert meta_path.exists(), f"Missing model_meta.json: {meta_path}"
    return meta_path


def _make_synthetic_features(n: int = 240, seed: int = 42) -> pd.DataFrame:
    """构造与 `ng_b_t9_adjust_v1.0.0` 10 维契约匹配的合成特征表。"""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "hist_early_repay_cnt": rng.integers(0, 8, n).astype(float),
            "hist_avg_reborrow_interval_hours": rng.uniform(12.0, 720.0, n),
            "prev_early_repay_days": rng.uniform(0.0, 10.0, n),
            "user_reg_tenure_days": rng.uniform(30.0, 600.0, n),
            "ui_monthly_income": rng.uniform(30_000.0, 300_000.0, n),
            "hist_tenure_days": rng.uniform(15.0, 500.0, n),
            "prev_repay_partial_77_cnt": rng.integers(0, 4, n).astype(float),
            "hist_last_reborrow_interval_hours": rng.uniform(6.0, 720.0, n),
            "hist_overdue_order_ratio": rng.uniform(0.0, 0.5, n),
            "hist_overdue_trend_last_minus_prev": rng.uniform(-5.0, 5.0, n),
        }
    )


def _score_features(profile, meta: dict[str, Any], x_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """调用只读 `PurePythonTreePredictor` 计算影子概率、PDO 分数与特征分贡献 JSON。"""
    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])
    features = list(meta["features"])
    feature_meta = dict(meta.get("feature_meta", {}))
    x_mat = x_df[features].to_numpy(dtype=np.float64)

    probs = np.zeros(len(x_df), dtype=np.float64)
    scores = np.zeros(len(x_df), dtype=np.float64)
    feat_score_jsons: list[str] = []
    for i in range(len(x_df)):
        res = score_with_online_engine(
            pure_tree=pure_tree,
            feat_arr=x_mat[i],
            feature_names=features,
            feature_meta=feature_meta,
            target_polarity=str(meta.get("target_polarity", "bad_is_1")),
            base_score=600.0,
            pdo=50.0,
        )
        probs[i] = float(res["risk_prob"])
        scores[i] = float(res["total_score"])
        feat_score_jsons.append(json.dumps(res["feature_points"], ensure_ascii=False))
    return probs, scores, feat_score_jsons


def test_ng_t9_b_adjust_monitor_profile_contract() -> None:
    """验证 `ng_t9_b_adjust` 的 `monitor_config` 包含完整 B 卡无主路监控契约字段。"""
    profile = load_profile("ng_t9_b_adjust")
    mon_cfg = profile.monitor_config
    assert mon_cfg["monitor_tenant_ids"] == [9]
    assert mon_cfg["online_primary_model"] == "none"
    assert mon_cfg["entity_key"] == "user_id"
    assert mon_cfg["shadow_is_new_values"] == [0, 2]
    assert mon_cfg["order_is_usernew"] == 2
    assert mon_cfg["enable_ng_crc_replay"] is False
    assert mon_cfg["rollout_env_prefix"] == "NG_T9_B_CARD"
    assert mon_cfg["rollout_salt"] == "ng_t9_b_adjust_salt_2026"


def test_ng_t9_b_adjust_daily_sql_skips_primary_and_crc() -> None:
    """验证无主路且禁用 CRC 重放时仅执行 2 条查询（shadow_log + product_credit）。"""
    profile = load_profile("ng_t9_b_adjust")
    cur = _RecordingCursor()
    bundle = fetch_shadow_daily_bundle(
        profile=profile,
        version="ng_b_t9_adjust_v1.0.0",
        env="prod",
        since="2026-12-11 00:00:00",
        conn=_RecordingConn(cur),
    )
    assert bundle["primary_df"].empty
    assert bundle["replay_features_df"].empty
    assert len(cur.queries) == 2

    all_sql = "\n".join(sql for sql, _ in cur.queries)
    assert "FROM rcp_risk_score " not in all_sql
    assert "rcp_crc_" not in all_sql.lower()

    shadow_sql, shadow_params = cur.queries[0]
    assert "FROM rcp_risk_score_shadow_log" in shadow_sql
    assert "FROM rcp_product_credit" in cur.queries[1][0]
    assert shadow_params["tid_0"] == 9
    assert [shadow_params["isnew_0"], shadow_params["isnew_1"]] == [0, 2]
    assert shadow_params["shadow_model"] == "ng_b_t9_adjust_v1.0.0"


def test_ng_t9_b_adjust_daily_no_primary_no_false_alarm() -> None:
    """验证无现役主模型时有 Shadow 流量返回 GREEN，仅在 Shadow 为空时触发 NO_TRAFFIC。"""
    profile = load_profile("ng_t9_b_adjust")
    meta_path = _load_real_ng_t9_b_adjust_meta_path(profile)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    x_ref = _make_synthetic_features(n=1500, seed=101)
    y_ref = (x_ref["hist_overdue_order_ratio"] > 0.25).astype(np.int64).to_numpy()
    baseline = build_monitor_baseline(
        profile=profile,
        version="ng_b_t9_adjust_v1.0.0",
        meta_path=meta_path,
        x_ref=x_ref,
        y_ref=y_ref,
    )

    x_cur = _make_synthetic_features(n=1000, seed=102)
    p_sha, s_sha, f_jsons = _score_features(profile, meta, x_cur)
    shadow_df = pd.DataFrame(
        {
            "id": range(1, len(x_cur) + 1),
            "tenant_id": [9] * len(x_cur),
            "user_id": [8000 + i for i in range(len(x_cur))],
            "bvn_no": [None] * len(x_cur),
            "is_new": [2] * len(x_cur),
            "primary_model": ["none"] * len(x_cur),
            "primary_score": [None] * len(x_cur),
            "primary_prob": [None] * len(x_cur),
            "shadow_model": ["ng_b_t9_adjust_v1.0.0"] * len(x_cur),
            "shadow_score": s_sha,
            "shadow_prob": p_sha,
            "shadow_feature_scores": f_jsons,
            "latency_ms": [8.0] * len(x_cur),
            "create_time": [datetime(2026, 12, 11, 10, 0) + timedelta(minutes=i) for i in range(len(x_cur))],
        }
    )

    rep_ok = evaluate_daily_monitor_frames(
        profile=profile,
        version="ng_b_t9_adjust_v1.0.0",
        baseline=baseline,
        meta=meta,
        shadow_df=shadow_df,
        primary_score_df=pd.DataFrame(),
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_ok["champion_version"] == "none"
    assert rep_ok["status"] == "GREEN"
    assert rep_ok["exit_code"] == 0
    assert "NO_TRAFFIC" not in {a["code"] for a in rep_ok["alerts"]}

    rep_empty = evaluate_daily_monitor_frames(
        profile=profile,
        version="ng_b_t9_adjust_v1.0.0",
        baseline=baseline,
        meta=meta,
        shadow_df=pd.DataFrame(),
        primary_score_df=pd.DataFrame(),
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_empty["status"] == "YELLOW"
    assert rep_empty["exit_code"] == 1
    assert "NO_TRAFFIC" in {a["code"] for a in rep_empty["alerts"]}


def test_ng_t9_b_adjust_diagnose_no_traffic_routes_to_engineering() -> None:
    """验证 `NO_TRAFFIC` 告警在诊断阶段归类为 `ENGINEERING_INCIDENT` 且不生成重训建议。"""
    profile = load_profile("ng_t9_b_adjust")
    run_id = "diag_no_traffic_01"
    run_dir = profile.tmp_root / "monitor" / profile.scoped_dir_name("ng_b_t9_adjust_v1.0.0") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "daily_report.json").write_text(
        json.dumps(
            {
                "status": "YELLOW",
                "traffic": {"shadow_coverage_ratio": None, "shadow_rows": 0},
                "score_drift": {"score_psi": None},
                "online_parity": {"passed": True},
                "feature_csi": [],
                "feature_score_drift": [],
                "alerts": [{"code": "NO_TRAFFIC", "severity": "YELLOW"}],
            }
        ),
        encoding="utf-8",
    )

    pkt = run_monitor_diagnose(
        profile=profile,
        version="ng_b_t9_adjust_v1.0.0",
        run_id=run_id,
    )
    assert pkt["root_cause_classification"] == "ENGINEERING_INCIDENT"
    assert pkt["allow_retrain"] is False
    assert pkt["retrain_brief_path"] is None
    assert "NO_TRAFFIC" in pkt["engineering_hits"]


def test_ng_t9_b_adjust_vintage_non_contiguous_mature_index_monotonicity() -> None:
    """防回归单测：前置与穿插大量未成熟订单导致成熟样本原始索引稀疏时，5 分箱须零丢样且保持真实单调性。"""
    as_of = date(2026, 12, 31)
    n_mature = 100
    rows: list[dict[str, Any]] = []

    # Step 1: 前置 120 条未成熟订单，确保所有成熟订单的原始行索引均大于 n_mature（旧实现会全量丢弃）
    for i in range(120):
        rows.append(
            {
                "first_must_refund_time": date(2026, 12, 28),
                "overdue_days": 0,
                "shadow_prob": 0.90 - 0.005 * (i % 50),
                "primary_prob": None,
            }
        )

    # Step 2: 穿插成熟订单与未成熟订单，令成熟订单 shadow_prob 与 FPD7 违约标签强正相关
    mature_probs = np.linspace(0.05, 0.95, n_mature)
    for idx, prob in enumerate(mature_probs):
        rows.append(
            {
                "first_must_refund_time": date(2026, 12, 20),
                "overdue_days": 10 if prob >= 0.50 else 0,
                "shadow_prob": float(prob),
                "primary_prob": None,
            }
        )
        # 每两条成熟订单间穿插一条未成熟订单，制造非连续稀疏索引
        if idx % 2 == 0:
            rows.append(
                {
                    "first_must_refund_time": date(2026, 12, 29),
                    "overdue_days": 0,
                    "shadow_prob": 0.50,
                    "primary_prob": None,
                }
            )

    joined_df = pd.DataFrame(rows)
    res = _evaluate_single_horizon(
        df=joined_df,
        horizon=7,
        as_of_date=as_of,
        swap_quantile=0.80,
        has_primary_model=False,
    )
    assert res["mature_count"] == n_mature
    bins = res["monotonicity_challenger"]["bins"]
    assert len(bins) == 5
    assert sum(b["n"] for b in bins) == n_mature
    assert res["monotonicity_challenger"]["inverted"] is False
    assert res["monotonicity_challenger"]["top_minus_bottom"] is not None
    assert res["monotonicity_challenger"]["top_minus_bottom"] > 0.2
