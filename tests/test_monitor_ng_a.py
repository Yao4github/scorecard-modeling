"""租户 9 A 卡 Shadow 监控融入 Monitoring Loop 端到端单元测试。

测试覆盖范围（全部受 `conftest.py` 的 `SC_MODEL_OUTPUT_ROOT` 自动隔离至临时目录）：
1. 监控基线构建与固定分箱 PSI/CSI 计算；
2. T+1 无标签巡检（GREEN 场景与覆盖率/延迟/常数输出/Online Parity RED 触发、BVN 脱敏落盘）；
3. 10 维纯 CRC 特征线上重放公式与 `scorecard-ng` ETL 严格一致性；
4. 成熟放款 Vintage 严格到期过滤、样本不足、PROMOTE_TO_CANARY_20、REJECT_PROMOTE 与 DAILY_RED 阻断；
5. `monitor-diagnose` 4 张诊断图与根因三分类（ENGINEERING_INCIDENT vs MODEL_DECAY + retrain_brief.json）；
6. CLI 子命令 `monitor-baseline` 与 `monitor-diagnose` 退出码与产物隔离验证。
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sc_modeling.cli import main as cli_main
from sc_modeling.config import load_profile
from sc_modeling.gates.parity_gate import load_online_predictor_module, score_with_online_engine
from sc_modeling.monitor import (
    NG_A_TRACK_A_V1_FEATURES,
    build_monitor_baseline,
    compute_ng_a_track_a_v1_features_from_tables,
    compute_psi_from_baseline,
    evaluate_daily_monitor_frames,
    evaluate_vintage_monitor_frame,
    load_monitor_ledger,
    run_monitor_diagnose,
)


def _load_real_track_a_meta_path(profile) -> Path:
    """只读定位 `../scorecard-ng/app/algorithm/ng_a_credit_track_a_v1/model_meta.json`。"""
    meta_path = (
        profile.project_root
        / "../scorecard-ng/app/algorithm/ng_a_credit_track_a_v1/model_meta.json"
    ).resolve()
    assert meta_path.exists(), f"Missing model_meta.json: {meta_path}"
    return meta_path


def _make_synthetic_track_a_features(n: int = 300, seed: int = 42, shift: float = 0.0) -> pd.DataFrame:
    """生成符合 ng_a_credit_track_a_v1 10 维契约的合成特征矩阵。"""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "non_performing_rate": np.clip(rng.uniform(0.0, 0.5, n) + shift * 0.4, 0.0, 1.0),
            "performing_facilities": np.clip(rng.integers(0, 12, n).astype(float) - shift * 4.0, 0.0, 20.0),
            "gender": rng.choice([0.0, 1.0, 2.0], size=n, p=[0.1, 0.55, 0.35]),
            "feat_secured_to_total_ratio": np.clip(rng.uniform(0.0, 0.6, n), 0.0, 1.0),
            "feat_closed_to_total_ratio": np.clip(rng.uniform(0.0, 0.8, n), 0.0, 1.0),
            "crc_new_inquiry_3m_cnt": np.clip(rng.poisson(2.0 + shift * 5.0, n).astype(float), 0.0, 20.0),
            "days_since_latest_inquiry": np.clip(rng.integers(1, 180, n).astype(float), 0.0, 365.0),
            "crc_new_active_gt0_to_total_ratio": np.clip(rng.uniform(0.0, 0.9, n), 0.0, 1.0),
            "crc_new_non_perf_to_active_ratio": np.clip(rng.uniform(0.0, 0.7, n) + shift * 0.3, 0.0, 1.0),
            "credit_usage_rate": np.clip(rng.uniform(0.0, 1.0, n) + shift * 0.3, 0.0, 1.5),
        }
    )


def _score_features_with_track_a(profile, meta: dict[str, Any], x_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """使用只读 PurePythonTreePredictor 计算真实影子概率、PDO 分数与中文特征分 JSON。"""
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


def test_baseline_generation_and_fixed_bin_psi() -> None:
    """验证基线冻结生成完整 10 维分箱与中文映射，且同分布 PSI 低、漂移分布 PSI 高。"""
    profile = load_profile("ng_a_credit")
    meta_path = _load_real_track_a_meta_path(profile)
    x_ref = _make_synthetic_track_a_features(n=400, seed=10)
    y_ref = (x_ref["non_performing_rate"] > 0.25).astype(np.int64).to_numpy()

    baseline = build_monitor_baseline(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        meta_path=meta_path,
        x_ref=x_ref,
        y_ref=y_ref,
    )
    baseline_path = Path(baseline["baseline_path"])
    assert baseline_path.exists()
    assert "t9_ng_a_credit_track_a_v1" in str(baseline_path)
    assert baseline["features_count"] == 10
    assert baseline["feature_name_map"]["non_performing_rate"] == "不良账户占比"
    assert set(baseline["feature_bins"].keys()) == set(NG_A_TRACK_A_V1_FEATURES)
    assert set(baseline["feature_score_bins"].keys()) == set(NG_A_TRACK_A_V1_FEATURES)

    # 同分布样本 PSI 应远小于 0.10；明显漂移样本 PSI 应大于 0.25
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    x_same = _make_synthetic_track_a_features(n=300, seed=11, shift=0.0)
    p_same, _, _ = _score_features_with_track_a(profile, meta, x_same)
    psi_same = compute_psi_from_baseline(pd.Series(p_same), baseline["prob_bins"])
    assert psi_same["psi"] is not None and psi_same["psi"] < 0.10

    x_drift = _make_synthetic_track_a_features(n=300, seed=12, shift=1.0)
    p_drift, _, _ = _score_features_with_track_a(profile, meta, x_drift)
    psi_drift = compute_psi_from_baseline(pd.Series(p_drift), baseline["prob_bins"])
    assert psi_drift["psi"] is not None and psi_drift["psi"] >= 0.25


def test_daily_monitor_green_and_red_triggers() -> None:
    """验证 T+1 无标签巡检 GREEN 正常态与 4 类 RED 熔断触发，且不落盘明文 BVN。"""
    profile = load_profile("ng_a_credit")
    meta_path = _load_real_track_a_meta_path(profile)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    x_ref = _make_synthetic_track_a_features(n=400, seed=21)
    baseline = build_monitor_baseline(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        meta_path=meta_path,
        x_ref=x_ref,
    )

    x_cur = _make_synthetic_track_a_features(n=250, seed=22)
    p_sha, s_sha, f_jsons = _score_features_with_track_a(profile, meta, x_cur)
    rng = np.random.default_rng(22)
    bvns = [f"2210000{1000 + i}" for i in range(len(x_cur))]
    user_ids = [5000 + i for i in range(len(x_cur))]
    p_pri = np.clip(p_sha + rng.normal(0.0, 0.03, len(x_cur)), 0.02, 0.98)

    shadow_df = pd.DataFrame(
        {
            "id": range(1, len(x_cur) + 1),
            "tenant_id": 9,
            "user_id": user_ids,
            "bvn_no": bvns,
            "is_new": 1,
            "primary_model": "a_ng_modelv2",
            "primary_score": 600.0 - (50.0 / np.log(2.0)) * np.log(p_pri / (1.0 - p_pri)),
            "primary_prob": p_pri,
            "shadow_model": "ng_a_credit_track_a_v1",
            "shadow_score": s_sha,
            "shadow_prob": p_sha,
            "shadow_feature_scores": f_jsons,
            "latency_ms": rng.integers(15, 90, len(x_cur)),
            "create_time": [datetime(2026, 12, 10, 10, 0) + timedelta(minutes=i) for i in range(len(x_cur))],
        }
    )
    primary_df = pd.DataFrame({"bvn_no": bvns, "user_id": user_ids, "model": "a_ng_modelv2"})
    credit_df = pd.DataFrame({"user_id": user_ids[:180], "credit_amount": [15000.0] * 180})
    replay_df = x_cur.copy()
    replay_df["shadow_prob"] = p_sha

    # 场景 1：健康流量应返回 GREEN (exit_code=0)，且 snapshot 无明文 bvn_no
    rep_green = evaluate_daily_monitor_frames(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        baseline=baseline,
        meta=meta,
        shadow_df=shadow_df,
        primary_score_df=primary_df,
        credit_df=credit_df,
        replay_features_df=replay_df,
        run_id="daily_green_case",
    )
    assert rep_green["status"] == "GREEN"
    assert rep_green["exit_code"] == 0
    assert rep_green["online_parity"]["passed"] is True
    assert rep_green["online_parity"]["max_abs_prob_diff"] < 1e-6
    assert rep_green["primary_vs_shadow_divergence"]["approved_but_shadow_top20_rate"] is not None
    snap_path = Path(rep_green["report_path"]).parent / "daily_snapshot.parquet"
    snap_df = pd.read_parquet(snap_path)
    assert "bvn_no" not in snap_df.columns
    assert "bvn_masked" in snap_df.columns

    # 场景 2：覆盖率跌破 95% -> LOW_SHADOW_COVERAGE / RED
    rep_low_cov = evaluate_daily_monitor_frames(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        baseline=baseline,
        meta=meta,
        shadow_df=shadow_df.iloc[:150].copy(),
        primary_score_df=primary_df,
        replay_features_df=replay_df.iloc[:150].copy(),
        run_id="daily_low_cov",
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_low_cov["status"] == "RED"
    assert rep_low_cov["exit_code"] == 2
    assert any(a["code"] == "LOW_SHADOW_COVERAGE" for a in rep_low_cov["alerts"])

    # 场景 3：延迟 P99 > 500ms -> HIGH_LATENCY / RED
    slow_df = shadow_df.copy()
    slow_df.loc[slow_df.index[-10:], "latency_ms"] = 850
    rep_slow = evaluate_daily_monitor_frames(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        baseline=baseline,
        meta=meta,
        shadow_df=slow_df,
        primary_score_df=primary_df,
        run_id="daily_slow",
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_slow["status"] == "RED"
    assert any(a["code"] == "HIGH_LATENCY" for a in rep_slow["alerts"])

    # 场景 4：常数输出 -> CONSTANT_OUTPUT / RED
    const_df = shadow_df.copy()
    const_df["shadow_prob"] = 0.4321
    const_df["shadow_score"] = 619.7
    rep_const = evaluate_daily_monitor_frames(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        baseline=baseline,
        meta=meta,
        shadow_df=const_df,
        primary_score_df=primary_df,
        run_id="daily_const",
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_const["status"] == "RED"
    assert any(a["code"] == "CONSTANT_OUTPUT" for a in rep_const["alerts"])

    # 场景 5：线上特征偏差导致重放 Parity 不一致 -> PARITY_DRIFT / RED
    tampered_replay = replay_df.copy()
    tampered_replay["non_performing_rate"] = 0.99
    rep_parity = evaluate_daily_monitor_frames(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        baseline=baseline,
        meta=meta,
        shadow_df=shadow_df,
        primary_score_df=primary_df,
        replay_features_df=tampered_replay,
        run_id="daily_parity_fail",
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_parity["status"] == "RED"
    assert rep_parity["online_parity"]["passed"] is False
    assert any(a["code"] == "PARITY_DRIFT" for a in rep_parity["alerts"])


def test_ng_a_crc_feature_replay_formula_parity() -> None:
    """验证线上 CRC 特征重放纯函数与 `scorecard-ng/app/core/etl.py` 10 维公式完全一致。"""
    rcf_row = {
        "facilities": 5,
        "performing_facilities": 3,
        "non_performing_facilities": 2,
        "secured_accounts": 1,
        "total_closed_accounts": 2,
        "non_performing_rate": None,
        "credit_usage_rate": "0.654321",
        "gender": "",
    }
    report_row = {"id": 9001, "create_time": datetime(2026, 12, 10, 9, 30), "gender": None}
    cf_rows = [
        {"account_number": "ACC-1", "current_balance_cal": "12,500.50"},
        {"account_number": "ACC-1", "current_balance_cal": "8,000"},  # 同账户去重只算 1 个
        {"account_number": "ACC-2", "current_balance_cal": "0"},
        {"account_number": "ACC-3", "current_balance_cal": 5000},
    ]
    inq_rows = [
        {"inquiry_date": "2026-12-01"},
        {"inquiry_date": "15/10/2026"},
        {"inquiry_date": "2026-05-01"},  # 超过 3 个月不计入近 3 月查询次数
    ]
    ui_row = {"gender": "Female"}

    feats = compute_ng_a_track_a_v1_features_from_tables(
        rcf_row=rcf_row,
        report_row=report_row,
        cf_rows=cf_rows,
        inq_rows=inq_rows,
        user_info_row=ui_row,
    )
    assert list(feats.keys()) == NG_A_TRACK_A_V1_FEATURES
    assert feats["non_performing_rate"] == 0.4
    assert feats["performing_facilities"] == 3.0
    assert feats["gender"] == 2.0
    assert abs(feats["feat_secured_to_total_ratio"] - (1.0 / 6.0)) < 1e-12
    assert abs(feats["feat_closed_to_total_ratio"] - (2.0 / 6.0)) < 1e-12
    assert feats["crc_new_inquiry_3m_cnt"] == 2.0
    assert feats["days_since_latest_inquiry"] == 9.0
    assert abs(feats["crc_new_active_gt0_to_total_ratio"] - (2.0 / 6.0)) < 1e-12
    assert abs(feats["crc_new_non_perf_to_active_ratio"] - (2.0 / 3.0)) < 1e-12
    assert feats["credit_usage_rate"] == 0.6543


def _build_vintage_df(n: int, signal_mode: str, as_of: date, seed: int = 99) -> pd.DataFrame:
    """构造 Vintage 测试样本集（含未到期干扰订单）。"""
    rng = np.random.default_rng(seed)
    latent = rng.normal(0.0, 1.0, n)
    p_bad_true = 1.0 / (1.0 + np.exp(-(-0.8 + 1.1 * latent)))
    y = rng.binomial(1, p_bad_true)

    if signal_mode == "challenger_wins":
        p_sha = np.clip(1.0 / (1.0 + np.exp(-(-0.8 + 1.15 * latent))) + rng.normal(0, 0.01, n), 0.02, 0.98)
        p_pri = np.clip(0.32 + 0.05 * latent + rng.normal(0, 0.14, n), 0.02, 0.98)
    else:
        # 挑战者严重失效甚至逆序，冠军保持有效排序
        p_sha = np.clip(0.32 - 0.10 * latent + rng.normal(0, 0.12, n), 0.02, 0.98)
        p_pri = np.clip(1.0 / (1.0 + np.exp(-(-0.8 + 1.0 * latent))), 0.02, 0.98)

    due_dates = [as_of - timedelta(days=20) for _ in range(n)]
    overdue = [18 if yi == 1 else 0 for yi in y]

    # 注入 40 条未到期且高风险倾向（若误纳入将拉偏）的在途订单，验证严格成熟过滤
    n_immature = 40
    df_mature = pd.DataFrame(
        {
            "order_id": range(1, n + 1),
            "user_id": range(1000, 1000 + n),
            "bvn_no": [f"229900{i:05d}" for i in range(n)],
            "first_must_refund_time": due_dates,
            "overdue_days": overdue,
            "primary_prob": p_pri,
            "shadow_prob": p_sha,
            "gad_source": rng.choice(["google_uac", "facebook", "organic"], size=n, p=[0.5, 0.3, 0.2]),
        }
    )
    df_immature = pd.DataFrame(
        {
            "order_id": range(n + 1, n + n_immature + 1),
            "user_id": range(9000, 9000 + n_immature),
            "bvn_no": [f"228800{i:05d}" for i in range(n_immature)],
            "first_must_refund_time": [as_of - timedelta(days=5) for _ in range(n_immature)],
            "overdue_days": [0] * n_immature,  # 尚未满 FPD7/FPD15 成熟期
            "primary_prob": [0.95] * n_immature,
            "shadow_prob": [0.95] * n_immature,
            "gad_source": ["google_uac"] * n_immature,
        }
    )
    return pd.concat([df_mature, df_immature], ignore_index=True)


def test_vintage_monitor_maturity_filter_and_rollout_decisions() -> None:
    """验证严格成熟过滤与 4 种确定性放量裁判结论。"""
    profile = load_profile("ng_a_credit")
    baseline = {"oot_reference_metrics": {"ks": 0.125}}
    as_of = date(2026, 12, 10)

    # 1. 样本不足 (<300) -> HOLD_INSUFFICIENT_SAMPLE，且未到期 40 条被排除
    small_df = _build_vintage_df(n=120, signal_mode="challenger_wins", as_of=as_of, seed=31)
    rep_small = evaluate_vintage_monitor_frame(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        baseline=baseline,
        joined_df=small_df,
        as_of_date=as_of,
        run_id="vin_small",
    )
    assert rep_small["horizons"]["fpd15"]["mature_count"] == 120
    assert rep_small["horizons"]["fpd7"]["mature_count"] == 120
    assert rep_small["rollout_decision"] == "HOLD_INSUFFICIENT_SAMPLE"
    assert rep_small["ready_to_promote"] is False
    assert rep_small["exit_code"] == 0

    # 2. 成熟样本充足且挑战者完胜 -> PROMOTE_TO_CANARY_20
    win_df = _build_vintage_df(n=450, signal_mode="challenger_wins", as_of=as_of, seed=32)
    rep_win = evaluate_vintage_monitor_frame(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        baseline=baseline,
        joined_df=win_df,
        as_of_date=as_of,
        run_id="vin_win",
    )
    assert rep_win["rollout_decision"] == "PROMOTE_TO_CANARY_20"
    assert rep_win["ready_to_promote"] is True
    assert rep_win["exit_code"] == 0
    assert rep_win["canary_action_patch"]["env_patch"]["NG_A_CARD_ROLLOUT_MODE"] == "canary"
    assert rep_win["canary_action_patch"]["env_patch"]["NG_A_CARD_CANARY_PCT"] == 20
    samples_df = pd.read_parquet(rep_win["samples_path"])
    assert "bvn_no" not in samples_df.columns
    assert "bvn_masked" in samples_df.columns

    # 3. 挑战者显著劣于冠军 -> REJECT_PROMOTE (RED, exit_code=2)
    lose_df = _build_vintage_df(n=450, signal_mode="challenger_loses", as_of=as_of, seed=33)
    rep_lose = evaluate_vintage_monitor_frame(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        baseline=baseline,
        joined_df=lose_df,
        as_of_date=as_of,
        run_id="vin_lose",
    )
    assert rep_lose["rollout_decision"] == "REJECT_PROMOTE"
    assert rep_lose["status"] == "RED"
    assert rep_lose["exit_code"] == 2

    # 4. 近 7 天存在 daily RED -> 强制 BLOCK_BY_DAILY_RED (RED, exit_code=2)
    rep_blocked = evaluate_vintage_monitor_frame(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        baseline=baseline,
        joined_df=win_df,
        recent_daily_records=[{"command": "monitor-daily", "status": "RED", "run_id": "daily_bad_01"}],
        as_of_date=as_of,
        run_id="vin_blocked",
        write_artifacts=False,
        write_ledger=False,
    )
    assert rep_blocked["rollout_decision"] == "BLOCK_BY_DAILY_RED"
    assert rep_blocked["exit_code"] == 2


def test_monitor_diagnose_plots_and_root_cause_routing() -> None:
    """验证诊断图生成与 ENGINEERING_INCIDENT vs MODEL_DECAY 分流（含 retrain_brief.json）。"""
    profile = load_profile("ng_a_credit")
    meta_path = _load_real_track_a_meta_path(profile)
    x_ref = _make_synthetic_track_a_features(n=200, seed=41)
    build_monitor_baseline(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        meta_path=meta_path,
        x_ref=x_ref,
    )

    # Case A: PARITY_DRIFT 触发 ENGINEERING_INCIDENT，禁止重训
    run_eng = "diag_eng_01"
    run_dir_eng = profile.tmp_root / "monitor" / profile.scoped_dir_name("ng_a_credit_track_a_v1") / run_eng
    run_dir_eng.mkdir(parents=True, exist_ok=True)
    (run_dir_eng / "daily_report.json").write_text(
        json.dumps(
            {
                "status": "RED",
                "traffic": {"shadow_coverage_ratio": 0.99},
                "score_drift": {"score_psi": 0.05},
                "online_parity": {"passed": False},
                "feature_csi": [{"feature": "non_performing_rate", "csi": 0.04, "status": "GREEN"}],
                "feature_score_drift": [{"feature": "non_performing_rate", "shap_psi": 0.03}],
                "alerts": [{"code": "PARITY_DRIFT", "severity": "RED"}],
            }
        ),
        encoding="utf-8",
    )
    pkt_eng = run_monitor_diagnose(profile=profile, version="ng_a_credit_track_a_v1", run_id=run_eng)
    assert pkt_eng["root_cause_classification"] == "ENGINEERING_INCIDENT"
    assert pkt_eng["allow_retrain"] is False
    assert pkt_eng["retrain_brief_path"] is None
    for item in pkt_eng["visual_review_checklist"]:
        p = Path(item["path"])
        assert p.exists() and p.stat().st_size > 1000

    # Case B: 无工程故障与单渠道异常，但全盘 SCORE_PSI_RED -> MODEL_DECAY + 生成 retrain_brief.json
    run_decay = "diag_decay_01"
    run_dir_decay = profile.tmp_root / "monitor" / profile.scoped_dir_name("ng_a_credit_track_a_v1") / run_decay
    run_dir_decay.mkdir(parents=True, exist_ok=True)
    (run_dir_decay / "daily_report.json").write_text(
        json.dumps(
            {
                "status": "RED",
                "traffic": {"shadow_coverage_ratio": 1.0},
                "score_drift": {"score_psi": 0.34},
                "online_parity": {"passed": True},
                "feature_csi": [{"feature": "credit_usage_rate", "csi": 0.28, "status": "RED"}],
                "feature_score_drift": [{"feature": "credit_usage_rate", "shap_psi": 0.22}],
                "alerts": [{"code": "SCORE_PSI_RED", "severity": "RED"}],
            }
        ),
        encoding="utf-8",
    )
    pkt_decay = run_monitor_diagnose(profile=profile, version="ng_a_credit_track_a_v1", run_id=run_decay)
    assert pkt_decay["root_cause_classification"] == "MODEL_DECAY"
    assert pkt_decay["allow_retrain"] is True
    brief_path = Path(pkt_decay["retrain_brief_path"])
    assert brief_path.exists()
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    assert "credit_usage_rate" in brief["drifted_features_watchlist"]


def test_cli_monitor_baseline_and_diagnose_subprocess(tmp_path: Path) -> None:
    """验证 CLI 子命令 `monitor-baseline` 与 `monitor-diagnose` 可端到端运行并按租户隔离写账本。"""
    profile = load_profile("ng_a_credit")
    meta_path = _load_real_track_a_meta_path(profile)

    x_ds = _make_synthetic_track_a_features(n=200, seed=55)
    x_ds["order_id"] = range(1, len(x_ds) + 1)
    x_ds["anchor_time"] = [datetime(2026, 10, 1) + timedelta(hours=i) for i in range(len(x_ds))]
    x_ds["label_bad"] = (x_ds["non_performing_rate"] > 0.25).astype(int)
    ds_path = tmp_path / "ng_a_cli_ds.parquet"
    x_ds.to_parquet(ds_path, index=False)

    assert (
        cli_main(
            [
                "monitor-baseline",
                "--profile",
                "ng_a_credit",
                "--version",
                "ng_a_cli_test_v1",
                "--dataset",
                str(ds_path),
                "--meta-path",
                str(meta_path),
            ]
        )
        == 0
    )
    baseline_out = profile.tmp_root / "release" / "t9_ng_a_cli_test_v1" / "monitor_baseline.json"
    assert baseline_out.exists()

    assert (
        cli_main(
            [
                "monitor-diagnose",
                "--profile",
                "ng_a_credit",
                "--version",
                "ng_a_cli_test_v1",
                "--run-id",
                "cli_diag_run",
            ]
        )
        == 0
    )
    ledger = load_monitor_ledger(profile, version="ng_a_cli_test_v1")
    assert len(ledger) == 1
    assert ledger[0]["command"] == "monitor-diagnose"


def test_fetch_shadow_daily_bundle_ng_crc_batch_stratified_replay() -> None:
    """验证 NG A 卡每日重放采用全窗口等距分层抽样与批量 IN 查询，且保留最新 id 与脱敏 BVN。"""
    from sc_modeling.monitor.data_loader import fetch_shadow_daily_bundle

    # Step 1: 构造覆盖 10 个时间点（10 个不同 BVN）的内存影子流水与多版本底表数据
    shadow_rows = [
        {
            "id": i + 1,
            "tenant_id": 9,
            "user_id": 1000 + i,
            "bvn_no": f"221000000{i:02d}",
            "is_new": 1,
            "primary_model": "a_ng_modelv2",
            "primary_score": 520.0,
            "primary_prob": 0.70,
            "shadow_model": "ng_a_credit_track_a_v1",
            "shadow_score": 605.0 + i,
            "shadow_prob": 0.45 + i * 0.005,
            "shadow_feature_scores": "{}",
            "latency_ms": 120,
            "create_time": f"2026-12-{11 + i % 7:02d} 10:00:00",
        }
        for i in range(10)
    ]

    # 故意为首尾抽中 BVN 构造高低两个 id 的 rcf/report/user_info 记录，验证批量 IN 后能取最大 id
    rcf_rows = [
        {
            "id": 1,
            "bvn_number": "22100000000",
            "facilities": "10",
            "performing_facilities": "1",
            "non_performing_facilities": "9",
            "secured_accounts": "1",
            "total_closed_accounts": "1",
            "non_performing_rate": "0.90",
            "credit_usage_rate": "0.90",
            "gender": "Female",
        },
        {
            "id": 2,
            "bvn_number": "22100000000",
            "facilities": "4",
            "performing_facilities": "3",
            "non_performing_facilities": "1",
            "secured_accounts": "1",
            "total_closed_accounts": "2",
            "non_performing_rate": "0.25",
            "credit_usage_rate": "0.40",
            "gender": "Male",
        },
        {
            "id": 3,
            "bvn_number": "22100000009",
            "facilities": "5",
            "performing_facilities": "4",
            "non_performing_facilities": "1",
            "secured_accounts": "0",
            "total_closed_accounts": "1",
            "non_performing_rate": "0.20",
            "credit_usage_rate": "0.30",
            "gender": "Female",
        },
    ]
    rep_rows = [
        {"id": 100, "bvn_number": "22100000000", "create_time": datetime(2026, 12, 10), "gender": "Female"},
        {"id": 101, "bvn_number": "22100000000", "create_time": datetime(2026, 12, 15), "gender": "Male"},
        {"id": 109, "bvn_number": "22100000009", "create_time": datetime(2026, 12, 16), "gender": "Female"},
    ]
    cf_rows = [
        {"report_id": 101, "account_number": "ACC1", "current_balance_cal": "5000"},
        {"report_id": 101, "account_number": "ACC2", "current_balance_cal": "0"},
        {"report_id": 109, "account_number": "ACC9", "current_balance_cal": "2000"},
    ]
    inq_rows = [
        {"report_id": 101, "inquiry_date": "2026-12-01"},
        {"report_id": 101, "inquiry_date": "2026-12-10"},
        {"report_id": 109, "inquiry_date": "2026-11-20"},
    ]
    ui_rows = [
        {"id": 10, "bvn_no": "22100000000", "gender": "Female"},
        {"id": 11, "bvn_no": "22100000000", "gender": "Male"},
    ]

    class _FakeBatchCursor:
        """模拟只读 PyMySQL 游标，记录实际下发 SQL 并按表返回匹配切片。"""

        def __init__(self) -> None:
            self.executed_sqls: list[str] = []
            self._rows: list[dict[str, Any]] = []

        def __enter__(self) -> _FakeBatchCursor:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        def execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
            self.executed_sqls.append(sql)
            p = params or {}
            if "FROM rcp_risk_score_shadow_log" in sql:
                self._rows = list(shadow_rows)
            elif "FROM rcp_risk_score " in sql:
                self._rows = []
            elif "FROM rcp_product_credit" in sql:
                self._rows = []
            elif "FROM rcp_crc_risk_control_features" in sql:
                bvns = {str(v) for k, v in p.items() if k.startswith("bvn_")}
                self._rows = sorted(
                    [r for r in rcf_rows if r["bvn_number"] in bvns],
                    key=lambda r: int(r["id"]),
                )
            elif "FROM rcp_crc_report" in sql:
                bvns = {str(v) for k, v in p.items() if k.startswith("bvn_")}
                self._rows = sorted(
                    [r for r in rep_rows if r["bvn_number"] in bvns],
                    key=lambda r: int(r["id"]),
                )
            elif "FROM user_info" in sql:
                bvns = {str(v) for k, v in p.items() if k.startswith("bvn_")}
                self._rows = sorted(
                    [r for r in ui_rows if r["bvn_no"] in bvns],
                    key=lambda r: int(r["id"]),
                )
            elif "FROM rcp_crc_credit_facility_history24" in sql:
                rids = {int(v) for k, v in p.items() if k.startswith("rid_")}
                self._rows = [r for r in cf_rows if int(r["report_id"]) in rids]
            elif "FROM rcp_crc_inquiry_history_details" in sql:
                rids = {int(v) for k, v in p.items() if k.startswith("rid_")}
                self._rows = [r for r in inq_rows if int(r["report_id"]) in rids]
            else:
                self._rows = []

        def fetchall(self) -> list[dict[str, Any]]:
            return list(self._rows)

    class _FakeBatchConn:
        def __init__(self, cur: _FakeBatchCursor) -> None:
            self._cur = cur

        def cursor(self) -> _FakeBatchCursor:
            return self._cur

    fake_cur = _FakeBatchCursor()
    profile = load_profile("ng_a_credit")
    bundle = fetch_shadow_daily_bundle(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        env="prod",
        since="2026-12-11 00:00:00",
        parity_samples=3,
        conn=_FakeBatchConn(fake_cur),
    )

    replay_df = bundle["replay_features_df"]
    assert len(replay_df) == 3
    # 严禁保留明文 bvn_no，且等距抽样须同时命中首(00)与尾(09)记录
    assert "bvn_no" not in replay_df.columns
    assert replay_df["bvn_masked"].iloc[0] == "221****0000"
    assert replay_df["bvn_masked"].iloc[-1] == "221****0009"

    # 验证首条命中 id=2 的最新 rcf/report 记录（而非 id=1 旧记录）
    first_row = replay_df.iloc[0]
    assert first_row["non_performing_rate"] == 0.25
    assert first_row["performing_facilities"] == 3.0
    assert first_row["crc_new_inquiry_3m_cnt"] == 2.0
    assert first_row["days_since_latest_inquiry"] == 5.0
    assert first_row["crc_new_active_gt0_to_total_ratio"] == 1.0 / 5.0

    # 验证 5 张底表均仅通过批量 IN 查询执行各 1 次（共 5 次而非 3*5=15 次）
    crc_queries = [s for s in fake_cur.executed_sqls if "rcp_crc_" in s or "FROM user_info" in s]
    assert len(crc_queries) == 5


def test_monitor_diagnose_vintage_fallback_channel_and_daily() -> None:
    """验证 vintage 诊断在 FPD15=0 时自动回退 FPD7 渠道切片并跨目录配对最新 daily_report.json。"""
    profile = load_profile("ng_a_credit")
    version_dir = profile.tmp_root / "monitor" / profile.scoped_dir_name("ng_a_credit_track_a_v1")

    # Step 1: 写入兄弟 daily_* 运行目录的 daily_report.json（含完整漂移与 Parity 信息）
    daily_run_id = "daily_20261228T000000Z_pair01"
    daily_dir = version_dir / daily_run_id
    daily_dir.mkdir(parents=True, exist_ok=True)
    (daily_dir / "daily_report.json").write_text(
        json.dumps(
            {
                "run_id": daily_run_id,
                "generated_at": datetime.now(UTC).isoformat(),
                "status": "GREEN",
                "traffic": {"shadow_coverage_ratio": 1.0},
                "score_drift": {"score_psi": 0.0184},
                "online_parity": {"passed": True},
                "feature_csi": [{"feature": "crc_new_inquiry_3m_cnt", "csi": 0.09, "status": "GREEN"}],
                "feature_score_drift": [{"feature": "crc_new_inquiry_3m_cnt", "shap_psi": 0.05}],
                "alerts": [],
            }
        ),
        encoding="utf-8",
    )

    # Step 2: 写入 vintage_* 目录，其中 mature_fpd15 全为 0，但 mature_fpd7 在多渠道上有成熟坏账标签
    vintage_run_id = "vintage_20261228T020000Z_diag01"
    vintage_dir = version_dir / vintage_run_id
    vintage_dir.mkdir(parents=True, exist_ok=True)
    samples_df = pd.DataFrame(
        {
            "order_id": list(range(1, 21)),
            "gad_source": ["3.0"] * 10 + ["UNKNOWN"] * 10,
            "shadow_prob": [0.45] * 20,
            "mature_fpd15": [0] * 20,
            "label_fpd15": [0] * 20,
            "mature_fpd7": [1] * 20,
            "label_fpd7": [1, 0] * 5 + [1, 1, 0, 0, 1] * 2,
        }
    )
    samples_path = vintage_dir / "vintage_samples.parquet"
    samples_df.to_parquet(samples_path, index=False)
    (vintage_dir / "vintage_report.json").write_text(
        json.dumps(
            {
                "status": "RED",
                "rollout_decision": "REJECT_PROMOTE",
                "samples_path": str(samples_path),
                "horizons": {
                    "fpd15": {"horizon": 15, "horizon_name": "fpd15", "mature_count": 0},
                    "fpd7": {
                        "horizon": 7,
                        "horizon_name": "fpd7",
                        "mature_count": 20,
                        "monotonicity_challenger": {
                            "bins": [
                                {"label": "Q1", "bad_rate": 0.6},
                                {"label": "Q5", "bad_rate": 0.4},
                            ]
                        },
                        "swap_set_primary": {
                            "swap_in_count": 4,
                            "swap_in_bad_rate": 0.75,
                            "swap_out_count": 4,
                            "swap_out_bad_rate": 0.25,
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # Step 3: 执行诊断并断言窗口回退、兄弟 daily_report 配对与 4 张 PNG 完整性
    pkt = run_monitor_diagnose(
        profile=profile,
        version="ng_a_credit_track_a_v1",
        run_id=vintage_run_id,
    )
    assert pkt["daily_summary"] is not None
    assert pkt["daily_summary"]["source_run_id"] == daily_run_id
    assert pkt["daily_summary"]["score_psi"] == 0.0184
    assert pkt["daily_summary"]["parity_passed"] is True
    assert len(pkt["channel_slices"]) == 2
    assert all(
        ch["horizon"] == "fpd7" and ch["mature_count"] == 10 and ch["bad_rate"] is not None
        for ch in pkt["channel_slices"]
    )
    for item in pkt["visual_review_checklist"]:
        p = Path(item["path"])
        assert p.exists() and p.stat().st_size > 1000


def test_ng_a_credit_v2_1_skips_legacy_crc_replay_and_profile_defaults():
    """验证 ng_t9_a_credit_v2.1.0 跳过旧 V1 10 维 CRC 重放查询，且 Profile 默认监控配置已对齐 V2.1。"""
    from sc_modeling.config import load_profile
    from sc_modeling.monitor.data_loader import _resolve_shadow_launch_time, fetch_shadow_daily_bundle

    # Step 1: 校验 Profile 默认挑战者版本与上线时间下限（NG WAT 11:05:00）
    profile = load_profile("ng_a_credit")
    mon_cfg = profile.monitor_config
    assert mon_cfg["default_challenger_version"] == "ng_t9_a_credit_v2.1.0"
    assert _resolve_shadow_launch_time(mon_cfg, "ng_t9_a_credit_v2.1.0") == "2026-12-30 11:05:00"

    # Step 2: 构造假只读连接并追踪 SQL，确认不触发旧 V1 的 rcp_crc_* 重放扫表
    executed_sqls: list[str] = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, sql: str, _params=None):
            executed_sqls.append(sql)

        def fetchall(self):
            if executed_sqls and "rcp_risk_score_shadow_log" in executed_sqls[-1]:
                return [
                    {
                        "id": 1,
                        "tenant_id": 9,
                        "user_id": 1001,
                        "bvn_no": "22212345678",
                        "is_new": 1,
                        "primary_model": "a_ng_modelv2",
                        "primary_score": 550.0,
                        "primary_prob": 0.65,
                        "shadow_model": "ng_t9_a_credit_v2.1.0",
                        "shadow_score": 590.0,
                        "shadow_prob": 0.52,
                        "shadow_feature_scores": "{}",
                        "latency_ms": 10,
                        "create_time": "2026-12-30 13:05:30",
                    }
                ]
            return []

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

        def close(self):
            pass

    bundle = fetch_shadow_daily_bundle(
        profile=profile,
        version="ng_t9_a_credit_v2.1.0",
        env="test",
        since="2026-12-30 11:05:00",
        conn=_FakeConn(),
    )
    assert bundle["replay_features_df"].empty
    assert not any("rcp_crc_" in sql for sql in executed_sqls)
