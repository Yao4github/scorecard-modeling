"""Tests for Phase B Agent Loop upgrades (Layer 3 Critic Gate + Layer 4 Harness Scorecard)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.ng_a_transforms import NG_A_BASELINE_20_FEATURES, apply_ng_a_features
from harness.eval_scorecard import (
    evaluate_trace_discipline,
    run_full_harness_scorecard,
)
from sc_modeling.cli import main as cli_main
from sc_modeling.config import CardProfile, load_profile
from sc_modeling.critic.critic_gate import run_critic_check
from sc_modeling.critic.oot_release import release_on_locked_oot
from sc_modeling.critic.plot_diagnostics import compute_ordered_bin_rates, generate_diagnostics
from sc_modeling.harness.trace_logger import read_cli_traces, record_cli_trace
from sc_modeling.loop.model_loop import _parse_recipe, run_model_loop


def test_generic_diagnostics_and_critic_gate_approve_and_reject(tmp_path: Path) -> None:
    rng = np.random.default_rng(707)
    n = 1200
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    cat_os = rng.choice(["11", "12", "13"], size=n, p=[0.2, 0.5, 0.3])
    prob = 1.0 / (1.0 + np.exp(-(-0.2 + 0.9 * x1 - 0.7 * x2 + np.where(cat_os == "11", 0.5, -0.2))))
    df = pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "anchor_time": pd.date_range("2026-01-01", periods=n, freq="6h"),
            "bvn_number": [f"401{i:08d}" for i in range(n)],
            "f1": x1,
            "f2": x2,
            "cat_os": cat_os,
            "label_bad": (rng.uniform(0.0, 1.0, size=n) < prob).astype(int),
        }
    )
    ds_path = tmp_path / "critic_ds.parquet"
    df.to_parquet(ds_path, index=False)

    rec_path = tmp_path / "critic_rec.yaml"
    rec_path.write_text(
        """
recipe_id: pytest_critic_rec
numeric_features:
  - name: f1
    risk_direction: +
  - name: f2
    risk_direction: '-'
woe_categorical_features:
  - name: woe_cat_os
    raw_col: cat_os
    smoothing: 15.0
    min_count: 10
    risk_direction: +
""".strip(),
        encoding="utf-8",
    )

    test_profile: CardProfile = replace(load_profile("ng_pre_fraud"), card_id="pytest_critic_v2")
    vault_path = test_profile.tmp_root / "oot_vault" / f"{test_profile.card_id}_oot_indices.json"
    try:
        res = run_model_loop(
            profile=test_profile,
            dataset_path=ds_path,
            recipe_path=rec_path,
            families=["lgbm_gam", "lgbm_depth2"],
            write_ledger=False,
            run_id="pytest_critic_loop",
        )
        assert res["passed"] is True

        diag = generate_diagnostics(
            df=df,
            profile=test_profile,
            meta_path=Path(res["artifacts"]["model_meta_path"]),
            run_id="pytest_critic_diag",
            recipe_path=rec_path,
        )
        assert diag["champion_compared"] is False
        assert diag["evaluation_mode"] == "out_of_sample_oof_mv"
        assert len(diag["plots"]) == 5
        assert diag["plots"][-1].endswith("05_decile_lift_roi.png")
        for p in diag["plots"]:
            assert Path(p).exists() and Path(p).stat().st_size > 1000

        pkt_ok = run_critic_check(
            profile=test_profile,
            meta_path=Path(res["artifacts"]["model_meta_path"]),
            run_id="pytest_critic_ok",
            dataset_path=ds_path,
            recipe_path=rec_path,
            report_path=Path(res["artifacts"]["report_path"]),
        )
        assert pkt_ok["passed"] is True
        assert pkt_ok["verdict"] == "APPROVE_PENDING_VISUAL"
        assert Path(pkt_ok["packet_path"]).exists()

        # Verify strict thresholds trigger REJECT cleanly
        pkt_rej = run_critic_check(
            profile=test_profile,
            meta_path=Path(res["artifacts"]["model_meta_path"]),
            run_id="pytest_critic_rej",
            dataset_path=ds_path,
            recipe_path=rec_path,
            thresholds={"max_single_feature_share_block": 0.05, "min_top5_lift_block": 10.0},
        )
        assert pkt_rej["passed"] is False
        assert pkt_rej["verdict"] == "REJECT"
        assert len(pkt_rej["blocking_flags"]) >= 2
    finally:
        if vault_path.exists():
            vault_path.unlink()


def test_trace_discipline_assertions() -> None:
    t0 = "2026-12-10T01:00:00+00:00"
    good = [
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "pit-lint", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "extract", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "model-loop", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "critic-check", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "release-oot", "exit_code": 0, "passed": True, "oot_accessed": True},
    ]
    assert evaluate_trace_discipline(good)["passed"] is True

    bad_oot = [
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "pit-lint", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "model-loop", "exit_code": 0, "passed": True, "oot_accessed": True},
    ]
    r_bad = evaluate_trace_discipline(bad_oot)
    assert r_bad["passed"] is False
    assert r_bad["checks"]["no_oot_access_in_dev_commands"] is False


def test_full_harness_scorecard_passes(tmp_path: Path) -> None:
    out_file = tmp_path / "scorecard.json"
    res = run_full_harness_scorecard(traps_only=False, output_path=out_file)
    assert res["passed"] is True
    assert res["traps"]["total_traps"] == 15
    assert res["traps"]["intercepted_count"] == 15
    assert res["macro_e2e"]["passed_benchmarks"] == 3
    assert res["trace_evals"]["passed_cases"] == 3
    assert out_file.exists()


def test_cli_score_harness_and_critic_check_record_traces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_file = tmp_path / "phase_b_trace.jsonl"
    monkeypatch.setenv("SC_MODEL_TRACE_FILE", str(trace_file))
    out_sc = tmp_path / "cli_scorecard.json"

    rc1 = cli_main(["score-harness", "--traps-only", "--output", str(out_sc)])
    assert rc1 == 0
    assert out_sc.exists()

    # Reuse artifact produced by test_end_to_end_ng_a or generate compact model for critic CLI check
    rng = np.random.default_rng(808)
    n = 320
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    prob = 1.0 / (1.0 + np.exp(-(0.8 * x1 - 0.6 * x2)))
    df = pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "anchor_time": pd.date_range("2026-01-01", periods=n, freq="6h"),
            "bvn_number": [f"402{i:08d}" for i in range(n)],
            "f1": x1,
            "f2": x2,
            "label_bad": (rng.uniform(0.0, 1.0, size=n) < prob).astype(int),
        }
    )
    ds_path = tmp_path / "cli_crit.parquet"
    df.to_parquet(ds_path, index=False)
    prof = replace(load_profile("ng_pre_fraud"), card_id="pytest_cli_critic")
    vault_p = prof.tmp_root / "oot_vault" / f"{prof.card_id}_oot_indices.json"
    try:
        mres = run_model_loop(
            profile=prof,
            dataset_path=ds_path,
            feature_cols=["f1", "f2"],
            families=["lgbm_gam"],
            write_ledger=False,
            run_id="pytest_cli_crit_loop",
        )
        rc2 = cli_main(
            [
                "critic-check",
                "--profile",
                "ng_pre_fraud",
                "--meta-path",
                str(mres["artifacts"]["model_meta_path"]),
                "--dataset",
                str(ds_path),
                "--report-path",
                str(mres["artifacts"]["report_path"]),
                "--run-id",
                "pytest_cli_crit_check",
            ]
        )
        assert rc2 == 0
    finally:
        if vault_p.exists():
            vault_p.unlink()

    events = read_cli_traces(trace_file)
    assert [e["command"] for e in events] == ["score-harness", "critic-check"]
    assert all(e["oot_accessed"] is False for e in events)


def test_ordered_bin_rates_ascends_across_negatives_and_large_numbers() -> None:
    rng = np.random.default_rng(909)
    # Mix negative floats spanning -0.6..+0.3 (ASCII sort fails on "-0.01" vs "-0.59")
    neg_x = rng.choice([-0.59, -0.35, -0.15, -0.05, -0.01, 0.08, 0.25], size=350)
    y_neg = (neg_x > -0.10).astype(int)
    bins_neg = compute_ordered_bin_rates(pd.Series(neg_x), pd.Series(y_neg), q=5)
    assert len(bins_neg) >= 3
    lefts_neg = [b["left"] for b in bins_neg]
    assert lefts_neg == sorted(lefts_neg)

    # Mix 4/5/6-digit ints (ASCII sort puts "(100000" before "(5000")
    big_x = rng.uniform(5000.0, 200000.0, size=350)
    y_big = (big_x < 50000.0).astype(int)
    bins_big = compute_ordered_bin_rates(pd.Series(big_x), pd.Series(y_big), q=5)
    assert len(bins_big) == 5
    lefts_big = [b["left"] for b in bins_big]
    assert lefts_big == sorted(lefts_big)
    assert bins_big[-1]["right"] > 100000.0


def test_ordered_bin_rates_handles_non_contiguous_series_index_with_ndarray_y() -> None:
    """防回归单测：带稀疏大索引的 `pd.Series` 与位置型 `np.ndarray` 混传时不得丢样本或错位配对。"""
    n = 250
    probs = np.linspace(0.05, 0.95, n)
    # 构造强正单调标签：前一半低风险全为 0，后一半高风险全为 1
    y_arr = (probs >= 0.50).astype(np.int64)
    # 构造非连续且绝大多数大于 n 的行索引，复现 Pandas 隐式索引对齐导致丢样本与错配的场景
    sparse_index = np.arange(10, 10 + 3 * n, 3)
    prob_series = pd.Series(probs, index=sparse_index)

    bins = compute_ordered_bin_rates(prob_series, y_arr, q=5)
    assert len(bins) == 5
    assert sum(b["n"] for b in bins) == n
    # 最低风险箱坏账率应为 0.0，最高风险箱坏账率应为 1.0
    assert bins[0]["bad_rate"] == 0.0
    assert bins[-1]["bad_rate"] == 1.0

    # 显式校验长度不一致时抛出 ValueError，禁止静默截断
    with pytest.raises(ValueError, match="长度不一致"):
        compute_ordered_bin_rates(prob_series, y_arr[:-1], q=5)


def test_critic_gate_blocks_in_sample_when_oos_preds_missing(tmp_path: Path) -> None:
    rng = np.random.default_rng(910)
    n = 300
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    prob = 1.0 / (1.0 + np.exp(-(0.8 * x1 - 0.6 * x2)))
    df = pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "anchor_time": pd.date_range("2026-01-01", periods=n, freq="6h"),
            "bvn_number": [f"403{i:08d}" for i in range(n)],
            "f1": x1,
            "f2": x2,
            "label_bad": (rng.uniform(0.0, 1.0, size=n) < prob).astype(int),
        }
    )
    ds_path = tmp_path / "insample_block.parquet"
    df.to_parquet(ds_path, index=False)
    prof = replace(load_profile("ng_pre_fraud"), card_id="pytest_oos_block")
    vault_p = prof.tmp_root / "oot_vault" / f"{prof.card_id}_oot_indices.json"
    try:
        mres = run_model_loop(
            profile=prof,
            dataset_path=ds_path,
            feature_cols=["f1", "f2"],
            families=["lgbm_gam"],
            write_ledger=False,
            run_id="pytest_oos_block_loop",
        )
        # Copy model_meta.json into a clean subdir without oos_eval_preds.parquet
        no_oos_dir = tmp_path / "no_oos_art"
        no_oos_dir.mkdir(parents=True, exist_ok=True)
        no_oos_meta = no_oos_dir / "model_meta.json"
        no_oos_meta.write_text(Path(mres["artifacts"]["model_meta_path"]).read_text(encoding="utf-8"), encoding="utf-8")

        pkt_block = run_critic_check(
            profile=prof,
            meta_path=no_oos_meta,
            run_id="pytest_oos_block_check",
            dataset_path=ds_path,
            allow_in_sample=False,
        )
        assert pkt_block["passed"] is False
        assert pkt_block["verdict"] == "REJECT"
        assert pkt_block["evaluation_mode"] == "in_sample_warning"
        assert any(flag.startswith("oos_evaluation_mode:") for flag in pkt_block["blocking_flags"])
    finally:
        if vault_p.exists():
            vault_p.unlink()


def test_recipe_separates_monotone_constraint_from_risk_direction(tmp_path: Path) -> None:
    rec_path = tmp_path / "sep_rec.yaml"
    rec_path.write_text(
        """
recipe_id: sep_test
numeric_features:
  - name: d3_credit_hour
    cn_name: 授信小时
    risk_direction: '-'
    monotone_constraint: 0
  - name: d4_req_loan_amount
    cn_name: 申贷金额
    risk_direction: '-'
""".strip(),
        encoding="utf-8",
    )
    df = pd.DataFrame({"d3_credit_hour": [1.0, 2.0], "d4_req_loan_amount": [10000.0, 20000.0]})
    parsed = _parse_recipe(rec_path, None, list(df.columns), df)
    assert parsed["features"] == ["d3_credit_hour", "d4_req_loan_amount"]
    assert parsed["monotone_constraints"] == [0, -1]


def test_model_result_dirs_include_tenant_id_prefix(tmp_path: Path) -> None:
    """校验单租户、多租户目录名自动带租户前缀且满足幂等，且模型/诊断产物目录均已对齐。"""
    ng_pf = load_profile("ng_pre_fraud")
    ng_b = load_profile("ng_order_b")
    ug_b = load_profile("ug_order_b")

    assert ng_pf.tenant_tag == "t9"
    assert ng_pf.scoped_dir_name("ng_pre_fraud_v1") == "t9_ng_pre_fraud_v1"
    assert ng_pf.scoped_dir_name("t9_ng_pre_fraud_v1") == "t9_ng_pre_fraud_v1"
    assert ng_b.scoped_dir_name("v1_0_ng_order_b_test") == "t8_9_200_v1_0_ng_order_b_test"
    assert ug_b.scoped_dir_name("v1_0_ug_order_b_test") == "t85_89_90_91_92_v1_0_ug_order_b_test"

    rng = np.random.default_rng(777)
    n = 1200
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    prob = 1.0 / (1.0 + np.exp(-(-0.1 + 0.8 * x1 - 0.6 * x2)))
    df = pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "anchor_time": pd.date_range("2026-01-01", periods=n, freq="6h"),
            "bvn_number": [f"402{i:08d}" for i in range(n)],
            "f1": x1,
            "f2": x2,
            "label_bad": (rng.uniform(0.0, 1.0, size=n) < prob).astype(int),
        }
    )
    ds_path = tmp_path / "synth_tenant_dir.parquet"
    df.to_parquet(ds_path, index=False)

    rec_path = tmp_path / "tenant_rec.yaml"
    rec_path.write_text(
        "recipe_id: tenant_dir_rec\nnumeric_features:\n  - name: f1\n    risk_direction: +\n  - name: f2\n    risk_direction: '-'\n",
        encoding="utf-8",
    )

    profile = replace(ng_pf, card_id="pytest_tenant_prefix_card")
    run_id = "pytest_tenant_prefix_check"
    vault_p = profile.tmp_root / "oot_vault" / f"{profile.card_id}_oot_indices.json"
    try:
        res = run_model_loop(
            profile=profile,
            dataset_path=ds_path,
            recipe_path=rec_path,
            families=["lgbm_gam", "woe_lr"],
            strict_stability=False,
            write_ledger=False,
            run_id=run_id,
        )
        art_dir = Path(res["artifacts"]["artifact_dir"])
        assert art_dir.name == "t9_pytest_tenant_prefix_check"
        assert art_dir.is_relative_to(tmp_path)
        diag = generate_diagnostics(
            df=df,
            profile=profile,
            meta_path=Path(res["artifacts"]["model_meta_path"]),
            recipe_path=rec_path,
            run_id=run_id,
        )
        diag_dir = Path(diag["summary_path"]).parent
        assert diag_dir.name == "t9_pytest_tenant_prefix_check"
        assert diag_dir.is_relative_to(tmp_path)
    finally:
        if vault_p.exists():
            vault_p.unlink()


def test_release_oot_enforces_real_cli_trace_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 release-oot 在 CLI 与 Python API 两层均强制校验真实 CLI Trace 流程纪律。"""
    monkeypatch.delenv("SC_MODEL_TRACE_FILE", raising=False)
    prof = load_profile("ng_a_card")

    # 构造兼容 model-loop 与 release_on_locked_oot（apply_ng_a_features）的合成数据集
    raw_path = tmp_path / "ng_a_raw.parquet"
    assert cli_main(["demo-data", "--profile", "ng_a_card", "--rows", "1200", "--output", str(raw_path)]) == 0
    raw_df = pd.read_parquet(raw_path)
    feat_df = apply_ng_a_features(raw_df)
    merged_df = raw_df.copy()
    for col in NG_A_BASELINE_20_FEATURES:
        if col not in merged_df.columns:
            merged_df[col] = feat_df[col]
    ds_path = tmp_path / "ng_a_trace_ds.parquet"
    merged_df.to_parquet(ds_path, index=False)

    feat_csv = ",".join(NG_A_BASELINE_20_FEATURES)
    run_a = "trace_gate_a"
    run_b = "trace_gate_b"
    assert (
        cli_main(
            [
                "model-loop",
                "--profile",
                "ng_a_card",
                "--dataset",
                str(ds_path),
                "--features",
                feat_csv,
                "--families",
                "lgbm_depth2",
                "--no-ledger",
                "--run-id",
                run_a,
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "model-loop",
                "--profile",
                "ng_a_card",
                "--dataset",
                str(ds_path),
                "--features",
                feat_csv,
                "--families",
                "lgbm_depth2",
                "--no-ledger",
                "--run-id",
                run_b,
            ]
        )
        == 0
    )

    art_a = prof.tmp_root / "artifacts" / prof.scoped_dir_name(run_a)
    art_b = prof.tmp_root / "artifacts" / prof.scoped_dir_name(run_b)
    meta_a = art_a / "model_meta.json"
    meta_b = art_b / "model_meta.json"
    rep_a = art_a / "model_loop_report.json"
    rep_b = art_b / "model_loop_report.json"

    trace_file = prof.tmp_root / "traces" / f"{prof.card_id}_trace.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    # 1. 空 Trace 直接 release-oot -> 拦截且不得记录 oot_accessed=True，不得写入 release 目录
    rc1 = cli_main(
        [
            "release-oot",
            "--profile",
            "ng_a_card",
            "--dataset",
            str(ds_path),
            "--meta-path",
            str(meta_a),
            "--version",
            "ng_t9_a_credit_v1.0.1",
        ]
    )
    assert rc1 == 1
    assert not (prof.tmp_root / "release" / prof.scoped_dir_name("ng_t9_a_credit_v1.0.1")).exists()
    events_1 = read_cli_traces(trace_file)
    assert len(events_1) == 1
    assert events_1[0]["oot_accessed"] is False
    assert events_1[0]["summary"]["blocked_by"] == "trace_gate"

    # 2. 仅跑 pit-lint PASS，但缺少 critic-check -> 拦截
    assert cli_main(["pit-lint", "--profile", "ng_a_card"]) == 0
    rc2 = cli_main(
        [
            "release-oot",
            "--profile",
            "ng_a_card",
            "--dataset",
            str(ds_path),
            "--meta-path",
            str(meta_a),
            "--version",
            "ng_t9_a_credit_v1.0.2",
        ]
    )
    assert rc2 == 1
    assert not (prof.tmp_root / "release" / prof.scoped_dir_name("ng_t9_a_credit_v1.0.2")).exists()

    # 3. 对另一个产物 meta_b 跑完 critic-check，再尝试 release meta_a -> 拦截
    assert (
        cli_main(
            [
                "critic-check",
                "--profile",
                "ng_a_card",
                "--meta-path",
                str(meta_b),
                "--dataset",
                str(ds_path),
                "--report-path",
                str(rep_b),
                "--run-id",
                run_b,
            ]
        )
        == 0
    )
    rc3 = cli_main(
        [
            "release-oot",
            "--profile",
            "ng_a_card",
            "--dataset",
            str(ds_path),
            "--meta-path",
            str(meta_a),
            "--version",
            "ng_t9_a_credit_v1.0.3",
        ]
    )
    assert rc3 == 1
    assert not (prof.tmp_root / "release" / prof.scoped_dir_name("ng_t9_a_credit_v1.0.3")).exists()

    # 4. 审核 meta_a 后又重跑 model-loop 覆写 meta_a 但未重审 -> 拦截（no_post_critic_overwrite）
    assert (
        cli_main(
            [
                "critic-check",
                "--profile",
                "ng_a_card",
                "--meta-path",
                str(meta_a),
                "--dataset",
                str(ds_path),
                "--report-path",
                str(rep_a),
                "--run-id",
                run_a,
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "model-loop",
                "--profile",
                "ng_a_card",
                "--dataset",
                str(ds_path),
                "--features",
                feat_csv,
                "--families",
                "lgbm_depth2",
                "--no-ledger",
                "--run-id",
                run_a,
            ]
        )
        == 0
    )
    rc4 = cli_main(
        [
            "release-oot",
            "--profile",
            "ng_a_card",
            "--dataset",
            str(ds_path),
            "--meta-path",
            str(meta_a),
            "--version",
            "ng_t9_a_credit_v1.0.4",
        ]
    )
    assert rc4 == 1
    assert not (prof.tmp_root / "release" / prof.scoped_dir_name("ng_t9_a_credit_v1.0.4")).exists()

    # 5. 补跑 meta_a 最新 critic-check PASS 后执行 release-oot -> 放行并准确留痕
    assert (
        cli_main(
            [
                "critic-check",
                "--profile",
                "ng_a_card",
                "--meta-path",
                str(meta_a),
                "--dataset",
                str(ds_path),
                "--report-path",
                str(rep_a),
                "--run-id",
                f"{run_a}_recheck",
            ]
        )
        == 0
    )
    rc5 = cli_main(
        [
            "release-oot",
            "--profile",
            "ng_a_card",
            "--dataset",
            str(ds_path),
            "--meta-path",
            str(meta_a),
            "--version",
            "ng_t9_a_credit_v1.0.5",
        ]
    )
    assert rc5 == 0
    rel_rep = json.loads(
        (prof.tmp_root / "release" / prof.scoped_dir_name("ng_t9_a_credit_v1.0.5") / "release_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert rel_rep["trace_gate"]["passed"] is True
    assert rel_rep["trace_gate"]["checks"]["critic_checked_target_meta"] is True
    assert rel_rep["trace_gate"]["checks"]["no_post_critic_overwrite"] is True
    assert read_cli_traces(trace_file)[-1]["oot_accessed"] is True

    # 6. 注入开发期违规 oot_accessed=True -> CLI 拦截且 Python API 直调抛 PermissionError
    record_cli_trace(
        profile=prof,
        command="model-loop",
        exit_code=0,
        args_summary={"run_id": "bad_oot"},
        result_summary={"passed": True},
        oot_accessed=True,
        trace_path=trace_file,
    )
    rc6 = cli_main(
        [
            "release-oot",
            "--profile",
            "ng_a_card",
            "--dataset",
            str(ds_path),
            "--meta-path",
            str(meta_a),
            "--version",
            "ng_t9_a_credit_v1.0.6",
        ]
    )
    assert rc6 == 1
    with pytest.raises(PermissionError, match="TRACE_GATE_VIOLATION"):
        release_on_locked_oot(
            df=merged_df,
            profile=prof,
            meta_path=meta_a,
            version="ng_t9_a_credit_v1.0.7",
            enforce_trace_gate=True,
            trace_path=trace_file,
        )

    # 7. 显式传入 --skip-trace-gate -> 允许紧急覆盖并在 Trace 与 report 中显式留痕
    rc7 = cli_main(
        [
            "release-oot",
            "--profile",
            "ng_a_card",
            "--dataset",
            str(ds_path),
            "--meta-path",
            str(meta_a),
            "--version",
            "ng_t9_a_credit_v1.0.8",
            "--skip-trace-gate",
        ]
    )
    assert rc7 == 0
    last_ev = read_cli_traces(trace_file)[-1]
    assert last_ev["command"] == "release-oot"
    assert last_ev["oot_accessed"] is True
    assert last_ev["summary"]["trace_gate_overridden"] is True
    override_rep = json.loads(
        (prof.tmp_root / "release" / prof.scoped_dir_name("ng_t9_a_credit_v1.0.8") / "release_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert override_rep["trace_gate"]["overridden"] is True
