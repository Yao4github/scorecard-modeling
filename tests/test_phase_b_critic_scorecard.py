"""Tests for Phase B Agent Loop upgrades (Layer 3 Critic Gate + Layer 4 Harness Scorecard)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from harness.eval_scorecard import (
    evaluate_trace_discipline,
    run_full_harness_scorecard,
)
from sc_modeling.cli import main as cli_main
from sc_modeling.config import CardProfile, load_profile
from sc_modeling.critic.critic_gate import run_critic_check
from sc_modeling.critic.plot_diagnostics import generate_diagnostics
from sc_modeling.harness.trace_logger import read_cli_traces
from sc_modeling.loop.model_loop import run_model_loop


def test_generic_diagnostics_and_critic_gate_approve_and_reject(tmp_path: Path) -> None:
    rng = np.random.default_rng(707)
    n = 420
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
    vault_path = test_profile.project_root / "tmp" / "oot_vault" / f"{test_profile.card_id}_oot_indices.json"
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
    vault_p = prof.project_root / "tmp" / "oot_vault" / f"{prof.card_id}_oot_indices.json"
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
