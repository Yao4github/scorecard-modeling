"""Tests for Phase A Agent Loop upgrades (Layer 1 trace + Layer 2 dual sentinel, stability & model-loop)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.ng_pre_fraud_transforms import PreFraudFoldWoEEncoder
from sc_modeling.cli import main as cli_main
from sc_modeling.config import CardProfile, load_profile
from sc_modeling.gates.feature_quality import (
    check_cross_period_stability,
    compute_categorical_psi,
)
from sc_modeling.gates.leakage_sentinel import run_fit_transform_sentinel
from sc_modeling.gates.parity_gate import load_online_predictor_module
from sc_modeling.harness.trace_logger import read_cli_traces
from sc_modeling.loop.model_loop import run_model_loop


def test_gate2_dual_sentinel_catches_categorical_woe_leak_and_passes_in_fold() -> None:
    rng = np.random.default_rng(101)
    n = 180
    df = pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "anchor_time": pd.date_range("2026-01-01", periods=n, freq="6h"),
            "bvn_number": [f"220{i:08d}" for i in range(n)],
            "num_x": rng.normal(0.0, 1.0, size=n),
            "cat_os": rng.choice(["11", "12", "13", "14"], size=n, p=[0.1, 0.3, 0.4, 0.2]),
            "label_bad": rng.integers(0, 2, size=n),
        }
    )
    tr_raw = df.iloc[:120].copy()
    va_raw = df.iloc[120:].copy()

    def _leaky_cat_pipeline(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        comb = pd.concat([tr, va], ignore_index=True)
        # Leaks validation category frequencies into rare collapsing / encoding
        vc = comb["cat_os"].astype(str).value_counts()
        freq_map = {k: float(v) for k, v in vc.items()}
        return (
            pd.DataFrame({"leaked_cat_cnt": tr["cat_os"].astype(str).map(freq_map).to_numpy()}),
            pd.DataFrame({"leaked_cat_cnt": va["cat_os"].astype(str).map(freq_map).to_numpy()}),
        )

    res_leak = run_fit_transform_sentinel(tr_raw, va_raw, _leaky_cat_pipeline, perturb_categorical=True)
    assert res_leak["passed"] is False
    assert "leaked_cat_cnt" in res_leak["leaking_columns"]
    assert res_leak["perturbed_categorical_cols_count"] >= 1

    def _safe_infold_pipeline(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        enc = PreFraudFoldWoEEncoder(cols=["cat_os"], smoothing=10.0, min_count=5)
        enc.fit(tr, tr["label_bad"])
        return enc.transform(tr), enc.transform(va)

    res_safe = run_fit_transform_sentinel(tr_raw, va_raw, _safe_infold_pipeline, perturb_categorical=True)
    assert res_safe["passed"] is True
    assert res_safe["max_train_diff_after_val_perturbation"] == 0.0


def test_gate3_categorical_psi_and_cross_period_stability() -> None:
    rng = np.random.default_rng(202)
    n = 400
    t = pd.date_range("2026-01-01", periods=n, freq="6h")
    stable_x = rng.normal(0.0, 1.0, size=n)
    # Construct feature with positive risk in early half and negative risk in recent half
    flip_x = rng.normal(0.0, 1.0, size=n)
    y = np.zeros(n, dtype=np.int64)
    half = n // 2
    y[:half] = (0.8 * stable_x[:half] + 1.1 * flip_x[:half] + rng.normal(0, 0.5, half) > 0).astype(int)
    y[half:] = (0.8 * stable_x[half:] - 1.1 * flip_x[half:] + rng.normal(0, 0.5, n - half) > 0).astype(int)

    cat_early = pd.Series(rng.choice(["A", "B", "C"], size=half, p=[0.5, 0.3, 0.2]))
    cat_recent_same = pd.Series(rng.choice(["A", "B", "C"], size=half, p=[0.48, 0.32, 0.2]))
    cat_recent_shift = pd.Series(rng.choice(["A", "B", "C", "D"], size=half, p=[0.1, 0.1, 0.2, 0.6]))
    assert compute_categorical_psi(cat_early, cat_recent_same, min_count=5) < 0.05
    assert compute_categorical_psi(cat_early, cat_recent_shift, min_count=5) > 0.25

    raw_cats = pd.concat([cat_early, cat_recent_same], ignore_index=True).to_numpy()
    woe_vals = np.where(raw_cats == "A", 0.2, -0.1)
    y[:half] = (0.8 * stable_x[:half] + 1.1 * flip_x[:half] + 0.9 * (raw_cats[:half] == "A") + rng.normal(0, 0.4, half) > 0.4).astype(int)
    y[half:] = (0.8 * stable_x[half:] - 1.1 * flip_x[half:] + 0.9 * (raw_cats[half:] == "A") + rng.normal(0, 0.4, n - half) > 0.4).astype(int)

    df_feat = pd.DataFrame(
        {
            "stable_x": stable_x,
            "flip_x": flip_x,
            "woe_cat": woe_vals,
            "raw_cat": raw_cats,
        }
    )
    audit = check_cross_period_stability(
        df_feat=df_feat,
        target=pd.Series(y),
        time_series=pd.Series(t),
        feature_cols=["stable_x", "flip_x", "woe_cat"],
        raw_cat_map={"woe_cat": "raw_cat"},
        min_group_n=80,
    )
    assert audit["skipped"] is False
    assert audit["passed"] is False
    assert "flip_x" in audit["reversed_features"]
    assert "stable_x" in audit["stable_features"]
    assert "woe_cat" not in audit["reversed_features"]
    assert "woe_cat" not in audit["high_psi_features"]


def test_generic_model_loop_e2e_preserves_locked_oot_and_passes_gates(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    n = 480
    t = pd.date_range("2026-01-01", periods=n, freq="6h")
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    cat_os = rng.choice(["11", "12", "13", "14"], size=n, p=[0.15, 0.35, 0.30, 0.20])
    cat_eff = np.where(cat_os == "11", 0.6, np.where(cat_os == "14", -0.5, 0.0))
    logit = -0.3 + 0.9 * x1 - 0.7 * x2 + cat_eff + rng.normal(0.0, 0.4, size=n)
    prob = 1.0 / (1.0 + np.exp(-logit))
    fpd15 = (rng.uniform(0.0, 1.0, size=n) < prob).astype(int)
    fpd7 = np.maximum(fpd15, (rng.uniform(0.0, 1.0, size=n) < 0.05).astype(int))
    fpd1 = np.maximum(fpd7, (rng.uniform(0.0, 1.0, size=n) < 0.08).astype(int))

    df = pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "anchor_time": t,
            "bvn_number": [f"221{i:08d}" for i in range(n)],
            "f_pos": x1,
            "f_neg": x2,
            "cat_os": cat_os,
            "label_bad": fpd15,
            "fpd15": fpd15,
            "fpd7": fpd7,
            "fpd1": fpd1,
        }
    )
    ds_path = tmp_path / "synth_loop.parquet"
    df.to_parquet(ds_path, index=False)

    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        """
recipe_id: pytest_loop_recipe
numeric_features:
  - name: f_pos
    cn_name: 正向风险特征
    risk_direction: +
  - name: f_neg
    cn_name: 负向缓释特征
    risk_direction: '-'
woe_categorical_features:
  - name: woe_cat_os
    raw_col: cat_os
    cn_name: 系统版本WoE
    smoothing: 15.0
    min_count: 10
    risk_direction: +
""".strip(),
        encoding="utf-8",
    )

    base_profile = load_profile("ng_pre_fraud")
    test_profile: CardProfile = replace(base_profile, card_id="pytest_loop_v2")
    vault_path = test_profile.project_root / "tmp" / "oot_vault" / "pytest_loop_v2_oot_indices.json"
    vault_path.parent.mkdir(parents=True, exist_ok=True)
    locked_oot = {
        "card_id": "pytest_loop_v2",
        "oot_count": 72,
        "oot_order_ids": list(range(n - 71, n + 1)),
    }
    vault_text_before = json.dumps(locked_oot, indent=2)
    vault_path.write_text(vault_text_before, encoding="utf-8")

    run_id = "pytest_phase_a_model_loop"
    try:
        res = run_model_loop(
            profile=test_profile,
            dataset_path=ds_path,
            recipe_path=recipe_path,
            ablate_labels=["fpd15", "fpd7", "fpd1"],
            write_ledger=False,
            run_id=run_id,
        )
        assert res["passed"] is True
        assert res["oot_vault_preexisting"] is True
        assert res["oot_locked_count"] == 72
        assert vault_path.read_text(encoding="utf-8") == vault_text_before

        assert res["gate2_sentinel"]["passed"] is True
        assert res["stability_audit"]["passed"] is True
        assert set(["lgbm_gam", "lgbm_depth2", "lgbm_depth3", "woe_lr", "blend"]).issubset(
            res["family_results"].keys()
        )
        assert len(res["label_ablation"]) == 3
        assert res["gate5_parity"]["passed"] is True
        assert res["gate5_parity"]["max_prob_diff"] < 1e-6

        meta_path = Path(res["artifacts"]["model_meta_path"])
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["target_polarity"] == "bad_is_1"
        assert "cat_os" in meta["woe_maps"]

        online_mod = load_online_predictor_module(test_profile.predictor_path)
        pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])
        p_out, _, _ = pure_tree.predict_proba(np.array([0.5, -0.3, 0.1], dtype=np.float64))
        assert 0.0 < p_out < 1.0
    finally:
        if vault_path.exists():
            vault_path.unlink()


def test_cli_trace_logger_records_non_oot_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_file = tmp_path / "cli_trace.jsonl"
    monkeypatch.setenv("SC_MODEL_TRACE_FILE", str(trace_file))

    rc = cli_main(["pit-lint", "--profile", "ng_pre_fraud", "--domains", "spine"])
    assert rc == 0

    events = read_cli_traces(trace_file)
    assert len(events) == 1
    ev = events[0]
    assert ev["card_id"] == "ng_pre_fraud"
    assert ev["command"] == "pit-lint"
    assert ev["exit_code"] == 0
    assert ev["passed"] is True
    assert ev["oot_accessed"] is False
