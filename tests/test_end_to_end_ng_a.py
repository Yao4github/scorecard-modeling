"""End-to-end integration tests for NG First-Loan A-Card workbench."""

from __future__ import annotations

import json
from pathlib import Path

from sc_modeling.cli import main as cli_main
from sc_modeling.config import load_profile
from sc_modeling.pit.sql_lint import lint_pit_sql_file


def test_ng_a_pit_sql_lint_passes() -> None:
    profile = load_profile("ng_a_card")
    res = lint_pit_sql_file(profile.pit_sql_path, profile)
    assert res.passed is True, f"Unexpected violations: {res.violations}"


def test_champion_a_ng_modelv2_parity_passes() -> None:
    profile = load_profile("ng_a_card")
    assert profile.champion_meta_path.exists()
    assert cli_main(["demo-data", "--profile", "ng_a_card", "--rows", "1200"]) == 0
    assert cli_main(["verify-parity", "--profile", "ng_a_card"]) == 0


def test_end_to_end_ng_a_dual_loop(tmp_path: Path) -> None:
    ds_path = tmp_path / "ng_a_e2e.parquet"
    assert cli_main(["demo-data", "--profile", "ng_a_card", "--rows", "2400", "--output", str(ds_path)]) == 0
    assert cli_main(["pit-lint", "--profile", "ng_a_card"]) == 0

    candidates = "feat_inquiry_velocity_1m_to_6m,feat_overdue_amount_to_limit_ratio"
    assert (
        cli_main(
            [
                "gate-check",
                "--profile",
                "ng_a_card",
                "--dataset",
                str(ds_path),
                "--candidates",
                candidates,
            ]
        )
        == 0
    )

    run_id = "pytest_e2e_nga"
    eval_rc = cli_main(
        [
            "evaluate",
            "--profile",
            "ng_a_card",
            "--dataset",
            str(ds_path),
            "--candidates",
            candidates,
            "--run-id",
            run_id,
        ]
    )
    assert eval_rc == 0, "Expected strong inquiry & overdue candidates to KEEP on synthetic dataset"

    profile = load_profile("ng_a_card")
    art_dir = profile.tmp_root / "artifacts" / profile.scoped_dir_name(run_id)
    cand_meta = art_dir / "model_meta.json"
    golden_path = art_dir / "parity_golden.parquet"
    assert cand_meta.exists()
    assert golden_path.exists()

    assert (
        cli_main(
            [
                "verify-parity",
                "--profile",
                "ng_a_card",
                "--meta-path",
                str(cand_meta),
                "--golden-path",
                str(golden_path),
            ]
        )
        == 0
    )

    assert (
        cli_main(
            [
                "diagnose",
                "--profile",
                "ng_a_card",
                "--dataset",
                str(ds_path),
                "--meta-path",
                str(cand_meta),
                "--run-id",
                run_id,
            ]
        )
        == 0
    )
    diag_dir = profile.tmp_root / "diagnostics" / profile.scoped_dir_name(run_id)
    for png_name in (
        "01_monthly_ks_auc.png",
        "02_feature_contrib_top20.png",
        "03_bin_monotonicity.png",
        "04_pdo_calibration.png",
        "05_swap_set_matrix.png",
    ):
        p = diag_dir / png_name
        assert p.exists() and p.stat().st_size > 1000
    assert (diag_dir / "diagnostics_summary.json").exists()

    pub_dir = tmp_path / "release_bundle"
    assert (
        cli_main(
            [
                "release-oot",
                "--profile",
                "ng_a_card",
                "--dataset",
                str(ds_path),
                "--meta-path",
                str(cand_meta),
                "--version",
                "ng_t9_a_credit_v3.0.0",
                "--publish-dir",
                str(pub_dir),
                "--skip-trace-gate",
            ]
        )
        == 0
    )
    for fname in ("model_meta.json", "parity_golden.json", "release_report.json"):
        assert (pub_dir / fname).exists()

    rel_report = json.loads((pub_dir / "release_report.json").read_text(encoding="utf-8"))
    assert rel_report["parity_passed"] is True
    assert rel_report["oot_metrics_challenger"]["ks"] > 0.20
