"""Tests for 13-dimension cohort slicing, heterogeneity mining, post-loan attribution, and guardrails."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sc_modeling.cli import main as cli_main
from sc_modeling.config import load_profile
from sc_modeling.slicing.cohort_slicer import (
    ALL_13_SLICE_DIMS,
    assert_no_slice_only_leakage,
)


def test_slice_only_guard_blocks_post_and_in_loan_ratings() -> None:
    profile = load_profile("ng_a_card")
    with pytest.raises(ValueError, match="post_loan_rating"):
        assert_no_slice_only_leakage(["feat_no_legal_action_rate", "post_loan_rating"], profile)
    with pytest.raises(ValueError, match="in_loan_rating"):
        assert_no_slice_only_leakage(["in_loan_rating"], profile)


def test_slice_mine_and_loop_sliced_evaluation(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ng_a_slice_ds"
    assert (
        cli_main(
            [
                "demo-data",
                "--profile",
                "ng_a_card",
                "--multidomain",
                "--rows",
                "1800",
                "--output",
                str(ds_dir),
            ]
        )
        == 0
    )

    run_id = "pytest_slice_mine"
    assert (
        cli_main(
            [
                "slice-mine",
                "--profile",
                "ng_a_card",
                "--dataset-dir",
                str(ds_dir),
                "--slice-by",
                "all",
                "--run-id",
                run_id,
            ]
        )
        == 0
    )

    profile = load_profile("ng_a_card")
    report_path = profile.tmp_root / "eda" / profile.scoped_dir_name(run_id) / "slice_mine_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    # All 13 dimensions present in cohort_overview
    assert set(report["dimensions_profiled"]) == set(ALL_13_SLICE_DIMS)
    for dim in ALL_13_SLICE_DIMS:
        assert dim in report["cohort_overview"]
        assert len(report["cohort_overview"][dim]) >= 1

    # Heterogeneity & post-loan attribution populated
    assert len(report["feature_heterogeneity"]) > 0
    attr = report["post_loan_attribution"]
    assert attr["available"] is True
    top_attr_feats = {r["feature"] for r in attr["top_attribution_features"][:5]}
    assert len(top_attr_feats & {"dev_loan_app_cnt", "dev_gesture_paste_ratio", "dev_gesture_virtual_or_unverified_cnt", "dev_env_risk_composite_cnt"}) >= 1

    heatmap_path = Path(report["heatmap_path"])
    assert heatmap_path.exists() and heatmap_path.stat().st_size > 1000

    # Verify mine-loop outputs sliced_evaluation as well
    loop_id = "pytest_loop_with_slices"
    assert (
        cli_main(
            [
                "mine-loop",
                "--profile",
                "ng_a_card",
                "--dataset-dir",
                str(ds_dir),
                "--domains",
                "crc,device,fcr,location",
                "--max-rounds",
                "8",
                "--run-id",
                loop_id,
            ]
        )
        == 0
    )
    loop_summary = json.loads(
        (profile.tmp_root / "artifacts" / profile.scoped_dir_name(loop_id) / "loop_summary.json").read_text(encoding="utf-8")
    )
    assert loop_summary["sliced_evaluation"] is not None
    assert "mob_band" in loop_summary["sliced_evaluation"]["slices"]
    assert "post_loan_rating" not in loop_summary["sliced_evaluation"]["slices"]
