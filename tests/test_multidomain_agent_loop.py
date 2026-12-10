"""End-to-end tests for cross-repo schema-sync, multi-domain PIT lint, EDA, and automated feature loop."""

from __future__ import annotations

import json
from pathlib import Path

from sc_modeling.cli import main as cli_main
from sc_modeling.config import load_profile
from sc_modeling.pit.sql_lint import lint_all_domain_sqls


def test_schema_sync_parses_backend_and_android() -> None:
    assert cli_main(["schema-sync", "--profile", "ng_a_card"]) == 0
    profile = load_profile("ng_a_card")
    assert profile.enriched_catalog_path.exists()

    catalog = json.loads(profile.enriched_catalog_path.read_text(encoding="utf-8"))
    assert catalog["missing_sources"] == []

    # Verify backend Java entities parsed into <table_name>.<col_name>
    entities = catalog["entities"]
    for tname in (
        "device_risk_record",
        "device_risk_detail",
        "device_app_dict",
        "device_app_feature",
        "user_location_record",
        "rcp_fcr_credit_account_summary",
    ):
        assert tname in entities, f"Missing synced entity: {tname}"
        assert entities[tname]["field_count"] > 0

    daf_cols = {f["canonical"] for f in entities["device_app_feature"]["fields"]}
    assert "device_app_feature.loan_app_cnt" in daf_cols

    # Verify Android GestureRecorder 30 keys parsed accurately
    gesture_info = catalog["android_gesture_summary"]
    assert gesture_info["gesture_key_count"] == 30
    for expected_key in ("downCount", "pasteLike", "virtualDevice", "unverifiedTouch", "inputDevices"):
        assert expected_key in gesture_info["gesture_keys"]


def test_all_domain_pit_sqls_pass_lint() -> None:
    profile = load_profile("ng_a_card")
    res = lint_all_domain_sqls(profile)
    assert res["passed"] is True, f"Domain SQL lint failed: {res}"
    for dom in ("spine", "crc", "device", "fcr", "location"):
        assert dom in res["domains"]
        assert res["domains"][dom]["passed"] is True


def test_multidomain_eda_and_automated_mine_loop(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ng_a_md"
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

    assert cli_main(["eda", "--profile", "ng_a_card", "--dataset-dir", str(ds_dir), "--run-id", "pytest_eda"]) == 0
    profile = load_profile("ng_a_card")
    eda_json = profile.tmp_root / "eda" / profile.scoped_dir_name("pytest_eda") / "eda_report.json"
    assert eda_json.exists()
    eda_payload = json.loads(eda_json.read_text(encoding="utf-8"))
    assert set(eda_payload["domain_coverage"].keys()) == {"crc", "device", "fcr", "location"}

    run_id = "pytest_mine_loop"
    rc = cli_main(
        [
            "mine-loop",
            "--profile",
            "ng_a_card",
            "--dataset-dir",
            str(ds_dir),
            "--domains",
            "crc,device,fcr,location",
            "--max-rounds",
            "12",
            "--run-id",
            run_id,
        ]
    )
    assert rc == 0

    summary_path = profile.tmp_root / "artifacts" / profile.scoped_dir_name(run_id) / "loop_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["parity"]["passed"] is True
    assert summary["parity"]["max_prob_diff"] < 1e-6
    assert summary["total_ks_lift_vs_baseline"] > 0.01
    assert len(summary["kept_new_features"]) >= 1
    assert "noise_random_col" not in summary["kept_new_features"]
