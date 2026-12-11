"""Tests for Phase 3 (v1.0): 5-Card Production Profiles & Homologous OOT Release Bundle."""

from __future__ import annotations

import json
from pathlib import Path

from sc_modeling.config import load_profile
from sc_modeling.critic.oot_release import release_multidomain_on_locked_oot
from sc_modeling.demo_data import (
    generate_ng_full_lifecycle_demo,
    generate_ng_order_b_demo,
    generate_ug_full_lifecycle_demo,
    generate_ug_order_b_demo,
)
from sc_modeling.loop.auto_fe_loop import run_auto_fe_loop
from sc_modeling.pit.sql_lint import lint_all_domain_sqls, lint_pit_sql


def test_five_production_profiles_pit_lint_and_isolation() -> None:
    profile_ids = [
        "ng_a_credit",
        "ng_mono_review",
        "ng_order_b",
        "ug_a_credit",
        "ug_order_b",
    ]
    profiles = {pid: load_profile(pid) for pid in profile_ids}
    for pid, prof in profiles.items():
        res = lint_all_domain_sqls(prof)
        assert res["passed"] is True, f"PIT lint failed for {pid}: {res}"

    # Verify NG credit_granting & mono_review block liveness / face_compare
    liveness_sql = (profiles["ng_a_credit"].project_root / "data/pit_sql/ng_a/domain_order_liveness.sql").read_text(
        encoding="utf-8"
    )
    assert lint_pit_sql(liveness_sql, profiles["ng_a_credit"]).passed is False
    assert lint_pit_sql(liveness_sql, profiles["ng_mono_review"]).passed is False

    # Verify NG A-credit blocks Mono tables while NG Mono Review allows them
    mono_sql = (profiles["ng_a_credit"].project_root / "data/pit_sql/ng_a/domain_mono.sql").read_text(encoding="utf-8")
    assert lint_pit_sql(mono_sql, profiles["ng_a_credit"]).passed is False
    assert lint_pit_sql(mono_sql, profiles["ng_mono_review"]).passed is True

    # Verify UG order_b blocks Mono & NG tables cleanly
    assert lint_pit_sql(mono_sql, profiles["ug_order_b"]).passed is False


def test_phase3_ng_mono_and_order_b_oot_release_bundle(tmp_path: Path) -> None:
    # 1. ng_mono_review end-to-end auto-fe + release-oot
    p_mono = load_profile("ng_mono_review")
    d_mono = generate_ng_full_lifecycle_demo(tmp_path / "ng_mono_ds", n_rows=900, seed=3001)
    r_mono = run_auto_fe_loop(d_mono, p_mono, max_final_features=24, run_id="p3_ng_mono")
    assert r_mono["passed"] is True

    pub_mono = tmp_path / "pub_ng_mono"
    rel_mono = release_multidomain_on_locked_oot(
        dataset_dir=d_mono,
        profile=p_mono,
        meta_path=Path(r_mono["model_meta_path"]),
        version="ng_t9_a_mono_v1.0.0",
        canary_ratio=20,
        publish_dir=pub_mono,
        enforce_trace_gate=False,
    )
    assert rel_mono["parity_passed"] is True
    assert rel_mono["online_transforms_parity"]["passed"] is True
    assert rel_mono["online_transforms_parity"]["max_prob_diff"] < 1e-6
    assert rel_mono["canary_verification"]["deterministic_bucket_ok"] is True

    mono_arts = rel_mono["bundle_artifacts"]
    for key in ("online_transforms", "online_sql_contract_json", "online_sql_contract_md", "canary_routing_patch", "lineage_delta"):
        assert Path(mono_arts[key]).exists()
    # Mono snapshot DDL MUST exist for NG Mono review if mono features survived pruning
    if mono_arts["mono_snapshot_ddl"]:
        ddl_txt = Path(mono_arts["mono_snapshot_ddl"]).read_text(encoding="utf-8")
        assert "user_mono_feature_snapshot" in ddl_txt

    canary_payload = json.loads(Path(mono_arts["canary_routing_patch"]).read_text(encoding="utf-8"))
    assert canary_payload["routing_scene"] == "ng_mono_review"
    assert canary_payload["canary_ratio_target_pct"] == 20
    assert (pub_mono / "online_transforms.py").exists()

    # 2. ng_order_b end-to-end auto-fe + release-oot
    p_ngb = load_profile("ng_order_b")
    d_ngb = generate_ng_order_b_demo(tmp_path / "ng_b_ds", n_rows=900, seed=3002)
    r_ngb = run_auto_fe_loop(d_ngb, p_ngb, max_final_features=24, run_id="p3_ng_b")
    assert r_ngb["passed"] is True

    rel_ngb = release_multidomain_on_locked_oot(
        dataset_dir=d_ngb,
        profile=p_ngb,
        meta_path=Path(r_ngb["model_meta_path"]),
        version="ng_t8_9_200_b_order_v1.0.0",
        canary_ratio=20,
        enforce_trace_gate=False,
    )
    assert rel_ngb["parity_passed"] is True
    assert rel_ngb["online_transforms_parity"]["max_prob_diff"] < 1e-6
    ngb_canary = json.loads(Path(rel_ngb["bundle_artifacts"]["canary_routing_patch"]).read_text(encoding="utf-8"))
    assert "tier_buckets" in ngb_canary["traffic_experiment_config_patch"]["ng_reloan_b"]


def test_phase3_ug_a_credit_and_order_b_oot_release_bundle(tmp_path: Path) -> None:
    for pid, gen_fn, seed, ver in (
        ("ug_a_credit", generate_ug_full_lifecycle_demo, 3003, "ug_t85_89_90_91_92_a_credit_v1.0.0"),
        ("ug_order_b", generate_ug_order_b_demo, 3004, "ug_t85_89_90_91_92_b_order_v1.0.0"),
    ):
        prof = load_profile(pid)
        ds_dir = gen_fn(tmp_path / f"{pid}_ds", n_rows=900, seed=seed)
        fe_res = run_auto_fe_loop(ds_dir, prof, max_final_features=22, run_id=f"p3_{pid}")
        assert fe_res["passed"] is True

        rel = release_multidomain_on_locked_oot(
            dataset_dir=ds_dir,
            profile=prof,
            meta_path=Path(fe_res["model_meta_path"]),
            version=ver,
            canary_ratio=20,
            enforce_trace_gate=False,
        )
        assert rel["parity_passed"] is True
        assert rel["online_transforms_parity"]["max_prob_diff"] < 1e-6
        arts = rel["bundle_artifacts"]
        assert arts["mono_snapshot_ddl"] is None
        assert not (Path(rel["release_dir"]) / "ddl" / "user_mono_feature_snapshot.sql").exists()

        # Verify zero NG/Mono/BVN leakage in UG released code, SQL contract & lineage
        for art_key in ("online_transforms", "online_sql_contract_json", "lineage_delta"):
            txt = Path(arts[art_key]).read_text(encoding="utf-8")
            assert "user_mono_" not in txt
            assert "bvn_no" not in txt
            assert "rcp_crc_" not in txt
