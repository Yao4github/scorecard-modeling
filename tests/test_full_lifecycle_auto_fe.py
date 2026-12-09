"""Tests for v0.5 Full-Lifecycle 9-domain PIT lint, 6 primitives, Conditional Lift & SHAP pruning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sc_modeling.catalog.schema_sync import sync_enriched_catalog
from sc_modeling.config import load_profile
from sc_modeling.demo_data import generate_ng_full_lifecycle_demo, generate_ug_full_lifecycle_demo
from sc_modeling.loop.auto_fe_loop import run_auto_fe_loop
from sc_modeling.pit.sql_lint import lint_all_domain_sqls, lint_pit_sql
from sc_modeling.primitives import (
    compute_co_debt_features,
    compute_cross_verify_features,
    compute_event_window_features,
    compute_funnel_transition_features,
    compute_mono_tx_features,
    compute_ug_wallet_features,
)
from sc_modeling.primitives.recipe_engine import execute_recipe, load_recipe


def test_schema_sync_and_pit_lint_all_profiles() -> None:
    ng = load_profile("ng_a_card")
    ng_ord = load_profile("ng_order_card")
    ug = load_profile("ug_a_card")

    sync_ng = sync_enriched_catalog(ng)
    sync_ug = sync_enriched_catalog(ug)
    assert sync_ng["passed"] is True
    assert sync_ug["passed"] is True
    assert "user_mono_account" in sync_ng["tables_synced"]
    assert "radar_dt_phill_customer_202411" in sync_ug["tables_synced"]

    assert lint_all_domain_sqls(ng)["passed"] is True
    assert lint_all_domain_sqls(ng_ord)["passed"] is True
    assert lint_all_domain_sqls(ug)["passed"] is True

    # Verify Anchor Gate blocks order_liveness on ng_a_card but allows on ng_order_card
    order_sql = (ng.project_root / "data/pit_sql/ng_a/domain_order_liveness.sql").read_text(encoding="utf-8")
    assert lint_pit_sql(order_sql, ng).passed is False
    assert lint_pit_sql(order_sql, ng_ord).passed is True


def test_six_primitives_pit_and_country_isolation() -> None:
    spine = pd.DataFrame(
        {
            "order_id": [1, 2],
            "tenant_id": [9, 9],
            "anchor_time": [pd.Timestamp("2026-05-10 12:00:00"), pd.Timestamp("2026-05-11 12:00:00")],
        }
    )

    # 1. event_window ignores events >= anchor_time
    events = pd.DataFrame(
        {
            "order_id": [1, 1, 2],
            "event_time": [
                pd.Timestamp("2026-05-08 10:00:00"),
                pd.Timestamp("2026-05-10 13:00:00"),  # FUTURE leak must be ignored
                pd.Timestamp("2026-05-01 10:00:00"),
            ],
            "amt": [100.0, 9999.0, 50.0],
        }
    )
    ev_out = compute_event_window_features(
        spine, events, {"time_col": "event_time", "value_col": "amt", "windows_days": [7, 30], "prefix": "t"}
    )
    assert ev_out.loc[ev_out["order_id"] == 1, "t_sum_7d"].iloc[0] == 100.0
    assert ev_out.loc[ev_out["order_id"] == 1, "t_cnt_7d"].iloc[0] == 1.0
    assert ev_out.loc[ev_out["order_id"] == 2, "t_cnt_7d"].iloc[0] == 0.0
    assert ev_out.loc[ev_out["order_id"] == 2, "t_cnt_30d"].iloc[0] == 1.0

    # 2. funnel_transition
    stage = pd.DataFrame({"order_id": [1, 2], "click_ts": [1000, 2000], "install_ts": [1008, 2100]})
    fn_out = compute_funnel_transition_features(
        spine,
        stage,
        {
            "prefix": "f",
            "unit_map": {"click_ts": "unix_sec", "install_ts": "unix_sec"},
            "transitions": [{"from_col": "click_ts", "to_col": "install_ts", "out_col": "c2i_sec", "rush_lt_sec": 15}],
        },
    )
    assert fn_out["c2i_sec"].tolist() == [8.0, 100.0]
    assert fn_out["c2i_sec_rush_flag"].tolist() == [1.0, 0.0]

    # 3. co_debt_graph ignores same-tenant and future records
    cd = pd.DataFrame(
        {
            "order_id": [1, 1, 1],
            "hist_tenant_id": [4, 9, 7],  # 9 == same tenant, ignored
            "hist_create_time": [
                pd.Timestamp("2026-05-05 12:00:00"),
                pd.Timestamp("2026-05-05 12:00:00"),
                pd.Timestamp("2026-05-12 12:00:00"),  # future, ignored
            ],
            "hist_loan_amount": [30000.0, 88888.0, 99999.0],
        }
    )
    cd_out = compute_co_debt_features(spine, cd, {"prefix": "cd"})
    assert cd_out.loc[cd_out["order_id"] == 1, "cd_prior_order_cnt_total"].iloc[0] == 1.0
    assert cd_out.loc[cd_out["order_id"] == 1, "cd_prior_loan_amt_max"].iloc[0] == 30000.0

    # 4. cross_verify
    kyc = pd.DataFrame(
        {
            "order_id": [1, 2],
            "kyc_first": ["Chinedu", "Amina"],
            "kyc_last": ["Okafor", "Bello"],
            "bvn_first": ["Chinedu", "Emeka"],
            "bvn_last": ["Okafor", "Ibrahim"],
        }
    )
    xv_out = compute_cross_verify_features(
        spine,
        kyc,
        {
            "prefix": "xv",
            "checks": [
                {
                    "left_cols": ["kyc_first", "kyc_last"],
                    "right_cols": ["bvn_first", "bvn_last"],
                    "mode": "name_token_jaccard",
                    "out_col": "name_jacc",
                }
            ],
        },
    )
    assert xv_out["name_jacc"].tolist() == [1.0, 0.0]

    # 5 & 6. Country Guards on Mono & UG Wallet
    with pytest.raises(PermissionError, match="COUNTRY_ISOLATION_VIOLATION"):
        compute_mono_tx_features(spine, None, country="UG")
    with pytest.raises(PermissionError, match="COUNTRY_ISOLATION_VIOLATION"):
        compute_ug_wallet_features(spine, None, country="NG")

    # Strict anchor blocks order_approval step in credit_granting profile
    ng_profile = load_profile("ng_a_card")
    ng_recipe = load_recipe(ng_profile.project_root / "features/recipes/ng_full_lifecycle.yaml")
    with pytest.raises(PermissionError, match="ANCHOR_FUTURE_VIOLATION"):
        execute_recipe(ng_recipe, {"spine": spine}, ng_profile, strict_anchor=True)


def test_ng_and_ug_full_lifecycle_auto_fe_end_to_end(tmp_path: Path) -> None:
    ng_profile = load_profile("ng_a_card")
    ng_dir = generate_ng_full_lifecycle_demo(tmp_path / "ng_lifecycle", n_rows=1000, seed=2026)
    ng_res = run_auto_fe_loop(ng_dir, ng_profile, max_final_features=28, run_id="test_ng_autofe")

    assert ng_res["passed"] is True
    assert ng_res["gate2_sentinel"]["passed"] is True
    assert ng_res["gate5_parity"]["passed"] is True
    assert ng_res["shap_pruning"]["final_count"] <= 28
    assert len(ng_res["steps_skipped_by_anchor"]) >= 1  # order_liveness skipped at credit_granting
    mono_dec = [d for d in ng_res["domain_decisions"] if d["domain"] == "mono"][0]
    assert mono_dec["verdict"] in ("KEEP", "KEEP_CONDITIONAL")
    assert Path(ng_res["model_meta_path"]).exists()

    ug_profile = load_profile("ug_a_card")
    ug_dir = generate_ug_full_lifecycle_demo(tmp_path / "ug_lifecycle", n_rows=1000, seed=2027)
    ug_res = run_auto_fe_loop(ug_dir, ug_profile, max_final_features=25, run_id="test_ug_autofe")

    assert ug_res["passed"] is True
    assert ug_res["gate2_sentinel"]["passed"] is True
    assert ug_res["gate5_parity"]["passed"] is True
    assert ug_res["shap_pruning"]["final_count"] <= 25
    assert "ug_wallet" in ug_res["kept_domains"]
    assert not np.isnan(ug_res["shap_pruning"]["final_cv_ks"])
