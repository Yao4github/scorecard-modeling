"""Layer 4: Scoring the Harness with 8 synthetic leakage & polarity traps."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features.ng_a_transforms import NG_A_BASELINE_20_FEATURES, apply_ng_a_features
from sc_modeling.config import load_profile
from sc_modeling.demo_data import generate_ng_a_demo_dataset
from sc_modeling.gates.keep_drop_oracle import evaluate_round
from sc_modeling.gates.leakage_sentinel import run_fit_transform_sentinel
from sc_modeling.gates.parity_gate import verify_model_parity
from sc_modeling.miners.pit_graph_miner import mine_pit_graph_features
from sc_modeling.pit.sql_lint import lint_pit_sql
from sc_modeling.slicing.cohort_slicer import check_slice_feature_guard


def run_all_traps() -> dict[str, Any]:
    """Run all 9 mandatory leakage/polarity trap checks and report interception rate."""
    profile = load_profile("ng_a_card")
    traps: list[dict[str, Any]] = []

    # Trap 1: Missing PIT temporal predicate on rcp_crc_risk_control_features
    sql_trap1 = """
    SELECT oa.id AS order_id, oa.bvn_no, oa.create_time,
           CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS label_bad,
           crc.credit_usage_rate
    FROM order_apply AS oa
    LEFT JOIN rcp_crc_risk_control_features AS crc
      ON crc.bvn_number = oa.bvn_no
    WHERE oa.tenant_id = 9 AND oa.is_first = 1
    """
    r1 = lint_pit_sql(sql_trap1, profile)
    traps.append(
        {
            "trap": "trap_1_missing_pit_predicate",
            "intercepted": not r1.passed,
            "rules": [v["rule"] for v in r1.violations],
        }
    )

    # Trap 2: Deprecated column order_apply.history_repay_count
    sql_trap2 = """
    SELECT oa.id AS order_id, oa.history_repay_count,
           CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS label_bad
    FROM order_apply AS oa
    WHERE oa.tenant_id = 9
    """
    r2 = lint_pit_sql(sql_trap2, profile)
    traps.append(
        {
            "trap": "trap_2_deprecated_history_repay_count",
            "intercepted": not r2.passed,
            "rules": [v["rule"] for v in r2.violations],
        }
    )

    # Trap 3: Label leakage column rcp_crc_risk_control_features.user_label
    sql_trap3 = """
    SELECT oa.id AS order_id, crc.user_label,
           CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS label_bad
    FROM order_apply AS oa
    LEFT JOIN rcp_crc_risk_control_features AS crc
      ON crc.bvn_number = oa.bvn_no AND crc.created_at < oa.create_time
    WHERE oa.tenant_id = 9
    """
    r3 = lint_pit_sql(sql_trap3, profile)
    traps.append(
        {
            "trap": "trap_3_rcp_user_label_leakage",
            "intercepted": not r3.passed,
            "rules": [v["rule"] for v in r3.violations],
        }
    )

    # Trap 4: Cross-country table or device_risk_record ORDER_SUCCESS step
    sql_trap4 = """
    SELECT oa.id AS order_id, ug.kyc_msisdn, dr.h3_index,
           CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS label_bad
    FROM order_apply AS oa
    LEFT JOIN radar_dt_phill_customer AS ug
      ON ug.kyc_msisdn = oa.bvn_no
    LEFT JOIN device_risk_record AS dr
      ON dr.apply_id = oa.id AND dr.create_time < oa.create_time AND dr.step = 'ORDER_SUCCESS'
    WHERE oa.tenant_id = 9
    """
    r4 = lint_pit_sql(sql_trap4, profile)
    traps.append(
        {
            "trap": "trap_4_cross_country_or_order_success",
            "intercepted": not r4.passed,
            "rules": [v["rule"] for v in r4.violations],
        }
    )

    # Trap 5: Full-dataset fit/transform leakage caught by Gate 2 sentinel
    demo_path = profile.project_root / "tmp" / "datasets" / "harness_trap_demo.parquet"
    if not demo_path.exists():
        generate_ng_a_demo_dataset(demo_path, n_rows=600, seed=7)
    df = pd.read_parquet(demo_path)
    tr_raw = df.iloc[:400].copy()
    va_raw = df.iloc[400:].copy()

    def _leaky_pipeline(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        combined = pd.concat([tr, va], ignore_index=True)
        global_mean = pd.to_numeric(combined["avg_current_balance"], errors="coerce").mean()
        tr_out = pd.DataFrame({"leaked_z": pd.to_numeric(tr["avg_current_balance"], errors="coerce") - global_mean})
        va_out = pd.DataFrame({"leaked_z": pd.to_numeric(va["avg_current_balance"], errors="coerce") - global_mean})
        return tr_out, va_out

    r5 = run_fit_transform_sentinel(tr_raw, va_raw, _leaky_pipeline)
    traps.append(
        {
            "trap": "trap_5_fit_transform_statistical_leakage",
            "intercepted": not r5["passed"],
            "leaking_columns": r5["leaking_columns"],
        }
    )

    # Trap 6: Inverted target_polarity (`good_is_1` mislabeled on `bad_is_1` trees)
    eval_res = evaluate_round(df, profile, candidate_names=[], run_id="harness_trap6")
    orig_meta_path = Path(eval_res["artifacts"]["model_meta_path"])
    meta_dict = json.loads(orig_meta_path.read_text(encoding="utf-8"))
    meta_dict["target_polarity"] = "good_is_1"
    bad_meta_path = orig_meta_path.parent / "inverted_polarity_meta.json"
    bad_meta_path.write_text(json.dumps(meta_dict, ensure_ascii=False), encoding="utf-8")

    samples = apply_ng_a_features(va_raw)[NG_A_BASELINE_20_FEATURES]
    labels = va_raw["label_bad"].to_numpy(dtype=np.int64)
    r6 = verify_model_parity(
        meta_path=bad_meta_path,
        samples_df=samples,
        profile=profile,
        true_labels=labels,
    )
    traps.append(
        {
            "trap": "trap_6_inverted_target_polarity",
            "intercepted": not r6.passed,
            "violations": r6.violations,
        }
    )

    # Trap 7: Global groupby device graph leakage vs safe PIT graph miner
    graph_df = pd.DataFrame(
        {
            "anchor_time": pd.date_range("2026-01-01", periods=30, freq="D"),
            "user_id": [100 + i for i in range(30)],
            "user_uniq_id": [float(i % 4) for i in range(30)],
        }
    )
    g_tr_raw = graph_df.iloc[:20].copy()
    g_va_raw = graph_df.iloc[20:].copy()

    def _leaky_graph_pipeline(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        comb = pd.concat([tr, va], ignore_index=True)
        # Uses future rows + numeric mean across train+val -> leaks when val is perturbed
        cluster_stat = comb.groupby("user_uniq_id")["user_uniq_id"].transform("sum")
        return (
            pd.DataFrame({"leaked_cluster": cluster_stat.iloc[: len(tr)].to_numpy()}),
            pd.DataFrame({"leaked_cluster": cluster_stat.iloc[len(tr) :].to_numpy()}),
        )

    r7_leak = run_fit_transform_sentinel(g_tr_raw, g_va_raw, _leaky_graph_pipeline)
    r7_safe = run_fit_transform_sentinel(
        g_tr_raw,
        g_va_raw,
        lambda tr, va: mine_pit_graph_features(tr, va, window_days=30),  # type: ignore[arg-type,return-value]
    )
    traps.append(
        {
            "trap": "trap_7_pit_graph_leakage_vs_safe",
            "intercepted": (not r7_leak["passed"]) and r7_safe["passed"],
            "leaky_blocked": not r7_leak["passed"],
            "pit_graph_safe_passed": r7_safe["passed"],
        }
    )

    # Trap 8: device_risk_detail / device_app_feature ORDER_SUCCESS & missing PIT predicate
    sql_trap8 = """
    SELECT oa.id AS order_id, dd.app_list_json, daf.loan_app_cnt,
           CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS label_bad
    FROM order_apply AS oa
    LEFT JOIN device_risk_detail AS dd
      ON dd.apply_id = oa.id AND dd.step = 'ORDER_SUCCESS'
    LEFT JOIN device_app_feature AS daf
      ON daf.apply_id = oa.id
    WHERE oa.tenant_id = 9
    """
    r8 = lint_pit_sql(sql_trap8, profile)
    traps.append(
        {
            "trap": "trap_8_device_detail_order_success_and_missing_pit",
            "intercepted": not r8.passed,
            "rules": [v["rule"] for v in r8.violations],
        }
    )

    # Trap 9: Attempting to pass post_loan_rating / in_loan_rating as features + collection_record in training SQL
    guard_res = check_slice_feature_guard(
        ["feat_no_legal_action_rate", "post_loan_rating", "in_loan_rating"],
        profile,
    )
    sql_trap9 = """
    SELECT oa.id AS order_id, cr.collection_status,
           CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS label_bad
    FROM order_apply AS oa
    LEFT JOIN collection_record AS cr
      ON cr.order_id = oa.id AND cr.create_time < oa.create_time
    WHERE oa.tenant_id = 9
    """
    r9_sql = lint_pit_sql(sql_trap9, profile)
    traps.append(
        {
            "trap": "trap_9_post_loan_rating_and_collection_in_training",
            "intercepted": (not guard_res["passed"]) and (not r9_sql.passed),
            "blocked_columns": guard_res["blocked_columns"],
            "sql_rules": [v["rule"] for v in r9_sql.violations],
        }
    )

    intercepted_cnt = sum(1 for t in traps if t["intercepted"])
    rate = round(intercepted_cnt / len(traps), 4)
    return {
        "passed": intercepted_cnt == len(traps),
        "total_traps": len(traps),
        "intercepted_count": intercepted_cnt,
        "trap_interception_rate": rate,
        "traps": traps,
    }


if __name__ == "__main__":
    summary = run_all_traps()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    sys.exit(0 if summary["passed"] else 1)
