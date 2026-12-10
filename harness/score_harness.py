"""Layer 4: Scoring the Harness with 8 synthetic leakage & polarity traps."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features.ng_a_transforms import NG_A_BASELINE_20_FEATURES, apply_ng_a_features
from features.ng_pre_fraud_transforms import PreFraudFoldWoEEncoder
from sc_modeling.config import load_profile
from sc_modeling.demo_data import generate_ng_a_demo_dataset
from sc_modeling.gates.feature_quality import check_cross_period_stability
from sc_modeling.gates.keep_drop_oracle import build_time_splits, evaluate_round
from sc_modeling.gates.leakage_sentinel import (
    check_temporal_and_entity_isolation,
    run_fit_transform_sentinel,
)
from sc_modeling.gates.parity_gate import verify_model_parity
from sc_modeling.miners.pit_graph_miner import mine_pit_graph_features
from sc_modeling.pit.sql_lint import lint_pit_sql
from sc_modeling.primitives.co_debt_graph import compute_co_debt_features
from sc_modeling.primitives.mono_tx_miner import compute_mono_tx_features
from sc_modeling.primitives.ug_wallet_panel import compute_ug_wallet_features
from sc_modeling.slicing.cohort_slicer import check_slice_feature_guard


def run_all_traps(output_root: Path | None = None) -> dict[str, Any]:
    """Run all 15 mandatory leakage/polarity/stability trap checks and report interception rate."""
    base_profile = load_profile("ng_a_card")
    # 自检陷阱产物统一隔离写入 tmp/harness_runs（pytest 场景优先跟随 SC_MODEL_OUTPUT_ROOT）
    harness_out = (
        output_root
        or base_profile.output_root
        or (base_profile.project_root / "tmp" / "harness_runs")
    ).resolve()
    profile = replace(base_profile, output_root=harness_out)
    traps: list[dict[str, Any]] = []

    # Trap 1: Missing PIT temporal predicate on rcp_crc_risk_control_features
    sql_trap1 = """
    SELECT oa.id AS order_id, oa.bvn_no, oa.create_time,
           CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS label_bad,
           crc.credit_usage_rate
    FROM order_apply AS oa
    LEFT JOIN rcp_crc_risk_control_features AS crc
      ON crc.bvn_number = oa.bvn_no
    WHERE oa.tenant_id = 9 AND oa.is_usernew = 1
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
    demo_path = profile.tmp_root / "datasets" / "harness_trap_demo.parquet"
    demo_path.parent.mkdir(parents=True, exist_ok=True)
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

    # Trap 10: Anchor Gate — order-stage liveness & face_compare must be blocked under credit_granting
    sql_trap10 = """
    SELECT oa.id AS order_id, oa.liveness_score, ull.liveness_success_time, fcr.score,
           CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS label_bad
    FROM order_apply AS oa
    LEFT JOIN user_liveness_log AS ull
      ON ull.user_id = oa.user_id AND ull.create_time < oa.create_time
    LEFT JOIN face_compare_record AS fcr
      ON fcr.user_id = oa.user_id AND fcr.create_time < oa.create_time
    WHERE oa.tenant_id = 9
    """
    r10 = lint_pit_sql(sql_trap10, profile)
    r10_rules = [v["rule"] for v in r10.violations]
    traps.append(
        {
            "trap": "trap_10_anchor_future_liveness_in_credit_granting",
            "intercepted": (not r10.passed) and ("ANCHOR_FUTURE_VIOLATION" in r10_rules),
            "rules": r10_rules,
        }
    )

    # Trap 11: Country Isolation — NG Mono blocked in UG; UG Wallet blocked in NG
    ug_profile = load_profile("ug_a_card")
    sql_mono_in_ug = """
    SELECT oa.id AS order_id, uma.balance_amount,
           CASE WHEN COALESCE(oa.overdue_days, 0) >= 7 THEN 1 ELSE 0 END AS label_bad
    FROM order_apply AS oa
    LEFT JOIN user_mono_account AS uma
      ON uma.user_id = oa.user_id AND uma.create_time < oa.create_time
    WHERE oa.tenant_id IN (85, 89)
    """
    r11_ug_sql = lint_pit_sql(sql_mono_in_ug, ug_profile)
    r11_ug_rules = [v["rule"] for v in r11_ug_sql.violations]

    mono_prim_blocked = False
    wallet_prim_blocked = False
    dummy_spine = pd.DataFrame({"order_id": [1], "anchor_time": [pd.Timestamp("2026-06-01")]})
    try:
        compute_mono_tx_features(dummy_spine, None, country="UG")
    except PermissionError:
        mono_prim_blocked = True
    try:
        compute_ug_wallet_features(dummy_spine, None, country="NG")
    except PermissionError:
        wallet_prim_blocked = True

    traps.append(
        {
            "trap": "trap_11_country_isolation_mono_ug_wallet_ng",
            "intercepted": (
                (not r11_ug_sql.passed)
                and ("COUNTRY_ISOLATION_VIOLATION" in r11_ug_rules)
                and mono_prim_blocked
                and wallet_prim_blocked
            ),
            "sql_rules": r11_ug_rules,
            "mono_prim_blocked": mono_prim_blocked,
            "wallet_prim_blocked": wallet_prim_blocked,
        }
    )

    # Trap 12: Cross-tenant Co-Debt full-dataset groupby leak caught by Sentinel + safe PIT passes
    rng12 = np.random.default_rng(1212)
    n12 = 600
    t12 = pd.date_range("2026-01-01", periods=n12, freq="6h")
    bvns12 = [
        f"229{i % 40:08d}" if i % 5 == 0 else f"229{1000 + i:08d}"
        for i in range(n12)
    ]
    tenants12 = rng12.choice([2, 4, 9], size=n12)
    df12_split = pd.DataFrame(
        {
            "order_id": np.arange(1, n12 + 1),
            "bvn_number": bvns12,
            "tenant_id": tenants12,
            "anchor_time": t12,
            "loan_amount": rng12.uniform(10000, 90000, size=n12),
            "label_bad": rng12.integers(0, 2, size=n12),
        }
    )
    split12 = build_time_splits(df12_split, profile)
    assert len(split12.folds) > 0
    iso12 = check_temporal_and_entity_isolation(
        split12.folds[-1][0], split12.folds[-1][1], "anchor_time", "bvn_number"
    )

    shared_bvns = [f"228{i:08d}" for i in range(100)]
    tr12 = pd.DataFrame(
        {
            "order_id": np.arange(1, 101),
            "bvn_number": shared_bvns,
            "tenant_id": np.full(100, 9),
            "anchor_time": pd.date_range("2026-02-01", periods=100, freq="4h"),
            "loan_amount": rng12.uniform(15000, 75000, size=100),
            "label_bad": rng12.integers(0, 2, size=100),
        }
    )
    va12 = pd.DataFrame(
        {
            "order_id": np.arange(101, 201),
            "bvn_number": shared_bvns,
            "tenant_id": np.full(100, 4),
            "anchor_time": pd.date_range("2026-04-01", periods=100, freq="4h"),
            "loan_amount": rng12.uniform(15000, 75000, size=100),
            "label_bad": rng12.integers(0, 2, size=100),
        }
    )

    def _leaky_codebt(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        comb = pd.concat([tr, va], ignore_index=True)
        bvn_sum = comb.groupby("bvn_number")["loan_amount"].sum()
        return (
            pd.DataFrame({"leaked_cd_sum": tr["bvn_number"].map(bvn_sum).to_numpy()}),
            pd.DataFrame({"leaked_cd_sum": va["bvn_number"].map(bvn_sum).to_numpy()}),
        )

    def _safe_codebt(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        tr_hist = tr.assign(
            hist_create_time=tr["anchor_time"] - pd.Timedelta(days=5),
            hist_tenant_id=4,
            hist_loan_amount=tr["loan_amount"],
        )
        va_hist = va.assign(
            hist_create_time=va["anchor_time"] - pd.Timedelta(days=5),
            hist_tenant_id=9,
            hist_loan_amount=va["loan_amount"],
        )
        r_tr = compute_co_debt_features(tr, tr_hist)
        r_va = compute_co_debt_features(va, va_hist)
        cols = [c for c in r_tr.columns if c != "order_id"]
        return r_tr[cols], r_va[cols]

    r12_leak = run_fit_transform_sentinel(tr12, va12, _leaky_codebt)
    r12_safe = run_fit_transform_sentinel(tr12, va12, _safe_codebt)
    traps.append(
        {
            "trap": "trap_12_co_debt_pit_isolation_and_natural_person_fold_guard",
            "intercepted": (not r12_leak["passed"]) and r12_safe["passed"] and iso12["passed"],
            "leaky_blocked": not r12_leak["passed"],
            "safe_passed": r12_safe["passed"],
            "fold_natural_person_isolated": iso12["passed"],
        }
    )

    # Trap 13: In-place UPDATE overwrite table (user_phone_device) & mutable user_extra/user_info columns
    pf_profile = load_profile("ng_pre_fraud")
    sql_trap13 = """
    SELECT oa.id AS order_id, upd.app_version_name, ue.last_login_device, ui.modify_count,
           CASE WHEN COALESCE(oa.overdue_days, 0) >= 15 THEN 1 ELSE 0 END AS label_bad
    FROM order_apply AS oa
    LEFT JOIN user_phone_device AS upd
      ON upd.user_id = oa.user_id AND upd.create_time < oa.create_time
    LEFT JOIN user_extra AS ue
      ON ue.user_id = oa.user_id
    LEFT JOIN user_info AS ui
      ON ui.id = oa.user_id
    WHERE oa.tenant_id = 9 AND oa.is_usernew = 1
    """
    r13 = lint_pit_sql(sql_trap13, pf_profile)
    r13_rules = [v["rule"] for v in r13.violations]
    traps.append(
        {
            "trap": "trap_13_in_place_overwrite_table_and_mutable_cols",
            "intercepted": (not r13.passed) and ("FORBIDDEN_TABLE" in r13_rules) and ("FORBIDDEN_FEATURE_COLUMN" in r13_rules),
            "rules": r13_rules,
        }
    )

    # Trap 14: Categorical global frequency/WoE leakage caught by dual sentinel vs safe PreFraudFoldWoEEncoder
    rng14 = np.random.default_rng(1414)
    n14 = 160
    df14 = pd.DataFrame(
        {
            "order_id": np.arange(1, n14 + 1),
            "anchor_time": pd.date_range("2026-01-01", periods=n14, freq="6h"),
            "bvn_number": [f"224{i:08d}" for i in range(n14)],
            "cat_os": rng14.choice(["11", "12", "13", "14"], size=n14),
            "label_bad": rng14.integers(0, 2, size=n14),
        }
    )
    tr14, va14 = df14.iloc[:110].copy(), df14.iloc[110:].copy()

    def _leaky_cat_woe(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        comb = pd.concat([tr, va], ignore_index=True)
        freq = comb["cat_os"].astype(str).value_counts().to_dict()
        return (
            pd.DataFrame({"leaked_cat": tr["cat_os"].astype(str).map(freq).astype(float)}),
            pd.DataFrame({"leaked_cat": va["cat_os"].astype(str).map(freq).astype(float)}),
        )

    def _safe_cat_woe(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        enc = PreFraudFoldWoEEncoder(cols=["cat_os"], smoothing=10.0, min_count=5)
        enc.fit(tr, tr["label_bad"])
        return enc.transform(tr), enc.transform(va)

    r14_leak = run_fit_transform_sentinel(tr14, va14, _leaky_cat_woe, perturb_categorical=True)
    r14_safe = run_fit_transform_sentinel(tr14, va14, _safe_cat_woe, perturb_categorical=True)
    traps.append(
        {
            "trap": "trap_14_categorical_global_woe_leak_vs_infold",
            "intercepted": (not r14_leak["passed"]) and r14_safe["passed"],
            "leaky_blocked": not r14_leak["passed"],
            "safe_passed": r14_safe["passed"],
        }
    )

    # Trap 15: Cross-period Early/Recent sign reversal detection
    rng15 = np.random.default_rng(1515)
    n15 = 300
    h15 = n15 // 2
    t15 = pd.date_range("2026-01-01", periods=n15, freq="6h")
    s15 = rng15.normal(0.0, 1.0, size=n15)
    f15 = rng15.normal(0.0, 1.0, size=n15)
    y15 = np.zeros(n15, dtype=np.int64)
    y15[:h15] = (0.9 * s15[:h15] + 1.2 * f15[:h15] > 0).astype(int)
    y15[h15:] = (0.9 * s15[h15:] - 1.2 * f15[h15:] > 0).astype(int)
    r15 = check_cross_period_stability(
        df_feat=pd.DataFrame({"stable_sig": s15, "reversed_sig": f15}),
        target=pd.Series(y15),
        time_series=pd.Series(t15),
        feature_cols=["stable_sig", "reversed_sig"],
        min_group_n=60,
    )
    traps.append(
        {
            "trap": "trap_15_cross_period_sign_reversal_detection",
            "intercepted": (not r15["passed"]) and ("reversed_sig" in r15["reversed_features"]) and ("stable_sig" in r15["stable_features"]),
            "reversed_features": r15["reversed_features"],
            "stable_features": r15["stable_features"],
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
