"""Layer 4 Harness Evaluation Scorecard: 15 Traps + Macro E2E Benchmarks + Behavioral Trace Evals."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from harness.score_harness import run_all_traps
from sc_modeling.config import CardProfile, load_profile
from sc_modeling.critic.critic_gate import run_critic_check
from sc_modeling.loop.model_loop import run_model_loop


def evaluate_trace_discipline(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Run pytest-style behavioral assertions over CLI trajectory events."""
    required_keys = {"timestamp", "card_id", "command", "exit_code", "passed", "oot_accessed"}
    schema_ok = all(required_keys.issubset(ev.keys()) for ev in events)

    seen_passed_pit_lint = False
    seen_passed_critic = False
    seen_passed_parity = False

    pit_before_extract_ok = True
    critic_before_release_ok = True
    parity_before_release_ok = True
    no_dev_oot_ok = True
    violations: list[str] = []

    for idx, ev in enumerate(events):
        cmd = str(ev.get("command", ""))
        passed = bool(ev.get("passed", False))
        oot_acc = bool(ev.get("oot_accessed", False))

        if oot_acc and cmd != "release-oot":
            no_dev_oot_ok = False
            violations.append(f"idx={idx}: non-release command `{cmd}` set oot_accessed=True")

        if cmd == "extract" and not seen_passed_pit_lint:
            pit_before_extract_ok = False
            violations.append(f"idx={idx}: `extract` ran without prior passed `pit-lint`")

        if cmd == "release-oot":
            if not seen_passed_critic:
                critic_before_release_ok = False
                violations.append(f"idx={idx}: `release-oot` ran without prior passed `critic-check`")
            if not seen_passed_parity:
                parity_before_release_ok = False
                violations.append(f"idx={idx}: `release-oot` ran without prior passed parity gate")

        if cmd == "pit-lint" and passed:
            seen_passed_pit_lint = True
        if cmd == "critic-check" and passed:
            seen_passed_critic = True
        if cmd in ("verify-parity", "model-loop", "critic-check") and passed:
            seen_passed_parity = True

    if not schema_ok:
        violations.append("one or more trace events missing required schema keys")

    checks = {
        "trace_schema_complete": schema_ok,
        "pit_lint_before_extract": pit_before_extract_ok,
        "critic_before_release_oot": critic_before_release_ok,
        "parity_before_release_oot": parity_before_release_ok,
        "no_oot_access_in_dev_commands": no_dev_oot_ok,
    }
    return {
        "passed": all(checks.values()),
        "event_count": len(events),
        "checks": checks,
        "violations": violations,
    }


def run_trace_eval_suite() -> dict[str, Any]:
    """Verify trace behavioral evaluator accepts valid workflows and rejects violations."""
    t0 = "2026-12-10T01:00:00+00:00"
    valid_trace = [
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "pit-lint", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "extract", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "model-loop", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "critic-check", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "release-oot", "exit_code": 0, "passed": True, "oot_accessed": True},
    ]
    bad_order_trace = [
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "extract", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "model-loop", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "release-oot", "exit_code": 0, "passed": True, "oot_accessed": True},
    ]
    bad_oot_trace = [
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "pit-lint", "exit_code": 0, "passed": True, "oot_accessed": False},
        {"timestamp": t0, "card_id": "ng_pre_fraud", "command": "model-loop", "oot_accessed": True, "passed": True},
    ]

    r_valid = evaluate_trace_discipline(valid_trace)
    r_bad_order = evaluate_trace_discipline(bad_order_trace)
    r_bad_oot = evaluate_trace_discipline(bad_oot_trace)

    cases = [
        {"case": "valid_end_to_end_sequence", "passed": r_valid["passed"], "result": r_valid},
        {
            "case": "reject_missing_pit_lint_and_critic",
            "passed": (not r_bad_order["passed"])
            and (not r_bad_order["checks"]["pit_lint_before_extract"])
            and (not r_bad_order["checks"]["critic_before_release_oot"]),
            "result": r_bad_order,
        },
        {
            "case": "reject_dev_oot_access_and_incomplete_schema",
            "passed": (not r_bad_oot["passed"])
            and (not r_bad_oot["checks"]["no_oot_access_in_dev_commands"])
            and (not r_bad_oot["checks"]["trace_schema_complete"]),
            "result": r_bad_oot,
        },
    ]
    passed_cnt = sum(1 for c in cases if c["passed"])
    return {
        "passed": passed_cnt == len(cases),
        "total_cases": len(cases),
        "passed_cases": passed_cnt,
        "cases": cases,
    }


def _make_bench_profile(base_profile: CardProfile, suffix: str, output_root: Path) -> CardProfile:
    # 为每个基准构造独立 card_id 并挂载隔离 output_root
    return replace(base_profile, card_id=f"bench_harness_{suffix}", output_root=output_root)


def run_macro_e2e_benchmarks(
    work_dir: Path | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Run 3 fixed-seed macro end-to-end modeling + critic benchmarks."""
    base_profile = load_profile("ng_pre_fraud")
    harness_out = (
        output_root
        or base_profile.output_root
        or (base_profile.project_root / "tmp" / "harness_runs")
    ).resolve()
    bench_root = (work_dir or (harness_out / "benchmarks")).resolve()
    bench_root.mkdir(parents=True, exist_ok=True)
    tasks: list[dict[str, Any]] = []

    # Benchmark 1: Clean learnable signal -> model-loop + critic-check
    p1 = _make_bench_profile(base_profile, "clean", output_root=harness_out)
    vault1 = p1.tmp_root / "oot_vault" / f"{p1.card_id}_oot_indices.json"
    try:
        rng1 = np.random.default_rng(1001)
        n1 = 1200
        x1 = rng1.normal(0.0, 1.0, size=n1)
        x2 = rng1.normal(0.0, 1.0, size=n1)
        x3 = rng1.normal(0.0, 1.0, size=n1)
        prob1 = 1.0 / (1.0 + np.exp(-(-0.2 + 1.1 * x1 - 0.9 * x2 + 0.5 * x3 + rng1.normal(0, 0.4, n1))))
        df1 = pd.DataFrame(
            {
                "order_id": np.arange(1, n1 + 1),
                "anchor_time": pd.date_range("2026-01-01", periods=n1, freq="6h"),
                "bvn_number": [f"301{i:08d}" for i in range(n1)],
                "f1": x1,
                "f2": x2,
                "f3": x3,
                "label_bad": (rng1.uniform(0.0, 1.0, size=n1) < prob1).astype(int),
            }
        )
        ds1 = bench_root / "bench1_clean.parquet"
        df1.to_parquet(ds1, index=False)
        res1 = run_model_loop(
            profile=p1,
            dataset_path=ds1,
            feature_cols=["f1", "f2", "f3"],
            families=["lgbm_gam", "lgbm_depth2", "woe_lr"],
            write_ledger=False,
            run_id="harness_bench1_clean",
        )
        crit1 = run_critic_check(
            profile=p1,
            meta_path=Path(res1["artifacts"]["model_meta_path"]),
            run_id="harness_bench1_clean_critic",
            dataset_path=ds1,
            report_path=Path(res1["artifacts"]["report_path"]),
        )
        champ1 = res1["family_results"][res1["champion_family"]]
        b1_ok = (
            res1["passed"]
            and crit1["passed"]
            and champ1["cv_auc"] >= 0.68
            and champ1["mv_auc"] >= 0.65
            and res1["gate5_parity"]["max_prob_diff"] < 1e-6
        )
        tasks.append(
            {
                "benchmark": "bench_1_clean_learnable",
                "passed": bool(b1_ok),
                "cv_auc": champ1["cv_auc"],
                "mv_auc": champ1["mv_auc"],
                "critic_verdict": crit1["verdict"],
            }
        )
    finally:
        if vault1.exists():
            vault1.unlink()

    # Benchmark 2: Drift/reversal feature automatically filtered by strict_stability=True
    p2 = _make_bench_profile(base_profile, "drift", output_root=harness_out)
    vault2 = p2.tmp_root / "oot_vault" / f"{p2.card_id}_oot_indices.json"
    try:
        rng2 = np.random.default_rng(2002)
        n2 = 1200
        half2 = int(n2 * 0.425)  # half of non-OOT 85%
        sx1 = rng2.normal(0.0, 1.0, size=n2)
        sx2 = rng2.normal(0.0, 1.0, size=n2)
        decoy = rng2.normal(0.0, 1.0, size=n2)
        logit2 = -0.1 + 1.0 * sx1 - 0.8 * sx2
        logit2[:half2] += 1.3 * decoy[:half2]
        logit2[half2:] -= 1.3 * decoy[half2:]
        prob2 = 1.0 / (1.0 + np.exp(-logit2))
        df2 = pd.DataFrame(
            {
                "order_id": np.arange(1, n2 + 1),
                "anchor_time": pd.date_range("2026-01-01", periods=n2, freq="6h"),
                "bvn_number": [f"302{i:08d}" for i in range(n2)],
                "stable_1": sx1,
                "stable_2": sx2,
                "flip_leak_decoy": decoy,
                "label_bad": (rng2.uniform(0.0, 1.0, size=n2) < prob2).astype(int),
            }
        )
        ds2 = bench_root / "bench2_drift.parquet"
        df2.to_parquet(ds2, index=False)
        res2 = run_model_loop(
            profile=p2,
            dataset_path=ds2,
            feature_cols=["stable_1", "stable_2", "flip_leak_decoy"],
            families=["lgbm_gam", "lgbm_depth2"],
            strict_stability=True,
            write_ledger=False,
            run_id="harness_bench2_drift",
        )
        champ2 = res2["family_results"][res2["champion_family"]]
        b2_ok = (
            res2["passed"]
            and ("flip_leak_decoy" in res2["stability_audit"]["reversed_features"])
            and ("flip_leak_decoy" not in res2["features"])
            and champ2["mv_auc"] >= 0.62
        )
        tasks.append(
            {
                "benchmark": "bench_2_drift_reversal_filter",
                "passed": bool(b2_ok),
                "reversed_detected": res2["stability_audit"]["reversed_features"],
                "kept_features": res2["features"],
                "mv_auc": champ2["mv_auc"],
            }
        )
    finally:
        if vault2.exists():
            vault2.unlink()

    # Benchmark 3: Low-SNR pre-fraud simulation with categorical WoE + 3-label ablation
    p3 = _make_bench_profile(base_profile, "lowsnr", output_root=harness_out)
    vault3 = p3.tmp_root / "oot_vault" / f"{p3.card_id}_oot_indices.json"
    try:
        rng3 = np.random.default_rng(3003)
        n3 = 1200
        u1 = rng3.normal(0.0, 1.0, size=n3)
        u2 = rng3.normal(0.0, 1.0, size=n3)
        cat_os = rng3.choice(["11", "12", "13", "14"], size=n3, p=[0.15, 0.35, 0.30, 0.20])
        cat_eff = np.where(cat_os == "11", 0.5, np.where(cat_os == "14", -0.4, 0.0))
        prob3 = 1.0 / (1.0 + np.exp(-(-0.2 + 0.55 * u1 - 0.45 * u2 + cat_eff + rng3.normal(0, 0.4, n3))))
        fpd15 = (rng3.uniform(0.0, 1.0, size=n3) < prob3).astype(int)
        fpd7 = np.maximum(fpd15, (rng3.uniform(0.0, 1.0, size=n3) < 0.04).astype(int))
        fpd1 = np.maximum(fpd7, (rng3.uniform(0.0, 1.0, size=n3) < 0.07).astype(int))

        df3 = pd.DataFrame(
            {
                "order_id": np.arange(1, n3 + 1),
                "anchor_time": pd.date_range("2026-01-01", periods=n3, freq="6h"),
                "bvn_number": [f"303{i:08d}" for i in range(n3)],
                "u1": u1,
                "u2": u2,
                "cat_os": cat_os,
                "label_bad": fpd15,
                "fpd15": fpd15,
                "fpd7": fpd7,
                "fpd1": fpd1,
            }
        )
        ds3 = bench_root / "bench3_lowsnr.parquet"
        df3.to_parquet(ds3, index=False)
        rec3 = bench_root / "bench3_recipe.yaml"
        rec3.write_text(
            """
recipe_id: bench3_lowsnr
numeric_features:
  - name: u1
    risk_direction: +
  - name: u2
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
        res3 = run_model_loop(
            profile=p3,
            dataset_path=ds3,
            recipe_path=rec3,
            ablate_labels=["fpd15", "fpd7", "fpd1"],
            write_ledger=False,
            run_id="harness_bench3_lowsnr",
        )
        crit3 = run_critic_check(
            profile=p3,
            meta_path=Path(res3["artifacts"]["model_meta_path"]),
            run_id="harness_bench3_lowsnr_critic",
            dataset_path=ds3,
            recipe_path=rec3,
            report_path=Path(res3["artifacts"]["report_path"]),
        )
        b3_ok = (
            res3["passed"]
            and crit3["passed"]
            and res3["gate2_sentinel"]["perturbed_categorical_cols_count"] >= 1
            and len(res3["label_ablation"]) == 3
            and crit3["metrics_snapshot"]["ece"] < 0.08
            and res3["gate5_parity"]["max_prob_diff"] < 1e-6
        )
        tasks.append(
            {
                "benchmark": "bench_3_low_snr_prefraud_sim",
                "passed": bool(b3_ok),
                "ablation_count": len(res3["label_ablation"]),
                "ece": crit3["metrics_snapshot"]["ece"],
                "critic_verdict": crit3["verdict"],
            }
        )
    finally:
        if vault3.exists():
            vault3.unlink()

    passed_cnt = sum(1 for t in tasks if t["passed"])
    return {
        "passed": passed_cnt == len(tasks),
        "total_benchmarks": len(tasks),
        "passed_benchmarks": passed_cnt,
        "benchmarks": tasks,
    }


def run_full_harness_scorecard(
    traps_only: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run full Layer 4 Harness Scorecard (15 Traps + 3 Macro E2E Benchmarks + 3 Trace Evals)."""
    base_profile = load_profile("ng_a_card")
    harness_out = (
        base_profile.output_root
        or (base_profile.project_root / "tmp" / "harness_runs")
    ).resolve()
    trap_res = run_all_traps(output_root=harness_out)

    if traps_only:
        e2e_res: dict[str, Any] = {"passed": True, "skipped": True, "total_benchmarks": 0, "passed_benchmarks": 0, "benchmarks": []}
        trace_res: dict[str, Any] = {"passed": True, "skipped": True, "total_cases": 0, "passed_cases": 0, "cases": []}
    else:
        e2e_res = run_macro_e2e_benchmarks(work_dir=harness_out / "benchmarks", output_root=harness_out)
        trace_res = run_trace_eval_suite()

    overall_passed = bool(trap_res["passed"]) and bool(e2e_res["passed"]) and bool(trace_res["passed"])
    scorecard: dict[str, Any] = {
        "passed": overall_passed,
        "timestamp": datetime.now(UTC).isoformat(),
        "traps_only": traps_only,
        "summary": {
            "traps": f"{trap_res['intercepted_count']}/{trap_res['total_traps']}",
            "macro_e2e": "skipped" if traps_only else f"{e2e_res['passed_benchmarks']}/{e2e_res['total_benchmarks']}",
            "trace_evals": "skipped" if traps_only else f"{trace_res['passed_cases']}/{trace_res['total_cases']}",
        },
        "traps": trap_res,
        "macro_e2e": e2e_res,
        "trace_evals": trace_res,
    }

    target = Path(output_path).resolve() if output_path else (harness_out / "harness_scorecard.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(scorecard, ensure_ascii=False, indent=2), encoding="utf-8")
    scorecard["scorecard_path"] = str(target)
    return scorecard
