"""Deterministic CLI for scorecard-modeling (`uv run sc-model ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from features.ng_a_transforms import NG_A_BASELINE_20_FEATURES, apply_ng_a_features
from sc_modeling.catalog.schema_sync import sync_enriched_catalog
from sc_modeling.config import CardProfile, load_profile
from sc_modeling.critic.critic_gate import run_critic_check
from sc_modeling.critic.oot_release import (
    release_multidomain_on_locked_oot,
    release_on_locked_oot,
)
from sc_modeling.critic.plot_diagnostics import generate_diagnostics
from sc_modeling.data.extractor import extract_domains_from_db
from sc_modeling.demo_data import (
    generate_ng_a_demo_dataset,
    generate_ng_a_multidomain_demo,
    generate_ng_full_lifecycle_demo,
    generate_ng_order_b_demo,
    generate_ug_full_lifecycle_demo,
    generate_ug_order_b_demo,
)
from sc_modeling.eda.profiler import run_multidomain_eda
from sc_modeling.gates.feature_quality import evaluate_feature_quality
from sc_modeling.gates.keep_drop_oracle import build_time_splits, evaluate_round
from sc_modeling.gates.leakage_sentinel import run_gate2_checks
from sc_modeling.gates.parity_gate import verify_model_parity
from sc_modeling.harness.trace_logger import check_release_trace_gate, record_cli_trace
from sc_modeling.loop.auto_fe_loop import run_auto_fe_loop
from sc_modeling.loop.feature_loop import run_multidomain_feature_loop
from sc_modeling.loop.model_loop import run_model_loop
from sc_modeling.miners.multidomain_assembler import load_multidomain_bundle
from sc_modeling.monitor import (
    backfill_monitor_baseline,
    run_daily_monitor,
    run_monitor_diagnose,
    run_vintage_monitor,
)
from sc_modeling.pit.sql_lint import lint_all_domain_sqls, lint_pit_sql_file
from sc_modeling.release.version_naming import validate_model_version_name
from sc_modeling.slicing.cohort_slicer import (
    ALL_13_SLICE_DIMS,
    build_slice_frame,
    plot_sliced_iv_heatmap,
    run_sliced_eda,
)


def _parse_csv_arg(val: str | None) -> list[str]:
    if not val:
        return []
    return [x.strip() for x in val.split(",") if x.strip()]


def _load_dataset(profile: CardProfile, dataset_arg: str | None) -> pd.DataFrame:
    ds_path = Path(dataset_arg).resolve() if dataset_arg else profile.default_dataset_path
    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset not found: {ds_path}")
    if ds_path.suffix == ".parquet":
        return pd.read_parquet(ds_path)
    return pd.read_csv(ds_path)


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sc-model", description="Scorecard modeling deterministic CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo-data", help="Generate synthetic dataset into ./tmp/datasets/")
    p_demo.add_argument("--profile", default="ng_a_card")
    p_demo.add_argument("--rows", type=int, default=3000)
    p_demo.add_argument("--output", default=None)
    p_demo.add_argument("--multidomain", action="store_true")
    p_demo.add_argument("--lifecycle", action="store_true")

    p_sync = sub.add_parser("schema-sync", help="Sync read-only schemas from XYCLoan & app-android")
    p_sync.add_argument("--profile", required=True)

    p_ext = sub.add_parser("extract", help="Read-only PIT extraction per domain into Parquet")
    p_ext.add_argument("--profile", required=True)
    p_ext.add_argument("--domains", default="all")
    p_ext.add_argument("--env", choices=["test", "prod"], default=None, help="Load ./tmp/.env.<env> directly")
    p_ext.add_argument("--output-dir", default=None)

    p_eda = sub.add_parser("eda", help="Run automated multi-domain EDA and hypothesis generation")
    p_eda.add_argument("--profile", required=True)
    p_eda.add_argument("--dataset-dir", default=None)
    p_eda.add_argument("--slice-by", default=None)
    p_eda.add_argument("--run-id", default=None)

    p_slice = sub.add_parser("slice-mine", help="Run 13-dimension cohort slicing, heterogeneity mining, and post-loan attribution")
    p_slice.add_argument("--profile", required=True)
    p_slice.add_argument("--dataset-dir", default=None)
    p_slice.add_argument("--slice-by", default="all")
    p_slice.add_argument("--run-id", default="slice_mine_latest")

    p_loop = sub.add_parser("mine-loop", help="Run automated multi-domain feature mining Agent Loop")
    p_loop.add_argument("--profile", required=True)
    p_loop.add_argument("--dataset-dir", default=None)
    p_loop.add_argument("--domains", default="crc,device,fcr,location")
    p_loop.add_argument("--max-rounds", type=int, default=8)
    p_loop.add_argument("--run-id", default=None)

    p_autofe = sub.add_parser(
        "auto-fe",
        help="Run full-lifecycle declarative YAML recipe auto-FE with Conditional Lift & SHAP pruning",
    )
    p_autofe.add_argument("--profile", required=True)
    p_autofe.add_argument("--dataset-dir", default=None)
    p_autofe.add_argument("--recipe", default=None)
    p_autofe.add_argument("--max-final-features", type=int, default=35)
    p_autofe.add_argument("--run-id", default=None)

    p_mloop = sub.add_parser(
        "model-loop",
        help="Generic multi-family modeling loop with cross-period stability, label ablation, PDO & Gate 5 parity",
    )
    p_mloop.add_argument("--profile", required=True)
    p_mloop.add_argument("--dataset", default=None)
    p_mloop.add_argument("--dataset-dir", default=None)
    p_mloop.add_argument("--recipe", default=None)
    p_mloop.add_argument("--features", default=None)
    p_mloop.add_argument("--families", default="lgbm_gam,lgbm_depth2,lgbm_depth3,woe_lr,blend")
    p_mloop.add_argument("--ablate-labels", default=None)
    p_mloop.add_argument("--strict-stability", action="store_true")
    p_mloop.add_argument("--no-ledger", action="store_true")
    p_mloop.add_argument("--run-id", default=None)

    p_lint = sub.add_parser("pit-lint", help="Gate 1: AST lint PIT SQL")
    p_lint.add_argument("--profile", required=True)
    p_lint.add_argument("--sql", default=None)
    p_lint.add_argument("--domains", default=None)

    p_gate = sub.add_parser("gate-check", help="Gate 2 + 3: leakage sentinel and feature quality gates")
    p_gate.add_argument("--profile", required=True)
    p_gate.add_argument("--dataset", default=None)
    p_gate.add_argument("--candidates", default="")

    p_eval = sub.add_parser("evaluate", help="Gate 4: Time-CV evaluation and KEEP/DROP oracle")
    p_eval.add_argument("--profile", required=True)
    p_eval.add_argument("--dataset", default=None)
    p_eval.add_argument("--candidates", default="")
    p_eval.add_argument("--run-id", default=None)

    p_diag = sub.add_parser("diagnose", help="Layer 3: Generate 5 diagnostic plots and summary JSON")
    p_diag.add_argument("--profile", required=True)
    p_diag.add_argument("--dataset", default=None)
    p_diag.add_argument("--dataset-dir", default=None)
    p_diag.add_argument("--recipe", default=None)
    p_diag.add_argument("--meta-path", required=True)
    p_diag.add_argument("--run-id", required=True)

    # 规则挖掘子命令（严格 Dev-Only，零 OOT 窥探，输出声明式 rulebook_dev.json）
    p_rm = sub.add_parser(
        "rule-mine",
        help="Dev-Only rule mining (Hard-Reject / Gray-Rescue) with Coverage Cliff & Fail-Closed gates",
    )
    p_rm.add_argument("--profile", required=True)
    p_rm.add_argument("--meta-path", required=True)
    p_rm.add_argument("--dataset", default=None)
    p_rm.add_argument("--dataset-dir", default=None)
    p_rm.add_argument("--recipe", default=None)
    p_rm.add_argument("--mode", choices=["both", "reject", "rescue"], default="both")
    p_rm.add_argument("--candidates-in", default=None)
    p_rm.add_argument("--run-id", default=None)

    p_crit = sub.add_parser("critic-check", help="Layer 3: Run deterministic Critic red-flag checks & export visual packet")
    p_crit.add_argument("--profile", required=True)
    p_crit.add_argument("--meta-path", required=True)
    p_crit.add_argument("--run-id", required=True)
    p_crit.add_argument("--dataset", default=None)
    p_crit.add_argument("--dataset-dir", default=None)
    p_crit.add_argument("--recipe", default=None)
    p_crit.add_argument("--report-path", default=None)
    p_crit.add_argument("--rules-path", default=None, help="Optional declarative rulebook_dev.json for Critic rule audit")

    p_har = sub.add_parser("score-harness", help="Layer 4: Run 15 Traps + 3 Macro E2E Benchmarks + 3 Trace Evals")
    p_har.add_argument("--profile", default="ng_a_card")
    p_har.add_argument("--traps-only", action="store_true")
    p_har.add_argument("--output", default=None)

    p_par = sub.add_parser("verify-parity", help="Gate 5: Verify parity with scorecard-ng PurePythonTreePredictor")
    p_par.add_argument("--profile", required=True)
    p_par.add_argument("--golden-path", default=None)
    p_par.add_argument("--meta-path", default=None)

    p_rel = sub.add_parser("release-oot", help="Stage 5: Locked OOT one-shot evaluation and production bundle export")
    p_rel.add_argument("--profile", required=True)
    p_rel.add_argument("--dataset", default=None)
    p_rel.add_argument("--dataset-dir", default=None)
    p_rel.add_argument("--recipe", default=None)
    p_rel.add_argument("--canary-ratio", type=int, default=20)
    p_rel.add_argument("--meta-path", required=True)
    p_rel.add_argument("--version", required=True)
    p_rel.add_argument("--publish-dir", default=None)
    p_rel.add_argument("--rules-path", default=None, help="Optional declarative rulebook_dev.json for one-shot OOT evaluation")
    p_rel.add_argument(
        "--skip-trace-gate",
        action="store_true",
        help="Emergency manual override to bypass real CLI trace discipline gate before unlocking Locked OOT",
    )

    # Monitoring Loop 4 条确定性子命令（退出码：0=GREEN / 1=YELLOW / 2=RED）
    p_mb = sub.add_parser("monitor-baseline", help="Backfill or generate monitor_baseline.json for a released model")
    p_mb.add_argument("--profile", required=True)
    p_mb.add_argument("--version", required=True)
    p_mb.add_argument("--dataset", default=None)
    p_mb.add_argument("--dataset-dir", default=None)
    p_mb.add_argument("--meta-path", default=None)

    p_md = sub.add_parser("monitor-daily", help="Run T+1 label-free shadow monitoring (coverage/latency/PSI/parity/CSI)")
    p_md.add_argument("--profile", required=True)
    p_md.add_argument("--version", required=True)
    p_md.add_argument("--env", choices=["test", "prod"], required=True)
    p_md.add_argument("--since", default=None)
    p_md.add_argument("--until", default=None)
    p_md.add_argument("--window-days", type=int, default=7)
    p_md.add_argument("--parity-samples", type=int, default=300)
    p_md.add_argument("--baseline-path", default=None)
    p_md.add_argument("--run-id", default=None)

    p_mv = sub.add_parser("monitor-vintage", help="Run mature loan vintage evaluation and Shadow->Canary rollout arbiter")
    p_mv.add_argument("--profile", required=True)
    p_mv.add_argument("--version", required=True)
    p_mv.add_argument("--env", choices=["test", "prod"], required=True)
    p_mv.add_argument("--since", default=None)
    p_mv.add_argument("--until", default=None)
    p_mv.add_argument("--horizons", default=None)
    p_mv.add_argument("--baseline-path", default=None)
    p_mv.add_argument("--run-id", default=None)

    p_mdiag = sub.add_parser("monitor-diagnose", help="Generate monitoring diagnostic plots and root-cause Critic packet")
    p_mdiag.add_argument("--profile", required=True)
    p_mdiag.add_argument("--version", required=True)
    p_mdiag.add_argument("--run-id", required=True)
    p_mdiag.add_argument("--daily-report", default=None)
    p_mdiag.add_argument("--vintage-report", default=None)

    args = parser.parse_args(argv)
    profile = load_profile(args.profile)
    # 独立运行 score-harness 时将 trace 与产物隔离到 tmp/harness_runs，避免污染正式目录
    if args.command == "score-harness" and profile.output_root is None:
        profile = replace(profile, output_root=(profile.project_root / "tmp" / "harness_runs").resolve())

    args_summary: dict[str, Any] = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(args).items()
        if k not in ("profile", "command") and v is not None
    }
    oot_accessed_default = args.command == "release-oot"
    try:
        exit_code, trace_summary = _dispatch_command(args, profile)
    except Exception as exc:
        # 被 TRACE_GATE 拦截未触及 OOT Vault 时，不得误记为 oot_accessed=True
        err_oot = oot_accessed_default and not (
            isinstance(exc, PermissionError) and "TRACE_GATE_VIOLATION" in str(exc)
        )
        record_cli_trace(
            profile=profile,
            command=args.command,
            exit_code=1,
            args_summary=args_summary,
            result_summary={"error": f"{type(exc).__name__}: {exc}"},
            oot_accessed=err_oot,
        )
        raise

    record_cli_trace(
        profile=profile,
        command=args.command,
        exit_code=exit_code,
        args_summary=args_summary,
        result_summary=trace_summary,
        oot_accessed=oot_accessed_default and bool(trace_summary.get("oot_accessed", True)),
    )
    return exit_code


def _dispatch_command(args: argparse.Namespace, profile: CardProfile) -> tuple[int, dict[str, Any]]:
    if args.command == "demo-data":
        if args.lifecycle:
            out_dir = Path(args.output).resolve() if args.output else profile.default_multidomain_dir
            if profile.country == "UG" and profile.is_new == 0:
                saved_dir = generate_ug_order_b_demo(out_dir, n_rows=args.rows)
            elif profile.country == "UG":
                saved_dir = generate_ug_full_lifecycle_demo(out_dir, n_rows=args.rows)
            elif profile.is_new == 0:
                saved_dir = generate_ng_order_b_demo(out_dir, n_rows=args.rows)
            else:
                saved_dir = generate_ng_full_lifecycle_demo(out_dir, n_rows=args.rows)
            _print_json(
                {
                    "passed": True,
                    "lifecycle": True,
                    "country": profile.country,
                    "anchor_type": profile.anchor_type,
                    "dataset_dir": str(saved_dir),
                    "rows": args.rows,
                }
            )
        elif args.multidomain:
            out_dir = Path(args.output).resolve() if args.output else profile.default_multidomain_dir
            saved_dir = generate_ng_a_multidomain_demo(out_dir, n_rows=args.rows)
            _print_json({"passed": True, "multidomain": True, "dataset_dir": str(saved_dir), "rows": args.rows})
        else:
            out = Path(args.output).resolve() if args.output else profile.default_dataset_path
            saved = generate_ng_a_demo_dataset(out, n_rows=args.rows)
            _print_json({"passed": True, "multidomain": False, "dataset_path": str(saved), "rows": args.rows})
        return 0, {"rows": args.rows}

    if args.command == "schema-sync":
        res = sync_enriched_catalog(profile)
        _print_json(res)
        return (0 if res["passed"] else 1), {"passed": bool(res.get("passed", False))}

    if args.command == "extract":
        doms = None if args.domains == "all" else _parse_csv_arg(args.domains)
        out_dir = Path(args.output_dir).resolve() if args.output_dir else None
        res = extract_domains_from_db(profile, domains=doms, output_dir=out_dir, env=args.env)
        _print_json(res)
        return (0 if res["passed"] else 1), {"passed": bool(res.get("passed", False)), "env": args.env}

    if args.command == "eda":
        ds_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else profile.default_multidomain_dir
        slice_dims = None if not args.slice_by or args.slice_by == "all" else _parse_csv_arg(args.slice_by)
        res = run_multidomain_eda(ds_dir, profile, run_id=args.run_id, slice_by=slice_dims)
        _print_json(res)
        return (0 if res["passed"] else 1), {"passed": bool(res.get("passed", False)), "run_id": res.get("run_id")}

    if args.command == "slice-mine":
        ds_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else profile.default_multidomain_dir
        slices_path = ds_dir / "domain_slices.parquet"
        if not slices_path.exists():
            raise FileNotFoundError(f"domain_slices.parquet not found in {ds_dir}")
        bundle = load_multidomain_bundle(ds_dir)
        slice_frame = build_slice_frame(bundle.spine_df, pd.read_parquet(slices_path))
        dims = ALL_13_SLICE_DIMS if args.slice_by == "all" else _parse_csv_arg(args.slice_by)
        s_res = run_sliced_eda(
            slice_df=slice_frame,
            feat_df=bundle.stateless_features_df,
            y=bundle.spine_df["label_bad"].to_numpy(),
            slice_dims=dims,
        )
        # 切片 EDA 目录统一携带租户 ID 前缀
        out_dir = profile.tmp_root / "eda" / profile.scoped_dir_name(args.run_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        heatmap = plot_sliced_iv_heatmap(
            s_res.get("feature_heterogeneity", []),
            out_dir / "sliced_iv_heatmap.png",
        )
        s_report = {"passed": True, "heatmap_path": str(heatmap) if heatmap else None, **s_res}
        report_path = out_dir / "slice_mine_report.json"
        report_path.write_text(json.dumps(s_report, ensure_ascii=False, indent=2), encoding="utf-8")
        s_report["report_path"] = str(report_path)
        _print_json(s_report)
        return 0, {"passed": True, "run_id": args.run_id}

    if args.command == "mine-loop":
        ds_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else profile.default_multidomain_dir
        doms = _parse_csv_arg(args.domains)
        res = run_multidomain_feature_loop(
            dataset_dir=ds_dir,
            profile=profile,
            domains=doms,
            max_rounds=args.max_rounds,
            run_id=args.run_id,
        )
        _print_json(res)
        return (0 if res["passed"] else 1), {
            "passed": bool(res.get("passed", False)),
            "run_id": res.get("run_id"),
            "meta_path": str(Path(res["model_meta_path"]).resolve()) if res.get("model_meta_path") else None,
        }

    if args.command == "auto-fe":
        ds_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else profile.default_multidomain_dir
        rec = Path(args.recipe).resolve() if args.recipe else None
        res = run_auto_fe_loop(
            dataset_dir=ds_dir,
            profile=profile,
            recipe_path=rec,
            max_final_features=args.max_final_features,
            run_id=args.run_id,
        )
        _print_json(res)
        return (0 if res["passed"] else 1), {
            "passed": bool(res.get("passed", False)),
            "run_id": res.get("run_id"),
            "meta_path": str(Path(res["model_meta_path"]).resolve()) if res.get("model_meta_path") else None,
        }

    if args.command == "model-loop":
        ds_path = Path(args.dataset).resolve() if args.dataset else None
        ds_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else None
        if ds_path is None and ds_dir is None:
            if profile.default_multidomain_dir.exists():
                ds_dir = profile.default_multidomain_dir
            else:
                ds_path = profile.default_dataset_path
        rec = Path(args.recipe).resolve() if args.recipe else None
        feats = _parse_csv_arg(args.features) if args.features else None
        fams = _parse_csv_arg(args.families) if args.families else None
        ablate = _parse_csv_arg(args.ablate_labels) if args.ablate_labels else None
        res = run_model_loop(
            profile=profile,
            dataset_path=ds_path,
            dataset_dir=ds_dir,
            recipe_path=rec,
            feature_cols=feats,
            families=fams,
            ablate_labels=ablate,
            strict_stability=bool(args.strict_stability),
            write_ledger=not bool(args.no_ledger),
            run_id=args.run_id,
        )
        _print_json(res)
        return (0 if res["passed"] else 1), {
            "passed": bool(res["passed"]),
            "run_id": res["run_id"],
            "champion_family": res["champion_family"],
            "gate2_passed": bool(res["gate2_sentinel"]["passed"]),
            "gate5_passed": bool(res["gate5_parity"]["passed"]),
            "meta_path": str(Path(res["artifacts"]["model_meta_path"]).resolve()),
        }

    if args.command == "pit-lint":
        if args.domains:
            doms = None if args.domains == "all" else _parse_csv_arg(args.domains)
            res = lint_all_domain_sqls(profile, domains=doms)
            _print_json(res)
            return (0 if res["passed"] else 1), {"passed": bool(res["passed"]), "domains": args.domains}
        sql_path = Path(args.sql).resolve() if args.sql else profile.pit_sql_path
        res = lint_pit_sql_file(sql_path, profile)
        _print_json(res.to_dict())
        return (0 if res.passed else 1), {"passed": bool(res.passed), "sql_path": str(sql_path)}

    if args.command == "gate-check":
        df = _load_dataset(profile, args.dataset)
        candidates = _parse_csv_arg(args.candidates)
        splits = build_time_splits(df, profile)
        tr_raw, va_raw = splits.folds[-1]
        time_col = "anchor_time" if "anchor_time" in df.columns else str(profile.schema_contract["anchor_time_col"]).split(".")[-1]
        entity_col = "bvn_number" if "bvn_number" in df.columns else str(profile.schema_contract["entity_id_col"]).split(".")[-1]
        label_col = str(profile.schema_contract.get("label_col", "label_bad"))

        def _pipeline(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
            return (
                apply_ng_a_features(tr, candidate_names=candidates),
                apply_ng_a_features(va, candidate_names=candidates),
            )

        g2 = run_gate2_checks(tr_raw, va_raw, time_col, entity_col, _pipeline)
        tr_feat, va_feat = _pipeline(tr_raw, va_raw)
        audit_cols = candidates or NG_A_BASELINE_20_FEATURES
        g3 = evaluate_feature_quality(
            train_feat_df=tr_feat,
            val_feat_df=va_feat,
            train_target=tr_raw[label_col],
            candidate_cols=audit_cols,
            baseline_cols=NG_A_BASELINE_20_FEATURES,
            thresholds=profile.quality_gates,
        )
        passed = g2.passed and g3.passed
        _print_json(
            {
                "passed": passed,
                "gate2_sentinel": g2.to_dict(),
                "gate3_quality": g3.to_dict(),
            }
        )
        return (0 if passed else 1), {"passed": bool(passed), "gate2_passed": bool(g2.passed), "gate3_passed": bool(g3.passed)}

    if args.command == "evaluate":
        df = _load_dataset(profile, args.dataset)
        candidates = _parse_csv_arg(args.candidates)
        res = evaluate_round(df, profile, candidate_names=candidates, run_id=args.run_id)
        _print_json(res)
        return (0 if res["decision"] in ("KEEP", "BASELINE") else 1), {
            "decision": res["decision"],
            "run_id": res["run_id"],
            "meta_path": str(Path(res["artifacts"]["model_meta_path"]).resolve()),
        }

    if args.command == "diagnose":
        ds_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else None
        rec = Path(args.recipe).resolve() if args.recipe else None
        df = None if ds_dir is not None else _load_dataset(profile, args.dataset)
        res = generate_diagnostics(
            df=df,
            profile=profile,
            meta_path=Path(args.meta_path).resolve(),
            run_id=args.run_id,
            dataset_dir=ds_dir,
            recipe_path=rec,
        )
        _print_json(res)
        return 0, {"run_id": res.get("run_id"), "leakage_alert": bool(res.get("leakage_alert", False))}

    if args.command == "rule-mine":
        # 延迟导入规则挖掘模块，严格保持 Dev-Only 零 OOT 窥探
        from sc_modeling.rules import run_rule_mining

        ds_path = Path(args.dataset).resolve() if args.dataset else None
        ds_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else None
        if ds_path is None and ds_dir is None:
            if profile.default_multidomain_dir.exists():
                ds_dir = profile.default_multidomain_dir
            else:
                ds_path = profile.default_dataset_path
        rec = Path(args.recipe).resolve() if args.recipe else None
        cand_in = Path(args.candidates_in).resolve() if args.candidates_in else None
        meta_resolved = Path(args.meta_path).resolve()
        res = run_rule_mining(
            profile=profile,
            meta_path=meta_resolved,
            dataset_path=ds_path,
            dataset_dir=ds_dir,
            recipe_path=rec,
            mode=args.mode,
            candidates_in=cand_in,
            run_id=args.run_id,
        )
        _print_json(res)
        return (0 if res["passed"] else 1), {
            "passed": bool(res["passed"]),
            "run_id": res.get("run_id"),
            "selected_count": res.get("selected_count"),
            "rulebook_path": res.get("rulebook_path"),
            "oot_accessed": False,
        }

    if args.command == "critic-check":
        ds_path = Path(args.dataset).resolve() if args.dataset else None
        ds_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else None
        if ds_path is None and ds_dir is None:
            if profile.default_multidomain_dir.exists():
                ds_dir = profile.default_multidomain_dir
            else:
                ds_path = profile.default_dataset_path
        rec = Path(args.recipe).resolve() if args.recipe else None
        rep = Path(args.report_path).resolve() if args.report_path else None
        rules_p = Path(args.rules_path).resolve() if args.rules_path else None
        meta_resolved = Path(args.meta_path).resolve()
        res = run_critic_check(
            profile=profile,
            meta_path=meta_resolved,
            run_id=args.run_id,
            dataset_path=ds_path,
            dataset_dir=ds_dir,
            recipe_path=rec,
            report_path=rep,
            rules_path=rules_p,
        )
        _print_json(res)
        trace_info: dict[str, Any] = {
            "passed": bool(res["passed"]),
            "verdict": res["verdict"],
            "run_id": args.run_id,
            "meta_path": str(meta_resolved),
        }
        if rules_p is not None:
            trace_info["rules_path"] = str(rules_p)
        return (0 if res["passed"] else 1), trace_info

    if args.command == "score-harness":
        root_str = str(profile.project_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from harness.eval_scorecard import run_full_harness_scorecard

        out_p = Path(args.output).resolve() if args.output else None
        res = run_full_harness_scorecard(traps_only=bool(args.traps_only), output_path=out_p)
        _print_json(res)
        return (0 if res["passed"] else 1), {
            "passed": bool(res["passed"]),
            "summary": res["summary"],
        }

    if args.command == "verify-parity":
        meta_path = Path(args.meta_path).resolve() if args.meta_path else profile.champion_meta_path
        if args.golden_path:
            gdf = pd.read_parquet(Path(args.golden_path).resolve())
            offline_probs = gdf["__offline_p_bad__"].to_numpy() if "__offline_p_bad__" in gdf.columns else None
            labels = gdf["__label_bad__"].to_numpy() if "__label_bad__" in gdf.columns else None
            samples = gdf.drop(columns=[c for c in ("__offline_p_bad__", "__label_bad__") if c in gdf.columns])
        else:
            df = _load_dataset(profile, None)
            samples = apply_ng_a_features(df).iloc[:200]
            offline_probs = None
            labels = df[str(profile.schema_contract.get("label_col", "label_bad"))].to_numpy()[:200]
        res = verify_model_parity(
            meta_path=meta_path,
            samples_df=samples,
            profile=profile,
            offline_probs=offline_probs,
            true_labels=labels,
        )
        _print_json(res.to_dict())
        return (0 if res.passed else 1), {"passed": bool(res.passed), "max_prob_diff": res.max_prob_diff}

    if args.command == "release-oot":
        meta_resolved = Path(args.meta_path).resolve()
        # Step 1: 最先强制校验模型版本命名规范（不触发 OOT 访问、不写 release 目录）
        naming_gate = validate_model_version_name(version=args.version, profile=profile)
        if not naming_gate["passed"]:
            _print_json(
                {
                    "passed": False,
                    "stage": "version_naming",
                    **naming_gate,
                    "hint": f"Use standard format `<country>_<tenant_tag>_<card>_<scene>_v<major>.<minor>.<patch>`, e.g. `{naming_gate['example']}`.",
                }
            )
            return 1, {
                "passed": False,
                "blocked_by": "version_naming",
                "violations": naming_gate["violations"],
                "oot_accessed": False,
            }
        # Step 2: 解封 Locked OOT 前强制核验真实 CLI Trace（pit-lint + critic-check + 开发期零 OOT）
        if not args.skip_trace_gate:
            gate = check_release_trace_gate(profile=profile, meta_path=meta_resolved)
            if not gate["passed"]:
                _print_json(
                    {
                        "passed": False,
                        "stage": "trace_gate",
                        **gate,
                        "hint": (
                            "Run `pit-lint` and `critic-check --meta-path <path>` before `release-oot`, "
                            "or pass `--skip-trace-gate` for emergency manual override."
                        ),
                    }
                )
                return 1, {
                    "passed": False,
                    "blocked_by": "trace_gate",
                    "violations": gate["violations"],
                    "oot_accessed": False,
                }
        pub = Path(args.publish_dir).resolve() if args.publish_dir else None
        rules_p = Path(args.rules_path).resolve() if args.rules_path else None
        if args.dataset_dir:
            rec = Path(args.recipe).resolve() if args.recipe else None
            res = release_multidomain_on_locked_oot(
                dataset_dir=Path(args.dataset_dir).resolve(),
                profile=profile,
                meta_path=meta_resolved,
                version=args.version,
                recipe_path=rec,
                canary_ratio=args.canary_ratio,
                publish_dir=pub,
                enforce_trace_gate=not bool(args.skip_trace_gate),
                rules_path=rules_p,
            )
        else:
            df = _load_dataset(profile, args.dataset)
            res = release_on_locked_oot(
                df=df,
                profile=profile,
                meta_path=meta_resolved,
                version=args.version,
                publish_dir=pub,
                enforce_trace_gate=not bool(args.skip_trace_gate),
                rules_path=rules_p,
            )
        _print_json(res)
        rel_trace: dict[str, Any] = {
            "parity_passed": bool(res["parity_passed"]),
            "version": args.version,
            "trace_gate_overridden": bool(args.skip_trace_gate),
            "meta_path": str(meta_resolved),
            "oot_accessed": True,
        }
        if rules_p is not None:
            rel_trace["rules_path"] = str(rules_p)
        return (0 if res["parity_passed"] else 1), rel_trace

    if args.command == "monitor-baseline":
        ds_path = Path(args.dataset).resolve() if args.dataset else None
        ds_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else None
        meta_resolved = Path(args.meta_path).resolve() if args.meta_path else None
        res = backfill_monitor_baseline(
            profile=profile,
            version=args.version,
            dataset_path=ds_path,
            dataset_dir=ds_dir,
            meta_path=meta_resolved,
        )
        _print_json(res)
        return 0, {
            "passed": bool(res.get("passed", True)),
            "version": args.version,
            "features_count": res.get("features_count"),
            "baseline_path": res.get("baseline_path"),
        }

    if args.command == "monitor-daily":
        b_path = Path(args.baseline_path).resolve() if args.baseline_path else None
        res = run_daily_monitor(
            profile=profile,
            version=args.version,
            env=args.env,
            since=args.since,
            until=args.until,
            window_days=args.window_days,
            parity_samples=args.parity_samples,
            baseline_path=b_path,
            run_id=args.run_id,
        )
        _print_json(res)
        return int(res["exit_code"]), {
            "status": res["status"],
            "version": args.version,
            "run_id": res["run_id"],
            "score_psi": (res.get("score_drift") or {}).get("score_psi"),
        }

    if args.command == "monitor-vintage":
        b_path = Path(args.baseline_path).resolve() if args.baseline_path else None
        # 未显式传 --horizons 时优先读取 Profile monitor.vintage_thresholds.horizons（C 卡为 [3, 7, 14]），兜底 [1, 7, 15]
        if args.horizons:
            horizons = [int(x) for x in _parse_csv_arg(args.horizons)]
        else:
            cfg_horizons = (profile.monitor_config.get("vintage_thresholds") or {}).get("horizons")
            horizons = [int(x) for x in cfg_horizons] if isinstance(cfg_horizons, (list, tuple)) and cfg_horizons else [1, 7, 15]
        res = run_vintage_monitor(
            profile=profile,
            version=args.version,
            env=args.env,
            since=args.since,
            until=args.until,
            horizons=horizons,
            baseline_path=b_path,
            run_id=args.run_id,
        )
        _print_json(res)
        return int(res["exit_code"]), {
            "status": res["status"],
            "version": args.version,
            "run_id": res["run_id"],
            "rollout_decision": res.get("rollout_decision"),
        }

    if args.command == "monitor-diagnose":
        d_rep = Path(args.daily_report).resolve() if args.daily_report else None
        v_rep = Path(args.vintage_report).resolve() if args.vintage_report else None
        res = run_monitor_diagnose(
            profile=profile,
            version=args.version,
            run_id=args.run_id,
            daily_report_path=d_rep,
            vintage_report_path=v_rep,
        )
        _print_json(res)
        return 0, {
            "version": args.version,
            "run_id": args.run_id,
            "root_cause": res.get("root_cause_classification"),
            "allow_retrain": bool(res.get("allow_retrain", False)),
        }

    return 1, {"error": f"unknown_command:{args.command}"}


if __name__ == "__main__":
    sys.exit(main())
