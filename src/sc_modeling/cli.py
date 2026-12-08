"""Deterministic CLI for scorecard-modeling (`uv run sc-model ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from features.ng_a_transforms import NG_A_BASELINE_20_FEATURES, apply_ng_a_features
from sc_modeling.config import CardProfile, load_profile
from sc_modeling.critic.oot_release import release_on_locked_oot
from sc_modeling.critic.plot_diagnostics import generate_diagnostics
from sc_modeling.demo_data import generate_ng_a_demo_dataset
from sc_modeling.gates.feature_quality import evaluate_feature_quality
from sc_modeling.gates.keep_drop_oracle import build_time_splits, evaluate_round
from sc_modeling.gates.leakage_sentinel import run_gate2_checks
from sc_modeling.gates.parity_gate import verify_model_parity
from sc_modeling.pit.sql_lint import lint_pit_sql_file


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

    p_demo = sub.add_parser("demo-data", help="Generate synthetic NG A-Card dataset into ./tmp/datasets/")
    p_demo.add_argument("--profile", default="ng_a_card")
    p_demo.add_argument("--rows", type=int, default=3000)
    p_demo.add_argument("--output", default=None)

    p_lint = sub.add_parser("pit-lint", help="Gate 1: AST lint PIT SQL")
    p_lint.add_argument("--profile", required=True)
    p_lint.add_argument("--sql", default=None)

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
    p_diag.add_argument("--meta-path", required=True)
    p_diag.add_argument("--run-id", required=True)

    p_par = sub.add_parser("verify-parity", help="Gate 5: Verify parity with scorecard-ng PurePythonTreePredictor")
    p_par.add_argument("--profile", required=True)
    p_par.add_argument("--golden-path", default=None)
    p_par.add_argument("--meta-path", default=None)

    p_rel = sub.add_parser("release-oot", help="Stage 5: Locked OOT one-shot evaluation and bundle export")
    p_rel.add_argument("--profile", required=True)
    p_rel.add_argument("--dataset", default=None)
    p_rel.add_argument("--meta-path", required=True)
    p_rel.add_argument("--version", required=True)
    p_rel.add_argument("--publish-dir", default=None)

    args = parser.parse_args(argv)
    profile = load_profile(args.profile)

    if args.command == "demo-data":
        out = Path(args.output).resolve() if args.output else profile.default_dataset_path
        saved = generate_ng_a_demo_dataset(out, n_rows=args.rows)
        _print_json({"passed": True, "dataset_path": str(saved), "rows": args.rows})
        return 0

    if args.command == "pit-lint":
        sql_path = Path(args.sql).resolve() if args.sql else profile.pit_sql_path
        res = lint_pit_sql_file(sql_path, profile)
        _print_json(res.to_dict())
        return 0 if res.passed else 1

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
        return 0 if passed else 1

    if args.command == "evaluate":
        df = _load_dataset(profile, args.dataset)
        candidates = _parse_csv_arg(args.candidates)
        res = evaluate_round(df, profile, candidate_names=candidates, run_id=args.run_id)
        _print_json(res)
        return 0 if res["decision"] in ("KEEP", "BASELINE") else 1

    if args.command == "diagnose":
        df = _load_dataset(profile, args.dataset)
        res = generate_diagnostics(
            df=df,
            profile=profile,
            meta_path=Path(args.meta_path).resolve(),
            run_id=args.run_id,
        )
        _print_json(res)
        return 0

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
        return 0 if res.passed else 1

    if args.command == "release-oot":
        df = _load_dataset(profile, args.dataset)
        pub = Path(args.publish_dir).resolve() if args.publish_dir else None
        res = release_on_locked_oot(
            df=df,
            profile=profile,
            meta_path=Path(args.meta_path).resolve(),
            version=args.version,
            publish_dir=pub,
        )
        _print_json(res)
        return 0 if res["parity_passed"] else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
