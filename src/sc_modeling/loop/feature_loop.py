"""Automated multi-domain feature mining Agent Loop with 5 deterministic gates."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from features.ng_a_transforms import FEATURE_CN_NAMES, NG_A_BASELINE_20_FEATURES
from sc_modeling.config import CardProfile
from sc_modeling.eda.profiler import run_multidomain_eda
from sc_modeling.gates.feature_quality import evaluate_feature_quality
from sc_modeling.gates.keep_drop_oracle import (
    DEFAULT_LGB_PARAMS,
    append_experiment_ledger,
    build_model_meta_dict,
    build_time_splits,
    compute_metrics,
    score_champion_model,
)
from sc_modeling.gates.leakage_sentinel import run_gate2_checks
from sc_modeling.gates.parity_gate import verify_model_parity
from sc_modeling.miners.fold_encoders import FoldWoEEncoder
from sc_modeling.miners.multidomain_assembler import (
    DEVICE_CAT_COLS,
    MULTIDOMAIN_FEATURE_METADATA,
    MultiDomainBundle,
    build_fold_feature_matrices,
    load_multidomain_bundle,
)
from sc_modeling.miners.pit_graph_miner import mine_pit_graph_features
from sc_modeling.slicing.cohort_slicer import (
    ALL_13_SLICE_DIMS,
    assert_no_slice_only_leakage,
    build_slice_frame,
    evaluate_by_slices,
)


def _build_candidate_batches(
    bundle: MultiDomainBundle,
    max_per_round: int,
    eda_report: dict[str, Any] | None = None,
) -> list[tuple[str, list[str]]]:
    """Group available mined features by domain family and prioritize by EDA univariate IV."""
    available_cols = set(bundle.stateless_features_df.columns)
    if "user_uniq_id" in bundle.graph_inputs_df.columns:
        available_cols.add("dev_same_uniq_id_user_cnt_30d")
    if "dev_wifi_bssid" in bundle.graph_inputs_df.columns:
        available_cols.add("dev_same_wifi_bssid_user_cnt_30d")
    if "h3_index" in bundle.graph_inputs_df.columns:
        available_cols.add("loc_same_h3_user_cnt_30d")
    for cc in DEVICE_CAT_COLS:
        if cc in bundle.cat_inputs_df.columns:
            available_cols.add(f"dev_{cc}_woe")

    domain_peak_iv: dict[str, float] = {}
    if eda_report:
        for sig in eda_report.get("top_univariate_signals", []):
            dom = str(sig.get("domain", ""))
            iv_v = float(sig.get("iv", 0.0))
            domain_peak_iv[dom] = max(domain_peak_iv.get(dom, 0.0), iv_v)

    family_domain = {
        "crc_ext": "crc",
        "device_app": "device",
        "device_gesture": "device",
        "device_env": "device",
        "device_graph": "device",
        "fcr": "fcr",
        "location": "location",
        "device_cat_woe": "device",
        "noise_probe": "noise",
    }
    base_families = list(family_domain.keys())
    # Sort families so strongest EDA domains (and Tier-1 crc_ext) are explored first; noise_probe always last
    family_order = sorted(
        base_families,
        key=lambda fam: (
            -1.0 if fam == "noise_probe" else domain_peak_iv.get(family_domain[fam], 0.01),
            1 if fam == "crc_ext" else 0,
        ),
        reverse=True,
    )

    batches: list[tuple[str, list[str]]] = []
    for fam in family_order:
        fam_cols = [
            fname
            for fname, meta in MULTIDOMAIN_FEATURE_METADATA.items()
            if meta.get("family") == fam and fname in available_cols
        ]
        for idx in range(0, len(fam_cols), max_per_round):
            chunk = fam_cols[idx : idx + max_per_round]
            if chunk:
                batches.append((fam, chunk))
    return batches


def _eval_multidomain_cv(
    bundle: MultiDomainBundle,
    folds: list[tuple[pd.DataFrame, pd.DataFrame]],
    feature_cols: list[str],
    label_col: str,
) -> tuple[list[dict[str, float]], float, float]:
    fold_metrics: list[dict[str, float]] = []
    for tr_slice, va_slice in folds:
        x_tr, x_va = build_fold_feature_matrices(
            bundle, tr_slice.index, va_slice.index, feature_cols
        )
        y_tr = bundle.spine_df.loc[tr_slice.index, label_col].to_numpy(dtype=np.int64)
        y_va = bundle.spine_df.loc[va_slice.index, label_col].to_numpy(dtype=np.int64)

        clf = lgb.LGBMClassifier(**DEFAULT_LGB_PARAMS)
        clf.fit(x_tr, y_tr)
        p_va = clf.predict_proba(x_va)[:, 1]
        fold_metrics.append(compute_metrics(y_va, p_va))

    mean_ks = float(np.mean([m["ks"] for m in fold_metrics]))
    mean_auc = float(np.mean([m["auc"] for m in fold_metrics]))
    return fold_metrics, mean_ks, mean_auc


def _make_sentinel_pipeline(
    bundle: MultiDomainBundle,
    feature_cols: list[str],
    label_col: str,
) -> Any:
    """Build a standalone raw-to-feature pipeline function for Gate 2 perturbation sentinel."""

    def _pipeline(tr_raw: pd.DataFrame, va_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        # Re-assemble directly from raw inputs passed by sentinel (so perturbations take effect)
        tr_idx = tr_raw.index
        va_idx = va_raw.index
        x_tr = bundle.stateless_features_df.loc[tr_idx].copy()
        x_va = bundle.stateless_features_df.loc[va_idx].copy()

        # Override any raw numeric columns that sentinel perturbed
        for col in feature_cols:
            if col in tr_raw.columns and col in x_tr.columns:
                x_tr[col] = pd.to_numeric(tr_raw[col], errors="coerce")
                x_va[col] = pd.to_numeric(va_raw[col], errors="coerce")

        # PIT graph features computed from raw DataFrames
        if any(c in feature_cols for c in (
            "dev_same_uniq_id_user_cnt_30d",
            "dev_same_wifi_bssid_user_cnt_30d",
            "loc_same_h3_user_cnt_30d",
        )):
            g_tr_in = bundle.graph_inputs_df.loc[tr_idx].copy()
            g_va_in = bundle.graph_inputs_df.loc[va_idx].copy()
            g_tr, g_va = mine_pit_graph_features(g_tr_in, g_va_in, window_days=30)
            x_tr = pd.concat([x_tr, g_tr], axis=1)
            assert g_va is not None
            x_va = pd.concat([x_va, g_va], axis=1)

        if any(c.endswith("_woe") for c in feature_cols) and len(bundle.cat_inputs_df.columns) > 0:
            enc = FoldWoEEncoder(cols=[c for c in DEVICE_CAT_COLS if c in bundle.cat_inputs_df.columns])
            y_tr = tr_raw[label_col].to_numpy(dtype=np.int64)
            w_tr = enc.fit_transform(bundle.cat_inputs_df.loc[tr_idx], y_tr)
            w_va = enc.transform(bundle.cat_inputs_df.loc[va_idx])
            x_tr = pd.concat([x_tr, w_tr], axis=1)
            x_va = pd.concat([x_va, w_va], axis=1)

        return x_tr[feature_cols], x_va[feature_cols]

    return _pipeline


def run_multidomain_feature_loop(
    dataset_dir: Path,
    profile: CardProfile,
    domains: list[str] | None = None,
    max_rounds: int = 8,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run automated multi-domain EDA -> Gate 2/3/4 feature loop -> Gate 5 parity & artifact export."""
    run_id = run_id or f"loop_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    eda_report = run_multidomain_eda(dataset_dir, profile, run_id=f"{run_id}_eda")
    bundle = load_multidomain_bundle(dataset_dir, domains=domains)

    splits = build_time_splits(bundle.spine_df, profile)
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))
    time_col = "anchor_time"
    entity_col = "bvn_number"

    # 1. Production Champion (`a_ng_modelv2`) & Baseline-20 benchmark
    champ_folds: list[dict[str, float]] = []
    for _, va_slice in splits.folds:
        va_base = bundle.stateless_features_df.loc[va_slice.index, NG_A_BASELINE_20_FEATURES]
        p_champ = score_champion_model(va_base, profile)
        y_va = bundle.spine_df.loc[va_slice.index, label_col].to_numpy(dtype=np.int64)
        champ_folds.append(compute_metrics(y_va, p_champ))
    champ_mean_ks = float(np.mean([m["ks"] for m in champ_folds]))
    champ_mean_auc = float(np.mean([m["auc"] for m in champ_folds]))

    current_features: list[str] = list(NG_A_BASELINE_20_FEATURES)
    cur_folds, cur_mean_ks, cur_mean_auc = _eval_multidomain_cv(
        bundle, splits.folds, current_features, label_col
    )
    baseline_mean_ks, baseline_mean_auc = cur_mean_ks, cur_mean_auc

    max_per_round = int(profile.stop_conditions.get("max_candidates_per_round", 3))
    patience = int(profile.stop_conditions.get("patience", 5))
    same_err_limit = int(profile.stop_conditions.get("same_error_limit", 3))
    cv_cfg = profile.cv_protocol

    batches = _build_candidate_batches(bundle, max_per_round=max_per_round, eda_report=eda_report)[:max_rounds]
    round_logs: list[dict[str, Any]] = []
    no_improve_streak = 0
    error_counts: dict[str, int] = {}
    stop_reason = "completed_all_batches"

    tr_last, va_last = splits.folds[-1]
    tr_raw_last = pd.concat(
        [
            bundle.spine_df.loc[tr_last.index],
            bundle.stateless_features_df.loc[tr_last.index].drop(columns=NG_A_BASELINE_20_FEATURES, errors="ignore"),
        ],
        axis=1,
    )
    va_raw_last = pd.concat(
        [
            bundle.spine_df.loc[va_last.index],
            bundle.stateless_features_df.loc[va_last.index].drop(columns=NG_A_BASELINE_20_FEATURES, errors="ignore"),
        ],
        axis=1,
    )

    for r_idx, (family, cand_batch) in enumerate(batches, start=1):
        try:
            trial_cols = current_features + cand_batch
            assert_no_slice_only_leakage(trial_cols, profile)
            pipeline_fn = _make_sentinel_pipeline(bundle, trial_cols, label_col)
            g2 = run_gate2_checks(tr_raw_last, va_raw_last, time_col, entity_col, pipeline_fn)
            if not g2.passed:
                decision = "DROP_SENTINEL"
                round_entry = {
                    "round": r_idx,
                    "family": family,
                    "candidates": cand_batch,
                    "decision": decision,
                    "gate2": g2.to_dict(),
                }
                round_logs.append(round_entry)
                append_experiment_ledger(profile, {"run_id": run_id, **round_entry})
                no_improve_streak += 1
                continue

            x_tr_q, x_va_q = build_fold_feature_matrices(
                bundle, tr_last.index, va_last.index, trial_cols
            )
            y_tr_q = bundle.spine_df.loc[tr_last.index, label_col]
            g3 = evaluate_feature_quality(
                train_feat_df=x_tr_q,
                val_feat_df=x_va_q,
                train_target=y_tr_q,
                candidate_cols=cand_batch,
                baseline_cols=current_features,
                thresholds=profile.quality_gates,
            )
            surviving = [r["feature"] for r in g3.features if r["status"] != "FAIL"]
            dropped_q = [r["feature"] for r in g3.features if r["status"] == "FAIL"]

            if not surviving:
                decision = "DROP_QUALITY"
                round_entry = {
                    "round": r_idx,
                    "family": family,
                    "candidates": cand_batch,
                    "dropped_quality": dropped_q,
                    "decision": decision,
                    "gate3": g3.to_dict(),
                }
                round_logs.append(round_entry)
                append_experiment_ledger(profile, {"run_id": run_id, **round_entry})
                no_improve_streak += 1
            else:
                cand_cols_all = current_features + surviving
                cand_folds, cand_mean_ks, cand_mean_auc = _eval_multidomain_cv(
                    bundle, splits.folds, cand_cols_all, label_col
                )
                fold_deltas_ks = [c["ks"] - b["ks"] for c, b in zip(cand_folds, cur_folds, strict=True)]
                delta_ks = cand_mean_ks - cur_mean_ks
                delta_auc = cand_mean_auc - cur_mean_auc
                pos_folds = sum(1 for d in fold_deltas_ks if d > 0)
                min_fold_delta = min(fold_deltas_ks) if fold_deltas_ks else 0.0

                keep_ok = (
                    delta_ks >= float(cv_cfg.get("delta_ks_threshold", 0.003))
                    and delta_auc >= float(cv_cfg.get("delta_auc_threshold", 0.001))
                    and pos_folds >= int(cv_cfg.get("min_positive_folds", 2))
                    and min_fold_delta >= -float(cv_cfg.get("max_single_fold_drop", 0.005))
                )
                decision = "KEEP" if keep_ok else "DROP_CV"
                if keep_ok:
                    current_features = cand_cols_all
                    cur_folds = cand_folds
                    cur_mean_ks = cand_mean_ks
                    cur_mean_auc = cand_mean_auc
                    no_improve_streak = 0
                else:
                    no_improve_streak += 1

                round_entry = {
                    "round": r_idx,
                    "family": family,
                    "candidates": cand_batch,
                    "surviving_after_quality": surviving,
                    "dropped_quality": dropped_q,
                    "decision": decision,
                    "delta_ks": round(delta_ks, 5),
                    "delta_auc": round(delta_auc, 5),
                    "positive_folds": pos_folds,
                    "new_mean_ks": round(cur_mean_ks, 5),
                    "new_mean_auc": round(cur_mean_auc, 5),
                }
                round_logs.append(round_entry)
                append_experiment_ledger(profile, {"run_id": run_id, **round_entry})

            if no_improve_streak >= patience:
                stop_reason = f"early_stop_patience_{patience}"
                break
        except Exception as exc:
            sig = f"{type(exc).__name__}:{exc}"
            error_counts[sig] = error_counts.get(sig, 0) + 1
            if error_counts[sig] >= same_err_limit:
                stop_reason = f"circuit_breaker_same_error_{same_err_limit}:{sig}"
                break

    # Train final model on Dev set and verify Parity (Gate 5)
    x_dev_final, x_meta_final = build_fold_feature_matrices(
        bundle, splits.dev_df.index, splits.meta_val_df.index, current_features
    )
    y_dev_final = bundle.spine_df.loc[splits.dev_df.index, label_col].to_numpy(dtype=np.int64)
    y_meta_final = bundle.spine_df.loc[splits.meta_val_df.index, label_col].to_numpy(dtype=np.int64)

    clf_final = lgb.LGBMClassifier(**DEFAULT_LGB_PARAMS)
    clf_final.fit(x_dev_final, y_dev_final)
    p_meta = clf_final.predict_proba(x_meta_final)[:, 1]
    meta_metrics = compute_metrics(y_meta_final, p_meta)

    meta_dict = build_model_meta_dict(
        clf=clf_final,
        feature_names=current_features,
        version=f"a_ng_multidomain_{run_id}",
        profile=profile,
    )
    # Enrich feature_meta with Chinese names and lineage/Tier
    for fname in current_features:
        fmeta = MULTIDOMAIN_FEATURE_METADATA.get(fname, {})
        meta_dict["feature_meta"][fname] = {
            "name_cn": fmeta.get("name_cn", FEATURE_CN_NAMES.get(fname, fname)),
            "family": fmeta.get("family", "baseline_20"),
            "tier": fmeta.get("tier", "Tier-1"),
            "lineage": fmeta.get("lineage", []),
        }

    # 产物目录统一携带租户 ID 前缀
    art_dir = profile.tmp_root / "artifacts" / profile.scoped_dir_name(run_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    cand_meta_path = art_dir / "model_meta.json"
    cand_meta_path.write_text(json.dumps(meta_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    golden_x = pd.concat([x_meta_final, x_dev_final.iloc[: max(0, 500 - len(x_meta_final))]], ignore_index=True)
    golden_y = np.concatenate([y_meta_final, y_dev_final[: max(0, 500 - len(y_meta_final))]])
    golden_probs = clf_final.predict_proba(golden_x)[:, 1]

    parity = verify_model_parity(
        meta_path=cand_meta_path,
        samples_df=golden_x,
        profile=profile,
        offline_probs=golden_probs,
        true_labels=golden_y,
    )

    added_features = [f for f in current_features if f not in NG_A_BASELINE_20_FEATURES]
    tier2_requirements = [
        {
            "feature": f,
            "family": MULTIDOMAIN_FEATURE_METADATA.get(f, {}).get("family", "unknown"),
            "tier": MULTIDOMAIN_FEATURE_METADATA.get(f, {}).get("tier", "Tier-2"),
            "lineage": MULTIDOMAIN_FEATURE_METADATA.get(f, {}).get("lineage", []),
        }
        for f in added_features
    ]

    # Cohort sliced evaluation (when domain_slices.parquet is present)
    sliced_evaluation: dict[str, Any] | None = None
    slices_file = dataset_dir / "domain_slices.parquet"
    if slices_file.exists():
        slice_raw = pd.read_parquet(slices_file)
        slice_frame_all = build_slice_frame(bundle.spine_df, slice_raw)
        # Evaluate on out-of-sample Meta-Val + last Dev validation fold
        eval_idx = splits.meta_val_df.index.union(va_last.index)
        x_eval_s, _ = build_fold_feature_matrices(bundle, eval_idx, eval_idx, current_features)
        p_eval_cand = clf_final.predict_proba(x_eval_s)[:, 1]
        p_eval_champ = score_champion_model(
            bundle.stateless_features_df.loc[eval_idx, NG_A_BASELINE_20_FEATURES],
            profile,
        )
        y_eval_s = bundle.spine_df.loc[eval_idx, label_col].to_numpy(dtype=np.int64)
        eval_dims = [d for d in ALL_13_SLICE_DIMS if d != "post_loan_rating"]
        sliced_evaluation = evaluate_by_slices(
            y_true=y_eval_s,
            y_prob_cand=p_eval_cand,
            slice_df=slice_frame_all.loc[eval_idx],
            slice_dims=eval_dims,
            y_prob_champ=p_eval_champ,
        )

    summary = {
        "passed": parity.passed,
        "run_id": run_id,
        "available_domains": bundle.available_domains,
        "stop_reason": stop_reason,
        "rounds_executed": len(round_logs),
        "champion_prod_mean_ks": round(champ_mean_ks, 5),
        "champion_prod_mean_auc": round(champ_mean_auc, 5),
        "baseline_20_mean_ks": round(baseline_mean_ks, 5),
        "baseline_20_mean_auc": round(baseline_mean_auc, 5),
        "final_dev_cv_mean_ks": round(cur_mean_ks, 5),
        "final_dev_cv_mean_auc": round(cur_mean_auc, 5),
        "total_ks_lift_vs_baseline": round(cur_mean_ks - baseline_mean_ks, 5),
        "meta_val_probe": meta_metrics,
        "kept_new_features": added_features,
        "tier2_requirements": tier2_requirements,
        "sliced_evaluation": sliced_evaluation,
        "parity": parity.to_dict(),
        "rounds": round_logs,
        "artifacts": {
            "model_meta_path": str(cand_meta_path),
            "eda_report_path": eda_report["report_path"],
            "oot_vault_path": str(splits.oot_vault_path),
        },
    }
    summary_path = art_dir / "loop_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["artifacts"]["loop_summary_path"] = str(summary_path)
    return summary
