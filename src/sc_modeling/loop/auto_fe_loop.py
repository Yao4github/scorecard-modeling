"""Full-lifecycle declarative auto-FE loop with dual-track Conditional Lift & SHAP backward pruning."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from sc_modeling.config import CardProfile
from sc_modeling.gates.feature_quality import compute_iv
from sc_modeling.gates.keep_drop_oracle import (
    DEFAULT_LGB_PARAMS,
    append_experiment_ledger,
    build_model_meta_dict,
    build_time_splits,
    compute_ks,
    compute_metrics,
)
from sc_modeling.gates.leakage_sentinel import run_gate2_checks
from sc_modeling.gates.parity_gate import verify_model_parity
from sc_modeling.primitives.recipe_engine import execute_recipe, load_recipe
from sc_modeling.slicing.cohort_slicer import assert_no_slice_only_leakage


def _load_domain_frames(dataset_dir: Path) -> dict[str, pd.DataFrame]:
    """Load `spine.parquet` and all `domain_*.parquet` files from `dataset_dir`."""
    spine_path = dataset_dir / "spine.parquet"
    if not spine_path.exists():
        raise FileNotFoundError(f"spine.parquet not found in {dataset_dir}")

    frames: dict[str, pd.DataFrame] = {"spine": pd.read_parquet(spine_path)}
    for pq in sorted(dataset_dir.glob("domain_*.parquet")):
        dom_key = pq.stem.removeprefix("domain_")
        frames[dom_key] = pd.read_parquet(pq)
    return frames


def _build_baseline_matrix(
    domain_frames: dict[str, pd.DataFrame],
    cand_df: pd.DataFrame,
    profile: CardProfile,
) -> tuple[pd.DataFrame, list[str]]:
    """Build country-consistent baseline feature frame anchored on `spine.order_id`."""
    spine = domain_frames["spine"]
    base = pd.DataFrame({"order_id": spine["order_id"].to_numpy()})

    if profile.country == "NG" and "crc" in domain_frames:
        crc = domain_frames["crc"].drop_duplicates(subset=["order_id"])
        crc_cols = [
            c
            for c in [
                "credit_usage_rate",
                "max_of_days_in_arrears_cal",
                "one_month_recent_inquiries",
                "six_month_recent_inquiries",
                "total_amount_overdue",
                "total_credit_limit",
                "performing_facilities_ratio",
            ]
            if c in crc.columns
        ]
        if crc_cols:
            base = base.merge(crc[["order_id", *crc_cols]], on="order_id", how="left")
            return base, crc_cols

    # Fallback baseline (e.g. UG without CRC): first two numeric attribution anchors
    attr_cols = [
        c
        for c in cand_df.columns
        if c != "order_id" and (c.startswith("ug_attr_") or c.startswith("attr_"))
    ][:2]
    if attr_cols:
        base = base.merge(cand_df[["order_id", *attr_cols]], on="order_id", how="left")
        return base, attr_cols

    first_two = [c for c in cand_df.columns if c != "order_id"][:2]
    base = base.merge(cand_df[["order_id", *first_two]], on="order_id", how="left")
    return base, first_two


def _slice_domain_frames(
    domain_frames: dict[str, pd.DataFrame],
    order_ids: np.ndarray,
) -> dict[str, pd.DataFrame]:
    id_set = set(order_ids.tolist())
    sliced: dict[str, pd.DataFrame] = {}
    for k, df in domain_frames.items():
        if "order_id" in df.columns:
            sliced[k] = df[df["order_id"].isin(id_set)].copy()
        else:
            sliced[k] = df.copy()
    return sliced


def _eval_fold_predictions(
    folds: list[tuple[pd.DataFrame, pd.DataFrame]],
    feature_matrix: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
) -> tuple[list[dict[str, float]], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Train LightGBM on Dev folds and return fold metrics + OOF validation arrays."""
    feat_indexed = feature_matrix.set_index("order_id")
    fold_metrics: list[dict[str, float]] = []
    val_ys: list[np.ndarray] = []
    val_ps: list[np.ndarray] = []
    val_ids: list[np.ndarray] = []

    for tr_raw, va_raw in folds:
        tr_ids = tr_raw["order_id"].to_numpy()
        va_ids = va_raw["order_id"].to_numpy()
        x_tr = feat_indexed.loc[tr_ids, feature_cols].apply(pd.to_numeric, errors="coerce")
        y_tr = tr_raw[label_col].to_numpy(dtype=np.int64)
        x_va = feat_indexed.loc[va_ids, feature_cols].apply(pd.to_numeric, errors="coerce")
        y_va = va_raw[label_col].to_numpy(dtype=np.int64)

        clf = lgb.LGBMClassifier(**DEFAULT_LGB_PARAMS)
        clf.fit(x_tr, y_tr)
        p_va = clf.predict_proba(x_va)[:, 1]

        fold_metrics.append(compute_metrics(y_va, p_va))
        val_ys.append(y_va)
        val_ps.append(p_va)
        val_ids.append(va_ids)

    return fold_metrics, val_ys, val_ps, val_ids


def prune_features_by_shap(
    folds: list[tuple[pd.DataFrame, pd.DataFrame]],
    feature_matrix: pd.DataFrame,
    candidate_features: list[str],
    label_col: str,
    max_final_features: int = 35,
    max_ks_drop: float = 0.004,
) -> dict[str, Any]:
    """Compute Dev-fold LightGBM TreeSHAP importance and backward-prune weak tail features."""
    current = list(dict.fromkeys(candidate_features))
    feat_indexed = feature_matrix.set_index("order_id")

    init_metrics, _, _, _ = _eval_fold_predictions(folds, feature_matrix, current, label_col)
    best_ks = float(np.mean([m["ks"] for m in init_metrics]))

    # Rank features via mean(|SHAP|) across validation folds (exclude last bias term)
    shap_accum = np.zeros(len(current), dtype=np.float64)
    for tr_raw, va_raw in folds:
        x_tr = feat_indexed.loc[tr_raw["order_id"].to_numpy(), current].apply(pd.to_numeric, errors="coerce")
        y_tr = tr_raw[label_col].to_numpy(dtype=np.int64)
        x_va = feat_indexed.loc[va_raw["order_id"].to_numpy(), current].apply(pd.to_numeric, errors="coerce")
        clf = lgb.LGBMClassifier(**DEFAULT_LGB_PARAMS)
        clf.fit(x_tr, y_tr)
        contribs = np.asarray(clf.predict_proba(x_va, pred_contrib=True), dtype=np.float64)
        shap_accum += np.mean(np.abs(contribs[:, : len(current)]), axis=0)

    shap_scores = {col: float(val / max(1, len(folds))) for col, val in zip(current, shap_accum, strict=True)}
    ranked = sorted(current, key=lambda c: shap_scores[c], reverse=True)

    pruned_features: list[str] = []
    if len(ranked) > max_final_features:
        # Try keeping top max_final_features first; restore gradually if KS drops beyond tolerance
        kept = list(ranked[:max_final_features])
        dropped_pool = list(ranked[max_final_features:])
        m_trim, _, _, _ = _eval_fold_predictions(folds, feature_matrix, kept, label_col)
        trim_ks = float(np.mean([m["ks"] for m in m_trim]))
        if trim_ks >= best_ks - max_ks_drop:
            current = kept
            pruned_features = dropped_pool
        else:
            # Backward step-by-step pruning from weakest SHAP
            working = list(ranked)
            while len(working) > max_final_features:
                worst = working[-1]
                trial = working[:-1]
                m_trial, _, _, _ = _eval_fold_predictions(folds, feature_matrix, trial, label_col)
                trial_ks = float(np.mean([m["ks"] for m in m_trial]))
                if trial_ks >= best_ks - max_ks_drop:
                    working = trial
                    pruned_features.append(worst)
                else:
                    break
            current = working
    else:
        # Even if <= max_final_features, prune near-zero SHAP features (< 1e-4) that don't hurt KS
        near_zero = [c for c in reversed(ranked) if shap_scores[c] < 1e-4]
        working = list(ranked)
        for col in near_zero:
            if len(working) <= 5:
                break
            trial = [c for c in working if c != col]
            m_trial, _, _, _ = _eval_fold_predictions(folds, feature_matrix, trial, label_col)
            trial_ks = float(np.mean([m["ks"] for m in m_trial]))
            if trial_ks >= best_ks - 0.001:
                working = trial
                pruned_features.append(col)
        current = working

    final_metrics, _, _, _ = _eval_fold_predictions(folds, feature_matrix, current, label_col)
    final_ks = float(np.mean([m["ks"] for m in final_metrics]))
    final_auc = float(np.mean([m["auc"] for m in final_metrics]))
    top_shap = [
        {"feature": f, "mean_abs_shap": round(shap_scores[f], 6)}
        for f in ranked[:15]
    ]
    return {
        "initial_count": len(ranked),
        "final_count": len(current),
        "final_features": current,
        "pruned_features": pruned_features,
        "initial_cv_ks": round(best_ks, 5),
        "final_cv_ks": round(final_ks, 5),
        "final_cv_auc": round(final_auc, 5),
        "top_shap": top_shap,
    }


def run_auto_fe_loop(
    dataset_dir: Path,
    profile: CardProfile,
    recipe_path: Path | None = None,
    max_final_features: int = 35,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run Gate 2 Sentinel + Domain-wise Dual-Track Gate 4 + SHAP Pruning + Gate 5 Parity."""
    run_id = run_id or f"autofe_{profile.card_id}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    default_recipe = profile.default_recipe_path or (
        profile.project_root
        / "features"
        / "recipes"
        / ("ng_full_lifecycle.yaml" if profile.country == "NG" else "ug_full_lifecycle.yaml")
    )
    resolved_recipe = (recipe_path or default_recipe).resolve()
    recipe_spec = load_recipe(resolved_recipe)

    domain_frames = _load_domain_frames(dataset_dir)
    spine_df = domain_frames["spine"].copy()
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))

    cand_df, recipe_meta = execute_recipe(recipe_spec, domain_frames, profile)
    base_df, baseline_cols = _build_baseline_matrix(domain_frames, cand_df, profile)

    merged_df = base_df.merge(
        cand_df[[c for c in cand_df.columns if c == "order_id" or c not in base_df.columns]],
        on="order_id",
        how="left",
    )

    splits = build_time_splits(spine_df, profile)
    nat_col = profile.natural_person_col.split(".")[-1]
    entity_col = (
        "natural_person_id"
        if "natural_person_id" in spine_df.columns
        else ("bvn_number" if "bvn_number" in spine_df.columns else ("nin_number" if "nin_number" in spine_df.columns else nat_col))
    )

    # Gate 2 Sentinel: verify primitive transforms over split folds produce zero cross-fold leakage
    last_tr, last_va = splits.folds[-1]

    def _fold_recipe_pipeline(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        tr_doms = _slice_domain_frames(domain_frames, tr["order_id"].to_numpy())
        tr_doms["spine"] = tr
        va_doms = _slice_domain_frames(domain_frames, va["order_id"].to_numpy())
        va_doms["spine"] = va
        tr_out, _ = execute_recipe(recipe_spec, tr_doms, profile)
        va_out, _ = execute_recipe(recipe_spec, va_doms, profile)
        feat_cols = [c for c in tr_out.columns if c != "order_id"]
        return tr_out[feat_cols], va_out[feat_cols]

    gate2 = run_gate2_checks(last_tr, last_va, "anchor_time", entity_col, _fold_recipe_pipeline)

    # Baseline Time-CV metrics
    base_metrics, base_ys, base_ps, _ = _eval_fold_predictions(
        splits.folds, merged_df, baseline_cols, label_col
    )
    base_ks = float(np.mean([m["ks"] for m in base_metrics]))
    base_auc = float(np.mean([m["auc"] for m in base_metrics]))

    # Group candidate features by domain in execution order
    feature_domain: dict[str, str] = dict(recipe_meta["feature_domain"])
    ordered_domains = list(dict.fromkeys(feature_domain.values()))
    cv_cfg = profile.cv_protocol
    sparse_cfg = profile.sparse_conditional_gates

    current_cols = list(baseline_cols)
    cur_metrics = base_metrics
    cur_ks = base_ks
    cur_auc = base_auc
    cur_ps = base_ps

    domain_decisions: list[dict[str, Any]] = []
    kept_domains: list[str] = []

    for dom in ordered_domains:
        dom_cols = [c for c, d in feature_domain.items() if d == dom and c not in current_cols]
        if not dom_cols:
            continue

        trial_cols = current_cols + dom_cols
        cand_metrics, cand_ys, cand_ps, cand_ids = _eval_fold_predictions(
            splits.folds, merged_df, trial_cols, label_col
        )
        cand_ks = float(np.mean([m["ks"] for m in cand_metrics]))
        cand_auc = float(np.mean([m["auc"] for m in cand_metrics]))
        fold_deltas = [c["ks"] - b["ks"] for c, b in zip(cand_metrics, cur_metrics, strict=True)]
        delta_ks = cand_ks - cur_ks
        delta_auc = cand_auc - cur_auc
        pos_folds = sum(1 for d in fold_deltas if d > 0)
        min_fold_delta = min(fold_deltas) if fold_deltas else 0.0

        std_ok = (
            delta_ks >= float(cv_cfg.get("delta_ks_threshold", 0.003))
            and delta_auc >= float(cv_cfg.get("delta_auc_threshold", 0.001))
            and pos_folds >= int(cv_cfg.get("min_positive_folds", 2))
            and min_fold_delta >= -float(cv_cfg.get("max_single_fold_drop", 0.005))
        )

        verdict = "KEEP" if std_ok else "DROP"
        cond_info: dict[str, Any] | None = None

        # Dual-track Conditional Lift for sparse domains (e.g. NG Mono Open Banking)
        if not std_ok and dom in sparse_cfg:
            sc = sparse_cfg[dom]
            hit_col = str(sc["hit_indicator_col"])
            min_hit = int(sc.get("min_hit_support", 50))
            min_cond_dks = float(sc.get("min_conditional_delta_ks", 0.005))
            if hit_col in merged_df.columns:
                hit_map = merged_df.set_index("order_id")[hit_col]
                cond_deltas: list[float] = []
                total_hits = 0
                for y_arr, p_base_arr, p_cand_arr, id_arr in zip(
                    cand_ys, cur_ps, cand_ps, cand_ids, strict=True
                ):
                    hits = (hit_map.loc[id_arr].to_numpy(dtype=np.float64) == 1.0)
                    n_h = int(hits.sum())
                    total_hits += n_h
                    if n_h >= 20 and len(np.unique(y_arr[hits])) > 1:
                        ks_b = compute_ks(y_arr[hits], p_base_arr[hits])
                        ks_c = compute_ks(y_arr[hits], p_cand_arr[hits])
                        cond_deltas.append(ks_c - ks_b)
                cond_mean_dks = float(np.mean(cond_deltas)) if cond_deltas else 0.0
                cond_pos = sum(1 for d in cond_deltas if d > 0)
                cond_ok = (
                    total_hits >= min_hit
                    and cond_mean_dks >= min_cond_dks
                    and cond_pos >= int(cv_cfg.get("min_positive_folds", 2))
                )
                cond_info = {
                    "hit_indicator": hit_col,
                    "oof_hit_support": total_hits,
                    "conditional_delta_ks": round(cond_mean_dks, 5),
                    "conditional_positive_folds": cond_pos,
                }
                if cond_ok:
                    verdict = "KEEP_CONDITIONAL"

        if verdict in ("KEEP", "KEEP_CONDITIONAL"):
            current_cols = trial_cols
            cur_metrics = cand_metrics
            cur_ks = cand_ks
            cur_auc = cand_auc
            cur_ps = cand_ps
            kept_domains.append(dom)

        domain_decisions.append(
            {
                "domain": dom,
                "candidate_count": len(dom_cols),
                "verdict": verdict,
                "delta_ks": round(delta_ks, 5),
                "delta_auc": round(delta_auc, 5),
                "positive_folds": pos_folds,
                "conditional_gate": cond_info,
            }
        )

    assert_no_slice_only_leakage(current_cols, profile)
    shap_report = prune_features_by_shap(
        splits.folds,
        merged_df,
        current_cols,
        label_col=label_col,
        max_final_features=max_final_features,
    )
    final_features = list(shap_report["final_features"])

    # Compute final IV ranking on Dev rows
    feat_indexed = merged_df.set_index("order_id")
    dev_ids = splits.dev_df["order_id"].to_numpy()
    x_dev = feat_indexed.loc[dev_ids, final_features].apply(pd.to_numeric, errors="coerce")
    y_dev = splits.dev_df[label_col].to_numpy(dtype=np.int64)
    iv_summary = {
        col: round(compute_iv(x_dev[col], pd.Series(y_dev, index=x_dev.index)), 4)
        for col in final_features[:12]
    }

    final_clf = lgb.LGBMClassifier(**DEFAULT_LGB_PARAMS)
    final_clf.fit(x_dev, y_dev)

    # 产物目录统一携带租户 ID 前缀
    art_dir = profile.tmp_root / "artifacts" / profile.scoped_dir_name(run_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    meta_dict = build_model_meta_dict(
        clf=final_clf,
        feature_names=final_features,
        version=f"{profile.card_id}_autofe_{run_id}",
        profile=profile,
    )
    meta_dict["card_id"] = profile.card_id
    meta_dict["country"] = profile.country
    meta_dict["anchor_type"] = profile.anchor_type
    meta_dict["routing_scene"] = profile.routing_scene
    meta_dict["feature_domain"] = {
        f: feature_domain.get(f, "crc" if profile.country == "NG" and "crc" in domain_frames else "baseline")
        for f in final_features
    }
    meta_path = art_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    # Gate 5 Parity Verification
    meta_ids = splits.meta_val_df["order_id"].to_numpy()
    x_meta = feat_indexed.loc[meta_ids, final_features].apply(pd.to_numeric, errors="coerce")
    y_meta = splits.meta_val_df[label_col].to_numpy(dtype=np.int64)
    p_meta = final_clf.predict_proba(x_meta)[:, 1]
    parity_res = verify_model_parity(
        meta_path=meta_path,
        samples_df=x_meta.iloc[:200],
        profile=profile,
        offline_probs=p_meta[:200],
        true_labels=y_meta[:200],
    )

    summary = {
        "passed": bool(gate2.passed and parity_res.passed and len(kept_domains) > 0),
        "run_id": run_id,
        "card_id": profile.card_id,
        "country": profile.country,
        "anchor_type": profile.anchor_type,
        "recipe_id": recipe_meta["recipe_id"],
        "steps_skipped_by_anchor": recipe_meta["steps_skipped_by_anchor"],
        "gate2_sentinel": gate2.to_dict(),
        "baseline": {"features_count": len(baseline_cols), "cv_ks": round(base_ks, 5), "cv_auc": round(base_auc, 5)},
        "domain_decisions": domain_decisions,
        "kept_domains": kept_domains,
        "shap_pruning": shap_report,
        "top_dev_iv": iv_summary,
        "gate5_parity": parity_res.to_dict(),
        "model_meta_path": str(meta_path),
    }
    report_path = art_dir / "auto_fe_summary.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(report_path)
    append_experiment_ledger(profile, summary)
    return summary
