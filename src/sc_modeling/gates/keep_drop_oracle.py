"""Gate 4: Time-series CV evaluation, Champion comparison, Keep/Drop oracle, and model export."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from features.ng_a_transforms import (
    FEATURE_CN_NAMES,
    NG_A_BASELINE_20_FEATURES,
    apply_ng_a_features,
)
from sc_modeling.config import CardProfile
from sc_modeling.gates.parity_gate import load_online_predictor_module

DEFAULT_LGB_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "max_depth": 4,
    "num_leaves": 12,
    "learning_rate": 0.05,
    "n_estimators": 80,
    "min_child_samples": 30,
    "subsample": 0.85,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.3,
    "reg_lambda": 5.0,
    "random_state": 42,
    "verbose": -1,
    "n_jobs": 1,
}


@dataclass
class TimeSplitBundle:
    """Strictly time-ordered Dev folds, Meta-Val, and Locked OOT indices."""

    dev_df: pd.DataFrame
    meta_val_df: pd.DataFrame
    oot_vault_path: Path
    folds: list[tuple[pd.DataFrame, pd.DataFrame]]


def compute_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute exact two-sample Kolmogorov-Smirnov (KS) statistic handling ties properly."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    return float(ks_2samp(pos, neg).statistic)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute KS, AUC, and positive rate."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5
    ks = compute_ks(y, p)
    return {
        "ks": round(ks, 5),
        "auc": round(auc, 5),
        "bad_rate": round(float(np.mean(y)), 5),
        "n": int(len(y)),
    }


def build_time_splits(
    df: pd.DataFrame,
    profile: CardProfile,
) -> TimeSplitBundle:
    """Split dataset chronologically into Dev (expanding time folds), Meta-Val, and Locked OOT."""
    contract = profile.schema_contract
    time_col = "anchor_time" if "anchor_time" in df.columns else str(contract["anchor_time_col"]).split(".")[-1]
    nat_col = profile.natural_person_col.split(".")[-1]
    if "natural_person_id" in df.columns:
        entity_col = "natural_person_id"
    elif "bvn_number" in df.columns:
        entity_col = "bvn_number"
    elif "nin_number" in df.columns:
        entity_col = "nin_number"
    elif nat_col in df.columns:
        entity_col = nat_col
    else:
        entity_col = str(contract["entity_id_col"]).split(".")[-1]

    sorted_df = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    n = len(sorted_df)
    cv_cfg = profile.cv_protocol
    oot_ratio = float(cv_cfg.get("oot_ratio", 0.15))
    meta_ratio = float(cv_cfg.get("meta_val_ratio", 0.10))
    n_folds = int(cv_cfg.get("n_time_folds", 3))

    oot_start = int(n * (1.0 - oot_ratio))
    meta_start = int(n * (1.0 - oot_ratio - meta_ratio))

    dev_raw = sorted_df.iloc[:meta_start].copy()
    meta_raw = sorted_df.iloc[meta_start:oot_start].copy()
    oot_raw = sorted_df.iloc[oot_start:].copy()

    # Persist Locked OOT indices in isolated vault; Dev/Maker flows never read OOT rows
    vault_dir = profile.tmp_root / "oot_vault"
    vault_dir.mkdir(parents=True, exist_ok=True)
    vault_path = vault_dir / f"{profile.card_id}_oot_indices.json"
    oot_ids = (
        oot_raw["order_id"].tolist()
        if "order_id" in oot_raw.columns
        else oot_raw.index.tolist()
    )
    vault_payload = {
        "card_id": profile.card_id,
        "oot_row_start": oot_start,
        "oot_row_end": n,
        "oot_count": len(oot_raw),
        "oot_min_time": str(oot_raw[time_col].min()),
        "oot_max_time": str(oot_raw[time_col].max()),
        "oot_order_ids": oot_ids,
    }
    vault_path.write_text(json.dumps(vault_payload, indent=2), encoding="utf-8")

    # B 卡老客天然跨时间折重复借款，通过 cv_protocol.enforce_entity_isolation 控制是否按自然人跨折剔除（默认 True 保 A 卡零变化）
    enforce_entity_iso = bool(cv_cfg.get("enforce_entity_isolation", True))

    # Enforce entity isolation between Dev and Meta-Val when configured
    if enforce_entity_iso:
        dev_entities = set(dev_raw[entity_col].dropna().astype(str))
        meta_val_df = meta_raw[~meta_raw[entity_col].dropna().astype(str).isin(dev_entities)].copy()
        if len(meta_val_df) == 0:
            meta_val_df = meta_raw.copy()
    else:
        meta_val_df = meta_raw.copy()

    # Expanding time folds within Dev
    # Minimum initial train chunk is 40% of Dev, followed by n_folds equal validation slices
    init_train_end = max(100, int(len(dev_raw) * 0.40))
    remaining = len(dev_raw) - init_train_end
    fold_size = max(50, remaining // n_folds)

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for f_idx in range(n_folds):
        tr_end = init_train_end + f_idx * fold_size
        va_end = len(dev_raw) if f_idx == n_folds - 1 else min(len(dev_raw), tr_end + fold_size)
        tr_slice = dev_raw.iloc[:tr_end].copy()
        va_slice = dev_raw.iloc[tr_end:va_end].copy()
        tr_max_t = pd.to_datetime(tr_slice[time_col]).max()
        va_slice = va_slice[pd.to_datetime(va_slice[time_col]) > tr_max_t].copy()
        if enforce_entity_iso:
            tr_ents = set(tr_slice[entity_col].dropna().astype(str))
            va_slice = va_slice[~va_slice[entity_col].astype(str).isin(tr_ents)].copy()
        if len(tr_slice) >= 50 and len(va_slice) >= 20:
            folds.append((tr_slice, va_slice))

    return TimeSplitBundle(
        dev_df=dev_raw,
        meta_val_df=meta_val_df,
        oot_vault_path=vault_path,
        folds=folds,
    )


def score_champion_model(
    df_features: pd.DataFrame,
    profile: CardProfile,
) -> np.ndarray:
    """Evaluate champion model (`a_ng_modelv2`) returning P(bad) in [0, 1]."""
    meta = json.loads(profile.champion_meta_path.read_text(encoding="utf-8"))
    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])

    feat_cols = list(meta["features"])
    x_mat = df_features[feat_cols].to_numpy(dtype=np.float64)
    polarity = str(meta.get("target_polarity", profile.champion_target_polarity))

    probs_bad = np.zeros(len(x_mat), dtype=np.float64)
    for i in range(len(x_mat)):
        p_raw, _, _ = pure_tree.predict_proba(x_mat[i])
        probs_bad[i] = float(1.0 - p_raw) if polarity == "good_is_1" else float(p_raw)
    return probs_bad


def _eval_lgb_folds(
    folds: list[tuple[pd.DataFrame, pd.DataFrame]],
    feature_cols: list[str],
    candidate_names: list[str],
    label_col: str,
    monotone_constraints: list[int] | None = None,
) -> tuple[list[dict[str, float]], np.ndarray, np.ndarray]:
    fold_metrics: list[dict[str, float]] = []
    oof_y: list[np.ndarray] = []
    oof_p: list[np.ndarray] = []

    params = dict(DEFAULT_LGB_PARAMS)
    if monotone_constraints is not None:
        params["monotone_constraints"] = monotone_constraints

    for tr_raw, va_raw in folds:
        x_tr = apply_ng_a_features(tr_raw, candidate_names=candidate_names)[feature_cols]
        y_tr = tr_raw[label_col].to_numpy(dtype=np.int64)
        x_va = apply_ng_a_features(va_raw, candidate_names=candidate_names)[feature_cols]
        y_va = va_raw[label_col].to_numpy(dtype=np.int64)

        clf = lgb.LGBMClassifier(**params)
        clf.fit(x_tr, y_tr)
        p_va = clf.predict_proba(x_va)[:, 1]
        fold_metrics.append(compute_metrics(y_va, p_va))
        oof_y.append(y_va)
        oof_p.append(p_va)

    return fold_metrics, np.concatenate(oof_y), np.concatenate(oof_p)


def build_model_meta_dict(
    clf: lgb.LGBMClassifier,
    feature_names: list[str],
    version: str,
    profile: CardProfile,
    monotone_constraints: list[int] | None = None,
) -> dict[str, Any]:
    """Build a `scorecard-ng`-compatible `model_meta.json` payload with `bad_is_1` polarity."""
    scaling = profile.score_scaling
    base_score = float(scaling.get("base_score", 600))
    pdo = float(scaling.get("pdo", 50))
    cutoffs = list(scaling.get("cutoffs", [0.18, 0.23, 0.30, 0.36, 0.42]))
    factor = pdo / np.log(2.0)
    score_cutoffs = [round(base_score - factor * float(np.log(p / (1.0 - p))), 1) for p in cutoffs]

    feature_meta = {
        f: {"name_cn": FEATURE_CN_NAMES.get(f, f)}
        for f in feature_names
    }
    tree_dump = clf.booster_.dump_model()

    return {
        "model_name": f"{profile.card_id} LightGBM Scorecard ({version})",
        "model_version": version,
        "tenant_id": profile.raw.get("tenant_ids", [9])[0],
        "algorithm": "LightGBM",
        "target_polarity": profile.candidate_target_polarity,
        "features_count": len(feature_names),
        "features": list(feature_names),
        "feature_meta": feature_meta,
        "monotone_constraints": monotone_constraints or [0] * len(feature_names),
        "hyperparameters": dict(DEFAULT_LGB_PARAMS),
        "score_scaling": {
            "method": "PDO_Formula",
            "base_score": int(base_score),
            "pdo": int(pdo),
            "formula": "Score = 600 - (50 / ln(2)) * ln(P_bad / (1 - P_bad))",
            "score_min": int(scaling.get("score_min", 300)),
            "score_max": int(scaling.get("score_max", 850)),
        },
        "cutoffs": cutoffs,
        "score_cutoffs": score_cutoffs,
        "tree_structure_dump": tree_dump,
    }


def append_experiment_ledger(
    profile: CardProfile,
    record: dict[str, Any],
) -> Path:
    """Append a structured experiment record to `runs/<card_id>_ledger.jsonl`."""
    runs_dir = profile.runs_root
    runs_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = runs_dir / f"{profile.card_id}_experiment_ledger.jsonl"
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return ledger_path


def evaluate_round(
    df: pd.DataFrame,
    profile: CardProfile,
    candidate_names: list[str] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run Gate 4 Time-CV evaluation, compare against Champion & Baseline, and decide KEEP/DROP."""
    run_id = run_id or f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))
    candidates = list(candidate_names or [])

    max_cands = int(profile.stop_conditions.get("max_candidates_per_round", 3))
    if len(candidates) > max_cands:
        raise ValueError(f"Too many candidates in one round ({len(candidates)} > {max_cands})")

    splits = build_time_splits(df, profile)

    # 1. Production Champion (`a_ng_modelv2`) on same validation slices
    champ_oof_y: list[np.ndarray] = []
    champ_oof_p: list[np.ndarray] = []
    champ_folds: list[dict[str, float]] = []
    for _, va_raw in splits.folds:
        va_feat = apply_ng_a_features(va_raw)
        p_champ = score_champion_model(va_feat, profile)
        y_va = va_raw[label_col].to_numpy(dtype=np.int64)
        champ_folds.append(compute_metrics(y_va, p_champ))
        champ_oof_y.append(y_va)
        champ_oof_p.append(p_champ)

    champ_mean_ks = float(np.mean([m["ks"] for m in champ_folds]))
    champ_mean_auc = float(np.mean([m["auc"] for m in champ_folds]))

    # 2. Retrained Baseline-20 LightGBM
    base_folds, _, _ = _eval_lgb_folds(
        splits.folds,
        feature_cols=NG_A_BASELINE_20_FEATURES,
        candidate_names=[],
        label_col=label_col,
    )
    base_mean_ks = float(np.mean([m["ks"] for m in base_folds]))
    base_mean_auc = float(np.mean([m["auc"] for m in base_folds]))

    # 3. Challenger (Baseline-20 + candidates)
    challenger_cols = list(NG_A_BASELINE_20_FEATURES) + candidates
    cand_folds, _, _ = _eval_lgb_folds(
        splits.folds,
        feature_cols=challenger_cols,
        candidate_names=candidates,
        label_col=label_col,
    )
    cand_mean_ks = float(np.mean([m["ks"] for m in cand_folds]))
    cand_mean_auc = float(np.mean([m["auc"] for m in cand_folds]))

    fold_deltas_ks = [c["ks"] - b["ks"] for c, b in zip(cand_folds, base_folds, strict=True)]
    delta_ks = cand_mean_ks - base_mean_ks
    delta_auc = cand_mean_auc - base_mean_auc
    positive_folds = sum(1 for d in fold_deltas_ks if d > 0)
    max_drop = min(fold_deltas_ks) if fold_deltas_ks else 0.0

    cv_cfg = profile.cv_protocol
    if not candidates:
        decision = "BASELINE"
    else:
        ok = (
            delta_ks >= float(cv_cfg.get("delta_ks_threshold", 0.003))
            and delta_auc >= float(cv_cfg.get("delta_auc_threshold", 0.001))
            and positive_folds >= int(cv_cfg.get("min_positive_folds", 2))
            and max_drop >= -float(cv_cfg.get("max_single_fold_drop", 0.005))
        )
        decision = "KEEP" if ok else "DROP"

    # Train candidate artifact on full Dev set and persist to ./tmp/artifacts/<run_id>/
    active_cols = challenger_cols if decision in ("KEEP", "BASELINE") else list(NG_A_BASELINE_20_FEATURES)
    active_cands = candidates if decision in ("KEEP", "BASELINE") else []
    x_dev = apply_ng_a_features(splits.dev_df, candidate_names=active_cands)[active_cols]
    y_dev = splits.dev_df[label_col].to_numpy(dtype=np.int64)

    clf = lgb.LGBMClassifier(**DEFAULT_LGB_PARAMS)
    clf.fit(x_dev, y_dev)

    x_meta = apply_ng_a_features(splits.meta_val_df, candidate_names=active_cands)[active_cols]
    y_meta = splits.meta_val_df[label_col].to_numpy(dtype=np.int64)
    p_meta = clf.predict_proba(x_meta)[:, 1]
    meta_metrics = compute_metrics(y_meta, p_meta)

    # 产物目录统一携带租户 ID 前缀
    art_dir = profile.tmp_root / "artifacts" / profile.scoped_dir_name(run_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    meta_dict = build_model_meta_dict(
        clf=clf,
        feature_names=active_cols,
        version=f"a_ng_cand_{run_id}",
        profile=profile,
    )
    cand_meta_path = art_dir / "model_meta.json"
    cand_meta_path.write_text(json.dumps(meta_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save offline parity golden samples (first 500 Dev+Meta rows)
    golden_df = pd.concat([x_meta, x_dev.iloc[: max(0, 500 - len(x_meta))]], ignore_index=True)
    golden_labels = np.concatenate([y_meta, y_dev[: max(0, 500 - len(y_meta))]])
    golden_probs = clf.predict_proba(golden_df)[:, 1]
    golden_path = art_dir / "parity_golden.parquet"
    golden_out = golden_df.copy()
    golden_out["__offline_p_bad__"] = golden_probs
    golden_out["__label_bad__"] = golden_labels
    golden_out.to_parquet(golden_path, index=False)

    result = {
        "run_id": run_id,
        "card_id": profile.card_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "candidates": candidates,
        "decision": decision,
        "champion_prod": {
            "version": profile.raw["champion"]["version"],
            "mean_ks": round(champ_mean_ks, 5),
            "mean_auc": round(champ_mean_auc, 5),
            "folds": champ_folds,
        },
        "baseline_20_lgb": {
            "mean_ks": round(base_mean_ks, 5),
            "mean_auc": round(base_mean_auc, 5),
            "folds": base_folds,
        },
        "challenger": {
            "features_count": len(challenger_cols),
            "mean_ks": round(cand_mean_ks, 5),
            "mean_auc": round(cand_mean_auc, 5),
            "delta_ks": round(delta_ks, 5),
            "delta_auc": round(delta_auc, 5),
            "positive_folds": positive_folds,
            "min_fold_delta_ks": round(max_drop, 5),
            "folds": cand_folds,
        },
        "meta_val_probe": meta_metrics,
        "artifacts": {
            "model_meta_path": str(cand_meta_path),
            "golden_path": str(golden_path),
            "oot_vault_path": str(splits.oot_vault_path),
        },
    }
    ledger_path = append_experiment_ledger(profile, result)
    result["ledger_path"] = str(ledger_path)
    return result
