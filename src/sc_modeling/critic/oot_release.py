"""Stage 5: Locked OOT one-shot evaluation and Release Bundle exporter."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import brier_score_loss

from features.ng_a_transforms import NG_A_BASELINE_20_FEATURES, apply_ng_a_features
from sc_modeling.config import CardProfile
from sc_modeling.critic.plot_diagnostics import _apply_frozen_woe_maps
from sc_modeling.gates.feature_quality import compute_psi
from sc_modeling.gates.keep_drop_oracle import compute_metrics, score_champion_model
from sc_modeling.gates.parity_gate import load_online_predictor_module, verify_model_parity
from sc_modeling.harness.trace_logger import check_release_trace_gate
from sc_modeling.loop.auto_fe_loop import _build_baseline_matrix, _load_domain_frames
from sc_modeling.loop.model_loop import _compute_ece, _load_loop_frame
from sc_modeling.monitor.baseline import build_monitor_baseline
from sc_modeling.primitives.recipe_engine import execute_recipe, load_recipe
from sc_modeling.release.bundle_exporter import export_production_bundle
from sc_modeling.release.version_naming import validate_model_version_name


def _resolve_release_feature_matrix(
    raw_df: pd.DataFrame,
    features: list[str],
    meta: dict[str, Any],
) -> pd.DataFrame:
    """解析单表发版特征矩阵：优先应用冻结 `woe_maps` 并直取已落盘数值列，缺失时再回退 `apply_ng_a_features`。"""
    work_df = raw_df.copy()
    missing = [f for f in features if f not in work_df.columns]

    # Step 1: 若模型包含折内 WoE 类别特征，优先使用已冻结的 woe_maps 离线编码
    if missing and meta.get("woe_maps"):
        woe_df = _apply_frozen_woe_maps(work_df, missing, meta["woe_maps"], recipe_path=None)
        for col in woe_df.columns:
            work_df[col] = woe_df[col]
        missing = [f for f in features if f not in work_df.columns]

    # Step 2: 若全部入模特征均已就绪，直接转换为 float64；否则按原有 CRC 逻辑补齐衍生列
    if not missing:
        return work_df[features].apply(pd.to_numeric, errors="coerce").astype("float64")

    extra_cands = [f for f in missing if f not in NG_A_BASELINE_20_FEATURES]
    nga_df = apply_ng_a_features(work_df, candidate_names=extra_cands)
    for col in nga_df.columns:
        if col not in work_df.columns:
            work_df[col] = nga_df[col]
    return work_df[features].apply(pd.to_numeric, errors="coerce").astype("float64")


def _evaluate_optional_oot_rules(
    base_oot_df: pd.DataFrame,
    x_oot: pd.DataFrame,
    y_oot: np.ndarray,
    p_oot: np.ndarray,
    profile: CardProfile,
    rules_path: Path | None,
    extra_oot_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None, dict[str, Any] | None]:
    """在同一次 Locked OOT 解封中执行可选规则书一次性验收，返回 `(rulebook_oot_dict, rule_parity_golden, rules_oot_summary)`。"""
    if rules_path is None:
        return None, None, None

    from sc_modeling.rules import RuleBook, evaluate_rulebook_on_oot

    resolved_rules = Path(rules_path).resolve()
    rulebook = RuleBook.load(resolved_rules)

    # Step 1: 合并原始 OOT 脊柱/域列与模型特征矩阵（不重名列全量保留，确保任意规则字段可命中）
    parts: list[pd.DataFrame] = [base_oot_df.reset_index(drop=True)]
    seen_cols = set(parts[0].columns)
    if extra_oot_df is not None:
        extra_reset = extra_oot_df.reset_index(drop=True)
        extra_cols = [c for c in extra_reset.columns if c not in seen_cols]
        if extra_cols:
            parts.append(extra_reset[extra_cols])
            seen_cols.update(extra_cols)
    x_reset = x_oot.reset_index(drop=True)
    x_extra_cols = [c for c in x_reset.columns if c not in seen_cols]
    if x_extra_cols:
        parts.append(x_reset[x_extra_cols])
    oot_eval_df = pd.concat(parts, axis=1)

    # Step 2: 在 Locked OOT 上一次性评估所有候选规则与联合漏斗，并构造规则金标准样本
    oot_rules_res = evaluate_rulebook_on_oot(oot_eval_df, y_oot, p_oot, rulebook, profile)
    rb_oot_obj = oot_rules_res.get("rulebook_oot")
    rulebook_oot_dict = rb_oot_obj.to_dict() if hasattr(rb_oot_obj, "to_dict") else rb_oot_obj
    rule_parity_golden = oot_rules_res.get("rule_parity_golden")

    # Step 3: 组装可 JSON 序列化摘要写入 release_report.json（优先复用 evaluate_rulebook_on_oot 精简摘要，避免重复嵌套与冗余对象）
    raw_summary = oot_rules_res.get("rules_oot_summary")
    if isinstance(raw_summary, dict):
        rules_oot_summary: dict[str, Any] = dict(raw_summary)
    else:
        rules_oot_summary = {
            k: (v.to_dict() if hasattr(v, "to_dict") else v)
            for k, v in oot_rules_res.items()
            if k not in ("rule_parity_golden", "rulebook_oot", "rulebook_oot_obj", "rules_oot_summary")
        }
    rules_oot_summary["rules_path"] = str(resolved_rules)
    if isinstance(rulebook_oot_dict, dict):
        rules_oot_summary["exported_rule_count"] = len(rulebook_oot_dict.get("rules", []))
    return rulebook_oot_dict, rule_parity_golden, rules_oot_summary


def release_on_locked_oot(
    df: pd.DataFrame,
    profile: CardProfile,
    meta_path: Path,
    version: str,
    publish_dir: Path | None = None,
    enforce_trace_gate: bool = True,
    trace_path: Path | None = None,
    rules_path: Path | None = None,
) -> dict[str, Any]:
    """Unlock Locked OOT once, evaluate Challenger vs Champion (and optional RuleBook), verify parity, and export bundle."""
    # 解封 OOT 与校验 Trace 之前先强制核验新模型版本命名规范，杜绝非法版本名流出
    naming_gate = validate_model_version_name(version=version, profile=profile)
    if not naming_gate["passed"]:
        raise ValueError(
            f"VERSION_NAMING_VIOLATION: {'; '.join(naming_gate['violations'])} (示例: {naming_gate['example']})"
        )

    # 解封 Locked OOT 前强制核验真实 CLI Trace 流程纪律
    if enforce_trace_gate:
        trace_gate = check_release_trace_gate(profile=profile, meta_path=meta_path, trace_path=trace_path)
        if not trace_gate["passed"]:
            raise PermissionError(f"TRACE_GATE_VIOLATION: {'; '.join(trace_gate['violations'])}")
    else:
        trace_gate = {"enforced": False, "overridden": True, "passed": True}

    vault_path = profile.tmp_root / "oot_vault" / f"{profile.card_id}_oot_indices.json"
    if not vault_path.exists():
        raise FileNotFoundError(f"OOT vault not found ({vault_path}). Run evaluate first.")

    vault = json.loads(vault_path.read_text(encoding="utf-8"))
    time_col = "anchor_time" if "anchor_time" in df.columns else str(profile.schema_contract["anchor_time_col"]).split(".")[-1]
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))

    sorted_df = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    # 优先使用 Locked OOT 保险库中登记的精确 order_id 集合，确保与 Dev 切分完全一致
    oot_ids = set(vault.get("oot_order_ids", []))
    if "order_id" in sorted_df.columns and oot_ids:
        oot_mask = sorted_df["order_id"].isin(oot_ids)
        dev_df = sorted_df[~oot_mask].copy().reset_index(drop=True)
        oot_df = sorted_df[oot_mask].copy().reset_index(drop=True)
    else:
        oot_start = int(vault["oot_row_start"])
        dev_df = sorted_df.iloc[:oot_start].copy()
        oot_df = sorted_df.iloc[oot_start:].copy()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    features = list(meta["features"])

    x_dev = _resolve_release_feature_matrix(dev_df, features, meta)
    x_oot = _resolve_release_feature_matrix(oot_df, features, meta)
    y_oot = oot_df[label_col].to_numpy(dtype=np.int64)

    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])
    x_mat = x_oot.to_numpy(dtype=np.float64)
    p_oot = np.array([pure_tree.predict_proba(x_mat[i])[0] for i in range(len(x_mat))], dtype=np.float64)
    if meta.get("target_polarity") == "good_is_1":
        p_oot = 1.0 - p_oot

    p_dev = np.array(
        [pure_tree.predict_proba(x_dev.to_numpy(dtype=np.float64)[i])[0] for i in range(min(500, len(x_dev)))],
        dtype=np.float64,
    )
    if meta.get("target_polarity") == "good_is_1":
        p_dev = 1.0 - p_dev

    if all(f in oot_df.columns for f in NG_A_BASELINE_20_FEATURES):
        p_champ_oot = score_champion_model(oot_df[NG_A_BASELINE_20_FEATURES], profile)
    else:
        p_champ_oot = score_champion_model(apply_ng_a_features(oot_df), profile)
    oot_metrics_cand = compute_metrics(y_oot, p_oot)
    oot_metrics_champ = compute_metrics(y_oot, p_champ_oot)
    score_psi = compute_psi(pd.Series(p_dev), pd.Series(p_oot))

    # Gate 5 parity verification on OOT slice
    parity = verify_model_parity(
        meta_path=meta_path,
        samples_df=x_oot,
        profile=profile,
        offline_probs=p_oot,
        true_labels=y_oot,
    )

    # Swap-Set summary at top-30% high-risk cutoff
    thr_champ = float(np.quantile(p_champ_oot, 0.70))
    thr_cand = float(np.quantile(p_oot, 0.70))
    champ_reject = p_champ_oot >= thr_champ
    cand_reject = p_oot >= thr_cand
    swap_in = (~cand_reject) & champ_reject
    swap_out = cand_reject & (~champ_reject)

    # 发布包目录统一携带租户 ID 前缀（如 t9_<version> / t8_9_200_<version>）
    release_dir = profile.tmp_root / "release" / profile.scoped_dir_name(version)
    release_dir.mkdir(parents=True, exist_ok=True)
    out_meta = dict(meta)
    out_meta["model_version"] = version
    (release_dir / "model_meta.json").write_text(
        json.dumps(out_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    golden_records = x_oot.iloc[: min(100, len(x_oot))].to_dict(orient="records")
    for idx, rec in enumerate(golden_records):
        rec["__expected_p_bad__"] = float(p_oot[idx])
    (release_dir / "parity_golden.json").write_text(
        json.dumps(golden_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "version": version,
        "card_id": profile.card_id,
        "oot_count": len(oot_df),
        "oot_metrics_challenger": oot_metrics_cand,
        "oot_metrics_champion": oot_metrics_champ,
        "oot_ks_lift_vs_champion": round(oot_metrics_cand["ks"] - oot_metrics_champ["ks"], 5),
        "oot_prob_psi": round(score_psi, 5),
        "swap_set": {
            "swap_in_count": int(swap_in.sum()),
            "swap_in_bad_rate": round(float(y_oot[swap_in].mean()), 4) if swap_in.any() else None,
            "swap_out_count": int(swap_out.sum()),
            "swap_out_bad_rate": round(float(y_oot[swap_out].mean()), 4) if swap_out.any() else None,
        },
        "parity_passed": parity.passed,
        "parity_details": parity.to_dict(),
        "version_naming_gate": naming_gate,
        "trace_gate": trace_gate,
        "release_dir": str(release_dir),
    }
    (release_dir / "release_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 可选在同一次 Locked OOT 解封中执行规则书一次性验收与联合漏斗评估
    rulebook_oot_dict, rule_parity_golden, rules_oot_summary = _evaluate_optional_oot_rules(
        base_oot_df=oot_df,
        x_oot=x_oot,
        y_oot=y_oot,
        p_oot=p_oot,
        profile=profile,
        rules_path=rules_path,
    )

    bundle_info = export_production_bundle(
        release_dir=release_dir,
        profile=profile,
        meta_path=release_dir / "model_meta.json",
        version=version,
        golden_records=golden_records,
        feature_names=features,
        feature_domain=meta.get("feature_domain"),
        canary_ratio=20,
        publish_dir=publish_dir,
        rulebook_oot=rulebook_oot_dict,
        rule_parity_golden=rule_parity_golden,
    )
    report.update(bundle_info)
    if rules_oot_summary is not None:
        report["rules_oot_summary"] = rules_oot_summary
    report["parity_passed"] = bool(parity.passed and bundle_info["online_transforms_parity"]["passed"])

    # 自动冻结并导出 monitor_baseline.json 供后续 T+1 / Vintage 监控同口径对比
    baseline_res = build_monitor_baseline(
        profile=profile,
        version=version,
        meta_path=release_dir / "model_meta.json",
        x_ref=x_oot,
        p_ref=p_oot,
        y_ref=y_oot,
        release_dir=release_dir,
        oot_summary={
            "oot_count": len(oot_df),
            "challenger": oot_metrics_cand,
            "champion": oot_metrics_champ,
            "ks_lift_vs_champion": report["oot_ks_lift_vs_champion"],
            "swap_set": report["swap_set"],
        },
    )
    report["monitor_baseline_path"] = baseline_res["baseline_path"]

    (release_dir / "release_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    if publish_dir is not None:
        publish_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("model_meta.json", "parity_golden.json", "release_report.json", "monitor_baseline.json"):
            shutil.copy2(release_dir / fname, publish_dir / fname)
        for opt_fname in ("rulebook_oot.json", "rule_parity_golden.json"):
            if (release_dir / opt_fname).exists():
                shutil.copy2(release_dir / opt_fname, publish_dir / opt_fname)

    return report


def release_multidomain_on_locked_oot(
    dataset_dir: Path,
    profile: CardProfile,
    meta_path: Path,
    version: str,
    recipe_path: Path | None = None,
    canary_ratio: int = 20,
    publish_dir: Path | None = None,
    enforce_trace_gate: bool = True,
    trace_path: Path | None = None,
    rules_path: Path | None = None,
) -> dict[str, Any]:
    """Unlock Locked OOT once for multi-domain auto-fe models (and optional RuleBook) and export full production bundle."""
    # 解封 OOT 与校验 Trace 之前先强制核验新模型版本命名规范，杜绝非法版本名流出
    naming_gate = validate_model_version_name(version=version, profile=profile)
    if not naming_gate["passed"]:
        raise ValueError(
            f"VERSION_NAMING_VIOLATION: {'; '.join(naming_gate['violations'])} (示例: {naming_gate['example']})"
        )

    # 解封 Locked OOT 前强制核验真实 CLI Trace 流程纪律
    if enforce_trace_gate:
        trace_gate = check_release_trace_gate(profile=profile, meta_path=meta_path, trace_path=trace_path)
        if not trace_gate["passed"]:
            raise PermissionError(f"TRACE_GATE_VIOLATION: {'; '.join(trace_gate['violations'])}")
    else:
        trace_gate = {"enforced": False, "overridden": True, "passed": True}

    vault_path = profile.tmp_root / "oot_vault" / f"{profile.card_id}_oot_indices.json"
    if not vault_path.exists():
        raise FileNotFoundError(f"OOT vault not found ({vault_path}). Run auto-fe first.")

    vault = json.loads(vault_path.read_text(encoding="utf-8"))
    default_recipe = profile.default_recipe_path or (
        profile.project_root
        / "features"
        / "recipes"
        / ("ng_full_lifecycle.yaml" if profile.country == "NG" else "ug_full_lifecycle.yaml")
    )
    resolved_recipe = (recipe_path or default_recipe).resolve()
    raw_recipe = yaml.safe_load(resolved_recipe.read_text(encoding="utf-8")) or {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    features = list(meta["features"])
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))

    # 区分声明式特征配方（含 numeric_features/woe_categorical_features，如 ug_a_prod_v1.yaml / ng_pre_fraud_v1.yaml）
    # 与自动特征衍生配方（含 domains/primitives 的 full_lifecycle 配方）
    uses_loop_transforms = (
        ("numeric_features" in raw_recipe)
        or ("woe_categorical_features" in raw_recipe)
        or (profile.card_id in ("ug_a_prod", "ng_pre_fraud", "ug_pre_fraud", "ug_a_order", "ng_t9_a_order", "ng_t9_b_adjust", "ng_t9_b_order", "ug_b_adjust", "ug_b_order", "ng_t9_c_collect", "ug_t89_90_91_c_collect"))
    )

    recipe_meta: dict[str, Any] = {}
    if uses_loop_transforms:
        combined_df, _ = _load_loop_frame(profile, dataset_dir=dataset_dir)
        time_col = (
            "anchor_time"
            if "anchor_time" in combined_df.columns
            else str(profile.schema_contract["anchor_time_col"]).split(".")[-1]
        )
        sorted_all = combined_df.sort_values([time_col, "order_id"], kind="mergesort").reset_index(drop=True)
        oot_ids = set(vault.get("oot_order_ids", []))
        if "order_id" in sorted_all.columns and oot_ids:
            oot_mask = sorted_all["order_id"].isin(oot_ids)
            dev_spine = sorted_all[~oot_mask].copy().reset_index(drop=True)
            oot_spine = sorted_all[oot_mask].copy().reset_index(drop=True)
        else:
            oot_start = int(vault["oot_row_start"])
            dev_spine = sorted_all.iloc[:oot_start].copy().reset_index(drop=True)
            oot_spine = sorted_all.iloc[oot_start:].copy().reset_index(drop=True)

        x_dev = _resolve_release_feature_matrix(dev_spine, features, meta)
        x_oot = _resolve_release_feature_matrix(oot_spine, features, meta)
        y_oot = oot_spine[label_col].to_numpy(dtype=np.int64)
    else:
        domain_frames = _load_domain_frames(dataset_dir)
        spine_df = domain_frames["spine"].copy()
        time_col = (
            "anchor_time"
            if "anchor_time" in spine_df.columns
            else str(profile.schema_contract["anchor_time_col"]).split(".")[-1]
        )
        sorted_spine = spine_df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
        oot_ids = set(vault.get("oot_order_ids", []))
        if "order_id" in sorted_spine.columns and oot_ids:
            oot_mask = sorted_spine["order_id"].isin(oot_ids)
            dev_spine = sorted_spine[~oot_mask].copy().reset_index(drop=True)
            oot_spine = sorted_spine[oot_mask].copy().reset_index(drop=True)
        else:
            oot_start = int(vault["oot_row_start"])
            dev_spine = sorted_spine.iloc[:oot_start].copy().reset_index(drop=True)
            oot_spine = sorted_spine.iloc[oot_start:].copy().reset_index(drop=True)

        recipe_spec = load_recipe(resolved_recipe)
        cand_df, recipe_meta = execute_recipe(recipe_spec, domain_frames, profile)
        base_df, _ = _build_baseline_matrix(domain_frames, cand_df, profile)
        merged_df = base_df.merge(
            cand_df[[c for c in cand_df.columns if c == "order_id" or c not in base_df.columns]],
            on="order_id",
            how="left",
        ).set_index("order_id")
        x_dev = merged_df.loc[dev_spine["order_id"].to_numpy(), features].apply(pd.to_numeric, errors="coerce")
        x_oot = merged_df.loc[oot_spine["order_id"].to_numpy(), features].apply(pd.to_numeric, errors="coerce")
        y_oot = oot_spine[label_col].to_numpy(dtype=np.int64)

    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])
    polarity = str(meta.get("target_polarity", profile.candidate_target_polarity))

    x_oot_mat = x_oot.to_numpy(dtype=np.float64)
    p_oot = np.array([pure_tree.predict_proba(x_oot_mat[i])[0] for i in range(len(x_oot_mat))], dtype=np.float64)
    if polarity == "good_is_1":
        p_oot = 1.0 - p_oot

    n_dev_probe = min(500, len(x_dev))
    x_dev_mat = x_dev.iloc[:n_dev_probe].to_numpy(dtype=np.float64)
    p_dev = np.array([pure_tree.predict_proba(x_dev_mat[i])[0] for i in range(n_dev_probe)], dtype=np.float64)
    if polarity == "good_is_1":
        p_dev = 1.0 - p_dev

    oot_metrics_cand = compute_metrics(y_oot, p_oot)
    score_psi = compute_psi(pd.Series(p_dev), pd.Series(p_oot))

    parity = verify_model_parity(
        meta_path=meta_path,
        samples_df=x_oot,
        profile=profile,
        offline_probs=p_oot,
        true_labels=y_oot,
    )

    # Safely evaluate Champion Swap-Set via champion_meta_path or historical domain_champion_scores.parquet
    champ_metrics: dict[str, Any] | None = None
    ks_lift: float | None = None
    swap_set: dict[str, Any] | None = None
    champ_status = "new_card_or_feature_set_upgraded"
    champ_scores_path = dataset_dir / "domain_champion_scores.parquet"
    if (not uses_loop_transforms) and profile.champion_meta_path.exists():
        champ_meta = json.loads(profile.champion_meta_path.read_text(encoding="utf-8"))
        champ_feats = list(champ_meta.get("features", []))
        if champ_feats and all(f in merged_df.columns for f in champ_feats):
            x_champ_oot = merged_df.loc[oot_spine["order_id"].to_numpy(), champ_feats]
            p_champ_oot = score_champion_model(x_champ_oot, profile)
            champ_metrics = compute_metrics(y_oot, p_champ_oot)
            ks_lift = round(oot_metrics_cand["ks"] - champ_metrics["ks"], 5)
            thr_c = float(np.quantile(p_champ_oot, 0.70))
            thr_n = float(np.quantile(p_oot, 0.70))
            swap_in = (~(p_oot >= thr_n)) & (p_champ_oot >= thr_c)
            swap_out = (p_oot >= thr_n) & (~(p_champ_oot >= thr_c))
            swap_set = {
                "swap_in_count": int(swap_in.sum()),
                "swap_in_bad_rate": round(float(y_oot[swap_in].mean()), 4) if swap_in.any() else None,
                "swap_out_count": int(swap_out.sum()),
                "swap_out_bad_rate": round(float(y_oot[swap_out].mean()), 4) if swap_out.any() else None,
            }
            champ_status = "compared"
    elif uses_loop_transforms and profile.champion_meta_path.exists():
        # 声明式特征配方（如 ng_t9_a_credit_v2）若在 modeling_table 中已落盘现役冠军全部基线列，
        # 则直接同源计算 Locked OOT 冠军指标与 Top-30% Swap-Set，并断言至少 1 列非全空以防静默输出常数分。
        champ_meta = json.loads(profile.champion_meta_path.read_text(encoding="utf-8"))
        champ_feats = list(champ_meta.get("features", []))
        if champ_feats and all(f in oot_spine.columns for f in champ_feats):
            non_empty_cnt = int(oot_spine[champ_feats].notna().any(axis=0).sum())
            if non_empty_cnt > 0:
                p_champ_oot = score_champion_model(oot_spine[champ_feats], profile)
                champ_metrics = compute_metrics(y_oot, p_champ_oot)
                ks_lift = round(oot_metrics_cand["ks"] - champ_metrics["ks"], 5)
                thr_c = float(np.quantile(p_champ_oot, 0.70))
                thr_n = float(np.quantile(p_oot, 0.70))
                swap_in = (~(p_oot >= thr_n)) & (p_champ_oot >= thr_c)
                swap_out = (p_oot >= thr_n) & (~(p_champ_oot >= thr_c))
                swap_set = {
                    "swap_in_count": int(swap_in.sum()),
                    "swap_in_bad_rate": round(float(y_oot[swap_in].mean()), 4) if swap_in.any() else None,
                    "swap_out_count": int(swap_out.sum()),
                    "swap_out_bad_rate": round(float(y_oot[swap_out].mean()), 4) if swap_out.any() else None,
                }
                champ_status = "compared"
    elif champ_scores_path.exists() and "order_id" in oot_spine.columns:
        champ_df = pd.read_parquet(champ_scores_path)
        oot_c = oot_spine[["order_id"]].merge(champ_df, on="order_id", how="left")
        if "champ_total_score" in oot_c.columns:
            c_raw = pd.to_numeric(oot_c["champ_total_score"], errors="coerce")
            valid_mask = (c_raw.fillna(-1.0) > 0.0).to_numpy()
            if int(valid_mask.sum()) >= 10:
                y_sub = y_oot[valid_mask]
                # 老分 total_score 为正分好客向，取负号对齐 bad_is_1 极性
                s_champ_sub = -c_raw.to_numpy(dtype=np.float64)[valid_mask]
                p_cand_sub = p_oot[valid_mask]
                champ_sub_m = compute_metrics(y_sub, s_champ_sub)
                cand_sub_m = compute_metrics(y_sub, p_cand_sub)
                champ_metrics = {
                    "covered_count": int(valid_mask.sum()),
                    "covered_rate": round(float(valid_mask.mean()), 4),
                    "uncovered_count": int((~valid_mask).sum()),
                    "champion_covered_ks": champ_sub_m["ks"],
                    "champion_covered_auc": champ_sub_m["auc"],
                    "challenger_covered_ks": cand_sub_m["ks"],
                    "challenger_covered_auc": cand_sub_m["auc"],
                    **champ_sub_m,
                }
                if (~valid_mask).sum() >= 20:
                    uncov_m = compute_metrics(y_oot[~valid_mask], p_oot[~valid_mask])
                    champ_metrics["challenger_uncovered_ks"] = uncov_m["ks"]
                    champ_metrics["challenger_uncovered_auc"] = uncov_m["auc"]
                    champ_metrics["challenger_uncovered_bad_rate"] = round(float(y_oot[~valid_mask].mean()), 4)
                ks_lift = round(cand_sub_m["ks"] - champ_sub_m["ks"], 5)
                thr_c = float(np.quantile(s_champ_sub, 0.70))
                thr_n = float(np.quantile(p_cand_sub, 0.70))
                swap_in = (~(p_cand_sub >= thr_n)) & (s_champ_sub >= thr_c)
                swap_out = (p_cand_sub >= thr_n) & (~(s_champ_sub >= thr_c))
                swap_set = {
                    "compared_subset": "champion_scored_orders",
                    "swap_in_count": int(swap_in.sum()),
                    "swap_in_bad_rate": round(float(y_sub[swap_in].mean()), 4) if swap_in.any() else None,
                    "swap_out_count": int(swap_out.sum()),
                    "swap_out_bad_rate": round(float(y_sub[swap_out].mean()), 4) if swap_out.any() else None,
                }
                champ_status = "compared_historical_scores"

    # 计算 OOT 多周期（FPD15/FPD7/FPD1）、分租户、分月与 Cutoff ROI 明细
    oot_multi_horizon: dict[str, Any] = {}
    for hz in ("fpd15", "fpd7", "fpd1"):
        if hz in oot_spine.columns and not oot_spine[hz].isna().any():
            y_hz = oot_spine[hz].to_numpy(dtype=np.int64)
            m_hz = compute_metrics(y_hz, p_oot)
            m_hz["bad_rate"] = round(float(y_hz.mean()), 4)
            m_hz["brier"] = round(float(brier_score_loss(y_hz, p_oot)), 5)
            m_hz["ece"] = round(float(_compute_ece(y_hz, p_oot)), 5)
            oot_multi_horizon[hz] = m_hz

    oot_tenant_slices: list[dict[str, Any]] = []
    if "tenant_id" in oot_spine.columns:
        for tid, grp in oot_spine.groupby("tenant_id", sort=True):
            idx_t = grp.index.to_numpy()
            if len(idx_t) >= 20:
                m_t = compute_metrics(y_oot[idx_t], p_oot[idx_t])
                oot_tenant_slices.append(
                    {
                        "tenant_id": int(tid),
                        "n": int(len(idx_t)),
                        "bad_rate": round(float(y_oot[idx_t].mean()), 4),
                        **m_t,
                    }
                )

    oot_monthly_slices: list[dict[str, Any]] = []
    ym_series = pd.to_datetime(oot_spine[time_col]).dt.strftime("%Y-%m")
    for ym, grp in oot_spine.groupby(ym_series, sort=True):
        idx_m = grp.index.to_numpy()
        if len(idx_m) >= 30:
            m_m = compute_metrics(y_oot[idx_m], p_oot[idx_m])
            oot_monthly_slices.append(
                {
                    "ym": str(ym),
                    "n": int(len(idx_m)),
                    "bad_rate": round(float(y_oot[idx_m].mean()), 4),
                    **m_m,
                }
            )

    oot_cutoff_roi: list[dict[str, Any]] = []
    base_bad = float(y_oot.mean()) if len(y_oot) else 0.0
    scaling = meta.get("score_scaling", profile.score_scaling)
    b_score = float(scaling.get("base_score", 600.0))
    b_pdo = float(scaling.get("pdo", 50.0))
    for rej_pct in (5, 10, 15, 20, 30, 40, 50):
        thr = float(np.percentile(p_oot, 100 - rej_pct))
        rej_mask = p_oot >= thr
        pass_mask = ~rej_mask
        rej_bad = float(y_oot[rej_mask].mean()) if rej_mask.any() else 0.0
        pass_bad = float(y_oot[pass_mask].mean()) if pass_mask.any() else 0.0
        p_clip = float(np.clip(thr, 1e-6, 1.0 - 1e-6))
        pdo_cut = float(np.clip(b_score - (b_pdo / np.log(2.0)) * np.log(p_clip / (1.0 - p_clip)), 300.0, 850.0))
        oot_cutoff_roi.append(
            {
                "reject_pct": rej_pct,
                "prob_threshold": round(thr, 5),
                "pdo_score_cutoff": round(pdo_cut, 1),
                "rejected_n": int(rej_mask.sum()),
                "rejected_bad_rate": round(rej_bad, 4),
                "approved_bad_rate": round(pass_bad, 4),
                "bad_rate_reduction_bps": round((base_bad - pass_bad) * 10000.0, 1),
                "recall_bad_pct": round(float(y_oot[rej_mask].sum() / max(y_oot.sum(), 1)) * 100.0, 2),
            }
        )

    # 对 UG 首贷前置反欺诈模型（ug_pre_fraud），按契约在 Dev 样本上分别校准 has_device=1/0 的 Top-5%/Top-15% 分组阈值
    # 并固化至 model_meta.json（严禁用 OOT 拟合阈值；OOT 仅用于验证分组命中与坏账率）
    grouped_thresholds_meta: dict[str, Any] | None = None
    oot_grouped_thresholds_eval: dict[str, Any] | None = None
    if profile.card_id == "ug_pre_fraud" and uses_loop_transforms and "d1_has_netease" in dev_spine.columns:
        x_dev_full_mat = x_dev.to_numpy(dtype=np.float64)
        p_dev_full = np.array(
            [pure_tree.predict_proba(x_dev_full_mat[i])[0] for i in range(len(x_dev_full_mat))],
            dtype=np.float64,
        )
        if polarity == "good_is_1":
            p_dev_full = 1.0 - p_dev_full
        dev_has_dev = (pd.to_numeric(dev_spine["d1_has_netease"], errors="coerce").fillna(0.0) == 1.0).to_numpy()
        oot_has_dev = (pd.to_numeric(oot_spine["d1_has_netease"], errors="coerce").fillna(0.0) == 1.0).to_numpy()

        def _prob_to_pdo(prob: float) -> float:
            pc = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
            return round(float(np.clip(b_score - (b_pdo / np.log(2.0)) * np.log(pc / (1.0 - pc)), 300.0, 850.0)), 1)

        grouped_thresholds_meta = {"group_col": "d1_has_netease", "calibrated_on": "dev_only"}
        oot_grouped_thresholds_eval = {}
        for g_key, d_mask, o_mask in (
            ("has_device_1", dev_has_dev, oot_has_dev),
            ("has_device_0", ~dev_has_dev, ~oot_has_dev),
        ):
            p_dg = p_dev_full[d_mask] if d_mask.any() else p_dev_full
            thr_top5 = float(np.percentile(p_dg, 95.0))
            thr_top15 = float(np.percentile(p_dg, 85.0))
            grouped_thresholds_meta[g_key] = {
                "dev_n": int(d_mask.sum()),
                "reject_top5_prob_threshold": round(thr_top5, 5),
                "reject_top5_pdo_cutoff": _prob_to_pdo(thr_top5),
                "gray_top15_prob_threshold": round(thr_top15, 5),
                "gray_top15_pdo_cutoff": _prob_to_pdo(thr_top15),
            }
            if o_mask.any():
                p_og = p_oot[o_mask]
                y_og = y_oot[o_mask]
                m5 = p_og >= thr_top5
                m15 = p_og >= thr_top15
                oot_grouped_thresholds_eval[g_key] = {
                    "oot_n": int(o_mask.sum()),
                    "oot_base_bad_rate": round(float(y_og.mean()), 4),
                    "reject_top5_hit_n": int(m5.sum()),
                    "reject_top5_hit_rate": round(float(m5.mean()), 4),
                    "reject_top5_bad_rate": round(float(y_og[m5].mean()), 4) if m5.any() else None,
                    "gray_top15_hit_n": int(m15.sum()),
                    "gray_top15_hit_rate": round(float(m15.mean()), 4),
                    "gray_top15_bad_rate": round(float(y_og[m15].mean()), 4) if m15.any() else None,
                }

    # 发布包目录统一携带租户 ID 前缀（如 t9_<version> / t8_9_200_<version>）
    release_dir = profile.tmp_root / "release" / profile.scoped_dir_name(version)
    release_dir.mkdir(parents=True, exist_ok=True)
    out_meta = dict(meta)
    out_meta["model_version"] = version
    if grouped_thresholds_meta is not None:
        out_meta["grouped_thresholds"] = grouped_thresholds_meta
    (release_dir / "model_meta.json").write_text(
        json.dumps(out_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    golden_records = x_oot.iloc[: min(100, len(x_oot))].to_dict(orient="records")
    for idx, rec in enumerate(golden_records):
        rec["__expected_p_bad__"] = float(p_oot[idx])
    (release_dir / "parity_golden.json").write_text(
        json.dumps(golden_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 可选在同一次 Locked OOT 解封中执行规则书一次性验收与联合漏斗评估
    extra_oot_frame = (
        merged_df.loc[oot_spine["order_id"].to_numpy()].reset_index(drop=True)
        if not uses_loop_transforms
        else None
    )
    rulebook_oot_dict, rule_parity_golden, rules_oot_summary = _evaluate_optional_oot_rules(
        base_oot_df=oot_spine,
        x_oot=x_oot,
        y_oot=y_oot,
        p_oot=p_oot,
        profile=profile,
        rules_path=rules_path,
        extra_oot_df=extra_oot_frame,
    )

    domain_map = meta.get("feature_domain") or recipe_meta.get("feature_domain")
    bundle_info = export_production_bundle(
        release_dir=release_dir,
        profile=profile,
        meta_path=release_dir / "model_meta.json",
        version=version,
        golden_records=golden_records,
        feature_names=features,
        feature_domain=domain_map,
        canary_ratio=canary_ratio,
        publish_dir=publish_dir,
        rulebook_oot=rulebook_oot_dict,
        rule_parity_golden=rule_parity_golden,
    )

    # 自动冻结并导出 monitor_baseline.json 供后续 T+1 / Vintage 监控同口径对比
    baseline_res = build_monitor_baseline(
        profile=profile,
        version=version,
        meta_path=release_dir / "model_meta.json",
        x_ref=x_oot,
        p_ref=p_oot,
        y_ref=y_oot,
        release_dir=release_dir,
        oot_summary={
            "oot_count": len(oot_spine),
            "challenger": oot_metrics_cand,
            "champion": champ_metrics,
            "ks_lift_vs_champion": ks_lift,
            "swap_set": swap_set,
        },
    )

    report = {
        "version": version,
        "card_id": profile.card_id,
        "country": profile.country,
        "anchor_type": profile.anchor_type,
        "oot_count": len(oot_spine),
        "oot_metrics_challenger": oot_metrics_cand,
        "champion_comparison": champ_status,
        "oot_metrics_champion": champ_metrics,
        "oot_ks_lift_vs_champion": ks_lift,
        "oot_prob_psi": round(score_psi, 5),
        "swap_set": swap_set,
        "oot_multi_horizon": oot_multi_horizon,
        "oot_tenant_slices": oot_tenant_slices,
        "oot_monthly_slices": oot_monthly_slices,
        "oot_cutoff_roi": oot_cutoff_roi,
        "parity_passed": bool(parity.passed and bundle_info["online_transforms_parity"]["passed"]),
        "parity_details": parity.to_dict(),
        "version_naming_gate": naming_gate,
        "trace_gate": trace_gate,
        "release_dir": str(release_dir),
        "monitor_baseline_path": baseline_res["baseline_path"],
        **bundle_info,
    }
    if rules_oot_summary is not None:
        report["rules_oot_summary"] = rules_oot_summary
    if oot_grouped_thresholds_eval is not None:
        report["oot_grouped_thresholds_eval"] = oot_grouped_thresholds_eval
    (release_dir / "release_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    if publish_dir is not None:
        publish_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("model_meta.json", "parity_golden.json", "release_report.json", "monitor_baseline.json"):
            shutil.copy2(release_dir / fname, publish_dir / fname)
        for opt_fname in ("rulebook_oot.json", "rule_parity_golden.json"):
            if (release_dir / opt_fname).exists():
                shutil.copy2(release_dir / opt_fname, publish_dir / opt_fname)

    return report
