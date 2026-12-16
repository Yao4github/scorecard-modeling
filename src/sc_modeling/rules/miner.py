"""通用三轨规则挖掘（严格 Dev-Only）与 Locked OOT 一次性验收模块（`sc_modeling.rules.miner`）。

职责边界与防泄漏设计：
1. `run_rule_mining`（严格 Dev-Only）：
   - 物理剔除 OOT 样本（优先按 `tmp/oot_vault/<card_id>_oot_indices.json` 的 `oot_order_ids` 或 `oot_row_start`
     剔除；若无保险库则按 `cv_protocol.oot_ratio` 剔除尾部样本），全程保证 `oot_accessed = False`；
   - 优先复用 `meta_path.parent / "oos_eval_preds.parquet"` 的 OOF 预测分，缺失时通过
     `PurePythonTreePredictor` 与冻结 `woe_maps` 计算 Dev 预测风险概率 `p_dev`；
   - 支持三轨挖掘：
     - Track A（拒绝规则 `HARD_REJECT`）：1D 极端分箱 + 受限浅树（`max_depth <= 2`），同时覆盖整体高危子群与评分卡放行池残差黑洞；
     - Track B（灰区捞回 `GRAY_RESCUE`）：在非拒样本/灰区上挖掘低坏账稳定子群（默认 `keep_downstream_bureau=True`）；
     - Track C（外部候选合并 `--candidates-in`）：加载手工/专家声明式 JSON 候选并统一走 3 折时间一致性校验 + 贪心 Jaccard 去重；
   - 统一执行 `audit_rulebook()` 与 `evaluate_joint_funnel()`，落盘 `rulebook_dev.json` 与 `rule_mine_report.json`。
2. `evaluate_rulebook_on_oot`（供 `release-oot` 一次性解封调用）：
   - 在 Locked OOT 上逐条复算命中与坏账率/Lift，按 `rule_mining_config` 裁决 `PASS / CONDITIONAL / REJECT`；
   - 导出过滤后的 `rulebook_oot`（保留 `PASS` 与 `CONDITIONAL`）、联合漏斗 `joint_funnel` 与金标准 `rule_parity_golden`。
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from sc_modeling.config import CardProfile
from sc_modeling.critic.plot_diagnostics import _apply_frozen_woe_maps
from sc_modeling.gates.parity_gate import load_online_predictor_module
from sc_modeling.loop.model_loop import _load_loop_frame
from sc_modeling.rules.audit import audit_rulebook
from sc_modeling.rules.evaluator import (
    build_rule_parity_golden,
    evaluate_rule_mask,
    evaluate_rulebook,
)
from sc_modeling.rules.funnel import evaluate_joint_funnel
from sc_modeling.rules.schema import ConditionClause, RuleBook, RuleSpec

# 自动挖掘时绝不进入候选特征池的元数据与评估标签列（含 fpd30/y_fpd30 及 spine 元数据）
_META_EXCLUDE_COLS: frozenset[str] = frozenset(
    {
        "order_id",
        "user_id",
        "tenant_id",
        "product_id",
        "bvn_number",
        "bvn_no",
        "nin_number",
        "nin",
        "natural_person_id",
        "anchor_time",
        "anchor_month",
        "due_date",
        "first_must_refund_time",
        "loan_time",
        "order_create_time",
        "credit_attempt_cnt",
        "apply_actual_loan_amount",
        "apply_bank_id",
        "label_bad",
        "spine_label_bad",
        "fpd1",
        "fpd7",
        "fpd15",
        "fpd30",
        "y_fpd1",
        "y_fpd7",
        "y_fpd15",
        "y_fpd30",
        "overdue_days",
        "overdue_interest",
        "refund_amount",
        "last_refund_time",
        "scorecard_p_bad",
        "p_bad",
        "oof_p_bad",
        "pred_prob",
    }
)


def _resolve_time_and_label_cols(df: pd.DataFrame, profile: CardProfile) -> tuple[str | None, str]:
    """解析时间列与二分类主标签列。"""
    contract = profile.schema_contract
    time_candidates = [
        "anchor_time",
        str(contract.get("anchor_time_col", "")).split(".")[-1],
    ]
    time_col = next((c for c in time_candidates if c and c in df.columns), None)

    label_col = str(contract.get("label_col", "label_bad"))
    if label_col not in df.columns:
        for alt in ("label_bad", "fpd15", "fpd7"):
            if alt in df.columns:
                label_col = alt
                break
    if label_col not in df.columns:
        raise KeyError(f"数据集中未找到标签列 {label_col!r}")
    return time_col, label_col


def _split_dev_only(
    df: pd.DataFrame,
    profile: CardProfile,
    time_col: str | None,
) -> tuple[pd.DataFrame, int]:
    """严格物理剔除 Locked OOT 样本，仅返回 `(dev_df, oot_excluded_count)`。"""
    work = df.copy()
    if time_col is not None and time_col in work.columns:
        work = work.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    else:
        work = work.reset_index(drop=True)

    vault_path = profile.tmp_root / "oot_vault" / f"{profile.card_id}_oot_indices.json"
    if vault_path.exists():
        vault = json.loads(vault_path.read_text(encoding="utf-8"))
        oot_ids = set(vault.get("oot_order_ids", []))
        if "order_id" in work.columns and oot_ids:
            # 统一类型比对（兼容 int / str）
            oot_id_strs = {str(x) for x in oot_ids}
            is_oot = work["order_id"].astype(str).isin(oot_id_strs)
            dev_df = work.loc[~is_oot].copy().reset_index(drop=True)
            return dev_df, int(is_oot.sum())
        if "oot_row_start" in vault:
            oot_start = max(0, min(len(work), int(vault["oot_row_start"])))
            dev_df = work.iloc[:oot_start].copy().reset_index(drop=True)
            return dev_df, len(work) - oot_start

    # 无 OOT 保险库时按 cv_protocol.oot_ratio 剔除时间尾部样本
    oot_ratio = float(profile.cv_protocol.get("oot_ratio", 0.15))
    oot_start = max(1, int(len(work) * (1.0 - oot_ratio)))
    dev_df = work.iloc[:oot_start].copy().reset_index(drop=True)
    return dev_df, len(work) - oot_start


def _score_dev_frame(
    dev_df: pd.DataFrame,
    profile: CardProfile,
    meta_path: Path,
    recipe_path: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """获取 Dev 样本的风险概率 `p_bad`（优先复用 `oos_eval_preds.parquet`，否则现算 `PurePythonTreePredictor`）。"""
    resolved_meta = Path(meta_path).resolve()
    meta = json.loads(resolved_meta.read_text(encoding="utf-8"))

    # Step 1: 若同目录存在 oos_eval_preds.parquet 且按 order_id 高度覆盖 dev_df，优先复用 OOF 预测分
    oos_path = resolved_meta.parent / "oos_eval_preds.parquet"
    if oos_path.exists() and "order_id" in dev_df.columns:
        try:
            oos_df = pd.read_parquet(oos_path)
            prob_col = next(
                (c for c in ("p_bad", "oof_p_bad", "pred_prob", "scorecard_p_bad") if c in oos_df.columns),
                None,
            )
            if prob_col is not None and "order_id" in oos_df.columns:
                dedup = oos_df.drop_duplicates(subset=["order_id"], keep="last")
                prob_map = dict(zip(dedup["order_id"].astype(str), dedup[prob_col], strict=False))
                mapped = dev_df["order_id"].astype(str).map(prob_map)
                if float(mapped.notna().mean()) >= 0.90:
                    vals = pd.to_numeric(mapped, errors="coerce").to_numpy(dtype=np.float64)
                    med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.5
                    return np.where(np.isfinite(vals), vals, med), meta
        except Exception:
            pass

    # Step 2: 否则用 PurePythonTreePredictor 现场推理（兼容冻结 woe_maps）
    features = list(meta["features"])
    work_df = dev_df.copy()
    missing = [f for f in features if f not in work_df.columns]
    if missing and meta.get("woe_maps"):
        woe_df = _apply_frozen_woe_maps(
            work_df, missing, meta["woe_maps"], recipe_path=recipe_path or profile.default_recipe_path
        )
        for c in woe_df.columns:
            work_df[c] = woe_df[c]

    mat = np.full((len(work_df), len(features)), np.nan, dtype=np.float64)
    for j, f in enumerate(features):
        if f in work_df.columns:
            mat[:, j] = pd.to_numeric(work_df[f], errors="coerce").to_numpy(dtype=np.float64)

    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])
    probs = np.array([float(pure_tree.predict_proba(mat[i])[0]) for i in range(len(mat))], dtype=np.float64)
    if meta.get("target_polarity") == "good_is_1":
        probs = 1.0 - probs
    return probs, meta


def _build_lineage_lookup(meta: dict[str, Any], profile: CardProfile) -> dict[str, tuple[str, ...]]:
    """从 `model_meta.json` 与已知变换字典收集特征名 -> `<表名>.<字段名>` 血缘映射。"""
    lookup: dict[str, tuple[str, ...]] = {}
    feat_meta = meta.get("feature_meta") or {}
    if isinstance(feat_meta, dict):
        for fname, info in feat_meta.items():
            if not isinstance(info, dict):
                continue
            raw_lin = str(info.get("lineage") or "").strip()
            cols = tuple(
                part.strip()
                for part in raw_lin.split(",")
                if "." in part.strip() and len(part.strip().split(".")) == 2
            )
            if cols:
                lookup[str(fname)] = cols

    # 按国别与卡种补充对应特征血缘字典（严格国别隔离：UG 卡种严禁回退加载 NG BVN 血缘字典）
    if profile.card_id == "ug_pre_fraud":
        try:
            from features.ug_pre_fraud_transforms import FEATURE_LINEAGE as UG_PF_LINEAGE

            for fname, raw_lin in UG_PF_LINEAGE.items():
                if fname in lookup:
                    continue
                cols = tuple(
                    part.strip()
                    for part in str(raw_lin).split(",")
                    if "." in part.strip() and len(part.strip().split(".")) == 2
                )
                if cols:
                    lookup[str(fname)] = cols
        except Exception:
            pass
    elif profile.card_id == "ug_a_order":
        try:
            from features.ug_a_order_transforms import FEATURE_LINEAGE as UG_A_ORDER_LINEAGE

            for fname, raw_lin in UG_A_ORDER_LINEAGE.items():
                if fname in lookup:
                    continue
                cols = tuple(
                    part.strip()
                    for part in str(raw_lin).split(",")
                    if "." in part.strip() and len(part.strip().split(".")) == 2
                )
                if cols:
                    lookup[str(fname)] = cols
        except Exception:
            pass
    elif profile.card_id == "ng_t9_c_collect":
        try:
            from features.ng_t9_c_collect_transforms import FEATURE_LINEAGE as NG_C_COLLECT_LINEAGE

            for fname, raw_lin in NG_C_COLLECT_LINEAGE.items():
                if fname in lookup:
                    continue
                cols = tuple(
                    part.strip()
                    for part in str(raw_lin).split(",")
                    if "." in part.strip() and len(part.strip().split(".")) == 2
                )
                if cols:
                    lookup[str(fname)] = cols
        except Exception:
            pass
    elif profile.card_id == "ug_t89_90_91_c_collect":
        try:
            from features.ug_t89_90_91_c_collect_transforms import FEATURE_LINEAGE as UG_C_COLLECT_LINEAGE

            for fname, raw_lin in UG_C_COLLECT_LINEAGE.items():
                if fname in lookup:
                    continue
                cols = tuple(
                    part.strip()
                    for part in str(raw_lin).split(",")
                    if "." in part.strip() and len(part.strip().split(".")) == 2
                )
                if cols:
                    lookup[str(fname)] = cols
        except Exception:
            pass
    elif profile.country.upper() == "NG":
        try:
            from features.ng_pre_fraud_transforms import FEATURE_LINEAGE as PF_LINEAGE

            for fname, raw_lin in PF_LINEAGE.items():
                if fname in lookup:
                    continue
                cols = tuple(
                    part.strip()
                    for part in str(raw_lin).split(",")
                    if "." in part.strip() and len(part.strip().split(".")) == 2
                )
                if cols:
                    lookup[str(fname)] = cols
        except Exception:
            pass

    return lookup


def _resolve_source_columns(
    features: tuple[str, ...],
    lineage_lookup: dict[str, tuple[str, ...]],
    profile: CardProfile,
) -> tuple[str, ...]:
    """将规则条件特征列表解析为合规 `<表名>.<字段名>` 元组。"""
    fallback_table = sorted(profile.allowed_tables)[0] if profile.allowed_tables else "order_apply"
    cols: list[str] = []
    for feat in features:
        if feat in lineage_lookup:
            for tc in lineage_lookup[feat]:
                if tc not in cols:
                    cols.append(tc)
        elif "." in feat and len(feat.split(".")) == 2:
            if feat not in cols:
                cols.append(feat)
        else:
            mapped = f"{fallback_table}.{feat}"
            if mapped not in cols:
                cols.append(mapped)
    return tuple(cols)


def _infer_tier(
    features: tuple[str, ...],
    model_features: set[str],
) -> str:
    """根据规则依赖特征是否全部落在现役模型特征集，保守标注 `Tier-1A` 或 `Tier-1B`。"""
    if features and all(f in model_features for f in features):
        return "Tier-1A"
    return "Tier-1B"


def _compute_rule_dev_stats(
    y: np.ndarray,
    p_bad: np.ndarray,
    mask: np.ndarray,
    fold_bounds: list[tuple[int, int]],
    rule_type: str,
) -> dict[str, Any]:
    """计算单条候选规则在 Dev 全量、3 个时间折及放行/灰区边际上的确定性统计指标。"""
    n = len(y)
    base_bad = float(np.mean(y)) if n > 0 else 0.0
    n_hit = int(np.sum(mask))
    hit_rate = n_hit / float(n) if n > 0 else 0.0
    bad_rate = float(np.mean(y[mask])) if n_hit > 0 else 0.0
    lift = (bad_rate / base_bad) if (n_hit > 0 and base_bad > 0.0) else 1.0

    # 3 个时间折方向一致性统计
    consistent_folds = 0
    active_folds = 0
    fold_lifts: list[float] = []
    for lo, hi in fold_bounds:
        f_y = y[lo:hi]
        f_m = mask[lo:hi]
        f_base = float(np.mean(f_y)) if len(f_y) > 0 else 0.0
        fn = int(np.sum(f_m))
        if fn >= 5 and f_base > 0.0:
            active_folds += 1
            fl = float(np.mean(f_y[f_m])) / f_base
            fold_lifts.append(round(fl, 4))
            if rule_type == "HARD_REJECT" and fl > 1.05:
                consistent_folds += 1
            elif rule_type != "HARD_REJECT" and fl < 0.95:
                consistent_folds += 1

    # 边际残差表现（拒绝规则看 Pass80 放行池边际；捞回规则看 Top25% 高风险灰区边际）
    q80 = float(np.quantile(p_bad, 0.80)) if n > 0 else 0.5
    q75 = float(np.quantile(p_bad, 0.75)) if n > 0 else 0.5
    if rule_type == "HARD_REJECT":
        marg_mask = mask & (p_bad < q80)
    else:
        marg_mask = mask & (p_bad >= q75)
    marg_n = int(np.sum(marg_mask))
    marg_bad = round(float(np.mean(y[marg_mask])), 5) if marg_n > 0 else None

    return {
        "n_hit": n_hit,
        "hit_rate": round(hit_rate, 5),
        "bad_rate": round(bad_rate, 5),
        "lift": round(lift, 4),
        "active_folds": active_folds,
        "consistent_folds": consistent_folds,
        "fold_lifts": fold_lifts,
        "marginal_n": marg_n,
        "marginal_bad_rate": marg_bad,
    }


def _jaccard_bool(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个布尔掩码的 Jaccard 相似度。"""
    union = int(np.sum(a | b))
    if union == 0:
        return 0.0
    return float(np.sum(a & b)) / float(union)


def _extract_tree_candidates(
    dev_df: pd.DataFrame,
    feat_cols: list[str],
    y: np.ndarray,
    fit_mask: np.ndarray,
    max_depth: int,
    min_samples_leaf: int,
    rule_type: str,
) -> list[tuple[ConditionClause, ...]]:
    """拟合受限浅树并提取满足方向条件的高纯度叶节点规则条件元组。"""
    if len(feat_cols) == 0 or int(np.sum(fit_mask)) < max(2 * min_samples_leaf, 40):
        return []
    sub_y = y[fit_mask]
    if len(np.unique(sub_y)) <= 1:
        return []

    x_sub = dev_df.loc[fit_mask, feat_cols].apply(pd.to_numeric, errors="coerce")
    meds = x_sub.median().fillna(0.0)
    x_filled = x_sub.fillna(meds)

    clf = DecisionTreeClassifier(
        max_depth=max(1, min(int(max_depth), 3)),
        min_samples_leaf=max(10, int(min_samples_leaf)),
        random_state=42,
    )
    clf.fit(x_filled, sub_y)
    tree = clf.tree_
    base_bad = float(np.mean(sub_y))
    candidates: list[tuple[ConditionClause, ...]] = []

    def _walk(node: int, clauses: list[ConditionClause]) -> None:
        if tree.children_left[node] == -1:
            if not clauses:
                return
            vals = tree.value[node][0]
            tot = float(np.sum(vals))
            if tot <= 0.0:
                return
            bad_rate = float(vals[1] / tot) if len(vals) > 1 else 0.0
            if rule_type == "HARD_REJECT" and bad_rate > base_bad * 1.10:
                candidates.append(tuple(clauses))
            elif rule_type != "HARD_REJECT" and bad_rate < base_bad * 0.90:
                candidates.append(tuple(clauses))
            return

        feat_idx = int(tree.feature[node])
        if feat_idx < 0 or feat_idx >= len(feat_cols):
            return
        fname = feat_cols[feat_idx]
        thr = round(float(tree.threshold[node]), 6)
        _walk(int(tree.children_left[node]), clauses + [ConditionClause(fname, "le", thr)])
        _walk(int(tree.children_right[node]), clauses + [ConditionClause(fname, "gt", thr)])

    _walk(0, [])
    return candidates


def _load_external_candidates(candidates_in: Path) -> list[RuleSpec]:
    """加载 `--candidates-in` JSON（支持完整 `RuleBook` 格式或纯 `list[dict]` 规则列表）。"""
    raw = json.loads(Path(candidates_in).resolve().read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "rules" in raw:
        return [RuleSpec.from_dict(item) for item in raw["rules"]]
    if isinstance(raw, list):
        return [RuleSpec.from_dict(item) for item in raw]
    raise ValueError(f"无法解析外部候选规则文件 {candidates_in}：期望包含 'rules' 的字典或规则列表")


def _select_clean_numeric_features(df: pd.DataFrame, profile: CardProfile) -> list[str]:
    """筛选可用于自动规则挖掘的安全数值特征列（严禁触碰禁字段与贷后列）。"""
    forbidden_short = {
        c.split(".")[-1]
        for c in (
            profile.forbidden_feature_columns
            | set(profile.pit_rules.get("anchor_forbidden_columns", []))
            | profile.slice_only_forbidden_in_features
        )
    } | set(_META_EXCLUDE_COLS)

    out: list[str] = []
    for col in df.columns:
        c_str = str(col)
        if c_str in forbidden_short or c_str.startswith(("upd_", "cat_")):
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().mean() < 0.20 or s.nunique(dropna=True) < 2:
            continue
        out.append(c_str)
    return out


def run_rule_mining(
    profile: CardProfile,
    meta_path: Path,
    *,
    dataset_path: Path | None = None,
    dataset_dir: Path | None = None,
    recipe_path: Path | None = None,
    mode: str = "both",
    candidates_in: Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """在严格 Dev-Only 样本上执行三轨规则挖掘、去重、覆盖率断崖/Fail-Closed 审计与联合漏斗评估。"""
    if mode not in ("both", "reject", "rescue"):
        raise ValueError(f"非法 mode={mode!r}，仅支持 'both' / 'reject' / 'rescue'")

    cfg = profile.rule_mining_config
    reject_min_lift = float(cfg["reject_min_lift"])
    rescue_max_lift = float(cfg["rescue_max_lift"])
    min_dev_hits = int(cfg["min_dev_hits"])
    min_hit_rate = float(cfg["min_hit_rate"])
    max_hit_rate = float(cfg["max_hit_rate"])
    max_conds = int(cfg["max_conditions_per_rule"])
    max_jacc = float(cfg["max_jaccard_overlap"])

    # Step 1: 加载数据集并物理剔除 Locked OOT 样本（绝不触碰 OOT 评估）
    if dataset_dir is not None:
        df_all, _ = _load_loop_frame(profile, dataset_dir=Path(dataset_dir).resolve())
    elif dataset_path is not None:
        ds_p = Path(dataset_path).resolve()
        df_all = pd.read_parquet(ds_p) if ds_p.suffix == ".parquet" else pd.read_csv(ds_p)
    elif profile.default_multidomain_dir.exists() and (profile.default_multidomain_dir / "spine.parquet").exists():
        df_all, _ = _load_loop_frame(profile, dataset_dir=profile.default_multidomain_dir)
    else:
        ds_p = profile.default_dataset_path
        df_all = pd.read_parquet(ds_p) if ds_p.suffix == ".parquet" else pd.read_csv(ds_p)

    time_col, label_col = _resolve_time_and_label_cols(df_all, profile)
    dev_df, oot_excluded_count = _split_dev_only(df_all, profile, time_col)
    y_dev = pd.to_numeric(dev_df[label_col], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    n_dev = len(dev_df)

    # Step 2: 现役评分卡 Dev 预测分与血缘映射
    p_dev, meta = _score_dev_frame(dev_df, profile, meta_path=meta_path, recipe_path=recipe_path)
    model_features = set(str(f) for f in meta.get("features", []))
    lineage_lookup = _build_lineage_lookup(meta, profile)
    cand_features = _select_clean_numeric_features(dev_df, profile)

    # 3 折时间切分边界（用于验证规则跨期方向一致性）
    f1 = n_dev // 3
    f2 = (2 * n_dev) // 3
    fold_bounds = [(0, f1), (f1, f2), (f2, n_dev)]
    eff_min_hits = min(min_dev_hits, max(10, int(n_dev * min_hit_rate)))

    raw_reject_pool: list[tuple[RuleSpec, np.ndarray, bool]] = []
    raw_rescue_pool: list[tuple[RuleSpec, np.ndarray, bool]] = []
    seen_signatures: set[tuple[str, tuple[tuple[str, str, Any], ...]]] = set()

    def _register_auto_candidate(
        rule_type: str,
        clauses: tuple[ConditionClause, ...],
        prefix: str,
        rationale: str,
    ) -> None:
        if len(clauses) == 0 or len(clauses) > max_conds:
            return
        sig = (rule_type, tuple((c.feature, c.op, c.value) for c in clauses))
        if sig in seen_signatures:
            return
        seen_signatures.add(sig)

        dep_feats = tuple(dict.fromkeys(c.feature for c in clauses))
        spec = RuleSpec(
            rule_id=f"{prefix}_{len(seen_signatures):03d}",
            name=" & ".join(f"{c.feature} {c.op} {c.value}" for c in clauses),
            rule_type=rule_type,
            tier=_infer_tier(dep_feats, model_features),
            conditions=clauses,
            source_columns=_resolve_source_columns(dep_feats, lineage_lookup, profile),
            fail_closed=True,
            keep_downstream_bureau=True,
            status="DEV_CANDIDATE",
            rationale=rationale,
        )
        m = evaluate_rule_mask(dev_df, spec)
        stats = _compute_rule_dev_stats(y_dev, p_dev, m, fold_bounds, rule_type)
        n_hit = int(stats["n_hit"])
        hr = float(stats["hit_rate"])
        lift = float(stats["lift"])
        min_consistent = 2 if stats["active_folds"] >= 2 else stats["active_folds"]

        if n_hit < eff_min_hits or hr < min_hit_rate:
            return
        if rule_type == "HARD_REJECT":
            if hr > max_hit_rate or lift < reject_min_lift:
                return
            if stats["consistent_folds"] < min_consistent:
                return
            spec.dev_metrics = stats
            raw_reject_pool.append((spec, m, False))
        else:
            if hr > max_hit_rate * 2.5 or lift > rescue_max_lift:
                return
            if stats["consistent_folds"] < min_consistent:
                return
            spec.dev_metrics = stats
            raw_rescue_pool.append((spec, m, False))

    # Step 3A: Track A — 自动挖掘拒绝规则（1D 极端分箱 + 全量/放行池浅树）
    if mode in ("both", "reject") and len(cand_features) > 0:
        for feat in cand_features:
            vals = pd.to_numeric(dev_df[feat], errors="coerce").dropna()
            if len(vals) < eff_min_hits:
                continue
            for q in (0.02, 0.05, 0.08, 0.10):
                thr = round(float(np.quantile(vals, q)), 6)
                _register_auto_candidate(
                    "HARD_REJECT",
                    (ConditionClause(feat, "le", thr),),
                    "AUTO_REJ_1D",
                    f"1D 低尾尖刺自动挖掘（Dev 分位 q={q}）",
                )
            for q in (0.90, 0.92, 0.95, 0.98):
                thr = round(float(np.quantile(vals, q)), 6)
                _register_auto_candidate(
                    "HARD_REJECT",
                    (ConditionClause(feat, "ge", thr),),
                    "AUTO_REJ_1D",
                    f"1D 高尾尖刺自动挖掘（Dev 分位 q={q}）",
                )

        # 全量池与放行池（剔除评分卡最差 20%）浅树挖掘残差黑洞
        tree_depth = min(2, max_conds)
        all_mask = np.ones(n_dev, dtype=bool)
        pass80_mask = p_dev < float(np.quantile(p_dev, 0.80))
        for tag, sub_m in (("FULL", all_mask), ("PASS80", pass80_mask)):
            for clauses in _extract_tree_candidates(
                dev_df, cand_features, y_dev, sub_m, tree_depth, eff_min_hits, "HARD_REJECT"
            ):
                _register_auto_candidate(
                    "HARD_REJECT",
                    clauses,
                    f"AUTO_REJ_{tag}",
                    f"浅层决策树挖掘（{tag} 池，depth<={tree_depth}）",
                )

    # Step 3B: Track B — 自动挖掘灰区捞回规则（默认保留下游征信 keep_downstream_bureau=True）
    if mode in ("both", "rescue") and len(cand_features) > 0:
        for feat in cand_features:
            vals = pd.to_numeric(dev_df[feat], errors="coerce").dropna()
            if len(vals) < eff_min_hits:
                continue
            for q in (0.05, 0.10, 0.15):
                thr = round(float(np.quantile(vals, q)), 6)
                _register_auto_candidate(
                    "GRAY_RESCUE",
                    (ConditionClause(feat, "le", thr),),
                    "AUTO_RESCUE_1D",
                    f"1D 低风险稳健子群自动挖掘（Dev 分位 q={q}，保留下游征信）",
                )
            for q in (0.85, 0.90, 0.95):
                thr = round(float(np.quantile(vals, q)), 6)
                _register_auto_candidate(
                    "GRAY_RESCUE",
                    (ConditionClause(feat, "ge", thr),),
                    "AUTO_RESCUE_1D",
                    f"1D 低风险稳健子群自动挖掘（Dev 分位 q={q}，保留下游征信）",
                )

        tree_depth = min(2, max_conds)
        # 在非硬拒样本和灰区（最差 30%）上挖掘低坏账捞回规则
        prelim_rej = np.zeros(n_dev, dtype=bool)
        for _, rm, _ in raw_reject_pool[:5]:
            prelim_rej |= rm
        non_rej_mask = ~prelim_rej
        gray_mask = non_rej_mask & (p_dev >= float(np.quantile(p_dev, 0.70)))
        for tag, sub_m in (("NONREJ", non_rej_mask), ("GRAY30", gray_mask)):
            for clauses in _extract_tree_candidates(
                dev_df, cand_features, y_dev, sub_m, tree_depth, eff_min_hits, "GRAY_RESCUE"
            ):
                _register_auto_candidate(
                    "GRAY_RESCUE",
                    clauses,
                    f"AUTO_RESCUE_{tag}",
                    f"浅层决策树灰区捞回挖掘（{tag} 池，保留下游征信）",
                )

    # Step 3C: Track C — 合并外部候选 `--candidates-in`
    if candidates_in is not None:
        ext_rules = _load_external_candidates(candidates_in)
        for spec in ext_rules:
            if mode == "reject" and spec.rule_type != "HARD_REJECT":
                continue
            if mode == "rescue" and spec.rule_type == "HARD_REJECT":
                continue
            if spec.rule_type == "WHITE_FAST_PASS" and not bool(cfg.get("enable_white_fast_pass", False)):
                continue
            m = evaluate_rule_mask(dev_df, spec)
            spec.dev_metrics = _compute_rule_dev_stats(y_dev, p_dev, m, fold_bounds, spec.rule_type)
            if spec.rule_type == "HARD_REJECT":
                raw_reject_pool.append((spec, m, True))
            else:
                raw_rescue_pool.append((spec, m, True))

    # Step 4: 贪心 Jaccard 去重（外部候选优先评估，同类内按 Lift 优劣排序，防止冗余规则堆叠）
    def _greedy_dedup(
        pool: list[tuple[RuleSpec, np.ndarray, bool]],
        descending_lift: bool,
        max_keep: int = 10,
    ) -> list[RuleSpec]:
        ordered = sorted(
            pool,
            key=lambda item: (
                1 if item[2] else 0,
                float(item[0].dev_metrics.get("lift", 1.0))
                if descending_lift
                else -float(item[0].dev_metrics.get("lift", 1.0)),
                int(item[0].dev_metrics.get("n_hit", 0)),
            ),
            reverse=True,
        )
        selected: list[RuleSpec] = []
        selected_masks: list[np.ndarray] = []
        seen_ids: set[str] = set()
        for spec, m, is_ext in ordered:
            if spec.rule_id in seen_ids:
                continue
            if not is_ext and len(selected) >= max_keep:
                continue
            if any(_jaccard_bool(m, prev_m) > max_jacc for prev_m in selected_masks):
                continue
            seen_ids.add(spec.rule_id)
            selected.append(spec)
            selected_masks.append(m)
        return selected

    selected_reject = _greedy_dedup(raw_reject_pool, descending_lift=True, max_keep=8)
    selected_rescue = _greedy_dedup(raw_rescue_pool, descending_lift=False, max_keep=6)
    selected_rules = selected_reject + selected_rescue

    resolved_run_id = run_id or f"rm_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    rulebook = RuleBook(
        card_id=profile.card_id,
        version=f"{profile.card_id}_rules_dev_{resolved_run_id}",
        target_polarity=profile.candidate_target_polarity,
        rules=selected_rules,
        metadata={
            "run_id": resolved_run_id,
            "mode": mode,
            "meta_path": str(Path(meta_path).resolve()),
            "dev_count": int(n_dev),
            "oot_excluded_count": int(oot_excluded_count),
            "oot_accessed": False,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )

    # Step 5: 执行完整审计与 Dev 联合漏斗评估
    audit_res = audit_rulebook(
        dev_df,
        rulebook,
        profile,
        time_col=time_col,
        y=y_dev,
        scores=p_dev,
    )
    eval_res = evaluate_rulebook(dev_df, rulebook)
    dev_funnel = evaluate_joint_funnel(y_dev, p_dev, eval_res)

    # Step 6: 落盘产物至隔离目录（绝不污染正式运行态或其他卡种）
    out_dir = profile.tmp_root / "artifacts" / profile.scoped_dir_name(profile.card_id) / "rules" / resolved_run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    rulebook_path = rulebook.save(out_dir / "rulebook_dev.json")
    report_path = out_dir / "rule_mine_report.json"

    result: dict[str, Any] = {
        "passed": bool(audit_res["passed"]),
        "run_id": resolved_run_id,
        "card_id": profile.card_id,
        "dev_count": int(n_dev),
        "oot_excluded_count": int(oot_excluded_count),
        "oot_accessed": False,
        "selected_count": len(selected_rules),
        "reject_count": len(selected_reject),
        "rescue_count": len(selected_rescue),
        "rulebook_path": str(rulebook_path),
        "report_path": str(report_path),
        "audit": audit_res,
        "dev_funnel": dev_funnel,
    }
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def evaluate_rulebook_on_oot(
    oot_df: pd.DataFrame,
    y_oot: np.ndarray,
    p_oot: np.ndarray,
    rulebook: RuleBook,
    profile: CardProfile,
) -> dict[str, Any]:
    """在 Locked OOT 上对冻结 `RuleBook` 执行一次性验收裁决，产出 `rulebook_oot` 与 `rule_parity_golden`。"""
    cfg = profile.rule_mining_config
    oot_min_hits = int(cfg["oot_min_hits"])
    oot_rej_min_lift = float(cfg["oot_reject_min_lift"])
    oot_res_max_lift = float(cfg["oot_rescue_max_lift"])

    y_arr = np.asarray(y_oot, dtype=np.int64)
    p_arr = np.asarray(p_oot, dtype=np.float64)
    n_oot = len(y_arr)
    base_bad = float(np.mean(y_arr)) if n_oot > 0 else 0.0

    per_rule_verdicts: list[dict[str, Any]] = []
    kept_rules: list[RuleSpec] = []
    pass_count = 0
    conditional_count = 0
    reject_count = 0

    for rule in rulebook.rules:
        m = evaluate_rule_mask(oot_df, rule)
        n_hit = int(np.sum(m))
        hit_rate = n_hit / float(n_oot) if n_oot > 0 else 0.0
        bad_rate = float(np.mean(y_arr[m])) if n_hit > 0 else None
        lift = (bad_rate / base_bad) if (bad_rate is not None and base_bad > 0.0) else None

        # 按规则类型与 OOT 门槛确定性裁决 PASS / CONDITIONAL / REJECT
        cond_min_hits = max(3, oot_min_hits // 2)
        if rule.rule_type == "HARD_REJECT":
            if n_hit >= oot_min_hits and lift is not None and lift >= oot_rej_min_lift:
                verdict = "PASS"
            elif n_hit >= cond_min_hits and lift is not None and lift >= 1.05:
                verdict = "CONDITIONAL"
            else:
                verdict = "REJECT"
        else:
            if n_hit >= oot_min_hits and lift is not None and lift <= oot_res_max_lift:
                verdict = "PASS"
            elif n_hit >= cond_min_hits and lift is not None and lift <= 0.95:
                verdict = "CONDITIONAL"
            else:
                verdict = "REJECT"

        if verdict == "PASS":
            pass_count += 1
        elif verdict == "CONDITIONAL":
            conditional_count += 1
        else:
            reject_count += 1

        oot_m = {
            "n_hit": n_hit,
            "hit_rate": round(hit_rate, 5),
            "bad_rate": round(bad_rate, 5) if bad_rate is not None else None,
            "lift": round(lift, 4) if lift is not None else None,
            "verdict": verdict,
        }
        per_rule_verdicts.append(
            {
                "rule_id": rule.rule_id,
                "name": rule.name,
                "rule_type": rule.rule_type,
                "tier": rule.tier,
                "status": verdict,
                "oot_metrics": oot_m,
            }
        )

        # rulebook_oot 保留 PASS 与 CONDITIONAL（标记清晰状态供上游灰度/观察）
        if verdict in ("PASS", "CONDITIONAL"):
            cloned = RuleSpec.from_dict(rule.to_dict())
            cloned.status = verdict
            cloned.oot_metrics = oot_m
            kept_rules.append(cloned)

    rulebook_oot_obj = RuleBook(
        card_id=rulebook.card_id,
        version=f"{rulebook.version}_oot",
        target_polarity=rulebook.target_polarity,
        rules=kept_rules,
        metadata={
            **dict(rulebook.metadata),
            "oot_evaluated_at": datetime.now(UTC).isoformat(),
            "oot_count": int(n_oot),
            "oot_base_bad_rate": round(base_bad, 5),
            "pass_count": pass_count,
            "conditional_count": conditional_count,
            "reject_count": reject_count,
        },
    )

    # 联合漏斗优先评估 PASS 规则组合（若 PASS 为空则退回 rulebook_oot 全部保留规则）
    eval_statuses = {"PASS"} if pass_count > 0 else None
    oot_eval = evaluate_rulebook(oot_df, rulebook_oot_obj, include_statuses=eval_statuses)
    joint_funnel = evaluate_joint_funnel(y_arr, p_arr, oot_eval)

    # 导出确定性 Parity 金标准（覆盖 rulebook_oot 全部保留规则）
    parity_golden = build_rule_parity_golden(oot_df, rulebook_oot_obj, max_samples=100)

    rules_oot_summary = {
        "card_id": rulebook.card_id,
        "rulebook_version": rulebook_oot_obj.version,
        "oot_count": int(n_oot),
        "oot_base_bad_rate": round(base_bad, 5),
        "total_evaluated": len(rulebook.rules),
        "pass_count": pass_count,
        "conditional_count": conditional_count,
        "reject_count": reject_count,
        "conflict_count": int(oot_eval["conflict_count"]),
        "per_rule_verdicts": per_rule_verdicts,
        "joint_funnel": joint_funnel,
        "parity_golden_count": len(parity_golden),
    }

    return {
        "card_id": rulebook.card_id,
        "oot_count": int(n_oot),
        "oot_base_bad_rate": round(base_bad, 5),
        "pass_count": pass_count,
        "conditional_count": conditional_count,
        "reject_count": reject_count,
        "per_rule_verdicts": per_rule_verdicts,
        "rulebook_oot": rulebook_oot_obj.to_dict(),
        "rulebook_oot_obj": rulebook_oot_obj,
        "joint_funnel": joint_funnel,
        "rule_parity_golden": parity_golden,
        "rules_oot_summary": rules_oot_summary,
    }
