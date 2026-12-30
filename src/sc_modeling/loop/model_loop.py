"""Layer 2 Generic Modeling Loop: multi-family benchmark, label ablation, PDO calibration & Gate 5 parity.

Decoupled from single-card feature modules (`ng_a_transforms`), supporting:
- Multi-domain Parquet directories (`ng_pre_fraud` transforms or `load_multidomain_bundle`) and single datasets
- Declarative recipe YAML (`numeric_features`, `woe_categorical_features`, `risk_direction`)
- Fold-safe WoE encoding + Gate 2 dual numerical/categorical sentinel
- Gate 3 cross-period Spearman direction stability & categorical/numeric PSI audit
- 4+1 model families (`lgbm_gam`, `lgbm_depth2`, `lgbm_depth3`, `woe_lr`, `blend`)
- Optional multi-label ablation (`fpd15`, `fpd7`, `fpd1`), PDO 600/50 ECE calibration, Gate 5 parity & ledger export
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from sc_modeling.config import CardProfile
from sc_modeling.gates.feature_quality import check_cross_period_stability, compute_psi
from sc_modeling.gates.keep_drop_oracle import (
    TimeSplitBundle,
    append_experiment_ledger,
    build_time_splits,
    compute_ks,
)
from sc_modeling.gates.leakage_sentinel import run_fit_transform_sentinel
from sc_modeling.gates.parity_gate import (
    load_online_predictor_module,
    score_with_online_engine,
    verify_model_parity,
)
from sc_modeling.miners.multidomain_assembler import load_multidomain_bundle

ALL_MODEL_FAMILIES: tuple[str, ...] = (
    "lgbm_gam",
    "lgbm_depth2",
    "lgbm_depth3",
    "woe_lr",
    "blend",
)
LGBM_FAMILIES: tuple[str, ...] = ("lgbm_gam", "lgbm_depth2", "lgbm_depth3")


class LoopFoldWoEEncoder:
    """Fold-safe smoothed WoE encoder with rare-category collapsing and JSON map export."""

    def __init__(
        self,
        specs: list[dict[str, Any]],
    ) -> None:
        self.specs = list(specs)
        self._woe_maps: dict[str, dict[str, float]] = {}

    @staticmethod
    def _norm_series(s: pd.Series) -> pd.Series:
        out = s.astype("object").fillna("__MISSING__").astype(str).str.strip()
        return out.replace(
            {
                "": "__MISSING__",
                "nan": "__MISSING__",
                "NaN": "__MISSING__",
                "None": "__MISSING__",
                "none": "__MISSING__",
            }
        )

    def fit(self, df: pd.DataFrame, y: np.ndarray | pd.Series) -> LoopFoldWoEEncoder:
        y_arr = np.asarray(y, dtype=np.float64)
        total_bad = float(np.sum(y_arr == 1.0))
        total_good = float(np.sum(y_arr == 0.0))
        self._woe_maps = {}
        if total_bad <= 0.0 or total_good <= 0.0:
            for sp in self.specs:
                self._woe_maps[str(sp["raw_col"])] = {}
            return self

        for sp in self.specs:
            raw_col = str(sp["raw_col"])
            smoothing = float(sp.get("smoothing", 25.0))
            min_cnt = int(sp.get("min_count", 20))
            if raw_col not in df.columns:
                self._woe_maps[raw_col] = {}
                continue

            vals = self._norm_series(df[raw_col])
            vc = vals.value_counts()
            frequent = set(vc[vc >= min_cnt].index)
            collapsed = vals.where(vals.isin(frequent) | (vals == "__MISSING__"), "__RARE__")

            tmp = pd.DataFrame({"k": collapsed, "y": y_arr})
            grp = tmp.groupby("k", observed=False)["y"].agg(
                cnt="size",
                bad=lambda s: float(np.sum(s == 1.0)),
                good=lambda s: float(np.sum(s == 0.0)),
            )
            col_map: dict[str, float] = {}
            for k, row in grp.iterrows():
                bad_dist = (row["bad"] + 0.5) / (total_bad + 1.0)
                good_dist = (row["good"] + 0.5) / (total_good + 1.0)
                raw_woe = float(np.log(bad_dist / good_dist))
                weight = float(row["cnt"]) / (float(row["cnt"]) + smoothing)
                col_map[str(k)] = round(weight * raw_woe, 6)
            self._woe_maps[raw_col] = col_map
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for sp in self.specs:
            raw_col = str(sp["raw_col"])
            feat_name = str(sp["name"])
            if raw_col not in df.columns:
                out[feat_name] = 0.0
                continue
            mapping = self._woe_maps.get(raw_col, {})
            rare_fallback = float(mapping.get("__RARE__", 0.0))
            miss_fallback = float(mapping.get("__MISSING__", 0.0))
            vals = self._norm_series(df[raw_col])
            out[feat_name] = vals.map(
                lambda k: miss_fallback if k == "__MISSING__" else mapping.get(k, rare_fallback)
            ).astype("float64")
        return out

    def fit_transform(self, df: pd.DataFrame, y: np.ndarray | pd.Series) -> pd.DataFrame:
        return self.fit(df, y).transform(df)

    def export_maps(self) -> dict[str, dict[str, float]]:
        return {k: dict(v) for k, v in self._woe_maps.items()}


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute equal-frequency Adaptive ECE matching Figure 4 reliability bins."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    q = min(int(n_bins), max(1, len(y) // 20))
    if q <= 1:
        return round(float(abs(np.mean(y) - np.mean(p))), 5)
    ranks = pd.Series(p).rank(method="first")
    bins = pd.qcut(ranks, q=q, labels=False, duplicates="drop")
    df_b = pd.DataFrame({"b": bins, "y": y, "p": p})
    grp = df_b.groupby("b", observed=False).agg(n=("y", "size"), actual=("y", "mean"), pred=("p", "mean"))
    ece = float(np.sum((grp["n"] / float(len(y))) * np.abs(grp["actual"] - grp["pred"])))
    return round(ece, 5)


def _decile_spearman(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(y_true) < 20 or len(np.unique(y_true)) <= 1:
        return 0.0
    ranks = pd.Series(y_prob).rank(method="first")
    bins = pd.qcut(ranks, 10, labels=False, duplicates="drop")
    rates = (
        pd.DataFrame({"b": bins, "y": y_true})
        .groupby("b", observed=False)["y"]
        .mean()
        .sort_index()
        .to_numpy(dtype=np.float64)
    )
    if len(rates) < 3:
        return 0.0
    rho, _ = spearmanr(np.arange(len(rates)), rates)
    return round(float(rho) if np.isfinite(rho) else 0.0, 4)


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) <= 1:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def _top_quantile_lift(y_true: np.ndarray, y_prob: np.ndarray, pct: float) -> float:
    base_rate = float(np.mean(y_true))
    if base_rate <= 0.0 or len(y_true) == 0:
        return 1.0
    thresh = float(np.percentile(y_prob, 100.0 - pct))
    mask = y_prob >= thresh
    if not mask.any():
        return 1.0
    return round(float(np.mean(y_true[mask])) / base_rate, 3)


def _parse_risk_direction(val: Any) -> int:
    s = str(val or "0").strip()
    if s in ("+", "+1", "1"):
        return 1
    if s in ("-", "-1"):
        return -1
    return 0


def _parse_recipe(
    recipe_path: Path | None,
    feature_cols: list[str] | None,
    available_cols: list[str],
    df_all: pd.DataFrame,
) -> dict[str, Any]:
    """Parse recipe YAML or explicit feature columns into ordered feature specs."""
    recipe_id = "custom_features"
    cn_names: dict[str, str] = {}
    monotone_map: dict[str, int] = {}
    woe_specs: list[dict[str, Any]] = []
    ordered_features: list[str] = []

    if recipe_path is not None and recipe_path.exists():
        raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8")) or {}
        recipe_id = str(raw.get("recipe_id", recipe_path.stem))

        num_items = raw.get("numeric_features") or raw.get("features") or raw.get("selected_features") or []
        for item in num_items:
            if isinstance(item, dict):
                fname = str(item["name"])
                ordered_features.append(fname)
                if item.get("cn_name"):
                    cn_names[fname] = str(item["cn_name"])
                if item.get("monotone_constraint") is not None:
                    monotone_map[fname] = _parse_risk_direction(item.get("monotone_constraint"))
                else:
                    monotone_map[fname] = _parse_risk_direction(item.get("risk_direction"))
            else:
                fname = str(item)
                ordered_features.append(fname)
                monotone_map[fname] = 0

        for item in raw.get("woe_categorical_features") or []:
            if isinstance(item, dict) and item.get("raw_col"):
                fname = str(item["name"])
                raw_col = str(item["raw_col"])
                woe_specs.append(
                    {
                        "name": fname,
                        "raw_col": raw_col,
                        "smoothing": float(item.get("smoothing", 25.0)),
                        "min_count": int(item.get("min_count", 20)),
                    }
                )
                ordered_features.append(fname)
                if item.get("cn_name"):
                    cn_names[fname] = str(item["cn_name"])
                if item.get("monotone_constraint") is not None:
                    monotone_map[fname] = _parse_risk_direction(item.get("monotone_constraint"))
                else:
                    monotone_map[fname] = _parse_risk_direction(item.get("risk_direction", "+"))

    if feature_cols:
        ordered_features = list(feature_cols)
        woe_specs = [sp for sp in woe_specs if sp["name"] in ordered_features]
    elif not ordered_features:
        exclude_meta = {
            "order_id",
            "user_id",
            "bvn_number",
            "nin_number",
            "natural_person_id",
            "anchor_time",
            "due_date",
            "label_bad",
            "fpd1",
            "fpd7",
            "fpd15",
            "overdue_days",
        }
        ordered_features = [
            c
            for c in available_cols
            if c not in exclude_meta
            and not str(c).startswith("cat_")
            and pd.api.types.is_numeric_dtype(df_all[c])
        ]

    woe_names = {sp["name"] for sp in woe_specs}
    valid_ordered = [
        f for f in ordered_features if (f in df_all.columns) or (f in woe_names)
    ]
    if not valid_ordered:
        raise ValueError("No usable features resolved for model_loop")

    return {
        "recipe_id": recipe_id,
        "features": valid_ordered,
        "monotone_constraints": [monotone_map.get(f, 0) for f in valid_ordered],
        "cn_names": cn_names,
        "woe_specs": woe_specs,
        "raw_cat_map": {str(sp["name"]): str(sp["raw_col"]) for sp in woe_specs},
    }


def _load_loop_frame(
    profile: CardProfile,
    dataset_path: Path | None = None,
    dataset_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load unified dataframe (metadata + labels + candidate numeric/cat columns) and CN map."""
    cn_names: dict[str, str] = {}

    if dataset_dir is not None:
        ds_dir = Path(dataset_dir).resolve()
        transforms_mod = str(profile.raw.get("candidate", {}).get("transforms_module", ""))
        if "ng_a_v2_transforms" in transforms_mod or (
            profile.card_id == "ng_a_credit" and (ds_dir / "domain_crc_inq.parquet").exists()
        ):
            # NG 租户 9 首贷授信 A 卡 V2 8 域加载分支：优先直读 modeling_table.parquet，缺失时由域表无状态重建
            from features.ng_a_v2_transforms import (
                FEATURE_CN_NAMES as NG_A_V2_CN_NAMES,
                build_ng_a_v2_feature_frame,
            )

            cn_names.update(NG_A_V2_CN_NAMES)
            mt_path = ds_dir / "modeling_table.parquet"
            if mt_path.exists():
                return pd.read_parquet(mt_path), cn_names

            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort")
            if "bvn_number" in spine.columns:
                spine = spine.drop_duplicates("bvn_number", keep="first")
            spine = spine.reset_index(drop=True)

            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [c for c in ("fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            feat_df, _, _ = build_ng_a_v2_feature_frame(ds_dir, spine_override=spine)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ng_pre_fraud" or "ng_pre_fraud_transforms" in transforms_mod:
            from features.ng_pre_fraud_transforms import (
                FEATURE_CN_NAMES as PRE_FRAUD_CN_NAMES,
                build_ng_pre_fraud_feature_frame,
            )

            cn_names.update(PRE_FRAUD_CN_NAMES)
            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort")
            nat_col = profile.natural_person_col.split(".")[-1]
            dedup_col = "bvn_number" if "bvn_number" in spine.columns else (nat_col if nat_col in spine.columns else None)
            if profile.is_new == 1 and dedup_col:
                spine = spine.drop_duplicates(dedup_col, keep="first")
            spine = spine.reset_index(drop=True)

            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [c for c in ("fpd1", "fpd7", "fpd15") if c in eval_df.columns and c not in spine.columns]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            d1 = pd.read_parquet(ds_dir / "domain_device_legacy.parquet") if (ds_dir / "domain_device_legacy.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d2 = pd.read_parquet(ds_dir / "domain_device_history.parquet") if (ds_dir / "domain_device_history.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d3 = pd.read_parquet(ds_dir / "domain_attribution.parquet") if (ds_dir / "domain_attribution.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d4 = pd.read_parquet(ds_dir / "domain_kyc_verify.parquet") if (ds_dir / "domain_kyc_verify.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d5 = pd.read_parquet(ds_dir / "domain_co_debt.parquet") if (ds_dir / "domain_co_debt.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d6 = pd.read_parquet(ds_dir / "domain_location.parquet") if (ds_dir / "domain_location.parquet").exists() else pd.DataFrame(columns=["order_id"])

            feat_df, _, _ = build_ng_pre_fraud_feature_frame(spine, d1, d2, d3, d4, d5, d6)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ug_a_prod" or "ug_a_prod_transforms" in transforms_mod:
            from features.ug_a_prod_transforms import (
                FEATURE_CN_NAMES as UG_A_PROD_CN_NAMES,
                build_ug_a_prod_feature_frame,
            )

            cn_names.update(UG_A_PROD_CN_NAMES)
            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort")
            nat_col = profile.natural_person_col.split(".")[-1]
            dedup_col = "nin_number" if "nin_number" in spine.columns else (nat_col if nat_col in spine.columns else None)
            if profile.is_new == 1 and dedup_col:
                spine = spine.drop_duplicates(dedup_col, keep="first")
            spine = spine.reset_index(drop=True)

            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [c for c in ("fpd1", "fpd7", "fpd15") if c in eval_df.columns and c not in spine.columns]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            d_nd = pd.read_parquet(ds_dir / "domain_netease_device.parquet") if (ds_dir / "domain_netease_device.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_dh = pd.read_parquet(ds_dir / "domain_device_history.parquet") if (ds_dir / "domain_device_history.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_attr = pd.read_parquet(ds_dir / "domain_attribution.parquet") if (ds_dir / "domain_attribution.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_kyc = pd.read_parquet(ds_dir / "domain_kyc_verify.parquet") if (ds_dir / "domain_kyc_verify.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_cd = pd.read_parquet(ds_dir / "domain_co_debt.parquet") if (ds_dir / "domain_co_debt.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_wal = pd.read_parquet(ds_dir / "domain_ug_wallet.parquet") if (ds_dir / "domain_ug_wallet.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_loc = pd.read_parquet(ds_dir / "domain_location.parquet") if (ds_dir / "domain_location.parquet").exists() else pd.DataFrame(columns=["order_id"])

            feat_df, _, _ = build_ug_a_prod_feature_frame(spine, d_nd, d_dh, d_attr, d_kyc, d_cd, d_wal, d_loc)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ng_t9_b_adjust" or "ng_t9_b_adjust_transforms" in transforms_mod:
            # 租户 9 结清调额 B 卡多域加载分支：优先直读已对齐的 modeling_table.parquet，缺失时由域表无状态重建
            from features.ng_t9_b_adjust_transforms import (
                FEATURE_CN_NAMES as T9_B_CN_NAMES,
                build_ng_t9_b_adjust_feature_frame,
            )

            cn_names.update(T9_B_CN_NAMES)
            mt_path = ds_dir / "modeling_table.parquet"
            if mt_path.exists():
                return pd.read_parquet(mt_path), cn_names

            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)
            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [c for c in ("fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            feat_df, _, _ = build_ng_t9_b_adjust_feature_frame(ds_dir)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ng_t9_a_order" or "ng_t9_a_order_transforms" in transforms_mod:
            # 租户 9 首贷提单审批 A 卡多域加载分支：优先直读已对齐的 modeling_table.parquet，缺失时由域表无状态重建
            from features.ng_t9_a_order_transforms import (
                FEATURE_CN_NAMES as T9_A_ORDER_CN_NAMES,
                build_ng_t9_a_order_feature_frame,
            )

            cn_names.update(T9_A_ORDER_CN_NAMES)
            mt_path = ds_dir / "modeling_table.parquet"
            if mt_path.exists():
                return pd.read_parquet(mt_path), cn_names

            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)
            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [c for c in ("fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            feat_df, _, _ = build_ng_t9_a_order_feature_frame(ds_dir)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ng_t9_b_order" or "ng_t9_b_order_transforms" in transforms_mod:
            # 租户 9 复贷提单准入 B 卡多域加载分支：优先直读已对齐的 modeling_table.parquet，缺失时由域表无状态重建
            from features.ng_t9_b_order_transforms import (
                FEATURE_CN_NAMES as T9_ORDER_CN_NAMES,
                build_ng_t9_b_order_feature_frame,
            )

            cn_names.update(T9_ORDER_CN_NAMES)
            mt_path = ds_dir / "modeling_table.parquet"
            if mt_path.exists():
                return pd.read_parquet(mt_path), cn_names

            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)
            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [c for c in ("fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            feat_df, _, _ = build_ng_t9_b_order_feature_frame(ds_dir)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ug_b_adjust" or "ug_b_adjust_transforms" in transforms_mod:
            # UG 租户 89/90/91 结清调额 B 卡多域加载分支：优先直读已对齐的 modeling_table.parquet，缺失时无状态重建
            from features.ug_b_adjust_transforms import (
                FEATURE_CN_NAMES as UG_B_CN_NAMES,
                build_ug_b_adjust_feature_frame,
            )

            cn_names.update(UG_B_CN_NAMES)
            mt_path = ds_dir / "modeling_table.parquet"
            if mt_path.exists():
                return pd.read_parquet(mt_path), cn_names

            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)
            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [c for c in ("fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            feat_df, _, _ = build_ug_b_adjust_feature_frame(ds_dir)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ug_pre_fraud" or "ug_pre_fraud_transforms" in transforms_mod:
            # UG 租户 89/90/91 首贷前置反欺诈多域加载分支：严格按自然人 NIN 去重并调用无状态特征变换
            from features.ug_pre_fraud_transforms import (
                FEATURE_CN_NAMES as UG_PRE_FRAUD_CN_NAMES,
                build_ug_pre_fraud_feature_frame,
            )

            cn_names.update(UG_PRE_FRAUD_CN_NAMES)
            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort")
            nat_col = profile.natural_person_col.split(".")[-1]
            dedup_col = "nin_number" if "nin_number" in spine.columns else (nat_col if nat_col in spine.columns else None)
            if profile.is_new == 1 and dedup_col:
                spine = spine.drop_duplicates(dedup_col, keep="first")
            spine = spine.reset_index(drop=True)

            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [c for c in ("fpd1", "fpd7", "fpd15") if c in eval_df.columns and c not in spine.columns]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            d_nd = pd.read_parquet(ds_dir / "domain_netease_device.parquet") if (ds_dir / "domain_netease_device.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_dg = pd.read_parquet(ds_dir / "domain_device_graph.parquet") if (ds_dir / "domain_device_graph.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_dh = pd.read_parquet(ds_dir / "domain_device_history.parquet") if (ds_dir / "domain_device_history.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_attr = pd.read_parquet(ds_dir / "domain_attribution.parquet") if (ds_dir / "domain_attribution.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_kyc = pd.read_parquet(ds_dir / "domain_kyc_verify.parquet") if (ds_dir / "domain_kyc_verify.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_cd = pd.read_parquet(ds_dir / "domain_co_debt.parquet") if (ds_dir / "domain_co_debt.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_loc = pd.read_parquet(ds_dir / "domain_location.parquet") if (ds_dir / "domain_location.parquet").exists() else pd.DataFrame(columns=["order_id"])
            d_momo = pd.read_parquet(ds_dir / "domain_momo_context.parquet") if (ds_dir / "domain_momo_context.parquet").exists() else pd.DataFrame(columns=["order_id"])

            feat_df, _, _ = build_ug_pre_fraud_feature_frame(
                spine, d_nd, d_dg, d_dh, d_attr, d_kyc, d_cd, d_loc, d_momo
            )
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ug_a_order" or "ug_a_order_transforms" in transforms_mod:
            # UG 租户 89/90/91 首贷提单审批 A 卡多域加载分支：优先直读已对齐的 modeling_table.parquet，缺失时按自然人 NIN 去重重建
            from features.ug_a_order_transforms import FEATURE_CN_NAMES as UG_A_ORDER_CN_NAMES
            from features.ug_a_order_transforms import build_ug_a_order_feature_frame

            cn_names.update(UG_A_ORDER_CN_NAMES)
            mt_path = ds_dir / "modeling_table.parquet"
            if mt_path.exists():
                return pd.read_parquet(mt_path), cn_names

            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort")
            if "nin_number" in spine.columns:
                spine = spine.drop_duplicates("nin_number", keep="first")
            spine = spine.reset_index(drop=True)

            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [c for c in ("fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            feat_df, _, _ = build_ug_a_order_feature_frame(ds_dir, spine_override=spine)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ug_b_order" or "ug_b_order_transforms" in transforms_mod:
            # UG 租户 89/90/91 复贷提单准入 B 卡多域加载分支：优先直读已对齐的 modeling_table.parquet，缺失时无状态重建
            from features.ug_b_order_transforms import (
                FEATURE_CN_NAMES as UG_ORDER_CN_NAMES,
                build_ug_b_order_feature_frame,
            )

            cn_names.update(UG_ORDER_CN_NAMES)
            mt_path = ds_dir / "modeling_table.parquet"
            if mt_path.exists():
                return pd.read_parquet(mt_path), cn_names

            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)
            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [c for c in ("fpd1", "fpd7", "fpd15", "fpd30") if c in eval_df.columns and c not in spine.columns]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            feat_df, _, _ = build_ug_b_order_feature_frame(ds_dir)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ng_t9_c_collect" or "ng_t9_c_collect_transforms" in transforms_mod:
            # NG 租户 9 贷后催收 S1 C 卡多域加载分支：全客群合训（严禁按 BVN 去重），优先直读 modeling_table.parquet
            from features.ng_t9_c_collect_transforms import (
                FEATURE_CN_NAMES as NG_C_COLLECT_CN_NAMES,
                build_ng_t9_c_collect_feature_frame,
            )

            cn_names.update(NG_C_COLLECT_CN_NAMES)
            mt_path = ds_dir / "modeling_table.parquet"
            if mt_path.exists():
                return pd.read_parquet(mt_path), cn_names

            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)
            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [
                    c
                    for c in ("unpaid_3d", "unpaid_7d", "unpaid_14d", "unpaid_30d", "any_pay_7d", "paid_ratio_7d")
                    if c in eval_df.columns and c not in spine.columns
                ]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            feat_df, _, _ = build_ng_t9_c_collect_feature_frame(ds_dir, spine_override=spine)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        if profile.card_id == "ug_t89_90_91_c_collect" or "ug_t89_90_91_c_collect_transforms" in transforms_mod:
            # UG 租户 89/90/91 贷后催收 S1 C 卡多域加载分支：全客群合训（严禁按 id_card 去重），优先直读 modeling_table.parquet
            from features.ug_t89_90_91_c_collect_transforms import (
                FEATURE_CN_NAMES as UG_C_COLLECT_CN_NAMES,
                build_ug_t89_90_91_c_collect_feature_frame,
            )

            cn_names.update(UG_C_COLLECT_CN_NAMES)
            mt_path = ds_dir / "modeling_table.parquet"
            if mt_path.exists():
                return pd.read_parquet(mt_path), cn_names

            spine = pd.read_parquet(ds_dir / "spine.parquet")
            spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
            spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort").reset_index(drop=True)
            eval_path = ds_dir / "domain_eval_labels.parquet"
            if eval_path.exists():
                eval_df = pd.read_parquet(eval_path)
                extra_cols = [
                    c
                    for c in ("unpaid_3d", "unpaid_7d", "unpaid_14d", "unpaid_30d", "any_pay_7d", "paid_ratio_7d")
                    if c in eval_df.columns and c not in spine.columns
                ]
                if extra_cols:
                    spine = spine.merge(eval_df[["order_id"] + extra_cols], on="order_id", how="left")

            feat_df, _, _ = build_ug_t89_90_91_c_collect_feature_frame(ds_dir, spine_override=spine)
            dup_cols = [c for c in feat_df.columns if c in spine.columns]
            combined = pd.concat([spine.reset_index(drop=True), feat_df.drop(columns=dup_cols).reset_index(drop=True)], axis=1)
            return combined, cn_names

        bundle = load_multidomain_bundle(ds_dir)
        combined = pd.concat(
            [
                bundle.spine_df.reset_index(drop=True),
                bundle.stateless_features_df.drop(
                    columns=[c for c in bundle.stateless_features_df.columns if c in bundle.spine_df.columns]
                ).reset_index(drop=True),
            ],
            axis=1,
        )
        return combined, cn_names

    ds_path = Path(dataset_path).resolve() if dataset_path is not None else profile.default_dataset_path
    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset not found: {ds_path}")
    df = pd.read_parquet(ds_path) if ds_path.suffix == ".parquet" else pd.read_csv(ds_path)
    return df, cn_names


def _prepare_non_oot_splits(
    df: pd.DataFrame,
    profile: CardProfile,
) -> tuple[TimeSplitBundle, bool, int]:
    """Prepare chronological Dev folds & Meta-Val strictly excluding any pre-locked OOT vault."""
    vault_path = profile.tmp_root / "oot_vault" / f"{profile.card_id}_oot_indices.json"
    time_col = "anchor_time" if "anchor_time" in df.columns else str(profile.schema_contract["anchor_time_col"]).split(".")[-1]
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
        entity_col = str(profile.schema_contract["entity_id_col"]).split(".")[-1]

    if not vault_path.exists():
        splits = build_time_splits(df, profile)
        vault_data = json.loads(splits.oot_vault_path.read_text(encoding="utf-8"))
        return splits, False, int(vault_data.get("oot_count", 0))

    vault_data = json.loads(vault_path.read_text(encoding="utf-8"))
    oot_ids = set(vault_data.get("oot_order_ids", []))
    sorted_df = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    if "order_id" in sorted_df.columns:
        non_oot = sorted_df[~sorted_df["order_id"].isin(oot_ids)].copy().reset_index(drop=True)
    else:
        non_oot = sorted_df[~sorted_df.index.isin(oot_ids)].copy().reset_index(drop=True)

    cv_cfg = profile.cv_protocol
    oot_ratio = float(cv_cfg.get("oot_ratio", 0.15))
    meta_ratio = float(cv_cfg.get("meta_val_ratio", 0.10))
    n_folds = int(cv_cfg.get("n_time_folds", 3))
    meta_share_of_non_oot = min(0.30, max(0.08, meta_ratio / max(1.0 - oot_ratio, 0.25)))

    # B 卡老客允许同一自然人跨时间窗进入验证集，通过 enforce_entity_isolation=false 保留全量时序老客样本
    enforce_entity_iso = bool(cv_cfg.get("enforce_entity_isolation", True))

    meta_start = int(len(non_oot) * (1.0 - meta_share_of_non_oot))
    dev_raw = non_oot.iloc[:meta_start].copy().reset_index(drop=True)
    meta_raw = non_oot.iloc[meta_start:].copy().reset_index(drop=True)

    if enforce_entity_iso:
        dev_entities = set(dev_raw[entity_col].dropna().astype(str))
        meta_val_df = meta_raw[~meta_raw[entity_col].astype(str).isin(dev_entities)].copy().reset_index(drop=True)
        if len(meta_val_df) == 0:
            meta_val_df = meta_raw.copy()
    else:
        meta_val_df = meta_raw.copy()

    init_train_end = max(60, int(len(dev_raw) * 0.40))
    remaining = len(dev_raw) - init_train_end
    fold_size = max(30, remaining // n_folds)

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
        if len(tr_slice) >= 40 and len(va_slice) >= 15:
            folds.append((tr_slice, va_slice))

    if not folds:
        half = len(dev_raw) // 2
        folds.append((dev_raw.iloc[:half].copy(), dev_raw.iloc[half:].copy()))

    return (
        TimeSplitBundle(
            dev_df=dev_raw,
            meta_val_df=meta_val_df,
            oot_vault_path=vault_path,
            folds=folds,
        ),
        True,
        len(oot_ids),
    )


def _fit_woe_lr_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    cols: list[str],
    n_bins: int = 5,
    smoothing: float = 25.0,
    c_val: float = 0.1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit strictly in-fold quantile/discrete WoE binning + L2 LogisticRegression."""
    tot_bad = float(np.sum(y_tr == 1))
    tot_good = float(np.sum(y_tr == 0))
    tr_woe = pd.DataFrame(index=X_tr.index)
    va_woe = pd.DataFrame(index=X_va.index)
    bin_specs: dict[str, Any] = {}

    if tot_bad <= 0.0 or tot_good <= 0.0:
        prior = float(np.mean(y_tr)) if len(y_tr) else 0.5
        return np.full(len(X_va), prior, dtype=np.float64), {
            "bin_specs": {},
            "intercept": 0.0,
            "coef": {c: 0.0 for c in cols},
        }

    for col in cols:
        if col.startswith("woe_"):
            tr_woe[col] = pd.to_numeric(X_tr[col], errors="coerce").fillna(0.0).astype("float64")
            va_woe[col] = pd.to_numeric(X_va[col], errors="coerce").fillna(0.0).astype("float64")
            bin_specs[col] = {"mode": "direct_woe"}
            continue

        s_tr = pd.to_numeric(X_tr[col], errors="coerce")
        s_va = pd.to_numeric(X_va[col], errors="coerce")
        valid_tr = s_tr.dropna()
        if len(valid_tr) < 20 or valid_tr.nunique() <= 1:
            tr_woe[col] = 0.0
            va_woe[col] = 0.0
            bin_specs[col] = {"mode": "constant"}
            continue

        if valid_tr.nunique() <= n_bins:
            uniq_vals = sorted([float(v) for v in valid_tr.unique()])
            tr_b = s_tr.map(lambda v: f"v_{v:.6g}" if pd.notna(v) else "__MISSING__")
            va_b = s_va.map(lambda v: f"v_{v:.6g}" if pd.notna(v) else "__MISSING__")
            mode = "discrete"
            edges_list: list[float] | None = None
        else:
            qs = np.linspace(0.0, 1.0, n_bins + 1)
            edges = np.unique(np.quantile(valid_tr.to_numpy(dtype=np.float64), qs))
            if len(edges) < 3:
                uniq_vals = sorted([float(v) for v in valid_tr.unique()])
                tr_b = s_tr.map(lambda v: f"v_{v:.6g}" if pd.notna(v) else "__MISSING__")
                va_b = s_va.map(lambda v: f"v_{v:.6g}" if pd.notna(v) else "__MISSING__")
                mode = "discrete"
                edges_list = None
            else:
                edges[0] = -np.inf
                edges[-1] = np.inf
                tr_b = pd.cut(s_tr, bins=edges, labels=False, include_lowest=True).map(
                    lambda b: f"b_{int(b)}" if pd.notna(b) else "__MISSING__"
                )
                va_b = pd.cut(s_va, bins=edges, labels=False, include_lowest=True).map(
                    lambda b: f"b_{int(b)}" if pd.notna(b) else "__MISSING__"
                )
                mode = "interval"
                edges_list = [float(e) for e in edges]
                uniq_vals = []

        tmp = pd.DataFrame({"b": tr_b, "y": y_tr})
        grp = tmp.groupby("b", observed=False)["y"].agg(
            cnt="size",
            bad=lambda s: float(np.sum(s == 1)),
            good=lambda s: float(np.sum(s == 0)),
        )
        bmap: dict[str, float] = {}
        for bk, row in grp.iterrows():
            bd = (row["bad"] + 0.5) / (tot_bad + 1.0)
            gd = (row["good"] + 0.5) / (tot_good + 1.0)
            w = float(row["cnt"]) / (float(row["cnt"]) + float(smoothing))
            bmap[str(bk)] = round(w * float(np.log(bd / gd)), 8)

        tr_woe[col] = tr_b.map(bmap).fillna(0.0).astype("float64")
        va_woe[col] = va_b.map(bmap).fillna(0.0).astype("float64")
        bin_specs[col] = {
            "mode": mode,
            "edges": edges_list,
            "discrete_values": uniq_vals,
            "woe_map": bmap,
        }

    lr = LogisticRegression(C=float(c_val), max_iter=500, random_state=42)
    lr.fit(tr_woe[cols], y_tr)
    p_va = lr.predict_proba(va_woe[cols])[:, 1]
    artifact = {
        "bin_specs": bin_specs,
        "intercept": float(lr.intercept_[0]),
        "coef": {c: float(w) for c, w in zip(cols, lr.coef_[0])},
    }
    return p_va, artifact


def _lgb_params_for_family(
    family: str,
    n_train: int,
    monotone_constraints: list[int],
) -> dict[str, Any]:
    depth_map = {
        "lgbm_gam": (1, 2),
        "lgbm_depth2": (2, 4),
        "lgbm_depth3": (3, 6),
    }
    max_depth, num_leaves = depth_map[family]
    min_child = min(80, max(10, int(n_train // 25)))
    params: dict[str, Any] = {
        "objective": "binary",
        "max_depth": max_depth,
        "num_leaves": num_leaves,
        "learning_rate": 0.05,
        "n_estimators": 150,
        "min_child_samples": min_child,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 5.0,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": 1,
    }
    if any(c != 0 for c in monotone_constraints):
        params["monotone_constraints"] = list(monotone_constraints)
    return params


def _build_fold_matrices(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    y_tr: np.ndarray,
    features: list[str],
    woe_specs: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    """Assemble strictly fold-isolated numeric + in-fold WoE feature matrices."""
    woe_maps: dict[str, dict[str, float]] = {}
    tr_woe_df = pd.DataFrame(index=tr_df.index)
    va_woe_df = pd.DataFrame(index=va_df.index)
    if woe_specs:
        enc = LoopFoldWoEEncoder(woe_specs)
        tr_woe_df = enc.fit_transform(tr_df, y_tr)
        va_woe_df = enc.transform(va_df)
        woe_maps = enc.export_maps()

    x_tr = pd.DataFrame(index=tr_df.index)
    x_va = pd.DataFrame(index=va_df.index)
    for col in features:
        if col in tr_woe_df.columns:
            x_tr[col] = tr_woe_df[col].to_numpy(dtype=np.float64)
            x_va[col] = va_woe_df[col].to_numpy(dtype=np.float64)
        else:
            x_tr[col] = pd.to_numeric(tr_df[col], errors="coerce").to_numpy(dtype=np.float64)
            x_va[col] = pd.to_numeric(va_df[col], errors="coerce").to_numpy(dtype=np.float64)
    return x_tr, x_va, woe_maps


def _summarize_family(
    fold_probs: list[np.ndarray],
    fold_y: list[np.ndarray],
    mv_prob: np.ndarray,
    mv_y: np.ndarray,
) -> dict[str, Any]:
    f_ks = [float(compute_ks(y, p)) for y, p in zip(fold_y, fold_probs, strict=True)]
    f_auc = [_safe_auc(y, p) for y, p in zip(fold_y, fold_probs, strict=True)]
    p_oof = np.concatenate(fold_probs)
    y_oof = np.concatenate(fold_y)
    mv_auc = _safe_auc(mv_y, mv_prob)
    mv_ks = float(compute_ks(mv_y, mv_prob))
    mv_ece = _compute_ece(mv_y, mv_prob)
    mv_top5 = _top_quantile_lift(mv_y, mv_prob, 5.0)
    mv_base = float(np.mean(mv_y)) if len(mv_y) else 0.0
    score_psi = float(compute_psi(pd.Series(p_oof), pd.Series(mv_prob))) if len(p_oof) >= 10 and len(mv_prob) >= 10 else 0.0
    cv_auc = float(np.mean(f_auc))
    composite = (
        0.45 * cv_auc
        + 0.45 * mv_auc
        + 0.05 * min(mv_top5, 2.0) / 2.0
        - 0.10 * mv_ece
        - 0.05 * max(0.0, score_psi - 0.10)
    )
    return {
        "fold_ks": [round(v, 5) for v in f_ks],
        "fold_auc": [round(v, 5) for v in f_auc],
        "cv_ks": round(float(np.mean(f_ks)), 5),
        "cv_auc": round(cv_auc, 5),
        "oof_brier": round(float(brier_score_loss(y_oof, p_oof)), 5),
        "oof_ece": _compute_ece(y_oof, p_oof),
        "oof_top5_lift": _top_quantile_lift(y_oof, p_oof, 5.0),
        "oof_top10_lift": _top_quantile_lift(y_oof, p_oof, 10.0),
        "oof_decile_spearman": _decile_spearman(y_oof, p_oof),
        "mv_ks": round(mv_ks, 5),
        "mv_auc": round(mv_auc, 5),
        "mv_brier": round(float(brier_score_loss(mv_y, mv_prob)), 5),
        "mv_naive_brier": round(mv_base * (1.0 - mv_base), 5),
        "mv_ece": mv_ece,
        "mv_top5_lift": mv_top5,
        "mv_top10_lift": _top_quantile_lift(mv_y, mv_prob, 10.0),
        "score_psi_oof_vs_mv": round(score_psi, 4),
        "composite_rank_score": round(composite, 5),
    }


def _export_oos_eval_preds(
    art_dir: Path,
    profile: CardProfile,
    splits: TimeSplitBundle,
    features: list[str],
    woe_specs: list[dict[str, Any]],
    label_col: str,
    fold_clfs: list[lgb.LGBMClassifier],
    clf_mv: lgb.LGBMClassifier,
    cn_names: dict[str, str],
) -> Path:
    """Export strictly out-of-sample OOF + Meta-Val predictions, scores, and TreeSHAP values."""
    online_mod = load_online_predictor_module(profile.predictor_path)
    feature_meta = {col: {"name_cn": cn_names.get(col, col)} for col in features}
    scaling = profile.score_scaling
    base_score = float(scaling.get("base_score", 600.0))
    pdo = float(scaling.get("pdo", 50.0))
    polarity = profile.candidate_target_polarity
    time_col = "anchor_time"

    chunks: list[pd.DataFrame] = []

    def _score_slice(
        raw_df: pd.DataFrame,
        x_df: pd.DataFrame,
        clf: lgb.LGBMClassifier,
        split_name: str,
        fold_idx: int,
    ) -> pd.DataFrame:
        pure_tree = online_mod.PurePythonTreePredictor(clf.booster_.dump_model())
        x_mat = x_df[features].to_numpy(dtype=np.float64)
        n_rows = len(x_mat)
        probs = np.zeros(n_rows, dtype=np.float64)
        scores = np.zeros(n_rows, dtype=np.float64)
        shap_mat = np.zeros((n_rows, len(features)), dtype=np.float64)
        for i in range(n_rows):
            _, contribs, _ = pure_tree.predict_proba(x_mat[i])
            shap_mat[i, :] = contribs
            res = score_with_online_engine(
                pure_tree=pure_tree,
                feat_arr=x_mat[i],
                feature_names=features,
                feature_meta=feature_meta,
                target_polarity=polarity,
                base_score=base_score,
                pdo=pdo,
            )
            probs[i] = res["risk_prob"]
            scores[i] = res["total_score"]

        out = pd.DataFrame(
            {
                "order_id": raw_df["order_id"].to_numpy() if "order_id" in raw_df.columns else np.arange(n_rows),
                "anchor_time": pd.to_datetime(raw_df[time_col]).to_numpy(),
                "label_bad": raw_df[label_col].to_numpy(dtype=np.int64),
                "split": split_name,
                "fold_idx": int(fold_idx),
                "p_bad": probs,
                "score": scores,
            }
        )
        for j, feat in enumerate(features):
            out[feat] = x_mat[:, j]
            out[f"shap_{feat}"] = shap_mat[:, j]
        return out

    for f_idx, ((tr_f, va_f), clf_f) in enumerate(zip(splits.folds, fold_clfs, strict=True)):
        y_tr_f = tr_f[label_col].to_numpy(dtype=np.int64)
        _, x_va_f, _ = _build_fold_matrices(tr_f, va_f, y_tr_f, features, woe_specs)
        chunks.append(_score_slice(va_f, x_va_f, clf_f, "oof", f_idx))

    y_dev_full = splits.dev_df[label_col].to_numpy(dtype=np.int64)
    _, x_mv_m, _ = _build_fold_matrices(splits.dev_df, splits.meta_val_df, y_dev_full, features, woe_specs)
    chunks.append(_score_slice(splits.meta_val_df, x_mv_m, clf_mv, "meta_val", -1))

    oos_df = pd.concat(chunks, ignore_index=True)
    oos_path = art_dir / "oos_eval_preds.parquet"
    oos_df.to_parquet(oos_path, index=False)
    return oos_path


def _build_loop_model_meta(
    clf: lgb.LGBMClassifier,
    family: str,
    features: list[str],
    monotone_constraints: list[int],
    hyperparameters: dict[str, Any],
    cn_names: dict[str, str],
    woe_maps: dict[str, dict[str, float]],
    profile: CardProfile,
    version: str,
    training_summary: dict[str, Any],
) -> dict[str, Any]:
    scaling = profile.score_scaling
    base_score = int(scaling.get("base_score", 600))
    pdo = int(scaling.get("pdo", 50))
    cutoffs = list(scaling.get("cutoffs", [0.35, 0.45, 0.55, 0.65, 0.75]))
    factor = float(pdo) / float(np.log(2.0))
    score_cutoffs = [round(base_score - factor * float(np.log(p / (1.0 - p))), 2) for p in cutoffs]

    feature_meta = {
        col: {"name_cn": cn_names.get(col, col)}
        for col in features
    }
    return {
        "model_name": f"{profile.card_id} {family} ({version})",
        "model_version": version,
        "model_family": family,
        "tenant_id": profile.tenant_ids[0] if profile.tenant_ids else 9,
        "tenant_ids": list(profile.tenant_ids),
        "country": profile.country,
        "anchor_type": profile.anchor_type,
        "algorithm": "LightGBM",
        "target_polarity": profile.candidate_target_polarity,
        "features_count": len(features),
        "features": list(features),
        "feature_meta": feature_meta,
        "monotone_constraints": list(monotone_constraints),
        "hyperparameters": dict(hyperparameters),
        "woe_maps": woe_maps,
        "score_scaling": {
            "method": "PDO_Formula",
            "base_score": base_score,
            "pdo": pdo,
            "formula": f"Score = {base_score} - ({pdo} / ln(2)) * ln(P_bad / (1 - P_bad))",
            "score_min": int(scaling.get("score_min", 300)),
            "score_max": int(scaling.get("score_max", 850)),
        },
        "cutoffs": cutoffs,
        "score_cutoffs": score_cutoffs,
        "training_summary": training_summary,
        "tree_structure_dump": clf.booster_.dump_model(),
    }


def run_model_loop(
    profile: CardProfile,
    dataset_path: Path | None = None,
    dataset_dir: Path | None = None,
    recipe_path: Path | None = None,
    feature_cols: list[str] | None = None,
    families: list[str] | None = None,
    ablate_labels: list[str] | None = None,
    strict_stability: bool = False,
    write_ledger: bool = True,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute full generic Layer 2 modeling loop strictly within Dev + Meta-Val (zero OOT access)."""
    run_id = run_id or f"modelloop_{profile.card_id}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))
    time_col = "anchor_time"

    df_all, loader_cn = _load_loop_frame(profile, dataset_path=dataset_path, dataset_dir=dataset_dir)
    if time_col not in df_all.columns:
        alt_t = str(profile.schema_contract["anchor_time_col"]).split(".")[-1]
        if alt_t in df_all.columns:
            df_all[time_col] = df_all[alt_t]

    rec_path = recipe_path or profile.default_recipe_path
    recipe_info = _parse_recipe(rec_path, feature_cols, list(df_all.columns), df_all)
    cn_names = {**loader_cn, **recipe_info["cn_names"]}
    features: list[str] = list(recipe_info["features"])
    monotone_constraints: list[int] = list(recipe_info["monotone_constraints"])
    woe_specs: list[dict[str, Any]] = list(recipe_info["woe_specs"])
    raw_cat_map: dict[str, str] = dict(recipe_info["raw_cat_map"])

    splits, vault_preexisting, oot_locked_count = _prepare_non_oot_splits(df_all, profile)
    dev_plus_meta = pd.concat([splits.dev_df, splits.meta_val_df], ignore_index=True)

    # Gate 2: dual numeric + categorical sentinel on last CV fold
    tr_last, va_last = splits.folds[-1]

    def _sentinel_pipeline(tr_raw: pd.DataFrame, va_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        y_t = tr_raw[label_col].to_numpy(dtype=np.int64)
        x_t, x_v, _ = _build_fold_matrices(tr_raw, va_raw, y_t, features, woe_specs)
        return x_t, x_v

    gate2_res = run_fit_transform_sentinel(tr_last, va_last, _sentinel_pipeline, perturb_categorical=True)

    # Gate 3: Cross-period direction stability & raw categorical/numeric PSI
    if woe_specs:
        full_enc = LoopFoldWoEEncoder(woe_specs).fit(splits.dev_df, splits.dev_df[label_col].to_numpy(dtype=np.int64))
        stab_df = dev_plus_meta.copy()
        stab_woe = full_enc.transform(stab_df)
        for col in stab_woe.columns:
            stab_df[col] = stab_woe[col]
    else:
        stab_df = dev_plus_meta

    stability_audit = check_cross_period_stability(
        df_feat=stab_df,
        target=stab_df[label_col],
        time_series=stab_df[time_col],
        feature_cols=features,
        raw_cat_map=raw_cat_map,
    )
    if strict_stability and stability_audit["reversed_features"]:
        rev_set = set(stability_audit["reversed_features"])
        keep_idx = [i for i, f in enumerate(features) if f not in rev_set]
        if keep_idx:
            features = [features[i] for i in keep_idx]
            monotone_constraints = [monotone_constraints[i] for i in keep_idx]
            woe_specs = [sp for sp in woe_specs if sp["name"] in set(features)]

    # Benchmark selected model families
    req_families = [f for f in (families or list(ALL_MODEL_FAMILIES)) if f in ALL_MODEL_FAMILIES]
    if not any(f in LGBM_FAMILIES for f in req_families):
        req_families = ["lgbm_gam"] + [f for f in req_families if f != "lgbm_gam"]

    y_dev_full = splits.dev_df[label_col].to_numpy(dtype=np.int64)
    y_meta = splits.meta_val_df[label_col].to_numpy(dtype=np.int64)

    family_results: dict[str, dict[str, Any]] = {}
    lgbm_fold_preds: dict[str, tuple[list[np.ndarray], np.ndarray]] = {}
    lgbm_models: dict[str, tuple[list[lgb.LGBMClassifier], lgb.LGBMClassifier]] = {}
    lr_fold_preds: tuple[list[np.ndarray], np.ndarray] | None = None
    fold_y_list = [va[label_col].to_numpy(dtype=np.int64) for _, va in splits.folds]

    for fam in LGBM_FAMILIES:
        if fam not in req_families:
            continue
        f_probs: list[np.ndarray] = []
        f_clfs: list[lgb.LGBMClassifier] = []
        for tr_f, va_f in splits.folds:
            y_tr = tr_f[label_col].to_numpy(dtype=np.int64)
            x_tr, x_va, _ = _build_fold_matrices(tr_f, va_f, y_tr, features, woe_specs)
            params = _lgb_params_for_family(fam, len(x_tr), monotone_constraints)
            clf = lgb.LGBMClassifier(**params)
            clf.fit(x_tr, y_tr)
            f_probs.append(clf.predict_proba(x_va)[:, 1])
            f_clfs.append(clf)

        x_dev_m, x_mv_m, _ = _build_fold_matrices(splits.dev_df, splits.meta_val_df, y_dev_full, features, woe_specs)
        params_mv = _lgb_params_for_family(fam, len(x_dev_m), monotone_constraints)
        clf_mv = lgb.LGBMClassifier(**params_mv)
        clf_mv.fit(x_dev_m, y_dev_full)
        mv_prob = clf_mv.predict_proba(x_mv_m)[:, 1]
        lgbm_fold_preds[fam] = (f_probs, mv_prob)
        lgbm_models[fam] = (f_clfs, clf_mv)
        family_results[fam] = _summarize_family(f_probs, fold_y_list, mv_prob, y_meta)

    if "woe_lr" in req_families or "blend" in req_families:
        lr_probs: list[np.ndarray] = []
        for tr_f, va_f in splits.folds:
            y_tr = tr_f[label_col].to_numpy(dtype=np.int64)
            x_tr, x_va, _ = _build_fold_matrices(tr_f, va_f, y_tr, features, woe_specs)
            p_va_lr, _ = _fit_woe_lr_fold(x_tr, y_tr, x_va, features)
            lr_probs.append(p_va_lr)

        x_dev_m, x_mv_m, _ = _build_fold_matrices(splits.dev_df, splits.meta_val_df, y_dev_full, features, woe_specs)
        mv_prob_lr, _ = _fit_woe_lr_fold(x_dev_m, y_dev_full, x_mv_m, features)
        lr_fold_preds = (lr_probs, mv_prob_lr)
        if "woe_lr" in req_families:
            family_results["woe_lr"] = _summarize_family(lr_probs, fold_y_list, mv_prob_lr, y_meta)

    best_lgbm_fam = max(
        lgbm_fold_preds.keys(),
        key=lambda k: family_results[k]["composite_rank_score"],
    )

    if "blend" in req_families and lr_fold_preds is not None:
        lgb_f_probs, lgb_mv_prob = lgbm_fold_preds[best_lgbm_fam]
        lr_f_probs, lr_mv_prob = lr_fold_preds
        blend_f = [0.5 * a + 0.5 * b for a, b in zip(lgb_f_probs, lr_f_probs, strict=True)]
        blend_mv = 0.5 * lgb_mv_prob + 0.5 * lr_mv_prob
        family_results["blend"] = _summarize_family(blend_f, fold_y_list, blend_mv, y_meta)

    # Optional multi-label ablation using champion LGBM config
    ablation_results: list[dict[str, Any]] = []
    valid_ablate_cols = [c for c in (ablate_labels or []) if c in dev_plus_meta.columns]
    if len(valid_ablate_cols) >= 2:
        for tr_lbl in valid_ablate_cols:
            if splits.dev_df[tr_lbl].isna().any() or splits.meta_val_df[tr_lbl].isna().any():
                continue
            oof_p_list: list[np.ndarray] = []
            oof_eval_targets: dict[str, list[np.ndarray]] = {el: [] for el in valid_ablate_cols}
            for tr_f, va_f in splits.folds:
                y_t = tr_f[tr_lbl].to_numpy(dtype=np.int64)
                x_tr, x_va, _ = _build_fold_matrices(tr_f, va_f, y_t, features, woe_specs)
                clf_ab = lgb.LGBMClassifier(**_lgb_params_for_family(best_lgbm_fam, len(x_tr), monotone_constraints))
                clf_ab.fit(x_tr, y_t)
                oof_p_list.append(clf_ab.predict_proba(x_va)[:, 1])
                for el in valid_ablate_cols:
                    oof_eval_targets[el].append(va_f[el].to_numpy(dtype=np.int64))

            y_dev_lbl = splits.dev_df[tr_lbl].to_numpy(dtype=np.int64)
            x_d, x_m, _ = _build_fold_matrices(splits.dev_df, splits.meta_val_df, y_dev_lbl, features, woe_specs)
            clf_m = lgb.LGBMClassifier(**_lgb_params_for_family(best_lgbm_fam, len(x_d), monotone_constraints))
            clf_m.fit(x_d, y_dev_lbl)
            p_mv_ab = clf_m.predict_proba(x_m)[:, 1]

            eval_map: dict[str, dict[str, Any]] = {}
            for el in valid_ablate_cols:
                oof_y_el = np.concatenate(oof_eval_targets[el])
                oof_p_all = np.concatenate(oof_p_list)
                mv_y_el = splits.meta_val_df[el].to_numpy(dtype=np.int64)
                eval_map[el] = {
                    "cv_ks": round(float(np.mean([compute_ks(y, p) for y, p in zip(oof_eval_targets[el], oof_p_list, strict=True)])), 5),
                    "cv_auc": round(float(np.mean([_safe_auc(y, p) for y, p in zip(oof_eval_targets[el], oof_p_list, strict=True)])), 5),
                    "oof_brier": round(float(brier_score_loss(oof_y_el, oof_p_all)), 5),
                    "mv_ks": round(float(compute_ks(mv_y_el, p_mv_ab)), 5),
                    "mv_auc": round(_safe_auc(mv_y_el, p_mv_ab), 5),
                    "mv_top5_lift": _top_quantile_lift(mv_y_el, p_mv_ab, 5.0),
                }
            ablation_results.append({"train_label": tr_lbl, "eval": eval_map})

    # Fit final champion candidate model on train_full (Dev + Meta-Val; strictly zero OOT)
    y_train_full = dev_plus_meta[label_col].to_numpy(dtype=np.int64)
    x_full_tr, _, full_woe_maps = _build_fold_matrices(
        dev_plus_meta, dev_plus_meta.iloc[:0], y_train_full, features, woe_specs
    )
    champ_params = _lgb_params_for_family(best_lgbm_fam, len(x_full_tr), monotone_constraints)
    champ_clf = lgb.LGBMClassifier(**champ_params)
    champ_clf.fit(x_full_tr, y_train_full)

    # 产物目录统一携带租户 ID 前缀（如 t9_<run_id>），避免多租户实验结果混淆
    art_dir = profile.tmp_root / "artifacts" / profile.scoped_dir_name(run_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    champ_fold_clfs, champ_clf_mv = lgbm_models[best_lgbm_fam]
    oos_eval_path = _export_oos_eval_preds(
        art_dir=art_dir,
        profile=profile,
        splits=splits,
        features=features,
        woe_specs=woe_specs,
        label_col=label_col,
        fold_clfs=champ_fold_clfs,
        clf_mv=champ_clf_mv,
        cn_names=cn_names,
    )
    version = f"{profile.card_id}_{best_lgbm_fam}_{run_id}"
    train_summary = {
        "train_full_n": int(len(dev_plus_meta)),
        "dev_n": int(len(splits.dev_df)),
        "meta_val_n": int(len(splits.meta_val_df)),
        "oot_locked_n": int(oot_locked_count),
        "oos_eval_path": str(oos_eval_path),
        "champion_metrics": family_results[best_lgbm_fam],
    }
    meta_dict = _build_loop_model_meta(
        clf=champ_clf,
        family=best_lgbm_fam,
        features=features,
        monotone_constraints=monotone_constraints,
        hyperparameters=champ_params,
        cn_names=cn_names,
        woe_maps=full_woe_maps,
        profile=profile,
        version=version,
        training_summary=train_summary,
    )
    meta_path = art_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    lr_meta_path: Path | None = None
    if "woe_lr" in req_families:
        _, lr_art = _fit_woe_lr_fold(x_full_tr, y_train_full, x_full_tr.iloc[:1], features)
        lr_payload = {
            "model_name": f"{profile.card_id} WoE_LR_L2 ({version})",
            "model_version": f"{version}_lr",
            "algorithm": "WoE_LogisticRegression_L2",
            "target_polarity": profile.candidate_target_polarity,
            "features": list(features),
            "feature_meta": meta_dict["feature_meta"],
            "woe_maps": full_woe_maps,
            "score_scaling": meta_dict["score_scaling"],
            **lr_art,
        }
        lr_meta_path = art_dir / "lr_model_meta.json"
        lr_meta_path.write_text(json.dumps(lr_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build golden parity sample (prefer Meta-Val + head of Dev, up to 500 rows)
    mv_offset = len(splits.dev_df)
    x_mv_golden = x_full_tr.iloc[mv_offset:].copy()
    y_mv_golden = y_train_full[mv_offset:]
    if len(x_mv_golden) < 500 and mv_offset > 0:
        need = min(mv_offset, 500 - len(x_mv_golden))
        golden_x = pd.concat([x_mv_golden, x_full_tr.iloc[:need]], ignore_index=True)
        golden_y = np.concatenate([y_mv_golden, y_train_full[:need]])
    else:
        golden_x = x_mv_golden.iloc[:500].copy()
        golden_y = y_mv_golden[:500]
    golden_probs = champ_clf.predict_proba(golden_x)[:, 1]
    golden_out = golden_x.copy()
    golden_out["__offline_p_bad__"] = golden_probs
    golden_out["__label_bad__"] = golden_y
    golden_path = art_dir / "parity_golden.parquet"
    golden_out.to_parquet(golden_path, index=False)

    parity_res = verify_model_parity(
        meta_path=meta_path,
        samples_df=golden_x,
        profile=profile,
        offline_probs=golden_probs,
        true_labels=golden_y,
        max_samples=len(golden_x),
    )

    overall_passed = bool(gate2_res["passed"]) and bool(parity_res.passed)
    report: dict[str, Any] = {
        "passed": overall_passed,
        "run_id": run_id,
        "card_id": profile.card_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "recipe_id": recipe_info["recipe_id"],
        "features": features,
        "monotone_constraints": monotone_constraints,
        "oot_vault_preexisting": vault_preexisting,
        "oot_locked_count": oot_locked_count,
        "split_sizes": {
            "dev": int(len(splits.dev_df)),
            "meta_val": int(len(splits.meta_val_df)),
            "n_folds": len(splits.folds),
        },
        "gate2_sentinel": gate2_res,
        "stability_audit": stability_audit,
        "champion_family": best_lgbm_fam,
        "family_results": family_results,
        "label_ablation": ablation_results,
        "gate5_parity": parity_res.to_dict(),
        "artifacts": {
            "artifact_dir": str(art_dir),
            "model_meta_path": str(meta_path),
            "lr_model_meta_path": str(lr_meta_path) if lr_meta_path else None,
            "golden_path": str(golden_path),
            "oos_eval_path": str(oos_eval_path),
            "oot_vault_path": str(splits.oot_vault_path),
        },
    }
    report_path = art_dir / "model_loop_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["artifacts"]["report_path"] = str(report_path)

    if write_ledger:
        ledger_entry = {
            "run_id": run_id,
            "card_id": profile.card_id,
            "command": "model-loop",
            "timestamp": report["timestamp"],
            "recipe_id": recipe_info["recipe_id"],
            "champion_family": best_lgbm_fam,
            "features_count": len(features),
            "champion_metrics": family_results[best_lgbm_fam],
            "gate2_passed": bool(gate2_res["passed"]),
            "gate5_passed": bool(parity_res.passed),
            "model_meta_path": str(meta_path),
        }
        ledger_path = append_experiment_ledger(profile, ledger_entry)
        report["ledger_path"] = str(ledger_path)

    return report
