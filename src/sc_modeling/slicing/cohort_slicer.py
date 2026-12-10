"""Cohort slicing for 13 business dimensions, sliced IV heterogeneity, and post-loan attribution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sc_modeling.config import CardProfile
from sc_modeling.gates.feature_quality import compute_iv
from sc_modeling.gates.keep_drop_oracle import compute_ks

ALL_13_SLICE_DIMS: list[str] = [
    "loan_stage",
    "product_id",
    "product_period",
    "app_package",
    "repay_tier",
    "active_loan_cnt_band",
    "active_loan_amt_band",
    "mob_band",
    "admin_area",
    "age_band",
    "pre_loan_rating",
    "in_loan_rating",
    "post_loan_rating",
]


def _bin_repay_tier(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "MISSING"
    try:
        v = int(float(val))
    except (TypeError, ValueError):
        return "MISSING"
    if v <= 0:
        return "new"
    if v == 1:
        return "tier_1"
    if v <= 3:
        return "tier_2_3"
    return "tier_4_plus"


def _bin_mob(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "MISSING"
    try:
        d = float(val)
    except (TypeError, ValueError):
        return "MISSING"
    if d <= 0:
        return "0d_instant"
    if d <= 7:
        return "1_7d"
    if d <= 30:
        return "8_30d"
    if d <= 90:
        return "31_90d"
    return "90d_plus"


def _bin_age(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "MISSING"
    try:
        a = float(val)
    except (TypeError, ValueError):
        return "MISSING"
    if a <= 0 or a > 120:
        return "MISSING"
    if a < 25:
        return "18_24"
    if a < 35:
        return "25_34"
    if a < 45:
        return "35_44"
    return "45_plus"


def _bin_active_cnt(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "MISSING"
    try:
        c = int(float(val))
    except (TypeError, ValueError):
        return "MISSING"
    if c <= 0:
        return "0"
    if c == 1:
        return "1"
    return "2+"


def _bin_active_amt(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "MISSING"
    try:
        amt = float(val)
    except (TypeError, ValueError):
        return "MISSING"
    if amt <= 0:
        return "0"
    if amt <= 50_000:
        return "1_50k"
    if amt <= 150_000:
        return "50k_150k"
    return "150k_plus"


def _clean_cat(series: pd.Series) -> pd.Series:
    return (
        series.fillna("MISSING")
        .astype(str)
        .str.strip()
        .replace({"": "MISSING", "nan": "MISSING", "None": "MISSING", "<NA>": "MISSING"})
    )


def build_slice_frame(spine_df: pd.DataFrame, slice_raw_df: pd.DataFrame) -> pd.DataFrame:
    """Align raw slice table onto `spine_df` and standardize all 13 discrete cohort bands."""
    merged = spine_df[["order_id"]].merge(slice_raw_df, on="order_id", how="left")

    # 优先使用 order_apply.is_usernew（1=新客首贷，2=老客复借）判定首复贷阶段；
    # is_first 仅代表首次申请而非首笔放款，仅在缺少 is_usernew 时作为历史兼容回退。
    if "is_usernew" in merged.columns and merged["is_usernew"].notna().any():
        loan_stage = np.where(
            pd.to_numeric(merged["is_usernew"], errors="coerce") == 1,
            "first_loan",
            np.where(merged["is_usernew"].notna(), "reloan", "MISSING"),
        )
    elif "is_first" in merged.columns:
        loan_stage = np.where(
            pd.to_numeric(merged["is_first"], errors="coerce") == 1,
            "first_loan",
            np.where(merged["is_first"].notna(), "reloan", "MISSING"),
        )
    elif "repay_count" in merged.columns:
        loan_stage = np.where(
            pd.to_numeric(merged["repay_count"], errors="coerce").fillna(0) == 0,
            "first_loan",
            "reloan",
        )
    else:
        loan_stage = np.full(len(merged), "MISSING", dtype=object)

    out = pd.DataFrame(
        {
            "order_id": merged["order_id"],
            "loan_stage": pd.Series(loan_stage, index=merged.index, dtype="object"),
            "product_id": _clean_cat(merged["product_id"]) if "product_id" in merged.columns else "MISSING",
            "product_period": _clean_cat(merged["product_period"]) if "product_period" in merged.columns else "MISSING",
            "app_package": _clean_cat(merged["app_package"]) if "app_package" in merged.columns else "MISSING",
            "repay_tier": merged["repay_count"].map(_bin_repay_tier) if "repay_count" in merged.columns else "MISSING",
            "active_loan_cnt_band": merged["active_loan_cnt"].map(_bin_active_cnt)
            if "active_loan_cnt" in merged.columns
            else "MISSING",
            "active_loan_amt_band": merged["active_loan_amt"].map(_bin_active_amt)
            if "active_loan_amt" in merged.columns
            else "MISSING",
            "mob_band": merged["reg_mob_days"].map(_bin_mob) if "reg_mob_days" in merged.columns else "MISSING",
            "admin_area": _clean_cat(merged["admin_area"]) if "admin_area" in merged.columns else "MISSING",
            "age_band": merged["age"].map(_bin_age) if "age" in merged.columns else "MISSING",
            "pre_loan_rating": _clean_cat(merged["pre_loan_rating"])
            if "pre_loan_rating" in merged.columns
            else "MISSING",
            "in_loan_rating": _clean_cat(merged["in_loan_rating"]) if "in_loan_rating" in merged.columns else "MISSING",
            "post_loan_rating": _clean_cat(merged["post_loan_rating"])
            if "post_loan_rating" in merged.columns
            else "MISSING",
        },
        index=spine_df.index,
    )
    return out


def check_slice_feature_guard(feature_cols: list[str], profile: CardProfile) -> dict[str, Any]:
    """Check whether any forbidden slice-only or post-loan attribution column is in `feature_cols`."""
    forbidden: set[str] = set(profile.slice_only_forbidden_in_features)
    for dim_name, dim_cfg in profile.slice_dimensions.items():
        if not bool(dim_cfg.get("allow_as_model_feature", True)):
            forbidden.add(dim_name)

    blocked = [c for c in feature_cols if c in forbidden]
    return {
        "passed": len(blocked) == 0,
        "blocked_columns": blocked,
        "forbidden_set": sorted(forbidden),
    }


def assert_no_slice_only_leakage(feature_cols: list[str], profile: CardProfile) -> None:
    """Raise ValueError immediately if any analysis-only slice column enters training features."""
    res = check_slice_feature_guard(feature_cols, profile)
    if not res["passed"]:
        raise ValueError(
            f"Slice-only / post-loan attribution columns forbidden in model features: {res['blocked_columns']}"
        )


def run_sliced_eda(
    slice_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    y: np.ndarray | pd.Series,
    slice_dims: list[str] | None = None,
    top_features: int = 12,
) -> dict[str, Any]:
    """Compute cohort overview, feature IV heterogeneity matrix, and pre-vs-post rating attribution."""
    y_arr = np.asarray(y, dtype=np.int64)
    overall_br = float(np.mean(y_arr)) if len(y_arr) else 0.0
    dims = [d for d in (slice_dims or ALL_13_SLICE_DIMS) if d in slice_df.columns]

    # A. Cohort overview across requested dimensions
    cohort_overview: dict[str, list[dict[str, Any]]] = {}
    for dim in dims:
        tmp = pd.DataFrame({"cohort": slice_df[dim].astype(str), "y": y_arr})
        rows: list[dict[str, Any]] = []
        for cohort_val, grp in tmp.groupby("cohort", sort=True):
            cnt = int(len(grp))
            br = float(grp["y"].mean()) if cnt > 0 else 0.0
            rows.append(
                {
                    "cohort": str(cohort_val),
                    "count": cnt,
                    "share": round(cnt / max(len(y_arr), 1), 4),
                    "bad_rate": round(br, 4),
                    "lift_vs_overall": round(br / overall_br, 4) if overall_br > 0 else 1.0,
                }
            )
        rows.sort(key=lambda r: r["count"], reverse=True)
        cohort_overview[dim] = rows

    # B. Sliced feature IV heterogeneity
    # Pick top_features numeric columns by global IV (excluding slice columns)
    global_ivs: list[tuple[str, float]] = []
    for col in feat_df.columns:
        if col in ALL_13_SLICE_DIMS or col in ("order_id", "user_id", "label_bad"):
            continue
        s = pd.to_numeric(feat_df[col], errors="coerce")
        if s.notna().sum() < 50 or s.std() == 0 or pd.isna(s.std()):
            continue
        iv_g = compute_iv(s, pd.Series(y_arr))
        global_ivs.append((col, iv_g))
    global_ivs.sort(key=lambda x: x[1], reverse=True)
    selected_feats = [c for c, _ in global_ivs[:top_features]]

    heterogeneity_rows: list[dict[str, Any]] = []
    for dim in dims:
        if dim == "post_loan_rating":
            continue
        dim_series = slice_df[dim].astype(str)
        # Keep valid cohorts with >= 30 rows and >= 5 bads & >= 5 goods
        valid_cohorts: list[str] = []
        for cval, grp_idx in dim_series.groupby(dim_series).groups.items():
            idx_arr = list(grp_idx)
            if len(idx_arr) < 30:
                continue
            y_sub = y_arr[idx_arr]
            if int((y_sub == 1).sum()) >= 5 and int((y_sub == 0).sum()) >= 5:
                valid_cohorts.append(str(cval))

        if len(valid_cohorts) < 2:
            continue

        for feat in selected_feats:
            f_series = pd.to_numeric(feat_df[feat], errors="coerce")
            cohort_ivs: dict[str, float] = {}
            for cval in valid_cohorts:
                mask = (dim_series == cval).to_numpy()
                iv_sub = compute_iv(f_series[mask], pd.Series(y_arr[mask]))
                cohort_ivs[cval] = round(iv_sub, 4)

            best_c = max(cohort_ivs, key=lambda k: cohort_ivs[k])
            worst_c = min(cohort_ivs, key=lambda k: cohort_ivs[k])
            spread = round(cohort_ivs[best_c] - cohort_ivs[worst_c], 4)
            rec = (
                "Add interaction term (`dim x feature`) or train sub-segment policy"
                if spread >= 0.15
                else "Stable signal across cohorts"
            )
            heterogeneity_rows.append(
                {
                    "slice_dim": dim,
                    "feature": feat,
                    "iv_spread": spread,
                    "best_cohort": best_c,
                    "best_iv": cohort_ivs[best_c],
                    "worst_cohort": worst_c,
                    "worst_iv": cohort_ivs[worst_c],
                    "cohort_ivs": cohort_ivs,
                    "recommendation": rec,
                }
            )

    heterogeneity_rows.sort(key=lambda r: r["iv_spread"], reverse=True)

    # C. Pre-loan x Post-loan rating false-negative attribution
    post_loan_attribution: dict[str, Any] = {"available": False}
    if "pre_loan_rating" in slice_df.columns and "post_loan_rating" in slice_df.columns:
        pre = slice_df["pre_loan_rating"].astype(str)
        post = slice_df["post_loan_rating"].astype(str)
        good_pre_mask = pre.isin(["A", "B"])
        fn_mask = good_pre_mask & post.isin(["SEVERE_BAD", "REFUSE", "MILD_BAD"])
        ok_mask = good_pre_mask & post.isin(["GOOD", "COOPERATIVE"])
        n_fn = int(fn_mask.sum())
        n_ok = int(ok_mask.sum())
        if n_fn >= 15 and n_ok >= 15:
            sub_y = np.concatenate([np.ones(n_fn, dtype=np.int64), np.zeros(n_ok, dtype=np.int64)])
            attr_rows: list[dict[str, Any]] = []
            for col in feat_df.columns:
                if col in ALL_13_SLICE_DIMS or col in ("order_id", "user_id", "label_bad"):
                    continue
                s = pd.to_numeric(feat_df[col], errors="coerce")
                s_fn = s[fn_mask.to_numpy()].dropna()
                s_ok = s[ok_mask.to_numpy()].dropna()
                if len(s_fn) < 10 or len(s_ok) < 10:
                    continue
                if s_fn.std() == 0 and s_ok.std() == 0 and float(s_fn.mean()) == float(s_ok.mean()):
                    continue
                vals = np.concatenate([s_fn.to_numpy(dtype=np.float64), s_ok.to_numpy(dtype=np.float64)])
                y_pair = np.concatenate([np.ones(len(s_fn), dtype=np.int64), np.zeros(len(s_ok), dtype=np.int64)])
                ks_sep = compute_ks(y_pair, vals)
                attr_rows.append(
                    {
                        "feature": col,
                        "ks_separation": round(ks_sep, 4),
                        "fn_mean": round(float(s_fn.mean()), 4),
                        "ok_mean": round(float(s_ok.mean()), 4),
                    }
                )
            attr_rows.sort(key=lambda r: r["ks_separation"], reverse=True)
            _ = sub_y
            post_loan_attribution = {
                "available": True,
                "pre_good_post_bad_count": n_fn,
                "pre_good_post_good_count": n_ok,
                "top_attribution_features": attr_rows[:10],
            }

    return {
        "overall_bad_rate": round(overall_br, 5),
        "dimensions_profiled": dims,
        "cohort_overview": cohort_overview,
        "feature_heterogeneity": heterogeneity_rows[:15],
        "post_loan_attribution": post_loan_attribution,
    }


def evaluate_by_slices(
    y_true: np.ndarray,
    y_prob_cand: np.ndarray,
    slice_df: pd.DataFrame,
    slice_dims: list[str] | None = None,
    y_prob_champ: np.ndarray | None = None,
    min_group_size: int = 30,
) -> dict[str, Any]:
    """Evaluate Challenger (and optional Champion) KS/AUC across business cohorts."""
    y = np.asarray(y_true, dtype=np.int64)
    p_cand = np.asarray(y_prob_cand, dtype=np.float64)
    p_champ = np.asarray(y_prob_champ, dtype=np.float64) if y_prob_champ is not None else None
    dims = [d for d in (slice_dims or ALL_13_SLICE_DIMS) if d in slice_df.columns]

    results: dict[str, list[dict[str, Any]]] = {}
    degraded: list[dict[str, Any]] = []

    for dim in dims:
        col_vals = slice_df[dim].astype(str).to_numpy()
        unique_vals = sorted(set(col_vals))
        dim_rows: list[dict[str, Any]] = []
        for val in unique_vals:
            mask = col_vals == val
            n = int(mask.sum())
            if n < min_group_size:
                continue
            y_sub = y[mask]
            if len(np.unique(y_sub)) < 2:
                continue
            ks_c = compute_ks(y_sub, p_cand[mask])
            auc_c = float(roc_auc_score(y_sub, p_cand[mask]))
            row: dict[str, Any] = {
                "cohort": val,
                "n": n,
                "bad_rate": round(float(np.mean(y_sub)), 4),
                "challenger_ks": round(ks_c, 4),
                "challenger_auc": round(auc_c, 4),
            }
            if p_champ is not None:
                ks_ch = compute_ks(y_sub, p_champ[mask])
                ks_lift = round(ks_c - ks_ch, 4)
                row["champion_ks"] = round(ks_ch, 4)
                row["ks_lift"] = ks_lift
                if n >= 50 and ks_lift < -0.02:
                    degraded.append({"slice_dim": dim, **row})
            dim_rows.append(row)
        dim_rows.sort(key=lambda r: r["n"], reverse=True)
        if dim_rows:
            results[dim] = dim_rows

    return {
        "slices": results,
        "degraded_cohorts": degraded,
    }


def plot_sliced_iv_heatmap(heterogeneity_rows: list[dict[str, Any]], output_path: Path) -> Path | None:
    """Render Top sliced feature IV heterogeneity matrix to PNG."""
    if not heterogeneity_rows:
        return None
    top_rows = heterogeneity_rows[:12]
    labels = [f"{r['slice_dim']} | {r['feature']}" for r in top_rows]
    best_ivs = [float(r["best_iv"]) for r in top_rows]
    worst_ivs = [float(r["worst_iv"]) for r in top_rows]

    mat = np.column_stack([worst_ivs, best_ivs])
    fig, ax = plt.subplots(figsize=(7.5, max(4.0, 0.4 * len(top_rows) + 1.5)))
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Min Cohort IV", "Max Cohort IV"])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(top_rows)):
        ax.text(0, i, f"{worst_ivs[i]:.3f}\n({top_rows[i]['worst_cohort']})", ha="center", va="center", fontsize=7)
        ax.text(1, i, f"{best_ivs[i]:.3f}\n({top_rows[i]['best_cohort']})", ha="center", va="center", fontsize=7)
    ax.set_title("Cohort Feature Heterogeneity (Min vs Max IV)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path
