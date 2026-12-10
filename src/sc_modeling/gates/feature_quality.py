"""Gate 3: Deterministic feature quality gates (Missing, Inf, Variance, Corr, IV, PSI)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


@dataclass
class FeatureQualityResult:
    """Structured result for Gate 3 quality audit."""

    passed: bool
    features: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and target distributions."""
    exp_vals = pd.to_numeric(expected, errors="coerce").dropna().to_numpy(dtype=np.float64)
    act_vals = pd.to_numeric(actual, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if len(exp_vals) < 10 or len(act_vals) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp_vals, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_cnt, _ = np.histogram(exp_vals, bins=edges)
    act_cnt, _ = np.histogram(act_vals, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_cnt / max(len(exp_vals), 1), eps, None)
    act_pct = np.clip(act_cnt / max(len(act_vals), 1), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_iv(feature: pd.Series, target: pd.Series, bins: int = 10) -> float:
    """Compute 10-bin Information Value (IV) on binary target (0/1)."""
    df = pd.DataFrame({"x": pd.to_numeric(feature, errors="coerce"), "y": pd.to_numeric(target, errors="coerce")})
    df = df.dropna(subset=["y"])
    total_bad = float((df["y"] == 1).sum())
    total_good = float((df["y"] == 0).sum())
    if total_bad == 0 or total_good == 0:
        return 0.0

    valid = df.dropna(subset=["x"]).copy()
    if len(valid) == 0:
        return 0.0

    if valid["x"].nunique() <= bins:
        valid["bin"] = valid["x"].astype(str)
    else:
        valid["bin"] = pd.qcut(valid["x"], q=bins, duplicates="drop").astype(str)

    if df["x"].isna().any():
        missing_df = df[df["x"].isna()].copy()
        missing_df["bin"] = "__MISSING__"
        binned = pd.concat([valid[["bin", "y"]], missing_df[["bin", "y"]]], ignore_index=True)
    else:
        binned = valid[["bin", "y"]]

    grouped = binned.groupby("bin", observed=False)["y"].agg(
        bad=lambda s: float((s == 1).sum()),
        good=lambda s: float((s == 0).sum()),
    )
    eps = 0.5
    dist_bad = (grouped["bad"] + eps) / (total_bad + eps * len(grouped))
    dist_good = (grouped["good"] + eps) / (total_good + eps * len(grouped))
    iv = float(np.sum((dist_bad - dist_good) * np.log(dist_bad / dist_good)))
    return iv


def evaluate_feature_quality(
    train_feat_df: pd.DataFrame,
    val_feat_df: pd.DataFrame,
    train_target: pd.Series,
    candidate_cols: list[str],
    baseline_cols: list[str],
    thresholds: dict[str, Any],
) -> FeatureQualityResult:
    """Audit candidate features against missing/Inf/variance/correlation/PSI/IV thresholds."""
    max_missing = float(thresholds.get("max_missing_rate", 0.95))
    max_abs_corr = float(thresholds.get("max_abs_corr", 0.95))
    warn_psi = float(thresholds.get("warn_psi", 0.15))
    max_psi = float(thresholds.get("max_psi", 0.25))
    min_iv = float(thresholds.get("min_iv", 0.02))

    reports: list[dict[str, Any]] = []
    all_passed = True

    base_existing = [c for c in baseline_cols if c in train_feat_df.columns]
    for col in candidate_cols:
        s_train = pd.to_numeric(train_feat_df[col], errors="coerce")
        s_val = pd.to_numeric(val_feat_df[col], errors="coerce")

        missing_rate = float(s_train.isna().mean())
        has_inf = bool(np.isinf(s_train.to_numpy(dtype=np.float64)).any() or np.isinf(s_val.to_numpy(dtype=np.float64)).any())
        std_val = float(s_train.dropna().std()) if s_train.dropna().shape[0] > 1 else 0.0
        iv_val = compute_iv(s_train, train_target)
        psi_val = compute_psi(s_train, s_val)

        max_corr = 0.0
        most_corr_col = ""
        for bcol in base_existing:
            if bcol == col:
                continue
            sb = pd.to_numeric(train_feat_df[bcol], errors="coerce")
            pair = pd.DataFrame({"a": s_train, "b": sb}).dropna()
            if len(pair) > 20 and pair["a"].std() > 0 and pair["b"].std() > 0:
                corr = abs(float(pair["a"].corr(pair["b"])))
                if corr > max_corr:
                    max_corr = corr
                    most_corr_col = bcol

        reasons: list[str] = []
        warnings: list[str] = []
        if has_inf:
            reasons.append("contains_inf")
        if missing_rate > max_missing:
            reasons.append(f"missing_rate={missing_rate:.3f}>{max_missing}")
        if std_val <= 1e-12:
            reasons.append("zero_variance")
        if max_corr > max_abs_corr:
            reasons.append(f"high_corr={max_corr:.3f}>{max_abs_corr} ({most_corr_col})")
        if psi_val > max_psi:
            reasons.append(f"psi={psi_val:.3f}>{max_psi}")
        elif psi_val > warn_psi:
            warnings.append(f"psi_warn={psi_val:.3f}>{warn_psi}")
        if iv_val < min_iv:
            reasons.append(f"low_iv={iv_val:.4f}<{min_iv}")

        status = "FAIL" if reasons else ("WARN" if warnings else "PASS")
        if status == "FAIL":
            all_passed = False

        reports.append(
            {
                "feature": col,
                "status": status,
                "missing_rate": round(missing_rate, 4),
                "has_inf": has_inf,
                "std": round(std_val, 6),
                "iv": round(iv_val, 4),
                "psi": round(psi_val, 4),
                "max_abs_corr": round(max_corr, 4),
                "most_corr_feature": most_corr_col,
                "reasons": reasons,
                "warnings": warnings,
            }
        )

    return FeatureQualityResult(passed=all_passed, features=reports)


def _norm_cat_series(s: pd.Series) -> pd.Series:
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


def compute_categorical_psi(expected: pd.Series, actual: pd.Series, min_count: int = 20) -> float:
    """Compute discrete PSI on raw categorical strings using expected-period rare collapsing."""
    exp_norm = _norm_cat_series(expected)
    act_norm = _norm_cat_series(actual)
    if len(exp_norm) < 10 or len(act_norm) < 10:
        return 0.0

    vc = exp_norm.value_counts()
    frequent = set(vc[vc >= min_count].index)
    exp_col = exp_norm.where(exp_norm.isin(frequent) | (exp_norm == "__MISSING__"), "__RARE__")
    act_col = act_norm.where(act_norm.isin(frequent) | (act_norm == "__MISSING__"), "__RARE__")

    cats = sorted(set(exp_col.unique()) | set(act_col.unique()))
    exp_counts = exp_col.value_counts()
    act_counts = act_col.value_counts()

    eps = 1e-6
    psi_val = 0.0
    n_exp = float(len(exp_col))
    n_act = float(len(act_col))
    for cat in cats:
        p_exp = max(float(exp_counts.get(cat, 0)) / n_exp, eps)
        p_act = max(float(act_counts.get(cat, 0)) / n_act, eps)
        psi_val += (p_act - p_exp) * float(np.log(p_act / p_exp))
    return float(psi_val)


def _spearman_corr_safe(x: pd.Series, y: pd.Series) -> float:
    sub = pd.DataFrame(
        {
            "x": pd.to_numeric(x, errors="coerce"),
            "y": pd.to_numeric(y, errors="coerce"),
        }
    ).dropna()
    if len(sub) < 20 or sub["x"].nunique() <= 1 or sub["y"].nunique() <= 1:
        return 0.0
    rho, _ = spearmanr(sub["x"].to_numpy(dtype=np.float64), sub["y"].to_numpy(dtype=np.float64))
    return float(rho) if np.isfinite(rho) else 0.0


def check_cross_period_stability(
    df_feat: pd.DataFrame,
    target: pd.Series,
    time_series: pd.Series,
    feature_cols: list[str],
    raw_cat_map: dict[str, str] | None = None,
    min_group_n: int = 50,
    split_quantile: float = 0.5,
    min_abs_corr: float = 0.005,
    max_psi: float = 0.25,
) -> dict[str, Any]:
    """Audit Early vs Recent Spearman sign consistency and PSI across chronological halves."""
    ts = pd.to_datetime(time_series, errors="coerce")
    y_num = pd.to_numeric(target, errors="coerce")
    valid_mask = ts.notna() & y_num.notna()
    n_valid = int(valid_mask.sum())
    if n_valid < max(2 * min_group_n, 40):
        return {
            "passed": True,
            "skipped": True,
            "reason": f"insufficient_samples ({n_valid} < {2 * min_group_n})",
            "early_n": 0,
            "recent_n": 0,
            "stable_features": list(feature_cols),
            "reversed_features": [],
            "high_psi_features": [],
            "details": [],
        }

    ts_valid = ts[valid_mask]
    cutoff = ts_valid.quantile(split_quantile)
    early_mask = valid_mask & (ts <= cutoff)
    recent_mask = valid_mask & (ts > cutoff)
    # Tie-breaker on timestamp quantile if median split collapses rows into one side
    if int(early_mask.sum()) < min_group_n or int(recent_mask.sum()) < min_group_n:
        order = ts_valid.sort_values(kind="mergesort").index
        half = max(1, int(len(order) * split_quantile))
        early_idx = order[:half]
        recent_idx = order[half:]
        early_mask = df_feat.index.isin(early_idx)
        recent_mask = df_feat.index.isin(recent_idx)

    early_n = int(early_mask.sum())
    recent_n = int(recent_mask.sum())
    if early_n < min_group_n or recent_n < min_group_n:
        return {
            "passed": True,
            "skipped": True,
            "reason": f"insufficient_period_split (early={early_n}, recent={recent_n} < {min_group_n})",
            "early_n": early_n,
            "recent_n": recent_n,
            "stable_features": list(feature_cols),
            "reversed_features": [],
            "high_psi_features": [],
            "details": [],
        }

    cat_map = dict(raw_cat_map or {})
    stable_features: list[str] = []
    reversed_features: list[str] = []
    high_psi_features: list[str] = []
    details: list[dict[str, Any]] = []

    y_early = y_num[early_mask]
    y_recent = y_num[recent_mask]

    for col in feature_cols:
        if col not in df_feat.columns:
            continue
        corr_early = _spearman_corr_safe(df_feat.loc[early_mask, col], y_early)
        corr_recent = _spearman_corr_safe(df_feat.loc[recent_mask, col], y_recent)

        raw_cat_col = cat_map.get(col)
        if raw_cat_col and raw_cat_col in df_feat.columns:
            psi_val = compute_categorical_psi(df_feat.loc[early_mask, raw_cat_col], df_feat.loc[recent_mask, raw_cat_col])
            psi_mode = f"categorical:{raw_cat_col}"
        else:
            psi_val = compute_psi(df_feat.loc[early_mask, col], df_feat.loc[recent_mask, col])
            psi_mode = "numeric"

        sign_reversed = bool(
            abs(corr_early) >= min_abs_corr
            and abs(corr_recent) >= min_abs_corr
            and (corr_early * corr_recent < 0.0)
        )
        high_psi = bool(psi_val > max_psi)

        if sign_reversed:
            reversed_features.append(col)
        if high_psi:
            high_psi_features.append(col)
        if not sign_reversed and not high_psi:
            stable_features.append(col)

        details.append(
            {
                "feature": col,
                "corr_early": round(corr_early, 5),
                "corr_recent": round(corr_recent, 5),
                "psi_early_recent": round(psi_val, 4),
                "psi_mode": psi_mode,
                "sign_reversed": sign_reversed,
                "high_psi": high_psi,
            }
        )

    passed = (len(reversed_features) == 0) and (len(high_psi_features) == 0)
    return {
        "passed": passed,
        "skipped": False,
        "early_n": early_n,
        "recent_n": recent_n,
        "stable_features": stable_features,
        "reversed_features": reversed_features,
        "high_psi_features": high_psi_features,
        "details": details,
    }
