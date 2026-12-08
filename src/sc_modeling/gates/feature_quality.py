"""Gate 3: Deterministic feature quality gates (Missing, Inf, Variance, Corr, IV, PSI)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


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
