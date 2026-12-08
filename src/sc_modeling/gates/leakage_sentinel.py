"""Gate 2: Temporal isolation, entity non-overlap, and fit/transform sentinel tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class SentinelResult:
    """Result of leakage sentinel checks."""

    passed: bool
    checks: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_temporal_and_entity_isolation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    time_col: str,
    entity_col: str,
) -> dict[str, Any]:
    """Assert strict time ordering and zero entity overlap between train and val."""
    train_max = pd.to_datetime(train_df[time_col]).max()
    val_min = pd.to_datetime(val_df[time_col]).min()
    time_ok = bool(val_min > train_max)

    train_entities = set(train_df[entity_col].dropna().astype(str))
    val_entities = set(val_df[entity_col].dropna().astype(str))
    overlap = sorted(train_entities & val_entities)
    entity_ok = len(overlap) == 0

    return {
        "check": "temporal_and_entity_isolation",
        "passed": time_ok and entity_ok,
        "train_max_time": str(train_max),
        "val_min_time": str(val_min),
        "time_strictly_increasing": time_ok,
        "entity_overlap_count": len(overlap),
        "sample_overlap_entities": overlap[:5],
    }


def run_fit_transform_sentinel(
    train_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    transform_pipeline_fn: Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]],
    seed: int = 42,
) -> dict[str, Any]:
    """Perturb 5 validation rows and assert training feature outputs remain bitwise identical.

    If `transform_pipeline_fn(train_df, val_df)` leaks validation statistics into
    the training transformation (e.g., fitting scaler/imputer/encoder on concatenated
    train+val), perturbing `val_raw` changes the training feature matrix and fails.
    """
    base_train_out, _ = transform_pipeline_fn(train_raw.copy(), val_raw.copy())

    perturbed_val = val_raw.copy()
    rng = np.random.default_rng(seed)
    n_perturb = min(5, len(perturbed_val))
    if n_perturb > 0:
        perturb_idx = rng.choice(perturbed_val.index.to_numpy(), size=n_perturb, replace=False)
        num_cols = [
            c
            for c in perturbed_val.columns
            if pd.api.types.is_numeric_dtype(perturbed_val[c])
            and c not in ("order_id", "label_bad")
        ]
        for col in num_cols:
            vals = pd.to_numeric(perturbed_val.loc[perturb_idx, col], errors="coerce").fillna(1.0)
            perturbed_val.loc[perturb_idx, col] = vals * 1e6 + 999.0

    pert_train_out, _ = transform_pipeline_fn(train_raw.copy(), perturbed_val)

    same_cols = list(base_train_out.columns) == list(pert_train_out.columns)
    max_diff = 0.0
    diff_cols: list[str] = []
    if same_cols:
        for col in base_train_out.columns:
            a = pd.to_numeric(base_train_out[col], errors="coerce").to_numpy(dtype=np.float64)
            b = pd.to_numeric(pert_train_out[col], errors="coerce").to_numpy(dtype=np.float64)
            nan_match = np.array_equal(np.isnan(a), np.isnan(b))
            finite_mask = (~np.isnan(a)) & (~np.isnan(b))
            col_diff = float(np.max(np.abs(a[finite_mask] - b[finite_mask]))) if finite_mask.any() else 0.0
            max_diff = max(max_diff, col_diff)
            if (not nan_match) or col_diff > 1e-12:
                diff_cols.append(col)

    passed = same_cols and len(diff_cols) == 0
    return {
        "check": "fit_transform_sentinel",
        "passed": passed,
        "same_columns": same_cols,
        "max_train_diff_after_val_perturbation": max_diff,
        "leaking_columns": diff_cols,
    }


def run_gate2_checks(
    train_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    time_col: str,
    entity_col: str,
    transform_pipeline_fn: Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]],
) -> SentinelResult:
    """Execute all Gate 2 leakage sentinel checks."""
    checks = [
        check_temporal_and_entity_isolation(train_raw, val_raw, time_col, entity_col),
        run_fit_transform_sentinel(train_raw, val_raw, transform_pipeline_fn),
    ]
    return SentinelResult(passed=all(c["passed"] for c in checks), checks=checks)
