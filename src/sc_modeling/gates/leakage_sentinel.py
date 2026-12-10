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
    perturb_categorical: bool = True,
) -> dict[str, Any]:
    """Perturb 5 validation rows (numeric + categorical) and assert training outputs stay bitwise identical.

    If `transform_pipeline_fn(train_df, val_df)` leaks validation statistics into
    the training transformation (e.g., fitting scaler/imputer/WoE/frequency maps on
    concatenated train+val), perturbing `val_raw` changes the training feature matrix
    and fails immediately.
    """
    base_train_out, _ = transform_pipeline_fn(train_raw.copy(), val_raw.copy())

    perturbed_val = val_raw.copy()
    rng = np.random.default_rng(seed)
    n_perturb = min(5, len(perturbed_val))
    excluded_exact = {
        "order_id",
        "label_bad",
        "anchor_time",
        "bvn_number",
        "nin_number",
        "natural_person_id",
    }
    excluded_suffixes = ("_time", "_date", "timestamp")
    num_cols: list[str] = []
    cat_cols: list[str] = []

    if n_perturb > 0:
        perturb_idx = rng.choice(perturbed_val.index.to_numpy(), size=n_perturb, replace=False)
        num_cols = [
            c
            for c in perturbed_val.columns
            if pd.api.types.is_numeric_dtype(perturbed_val[c])
            and not pd.api.types.is_bool_dtype(perturbed_val[c])
            and c not in excluded_exact
        ]
        for col in num_cols:
            perturbed_val[col] = pd.to_numeric(perturbed_val[col], errors="coerce").astype("float64")
            vals = perturbed_val.loc[perturb_idx, col].fillna(1.0)
            perturbed_val.loc[perturb_idx, col] = vals * 1e6 + 999.0

        if perturb_categorical:
            cat_cols = [
                c
                for c in perturbed_val.columns
                if c not in excluded_exact
                and not str(c).lower().endswith(excluded_suffixes)
                and (
                    isinstance(perturbed_val[c].dtype, pd.CategoricalDtype)
                    or pd.api.types.is_object_dtype(perturbed_val[c])
                    or pd.api.types.is_string_dtype(perturbed_val[c])
                )
            ]
            for col in cat_cols:
                if isinstance(perturbed_val[col].dtype, pd.CategoricalDtype):
                    perturbed_val[col] = perturbed_val[col].astype("object")
                perturbed_val.loc[perturb_idx, col] = "__SENTINEL_CAT_PERTURB__"

    pert_train_out, _ = transform_pipeline_fn(train_raw.copy(), perturbed_val)

    same_cols = list(base_train_out.columns) == list(pert_train_out.columns)
    max_diff = 0.0
    diff_cols: list[str] = []
    if same_cols:
        for col in base_train_out.columns:
            base_s = base_train_out[col]
            pert_s = pert_train_out[col]
            is_num_pair = pd.api.types.is_numeric_dtype(base_s) and pd.api.types.is_numeric_dtype(pert_s)
            if is_num_pair:
                a = pd.to_numeric(base_s, errors="coerce").to_numpy(dtype=np.float64)
                b = pd.to_numeric(pert_s, errors="coerce").to_numpy(dtype=np.float64)
                nan_match = np.array_equal(np.isnan(a), np.isnan(b))
                finite_mask = (~np.isnan(a)) & (~np.isnan(b))
                col_diff = float(np.max(np.abs(a[finite_mask] - b[finite_mask]))) if finite_mask.any() else 0.0
                max_diff = max(max_diff, col_diff)
                if (not nan_match) or col_diff > 1e-12:
                    diff_cols.append(col)
            else:
                a_str = base_s.astype("object").fillna("__NA__").astype(str).to_numpy()
                b_str = pert_s.astype("object").fillna("__NA__").astype(str).to_numpy()
                if not np.array_equal(a_str, b_str):
                    diff_cols.append(col)
                    max_diff = max(max_diff, 1.0)

    passed = same_cols and len(diff_cols) == 0
    return {
        "check": "fit_transform_sentinel",
        "passed": passed,
        "same_columns": same_cols,
        "max_train_diff_after_val_perturbation": max_diff,
        "leaking_columns": diff_cols,
        "perturbed_numeric_cols_count": len(num_cols),
        "perturbed_categorical_cols_count": len(cat_cols),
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
