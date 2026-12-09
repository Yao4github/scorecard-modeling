"""Primitive 3: Strictly chronological cross-tenant natural-person co-debt graph miner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_co_debt_features(
    spine_df: pd.DataFrame,
    co_debt_df: pd.DataFrame | None,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute cross-tenant co-debt pressure strictly where `hist_create_time < anchor_time`.

    Each spine order aggregates ONLY its own matched pre-anchor rows from `co_debt_df`,
    ensuring zero future cross-tenant leakage and bitwise invariance to validation perturbations.
    """
    cfg = params or {}
    id_col = str(cfg.get("id_col", "order_id"))
    anchor_col = str(cfg.get("anchor_col", "anchor_time"))
    hist_time_col = str(cfg.get("hist_time_col", "hist_create_time"))
    hist_tenant_col = str(cfg.get("hist_tenant_col", "hist_tenant_id"))
    hist_amt_col = str(cfg.get("hist_amt_col", "hist_loan_amount"))
    hist_due_col = str(cfg.get("hist_due_col", "hist_first_must_refund_time"))
    prefix = str(cfg.get("prefix", "cd"))

    out = pd.DataFrame(
        {
            id_col: spine_df[id_col].to_numpy(),
            f"{prefix}_prior_tenant_cnt": 0.0,
            f"{prefix}_prior_order_cnt_7d": 0.0,
            f"{prefix}_prior_order_cnt_30d": 0.0,
            f"{prefix}_prior_order_cnt_total": 0.0,
            f"{prefix}_prior_loan_amt_sum_30d": 0.0,
            f"{prefix}_prior_loan_amt_max": 0.0,
            f"{prefix}_active_unmatured_cnt": 0.0,
            f"{prefix}_days_since_last_app": np.nan,
        }
    )

    if co_debt_df is None or len(co_debt_df) == 0 or hist_time_col not in co_debt_df.columns:
        return out

    work = co_debt_df.copy()
    if anchor_col not in work.columns:
        anchor_map = spine_df[[id_col, anchor_col]].drop_duplicates(subset=[id_col])
        work = work.merge(anchor_map, on=id_col, how="inner")

    if "tenant_id" in spine_df.columns and "tenant_id" not in work.columns:
        t_map = spine_df[[id_col, "tenant_id"]].drop_duplicates(subset=[id_col])
        work = work.merge(t_map, on=id_col, how="inner")

    work["_h_ts"] = pd.to_datetime(work[hist_time_col], errors="coerce")
    work["_anc_ts"] = pd.to_datetime(work[anchor_col], errors="coerce")
    mask = work["_h_ts"].notna() & work["_anc_ts"].notna() & (work["_h_ts"] < work["_anc_ts"])
    if "tenant_id" in work.columns and hist_tenant_col in work.columns:
        mask &= work[hist_tenant_col] != work["tenant_id"]

    work = work[mask].copy()
    if len(work) == 0:
        return out

    work["_delta_days"] = (work["_anc_ts"] - work["_h_ts"]).dt.total_seconds() / 86400.0
    work["_amt"] = (
        pd.to_numeric(work[hist_amt_col], errors="coerce").fillna(0.0)
        if hist_amt_col in work.columns
        else 0.0
    )

    out[f"{prefix}_prior_order_cnt_total"] = (
        out[id_col].map(work.groupby(id_col).size()).fillna(0.0).astype(np.float64)
    )
    if hist_tenant_col in work.columns:
        out[f"{prefix}_prior_tenant_cnt"] = (
            out[id_col].map(work.groupby(id_col)[hist_tenant_col].nunique()).fillna(0.0).astype(np.float64)
        )

    out[f"{prefix}_prior_loan_amt_max"] = (
        out[id_col].map(work.groupby(id_col)["_amt"].max()).fillna(0.0).astype(np.float64)
    )
    out[f"{prefix}_days_since_last_app"] = (
        out[id_col].map(work.groupby(id_col)["_delta_days"].min()).astype(np.float64)
    )

    sub7 = work[work["_delta_days"] <= 7.0]
    out[f"{prefix}_prior_order_cnt_7d"] = (
        out[id_col].map(sub7.groupby(id_col).size()).fillna(0.0).astype(np.float64)
    )

    sub30 = work[work["_delta_days"] <= 30.0]
    out[f"{prefix}_prior_order_cnt_30d"] = (
        out[id_col].map(sub30.groupby(id_col).size()).fillna(0.0).astype(np.float64)
    )
    out[f"{prefix}_prior_loan_amt_sum_30d"] = (
        out[id_col].map(sub30.groupby(id_col)["_amt"].sum()).fillna(0.0).astype(np.float64)
    )

    if hist_due_col in work.columns:
        due_ts = pd.to_datetime(work[hist_due_col], errors="coerce")
        active_sub = work[due_ts.notna() & (due_ts > work["_anc_ts"])]
        out[f"{prefix}_active_unmatured_cnt"] = (
            out[id_col].map(active_sub.groupby(id_col).size()).fillna(0.0).astype(np.float64)
        )

    return out
