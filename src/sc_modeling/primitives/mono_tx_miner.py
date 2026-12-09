"""Primitive 5: NG-only Mono Open Banking transaction & authorization miner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_mono_tx_features(
    spine_df: pd.DataFrame,
    mono_df: pd.DataFrame | None,
    country: str = "NG",
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Mine Mono Open Banking cashflow signals strictly for NG and pre-anchor transactions."""
    if country.upper() != "NG":
        raise PermissionError(
            f"COUNTRY_ISOLATION_VIOLATION: mono_tx_miner is strictly restricted to Nigeria (NG), got `{country}`."
        )

    cfg = params or {}
    id_col = str(cfg.get("id_col", "order_id"))
    anchor_col = str(cfg.get("anchor_col", "anchor_time"))

    out = pd.DataFrame(
        {
            id_col: spine_df[id_col].to_numpy(),
            "mono_has_authorized": 0.0,
            "mono_balance_log": np.nan,
            "mono_tx_count_30d": np.nan,
            "mono_inflow_30d_sum": np.nan,
            "mono_outflow_30d_sum": np.nan,
            "mono_net_cashflow_30d": np.nan,
            "mono_credit_debit_ratio_30d": np.nan,
            "mono_min_balance_30d": np.nan,
            "mono_salary_inflow_hit": np.nan,
            "mono_risk_outflow_cnt_30d": np.nan,
            "mono_auth_lag_hours": np.nan,
        }
    )

    if mono_df is None or len(mono_df) == 0:
        return out

    work = mono_df.copy()
    if anchor_col not in work.columns:
        work = work.merge(spine_df[[id_col, anchor_col]].drop_duplicates(subset=[id_col]), on=id_col, how="inner")

    work["_anc_ts"] = pd.to_datetime(work[anchor_col], errors="coerce")
    if "mono_auth_time" in work.columns:
        work["_auth_ts"] = pd.to_datetime(work["mono_auth_time"], errors="coerce")
        work = work[work["_auth_ts"].notna() & work["_anc_ts"].notna() & (work["_auth_ts"] < work["_anc_ts"])].copy()

    if len(work) == 0:
        return out

    auth_ids = set(work[id_col].dropna().tolist())
    hit_mask = out[id_col].isin(auth_ids)
    out.loc[hit_mask, "mono_has_authorized"] = 1.0

    # Account-level balance & auth lag
    acct_grp = work.groupby(id_col)
    if "mono_balance_amount" in work.columns:
        bal = pd.to_numeric(work["mono_balance_amount"], errors="coerce")
        bal_s = work.assign(_bal=bal).groupby(id_col)["_bal"].first()
        mapped_bal = out[id_col].map(bal_s)
        out.loc[hit_mask, "mono_balance_log"] = np.log1p(np.maximum(0.0, mapped_bal.loc[hit_mask].fillna(0.0)))

    if "_auth_ts" in work.columns:
        lag_h = ((work["_anc_ts"] - work["_auth_ts"]).dt.total_seconds() / 3600.0).clip(lower=0.0)
        lag_s = work.assign(_lag=lag_h).groupby(id_col)["_lag"].min()
        out.loc[hit_mask, "mono_auth_lag_hours"] = out[id_col].map(lag_s).loc[hit_mask]

    # Filter transactions strictly < anchor_time and within 30d
    if "tx_time" in work.columns:
        tx_col = "tx_create_time" if "tx_create_time" in work.columns else "tx_time"
        work["_tx_ts"] = pd.to_datetime(work[tx_col], errors="coerce")
        tx = work[work["_tx_ts"].notna() & (work["_tx_ts"] < work["_anc_ts"])].copy()
        tx["_delta_days"] = (tx["_anc_ts"] - tx["_tx_ts"]).dt.total_seconds() / 86400.0
        tx30 = tx[(tx["_delta_days"] >= 0.0) & (tx["_delta_days"] <= 30.0)].copy()

        if len(tx30) > 0:
            tx30["_amt"] = pd.to_numeric(tx30.get("tx_amount", 0.0), errors="coerce").fillna(0.0)
            tx30["_type"] = tx30.get("tx_type", "").astype(str).str.lower()

            cnt_s = tx30.groupby(id_col).size()
            out.loc[hit_mask, "mono_tx_count_30d"] = out[id_col].map(cnt_s).fillna(0.0).loc[hit_mask]

            inflow_s = tx30[tx30["_type"] == "credit"].groupby(id_col)["_amt"].sum()
            outflow_s = tx30[tx30["_type"] == "debit"].groupby(id_col)["_amt"].sum()
            inflow_v = out[id_col].map(inflow_s).fillna(0.0)
            outflow_v = out[id_col].map(outflow_s).fillna(0.0)

            out.loc[hit_mask, "mono_inflow_30d_sum"] = inflow_v.loc[hit_mask]
            out.loc[hit_mask, "mono_outflow_30d_sum"] = outflow_v.loc[hit_mask]
            out.loc[hit_mask, "mono_net_cashflow_30d"] = (inflow_v - outflow_v).loc[hit_mask]
            out.loc[hit_mask, "mono_credit_debit_ratio_30d"] = (
                inflow_v / (outflow_v + 1.0)
            ).loc[hit_mask]

            if "tx_balance" in tx30.columns:
                tx30["_tbal"] = pd.to_numeric(tx30["tx_balance"], errors="coerce")
                min_bal_s = tx30.groupby(id_col)["_tbal"].min()
                out.loc[hit_mask, "mono_min_balance_30d"] = out[id_col].map(min_bal_s).loc[hit_mask]

            narr = tx30.get("narration", tx30.get("tx_narration", pd.Series("", index=tx30.index))).astype(str).str.lower()
            sal_hit = tx30[(tx30["_type"] == "credit") & narr.str.contains("salary|payroll|wage", regex=True)].groupby(id_col).size()
            risk_out = tx30[(tx30["_type"] == "debit") & narr.str.contains("bet|gambl|sporty|loan|repay|branch|carbon|fairmoney", regex=True)].groupby(id_col).size()
            out.loc[hit_mask, "mono_salary_inflow_hit"] = (
                (out[id_col].map(sal_hit).fillna(0.0) > 0).astype(np.float64).loc[hit_mask]
            )
            out.loc[hit_mask, "mono_risk_outflow_cnt_30d"] = out[id_col].map(risk_out).fillna(0.0).loc[hit_mask]
        elif len(acct_grp) > 0:
            out.loc[hit_mask, "mono_tx_count_30d"] = 0.0

    return out
