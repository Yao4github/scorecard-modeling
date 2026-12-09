"""Primitive 6: UG-only Mobile Wallet & GSM panel feature generator (`radar_dt_phill_customer`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_ug_wallet_features(
    spine_df: pd.DataFrame,
    wallet_df: pd.DataFrame | None,
    country: str = "UG",
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Derive Uganda MoMo/GSM behavioral velocities strictly under `country == 'UG'` and `date_key < DATE(anchor_time)`."""
    if country.upper() != "UG":
        raise PermissionError(
            f"COUNTRY_ISOLATION_VIOLATION: ug_wallet_panel is strictly restricted to Uganda (UG), got `{country}`."
        )

    cfg = params or {}
    id_col = str(cfg.get("id_col", "order_id"))
    anchor_col = str(cfg.get("anchor_col", "anchor_time"))

    if wallet_df is None or len(wallet_df) == 0:
        return pd.DataFrame({id_col: spine_df[id_col].to_numpy()})

    work = wallet_df.copy()
    if anchor_col not in work.columns:
        work = work.merge(spine_df[[id_col, anchor_col]].drop_duplicates(subset=[id_col]), on=id_col, how="inner")

    if "wallet_date_key" in work.columns:
        dk = pd.to_datetime(work["wallet_date_key"], errors="coerce").dt.normalize()
        anc_d = pd.to_datetime(work[anchor_col], errors="coerce").dt.normalize()
        valid_pit = dk.isna() | (dk < anc_d)
        work = work[valid_pit].copy()

    merged = spine_df[[id_col]].merge(work.drop_duplicates(subset=[id_col]), on=id_col, how="left")
    out = pd.DataFrame({id_col: merged[id_col].to_numpy()})

    def _num(col: str) -> pd.Series:
        if col in merged.columns:
            return pd.to_numeric(merged[col], errors="coerce").astype(np.float64)
        return pd.Series(np.nan, index=merged.index, dtype=np.float64)

    dep_1m = _num("mom_deposit_amt_1m")
    dep_3m = _num("mom_deposit_amt_3m")
    dep_6m = _num("mom_deposit_amt_6m")
    wdr_3m = _num("mom_withdrawal_amt_3m")
    p2p_send_3m = _num("mom_p2p_send_amt_3m")
    p2p_recv_3m = _num("mom_p2p_received_amt_3m")
    bill_3m = _num("mom_bill_payment_amt_3m")
    active_1m = _num("gsm_active_days_qty_1m")
    active_3m = _num("gsm_active_days_qty_3m")
    blocked_3m = _num("gsm_times_blocked_po_qty_3m")
    nta_3m = _num("gsm_nta_amt_3m")

    out["ug_mom_deposit_velocity_1m_3m"] = dep_1m / ((dep_3m / 3.0) + 1.0)
    out["ug_mom_deposit_trend_3m_6m"] = dep_3m / ((dep_6m / 2.0) + 1.0)
    out["ug_mom_withdrawal_deposit_ratio_3m"] = wdr_3m / (dep_3m + 1.0)
    out["ug_mom_net_inflow_3m"] = dep_3m - wdr_3m
    out["ug_mom_p2p_net_ratio_3m"] = (p2p_recv_3m - p2p_send_3m) / (p2p_recv_3m + p2p_send_3m + 1.0)
    out["ug_mom_bill_payment_share_3m"] = bill_3m / (wdr_3m + 1.0)
    out["ug_gsm_active_ratio_1m"] = (active_1m / 30.0).clip(0.0, 1.0)
    out["ug_gsm_blocked_po_3m"] = blocked_3m
    out["ug_gsm_nta_per_active_day_3m"] = nta_3m / (active_3m + 1.0)
    out["ug_wallet_has_record"] = np.where(dep_3m.notna() | active_3m.notna(), 1.0, 0.0)
    return out
