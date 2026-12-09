"""Primitive 1: PIT-safe multi-window event aggregator (clicks, swaps, reinstalls, inquiries, logs)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_event_window_features(
    spine_df: pd.DataFrame,
    events_df: pd.DataFrame | None,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Aggregate pre-anchor events strictly where `event_time < anchor_time` over sliding windows."""
    cfg = params or {}
    id_col = str(cfg.get("id_col", "order_id"))
    anchor_col = str(cfg.get("anchor_col", "anchor_time"))
    time_col = str(cfg.get("time_col", "event_time"))
    value_col = cfg.get("value_col")
    group_col = cfg.get("group_col")
    prefix = str(cfg.get("prefix", "ev"))
    windows_days = [int(w) for w in cfg.get("windows_days", [7, 30, 90])]

    out = pd.DataFrame({id_col: spine_df[id_col].to_numpy()})
    for w in windows_days:
        out[f"{prefix}_cnt_{w}d"] = 0.0
        if value_col:
            out[f"{prefix}_sum_{w}d"] = 0.0
            out[f"{prefix}_max_{w}d"] = 0.0
        if group_col:
            out[f"{prefix}_nunique_{w}d"] = 0.0
    out[f"{prefix}_recency_days"] = np.nan

    if events_df is None or len(events_df) == 0 or time_col not in events_df.columns:
        if len(windows_days) >= 2:
            out[f"{prefix}_burst_{windows_days[0]}d_{windows_days[-1]}d"] = 0.0
        return out

    work = events_df.copy()
    if anchor_col not in work.columns:
        anchor_map = spine_df[[id_col, anchor_col]].drop_duplicates(subset=[id_col])
        work = work.merge(anchor_map, on=id_col, how="inner")

    work["_ev_ts"] = pd.to_datetime(work[time_col], errors="coerce")
    work["_anc_ts"] = pd.to_datetime(work[anchor_col], errors="coerce")
    # Strict Point-in-Time guard: drop any event at or after anchor_time
    work = work[work["_ev_ts"].notna() & work["_anc_ts"].notna() & (work["_ev_ts"] < work["_anc_ts"])].copy()
    if len(work) == 0:
        if len(windows_days) >= 2:
            out[f"{prefix}_burst_{windows_days[0]}d_{windows_days[-1]}d"] = 0.0
        return out

    work["_delta_days"] = (work["_anc_ts"] - work["_ev_ts"]).dt.total_seconds() / 86400.0
    recency = work.groupby(id_col)["_delta_days"].min().rename(f"{prefix}_recency_days")
    out = out.drop(columns=[f"{prefix}_recency_days"]).merge(recency, on=id_col, how="left")

    for w in windows_days:
        sub = work[work["_delta_days"] <= float(w)]
        cnt_s = sub.groupby(id_col).size().rename("_cnt")
        mapped_cnt = out[id_col].map(cnt_s).fillna(0.0).astype(np.float64)
        out[f"{prefix}_cnt_{w}d"] = mapped_cnt

        if value_col and value_col in sub.columns:
            num_vals = pd.to_numeric(sub[value_col], errors="coerce").fillna(0.0)
            sub_val = sub.assign(_val=num_vals)
            sum_s = sub_val.groupby(id_col)["_val"].sum()
            max_s = sub_val.groupby(id_col)["_val"].max()
            out[f"{prefix}_sum_{w}d"] = out[id_col].map(sum_s).fillna(0.0).astype(np.float64)
            out[f"{prefix}_max_{w}d"] = out[id_col].map(max_s).fillna(0.0).astype(np.float64)

        if group_col and group_col in sub.columns:
            uniq_s = sub.groupby(id_col)[group_col].nunique(dropna=True)
            out[f"{prefix}_nunique_{w}d"] = out[id_col].map(uniq_s).fillna(0.0).astype(np.float64)

    if len(windows_days) >= 2:
        short_w, long_w = windows_days[0], windows_days[-1]
        out[f"{prefix}_burst_{short_w}d_{long_w}d"] = (
            out[f"{prefix}_cnt_{short_w}d"] / (out[f"{prefix}_cnt_{long_w}d"] + 1.0)
        )
    return out
