"""Primitive 2: Chrono-funnel velocity & lag between lifecycle timestamps."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _to_unix_seconds(series: pd.Series, unit: str = "datetime") -> pd.Series:
    if unit == "unix_sec":
        return pd.to_numeric(series, errors="coerce").astype(np.float64)
    if unit == "unix_ms":
        return pd.to_numeric(series, errors="coerce").astype(np.float64) / 1000.0
    dt = pd.to_datetime(series, errors="coerce")
    valid = dt.notna()
    res = pd.Series(np.nan, index=series.index, dtype=np.float64)
    if valid.any():
        res.loc[valid] = dt.loc[valid].astype("int64").astype(np.float64) / 1e9
    return res


def compute_funnel_transition_features(
    spine_df: pd.DataFrame,
    stage_df: pd.DataFrame | None,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute elapsed seconds, ratios, and rush flags across user onboarding & order funnels."""
    cfg = params or {}
    id_col = str(cfg.get("id_col", "order_id"))
    prefix = str(cfg.get("prefix", "fnl"))

    if stage_df is None or len(stage_df) == 0:
        return pd.DataFrame({id_col: spine_df[id_col].to_numpy()})

    merged = spine_df[[id_col]].merge(stage_df.drop_duplicates(subset=[id_col]), on=id_col, how="left")
    out = pd.DataFrame({id_col: merged[id_col].to_numpy()})

    unit_map: dict[str, str] = dict(cfg.get("unit_map", {}))
    ts_cache: dict[str, pd.Series] = {}
    for col, unit in unit_map.items():
        if col in merged.columns:
            ts_cache[col] = _to_unix_seconds(merged[col], unit=unit)

    for pair in cfg.get("transitions", []):
        from_col = str(pair["from_col"])
        to_col = str(pair["to_col"])
        out_name = str(pair.get("out_col", f"{prefix}_{from_col}_to_{to_col}_sec"))
        if from_col not in merged.columns or to_col not in merged.columns:
            out[out_name] = np.nan
            continue
        t_from = ts_cache.get(from_col)
        if t_from is None:
            t_from = _to_unix_seconds(merged[from_col], unit=unit_map.get(from_col, "datetime"))
            ts_cache[from_col] = t_from
        t_to = ts_cache.get(to_col)
        if t_to is None:
            t_to = _to_unix_seconds(merged[to_col], unit=unit_map.get(to_col, "datetime"))
            ts_cache[to_col] = t_to

        delta = (t_to - t_from).where((t_to - t_from) >= 0.0, np.nan)
        out[out_name] = delta.astype(np.float64)
        rush_sec = pair.get("rush_lt_sec")
        if rush_sec is not None:
            out[f"{out_name}_rush_flag"] = np.where(delta.notna() & (delta < float(rush_sec)), 1.0, 0.0)

    for col in cfg.get("passthrough_numeric_cols", []):
        if col in merged.columns:
            out[f"{prefix}_{col}"] = pd.to_numeric(merged[col], errors="coerce").astype(np.float64)

    return out
