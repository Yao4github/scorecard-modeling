"""Location trajectory & H3 spatial dispersion miner (`user_location_record`)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mine_location_features(
    spine_order_ids: pd.Series,
    loc_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Aggregate 1-to-N pre-order `user_location_record` rows onto `order_id`."""
    cols = [
        "loc_record_cnt_30d",
        "loc_distinct_h3_cnt_30d",
        "loc_distinct_city_cnt_30d",
        "loc_mock_flag_ratio",
        "loc_avg_accuracy_meters",
        "loc_max_grid_distance_meters",
    ]
    base = pd.DataFrame({"order_id": spine_order_ids})
    if loc_df is None or len(loc_df) == 0:
        for c in cols:
            base[c] = np.nan
        return base[cols]

    df = loc_df.copy()
    df["mock_location_flag"] = pd.to_numeric(df.get("mock_location_flag"), errors="coerce")
    df["gps_accuracy_meters"] = pd.to_numeric(df.get("gps_accuracy_meters"), errors="coerce")
    df["grid_distance_meters"] = pd.to_numeric(df.get("grid_distance_meters"), errors="coerce")

    agg = df.groupby("order_id", as_index=False).agg(
        loc_record_cnt_30d=("order_id", "size"),
        loc_distinct_h3_cnt_30d=("h3_index", "nunique"),
        loc_distinct_city_cnt_30d=("locality", "nunique"),
        loc_mock_flag_ratio=("mock_location_flag", "mean"),
        loc_avg_accuracy_meters=("gps_accuracy_meters", "mean"),
        loc_max_grid_distance_meters=("grid_distance_meters", "max"),
    )

    merged = base.merge(agg, on="order_id", how="left")
    for c in cols:
        merged[c] = pd.to_numeric(merged[c], errors="coerce").astype("float64")
    return merged[cols].set_axis(spine_order_ids.index)
