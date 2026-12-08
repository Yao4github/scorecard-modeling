"""Fold-safe smoothed WoE encoder for categorical device attributes."""

from __future__ import annotations

import numpy as np
import pandas as pd


class FoldWoEEncoder:
    """Smoothed Weight-of-Evidence encoder strictly fitted on training fold only."""

    def __init__(self, cols: list[str], smoothing: float = 10.0) -> None:
        self.cols = list(cols)
        self.smoothing = float(smoothing)
        self._woe_maps: dict[str, dict[str, float]] = {}

    def fit(self, df: pd.DataFrame, y: np.ndarray | pd.Series) -> FoldWoEEncoder:
        y_arr = np.asarray(y, dtype=np.float64)
        total_bad = float(np.sum(y_arr == 1.0))
        total_good = float(np.sum(y_arr == 0.0))
        if total_bad <= 0 or total_good <= 0:
            self._woe_maps = {c: {} for c in self.cols}
            return self

        prior_log_odds = np.log(total_bad / total_good)
        self._woe_maps = {}

        for col in self.cols:
            if col not in df.columns:
                self._woe_maps[col] = {}
                continue
            vals = df[col].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
            tmp = pd.DataFrame({"k": vals, "y": y_arr})
            grp = tmp.groupby("k", observed=False)["y"].agg(
                cnt="size",
                bad=lambda s: float(np.sum(s == 1.0)),
                good=lambda s: float(np.sum(s == 0.0)),
            )
            col_map: dict[str, float] = {}
            for k, row in grp.iterrows():
                bad_rate_dist = (row["bad"] + 0.5) / (total_bad + 1.0)
                good_rate_dist = (row["good"] + 0.5) / (total_good + 1.0)
                raw_woe = float(np.log(bad_rate_dist / good_rate_dist))
                # Shrink small categories toward 0.0 (neutral log-odds relative to prior)
                weight = float(row["cnt"]) / (float(row["cnt"]) + self.smoothing)
                _ = prior_log_odds
                col_map[str(k)] = round(weight * raw_woe, 6)
            self._woe_maps[col] = col_map
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in self.cols:
            feat_name = f"dev_{col}_woe"
            if col not in df.columns:
                out[feat_name] = 0.0
                continue
            vals = df[col].fillna("__MISSING__").astype(str).str.strip().replace({"": "__MISSING__"})
            mapping = self._woe_maps.get(col, {})
            out[feat_name] = vals.map(mapping).fillna(0.0).astype("float64")
        return out

    def fit_transform(self, df: pd.DataFrame, y: np.ndarray | pd.Series) -> pd.DataFrame:
        return self.fit(df, y).transform(df)
