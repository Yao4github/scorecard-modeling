"""FirstCentral Credit Bureau (FCR) feature miner."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    res = np.where(np.isfinite(num) & np.isfinite(den) & (den != 0.0), num / den, np.nan)
    return pd.Series(res, index=num.index, dtype="float64")


def mine_fcr_features(fcr_df: pd.DataFrame) -> pd.DataFrame:
    """Derive FCR hit indicator, arrear ratios, judgement flags, and guarantor coverage."""
    rep_id = _num(fcr_df, "fcr_report_id")
    hit_flag = rep_id.notna().astype("float64")

    total_acc = _num(fcr_df, "fcr_total_accounts")
    arrear_acc = _num(fcr_df, "fcr_total_account_arrear")
    bad_acc = _num(fcr_df, "fcr_total_account_in_bad_condition")
    debt = _num(fcr_df, "fcr_total_outstanding_debt")
    arrear_amt = _num(fcr_df, "fcr_amount_arrear")
    judgement = _num(fcr_df, "fcr_total_number_of_judgement").fillna(0.0)
    dishonoured = _num(fcr_df, "fcr_total_number_of_dishonoured").fillna(0.0)
    guarantors = _num(fcr_df, "fcr_guarantors_secured")

    judg_dishon = np.where(hit_flag > 0, judgement + dishonoured, np.nan)

    return pd.DataFrame(
        {
            "fcr_hit_flag": hit_flag,
            "fcr_arrear_account_ratio": _safe_div(arrear_acc, total_acc + 1.0),
            "fcr_arrear_amount_to_debt_ratio": _safe_div(arrear_amt, debt + 1.0),
            "fcr_bad_to_total_account_ratio": _safe_div(bad_acc, total_acc + 1.0),
            "fcr_judgement_or_dishonoured_cnt": pd.Series(judg_dishon, index=fcr_df.index, dtype="float64"),
            "fcr_guarantor_coverage_ratio": _safe_div(guarantors, total_acc + 1.0),
        },
        index=fcr_df.index,
    )
