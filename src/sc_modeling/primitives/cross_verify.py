"""Primitive 4: Cross-source KYC verification & consistency discrepancy miner."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


def _tokens(val: Any) -> set[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return set()
    return {t for t in re.split(r"[^a-z0-9]+", str(val).strip().lower()) if len(t) >= 2}


def _name_jaccard(a: Any, b: Any) -> float:
    ta = _tokens(a)
    tb = _tokens(b)
    if not ta or not tb:
        return np.nan
    return float(len(ta & tb)) / float(len(ta | tb))


def _norm_phone_last9(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    digits = re.sub(r"\D", "", str(val))
    return digits[-9:] if len(digits) >= 7 else ""


def _norm_date(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return ""
    dt = pd.to_datetime(s, errors="coerce")
    return dt.strftime("%Y-%m-%d") if pd.notna(dt) else ""


def compute_cross_verify_features(
    spine_df: pd.DataFrame,
    kyc_df: pd.DataFrame | None,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compare self-reported KYC fields against 3rd-party BVN/NIN/MoMo bureau records."""
    cfg = params or {}
    id_col = str(cfg.get("id_col", "order_id"))
    prefix = str(cfg.get("prefix", "xv"))

    if kyc_df is None or len(kyc_df) == 0:
        return pd.DataFrame({id_col: spine_df[id_col].to_numpy()})

    merged = spine_df[[id_col]].merge(kyc_df.drop_duplicates(subset=[id_col]), on=id_col, how="left")
    out = pd.DataFrame({id_col: merged[id_col].to_numpy()})

    mismatch_terms: list[pd.Series] = []
    available_terms: list[pd.Series] = []

    for chk in cfg.get("checks", []):
        left_cols = list(chk.get("left_cols", [chk.get("left_col")]))
        right_cols = list(chk.get("right_cols", [chk.get("right_col")]))
        mode = str(chk.get("mode", "exact_str"))
        out_col = str(chk["out_col"])

        if not all(c in merged.columns for c in left_cols + right_cols):
            out[out_col] = np.nan
            continue

        left_vals = merged[left_cols].fillna("").astype(str).agg(" ".join, axis=1)
        right_vals = merged[right_cols].fillna("").astype(str).agg(" ".join, axis=1)

        if mode == "name_token_jaccard":
            scores = np.array([_name_jaccard(a, b) for a, b in zip(left_vals, right_vals, strict=True)], dtype=np.float64)
            out[out_col] = scores
            valid = ~np.isnan(scores)
            available_terms.append(pd.Series(valid.astype(np.float64), index=out.index))
            mismatch_terms.append(pd.Series(np.where(valid & (scores < 0.5), 1.0, 0.0), index=out.index))
        elif mode == "phone_last9":
            la = [_norm_phone_last9(v) for v in left_vals]
            rb = [_norm_phone_last9(v) for v in right_vals]
            vals = np.array(
                [np.nan if (not a or not b) else (1.0 if a == b else 0.0) for a, b in zip(la, rb, strict=True)],
                dtype=np.float64,
            )
            out[out_col] = vals
            valid = ~np.isnan(vals)
            available_terms.append(pd.Series(valid.astype(np.float64), index=out.index))
            mismatch_terms.append(pd.Series(np.where(valid & (vals == 0.0), 1.0, 0.0), index=out.index))
        elif mode == "exact_date":
            la = [_norm_date(v) for v in left_vals]
            rb = [_norm_date(v) for v in right_vals]
            vals = np.array(
                [np.nan if (not a or not b) else (1.0 if a == b else 0.0) for a, b in zip(la, rb, strict=True)],
                dtype=np.float64,
            )
            out[out_col] = vals
            valid = ~np.isnan(vals)
            available_terms.append(pd.Series(valid.astype(np.float64), index=out.index))
            mismatch_terms.append(pd.Series(np.where(valid & (vals == 0.0), 1.0, 0.0), index=out.index))
        else:
            la = [str(v).strip().lower() for v in left_vals]
            rb = [str(v).strip().lower() for v in right_vals]
            vals = np.array(
                [np.nan if (not a or not b) else (1.0 if a == b else 0.0) for a, b in zip(la, rb, strict=True)],
                dtype=np.float64,
            )
            out[out_col] = vals
            valid = ~np.isnan(vals)
            available_terms.append(pd.Series(valid.astype(np.float64), index=out.index))
            mismatch_terms.append(pd.Series(np.where(valid & (vals == 0.0), 1.0, 0.0), index=out.index))

    for num_col in cfg.get("passthrough_numeric_cols", []):
        if num_col in merged.columns:
            out[f"{prefix}_{num_col}"] = pd.to_numeric(merged[num_col], errors="coerce").astype(np.float64)

    if mismatch_terms:
        out[f"{prefix}_mismatch_cnt"] = pd.concat(mismatch_terms, axis=1).sum(axis=1).astype(np.float64)
        out[f"{prefix}_checks_available_cnt"] = pd.concat(available_terms, axis=1).sum(axis=1).astype(np.float64)
    return out
