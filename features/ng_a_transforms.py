"""NG First-Loan A-Card (Tenant 9, is_new=1) shared offline/online feature transforms.

All Tier-1 features depend only on existing `rcp_crc_risk_control_features`,
`rcp_crc_report`, and pre-application `user_info` columns so they can be
directly imported by `scorecard-ng/app/core/etl.py` without backend changes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

NG_A_BASELINE_20_FEATURES: list[str] = [
    "feat_no_legal_action_rate",
    "crc_avg_current_balance",
    "feat_closed_to_total_ratio",
    "crc_max_of_days_in_arrears_cal",
    "age",
    "crc_avg_credit_limit",
    "feat_performing_to_facilities_ratio",
    "crc_total_credit_limit",
    "gender",
    "feat_arrears_days_spread",
    "crc_single_institution_concentration",
    "feat_secured_to_total_ratio",
    "exp_healthy_margin",
    "feat_performing_asset_to_total_ratio",
    "feat_secured_to_active_ratio",
    "crc_security_coverage_rate",
    "exp_address_change_density",
    "crc_total_address_changes",
    "crc_performing_facilities_ratio",
    "crc_non_performing_facilities",
]

FEATURE_CN_NAMES: dict[str, str] = {
    "feat_no_legal_action_rate": "无诉讼账户比率",
    "crc_avg_current_balance": "平均当前余额",
    "feat_closed_to_total_ratio": "结清账户比率",
    "crc_max_of_days_in_arrears_cal": "最大逾期天数",
    "age": "年龄",
    "crc_avg_credit_limit": "平均授信额度",
    "feat_performing_to_facilities_ratio": "正常履约授信比率",
    "crc_total_credit_limit": "总授信额度",
    "gender": "性别",
    "feat_arrears_days_spread": "逾期天数离散度",
    "crc_single_institution_concentration": "单一机构集中度",
    "feat_secured_to_total_ratio": "担保账户占总授信比",
    "exp_healthy_margin": "健康资产净额",
    "feat_performing_asset_to_total_ratio": "正常资产占总资产比",
    "feat_secured_to_active_ratio": "担保账户占在贷比",
    "crc_security_coverage_rate": "担保覆盖率",
    "exp_address_change_density": "地址变更密度",
    "crc_total_address_changes": "地址变更总数",
    "crc_performing_facilities_ratio": "正常还款账户占比",
    "crc_non_performing_facilities": "不良授信笔数",
    "feat_inquiry_velocity_1m_to_6m": "近1月查询占近6月比",
    "feat_credit_utilization_pressure": "总余额占总授信压力比",
    "feat_overdue_amount_to_limit_ratio": "逾期金额占总授信比",
}


def _to_numeric_series(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    s = df[col].replace({"": np.nan, "null": np.nan, "None": np.nan})
    if s.dtype == object:
        s = s.astype(str).str.replace(",", "", regex=False).replace({"nan": np.nan, "None": np.nan})
    out = pd.to_numeric(s, errors="coerce").astype("float64")
    if not np.isnan(default):
        out = out.fillna(default)
    return out


def _parse_gender_value(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).strip().lower()
    if s in ("1", "1.0", "male", "m", "男"):
        return 1.0
    if s in ("2", "2.0", "female", "f", "女"):
        return 2.0
    try:
        parsed = float(s)
        return 0.0 if (np.isnan(parsed) or np.isinf(parsed)) else parsed
    except (ValueError, TypeError):
        return 0.0


def _compute_age_series(df: pd.DataFrame) -> pd.Series:
    if "age" in df.columns:
        age = _to_numeric_series(df, "age")
        valid = age.where((age > 0) & (age <= 120))
        if valid.notna().all():
            return valid.astype("float64")
    days_birth = _to_numeric_series(df, "days_since_birth", default=0.0)
    derived = np.where(days_birth > 0, days_birth / 365.25, 30.0)
    if "age" in df.columns:
        raw_age = _to_numeric_series(df, "age")
        mask = (raw_age > 0) & (raw_age <= 120)
        return pd.Series(np.where(mask, raw_age, derived), index=df.index, dtype="float64")
    return pd.Series(derived, index=df.index, dtype="float64")


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    res = np.where(np.isfinite(num) & np.isfinite(den) & (den != 0.0), num / den, np.nan)
    return pd.Series(res, index=num.index, dtype="float64")


def _feat_inquiry_velocity_1m_to_6m(df: pd.DataFrame) -> pd.Series:
    inq_1m = _to_numeric_series(df, "one_month_recent_inquiries")
    inq_6m = _to_numeric_series(df, "six_month_recent_inquiries")
    return _safe_div(inq_1m, inq_6m + 1.0)


def _feat_credit_utilization_pressure(df: pd.DataFrame) -> pd.Series:
    bal = _to_numeric_series(df, "total_outstanding_balance")
    lim = _to_numeric_series(df, "total_credit_limit")
    return _safe_div(bal, lim + 1.0)


def _feat_overdue_amount_to_limit_ratio(df: pd.DataFrame) -> pd.Series:
    overdue_amt = _to_numeric_series(df, "total_amount_overdue")
    lim = _to_numeric_series(df, "total_credit_limit")
    return _safe_div(overdue_amt, lim + 1.0)


CANDIDATE_FEATURE_FUNCS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "feat_inquiry_velocity_1m_to_6m": _feat_inquiry_velocity_1m_to_6m,
    "feat_credit_utilization_pressure": _feat_credit_utilization_pressure,
    "feat_overdue_amount_to_limit_ratio": _feat_overdue_amount_to_limit_ratio,
}


def build_baseline_20_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the exact 20 features matching `a_ng_modelv2` online logic."""
    no_legal = _to_numeric_series(df, "no_legal_action_accounts", 0.0)
    closed_acc = _to_numeric_series(df, "total_closed_accounts", 0.0)
    active_acc = _to_numeric_series(df, "active_accounts", 0.0)
    facilities = _to_numeric_series(df, "facilities", 0.0)
    perf_fac = _to_numeric_series(df, "performing_facilities", 0.0)

    arrears_max = _to_numeric_series(df, "max_of_days_in_arrears_cal", 0.0)
    arrears_sum = _to_numeric_series(df, "sum_of_days_in_arrears_cal", 0.0)
    secured_acc = _to_numeric_series(df, "secured_accounts", 0.0)

    perf_asset_cnt = _to_numeric_series(df, "performing_asset_count", 0.0)
    sub_std_cnt = _to_numeric_series(df, "sub_standard_asset_count", 0.0)
    total_asset = _to_numeric_series(df, "total_asset_count", 0.0)

    addr_changes = _to_numeric_series(df, "total_address_changes", 0.0)
    addresses = _to_numeric_series(df, "total_addresses", 0.0)

    avg_curr_bal = _to_numeric_series(df, "avg_current_balance", 0.0)
    avg_credit_lim = _to_numeric_series(df, "avg_credit_limit", 0.0)
    tot_credit_lim = _to_numeric_series(df, "total_credit_limit", 0.0)
    single_inst_conc = _to_numeric_series(df, "single_institution_concentration", 0.0)
    sec_cov_rate = _to_numeric_series(df, "security_coverage_rate", 0.0)
    perf_fac_ratio = _to_numeric_series(df, "performing_facilities_ratio", 0.0)
    non_perf_fac = _to_numeric_series(df, "non_performing_facilities", 0.0)

    gender_src = df["gender"] if "gender" in df.columns else df.get("crc_gender", pd.Series(0.0, index=df.index))
    gender = pd.Series([_parse_gender_value(v) for v in gender_src], index=df.index, dtype="float64")
    age = _compute_age_series(df)

    out = pd.DataFrame(
        {
            "feat_no_legal_action_rate": no_legal / (closed_acc + active_acc + 1.0),
            "crc_avg_current_balance": avg_curr_bal,
            "feat_closed_to_total_ratio": closed_acc / (facilities + 1.0),
            "crc_max_of_days_in_arrears_cal": arrears_max,
            "age": age,
            "crc_avg_credit_limit": avg_credit_lim,
            "feat_performing_to_facilities_ratio": perf_fac / (facilities + 1.0),
            "crc_total_credit_limit": tot_credit_lim,
            "gender": gender,
            "feat_arrears_days_spread": arrears_max / (arrears_sum + 1.0),
            "crc_single_institution_concentration": single_inst_conc,
            "feat_secured_to_total_ratio": secured_acc / (facilities + 1.0),
            "exp_healthy_margin": perf_asset_cnt - sub_std_cnt,
            "feat_performing_asset_to_total_ratio": perf_asset_cnt / (total_asset + 1.0),
            "feat_secured_to_active_ratio": secured_acc / (active_acc + 1.0),
            "crc_security_coverage_rate": sec_cov_rate,
            "exp_address_change_density": addr_changes / (addresses + 1.0),
            "crc_total_address_changes": addr_changes,
            "crc_performing_facilities_ratio": perf_fac_ratio,
            "crc_non_performing_facilities": non_perf_fac,
        },
        index=df.index,
    )
    return out[NG_A_BASELINE_20_FEATURES]


def apply_ng_a_features(
    df: pd.DataFrame,
    candidate_names: list[str] | None = None,
) -> pd.DataFrame:
    """Return baseline 20 features plus requested Tier-1 candidate features."""
    base = build_baseline_20_features(df)
    if not candidate_names:
        return base
    out = base.copy()
    for name in candidate_names:
        if name in CANDIDATE_FEATURE_FUNCS:
            out[name] = CANDIDATE_FEATURE_FUNCS[name](df)
        elif name in df.columns:
            out[name] = pd.to_numeric(df[name], errors="coerce").astype("float64")
        else:
            raise KeyError(f"Unknown candidate feature: {name}")
    return out


def transform_single_record(
    raw_dict: dict[str, Any],
    feature_names: list[str] | None = None,
) -> dict[str, float]:
    """Stateless single-row transform helper for online ETL / Gate 5 parity checks."""
    df = pd.DataFrame([raw_dict])
    cols = feature_names or NG_A_BASELINE_20_FEATURES
    cand = [c for c in cols if c not in NG_A_BASELINE_20_FEATURES]
    feat_df = apply_ng_a_features(df, candidate_names=cand)
    row = feat_df.iloc[0]
    return {c: float(row[c]) if not pd.isna(row[c]) else np.nan for c in cols}
