"""Synthetic NG A-Card dataset generator for offline pipeline and regression verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_ng_a_demo_dataset(
    output_path: Path,
    n_rows: int = 3000,
    seed: int = 42,
) -> Path:
    """Generate a realistic synthetic NG First-Loan A-Card dataset matching PIT SQL columns."""
    rng = np.random.default_rng(seed)

    # 10 months of strictly ordered anchor timestamps
    start_ts = pd.Timestamp("2026-01-01 08:00:00")
    offsets_sec = np.sort(rng.integers(0, 300 * 86400, size=n_rows))
    anchor_time = pd.to_datetime([start_ts + pd.Timedelta(seconds=int(s)) for s in offsets_sec])

    order_id = np.arange(100001, 100001 + n_rows, dtype=np.int64)
    bvn_number = [f"22{100000000 + i}" for i in range(n_rows)]

    facilities = rng.integers(1, 18, size=n_rows)
    active_accounts = rng.integers(0, np.maximum(1, facilities), size=n_rows)
    total_closed_accounts = np.maximum(0, facilities - active_accounts)
    no_legal_action_accounts = np.maximum(0, total_closed_accounts - rng.integers(0, 2, size=n_rows))

    # Latent risk score drives both CRC delinquency signals and true label
    latent_risk = rng.normal(0.0, 1.0, size=n_rows)

    non_performing_facilities = np.clip(
        np.round(np.maximum(0.0, latent_risk * 1.4 + rng.normal(0.6, 0.8, size=n_rows))),
        0,
        facilities,
    ).astype(int)
    performing_facilities = np.maximum(0, facilities - non_performing_facilities)
    performing_facilities_ratio = performing_facilities / np.maximum(1, facilities)

    max_of_days_in_arrears_cal = np.where(
        non_performing_facilities > 0,
        np.clip(np.round(np.exp(latent_risk + 2.5) + rng.integers(0, 30, size=n_rows)), 0, 360),
        0,
    )
    sum_of_days_in_arrears_cal = max_of_days_in_arrears_cal * np.maximum(1, non_performing_facilities)

    secured_accounts = rng.integers(0, np.maximum(1, facilities // 2 + 1), size=n_rows)
    security_coverage_rate = np.clip(secured_accounts / np.maximum(1, facilities), 0.0, 1.0)
    total_asset_count = facilities
    performing_asset_count = performing_facilities
    sub_standard_asset_count = non_performing_facilities

    total_addresses = rng.integers(1, 6, size=n_rows)
    total_address_changes = rng.integers(0, 5, size=n_rows)
    avg_credit_limit = np.round(rng.lognormal(mean=11.5, sigma=0.7, size=n_rows), 2)
    total_credit_limit = np.round(avg_credit_limit * facilities, 2)
    avg_current_balance = np.round(
        avg_credit_limit * np.clip(0.35 + 0.18 * latent_risk + rng.normal(0, 0.15, size=n_rows), 0.0, 1.8),
        2,
    )
    total_outstanding_balance = np.round(avg_current_balance * np.maximum(1, active_accounts), 2)
    total_amount_overdue = np.round(
        np.where(
            non_performing_facilities > 0,
            total_credit_limit * np.clip(0.15 + 0.12 * latent_risk + rng.uniform(0, 0.2, size=n_rows), 0.01, 0.9),
            0.0,
        ),
        2,
    )
    single_institution_concentration = np.round(rng.uniform(0.15, 1.0, size=n_rows), 4)

    # Strong inquiry velocity signal (recent 1m spike over 6m baseline)
    six_month_recent_inquiries = rng.integers(1, 14, size=n_rows)
    one_month_recent_inquiries = np.clip(
        np.round(six_month_recent_inquiries * np.clip(0.25 + 0.22 * latent_risk + rng.normal(0, 0.1, size=n_rows), 0.0, 1.0)),
        0,
        six_month_recent_inquiries,
    ).astype(int)

    days_since_birth = rng.integers(21 * 365, 55 * 365, size=n_rows)
    gender = rng.choice(["1", "2"], size=n_rows, p=[0.58, 0.42])

    # True bad probability combines baseline CRC signals + inquiry/utilization signals
    logit = (
        -1.25
        + 0.70 * latent_risk
        + 0.015 * np.minimum(max_of_days_in_arrears_cal, 120)
        + 1.60 * (one_month_recent_inquiries / (six_month_recent_inquiries + 1.0))
        + 1.10 * (total_amount_overdue / (total_credit_limit + 1.0))
        - 0.80 * performing_facilities_ratio
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    label_bad = rng.binomial(1, prob).astype(np.int64)

    df = pd.DataFrame(
        {
            "order_id": order_id,
            "bvn_number": bvn_number,
            "anchor_time": anchor_time,
            "label_bad": label_bad,
            "days_since_birth": days_since_birth,
            "gender": gender,
            "no_legal_action_accounts": no_legal_action_accounts,
            "total_closed_accounts": total_closed_accounts,
            "active_accounts": active_accounts,
            "facilities": facilities,
            "performing_facilities": performing_facilities,
            "non_performing_facilities": non_performing_facilities,
            "performing_facilities_ratio": performing_facilities_ratio,
            "single_institution_concentration": single_institution_concentration,
            "max_of_days_in_arrears_cal": max_of_days_in_arrears_cal,
            "sum_of_days_in_arrears_cal": sum_of_days_in_arrears_cal,
            "secured_accounts": secured_accounts,
            "security_coverage_rate": security_coverage_rate,
            "performing_asset_count": performing_asset_count,
            "sub_standard_asset_count": sub_standard_asset_count,
            "total_asset_count": total_asset_count,
            "total_address_changes": total_address_changes,
            "total_addresses": total_addresses,
            "avg_current_balance": avg_current_balance,
            "avg_credit_limit": avg_credit_limit,
            "total_credit_limit": total_credit_limit,
            "total_outstanding_balance": total_outstanding_balance,
            "total_amount_overdue": total_amount_overdue,
            "one_month_recent_inquiries": one_month_recent_inquiries,
            "six_month_recent_inquiries": six_month_recent_inquiries,
        }
    )

    # Inject ~5% realistic missingness into optional inquiry & balance columns
    miss_mask = rng.random(n_rows) < 0.05
    df.loc[miss_mask, "one_month_recent_inquiries"] = np.nan
    df.loc[rng.random(n_rows) < 0.03, "total_outstanding_balance"] = np.nan

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return output_path
