"""Synthetic NG A-Card dataset generator for offline pipeline and regression verification."""

from __future__ import annotations

import json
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


def generate_ng_a_multidomain_demo(
    output_dir: Path,
    n_rows: int = 2400,
    seed: int = 42,
) -> Path:
    """Generate realistic multi-domain star-schema Parquet files (CRC + Device + FCR + Location)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = output_dir / "_base_crc_tmp.parquet"
    generate_ng_a_demo_dataset(base_path, n_rows=n_rows, seed=seed)
    crc_full = pd.read_parquet(base_path)
    base_path.unlink(missing_ok=True)

    rng = np.random.default_rng(seed + 101)
    n = len(crc_full)
    user_ids = np.arange(500001, 500001 + n, dtype=np.int64)
    crc_full["user_id"] = user_ids

    # Latent device/fraud risk and bureau FCR risk (independent incremental signals beyond CRC)
    fraud_latent = rng.normal(0.0, 1.0, size=n)
    fcr_latent = rng.normal(0.0, 1.0, size=n)
    loc_latent = rng.normal(0.0, 1.0, size=n)

    # Inject true incremental risk into label_bad using realistic logistic combination
    crc_signal = (
        0.018 * np.minimum(crc_full["max_of_days_in_arrears_cal"].to_numpy(dtype=np.float64), 120.0)
        - 1.20 * crc_full["performing_facilities_ratio"].to_numpy(dtype=np.float64)
        + 1.30 * (
            crc_full["one_month_recent_inquiries"].fillna(0.0).to_numpy(dtype=np.float64)
            / (crc_full["six_month_recent_inquiries"].to_numpy(dtype=np.float64) + 1.0)
        )
    )
    md_logit = -1.10 + crc_signal + 1.65 * fraud_latent + 1.25 * fcr_latent + 0.95 * loc_latent
    base_prob = 1.0 / (1.0 + np.exp(-md_logit))
    crc_full["label_bad"] = rng.binomial(1, base_prob).astype(np.int64)

    # 1. spine.parquet
    spine = crc_full[["order_id", "user_id", "bvn_number", "anchor_time", "label_bad"]].copy()
    spine.to_parquet(output_dir / "spine.parquet", index=False)

    # 2. domain_crc.parquet
    drop_from_crc = ["user_id", "bvn_number", "anchor_time", "label_bad"]
    crc_dom = crc_full.drop(columns=drop_from_crc).copy()
    crc_dom["crc_report_status"] = rng.choice([1, 2], size=n, p=[0.90, 0.10])
    crc_dom.to_parquet(output_dir / "domain_crc.parquet", index=False)

    # 3. device_app_dict.parquet (matches DeviceAppDictEntity)
    dict_rows = [
        ("com.loan.cash1", "FINANCE", "CASH_LOAN", "EXTERNAL_COMPETITOR", "MEDIUM_RISK", -10),
        ("com.loan.cash2", "FINANCE", "CASH_LOAN", "EXTERNAL_COMPETITOR", "MEDIUM_RISK", -10),
        ("com.loan.cash3", "FINANCE", "CASH_LOAN", "EXTERNAL_COMPETITOR", "HIGH_RISK", -20),
        ("com.loan.cash4", "FINANCE", "CASH_LOAN", "EXTERNAL_COMPETITOR", "HIGH_RISK", -20),
        ("com.bet.sport1", "GAMBLING", "SPORTS_BET", "NEUTRAL", "HIGH_RISK", -30),
        ("com.tool.mockgps", "RISK_TOOL", "MOCK_GPS", "NEUTRAL", "BLACK_REJECT", -80),
        ("com.tool.clone", "RISK_TOOL", "CLONE_MULTI", "NEUTRAL", "HIGH_RISK", -50),
        ("com.bank.gtb", "FINANCE", "TRADITIONAL_BANK", "NEUTRAL", "POSITIVE_CREDIT", 20),
        ("com.whatsapp", "LIFESTYLE", "SOCIAL", "NEUTRAL", "NEUTRAL", 0),
    ]
    pd.DataFrame(
        dict_rows,
        columns=["package_name", "category_l1", "category_l2", "relation_type", "risk_polarity", "risk_weight"],
    ).to_parquet(output_dir / "device_app_dict.parquet", index=False)

    # 4. domain_device.parquet (matches DeviceRiskRecordEntity + DeviceRiskDetailEntity + DeviceAppFeatureEntity)
    loan_pkgs = ["com.loan.cash1", "com.loan.cash2", "com.loan.cash3", "com.loan.cash4"]
    brands = ["TECNO", "INFINIX", "samsung", "itel", "vivo"]
    oses = ["Android 13 (SDK 33)", "Android 14 (SDK 34)", "Android 11 (SDK 30)", "Android 12 (SDK 31)"]
    keystore_levels = ["TEE", "STRONGBOX", "SOFTWARE"]

    # Create controlled fraud clusters: high fraud_latent shares hardware/wifi BSSID with earlier rows
    cluster_pool_uniq = [f"hw_cluster_{k}" for k in range(30)]
    cluster_pool_bssid = [f"aa:bb:cc:00:00:{k:02x}" for k in range(30)]
    shared_h3_pool = [f"87754e64{k:01x}ffffff" for k in range(25)]

    app_list_jsons, gesture_jsons, wifi_jsons = [], [], []
    hook_jsons, sensor_jsons, mock_perm_jsons, acc_jsons = [], [], [], []
    uniq_ids, h3_indices, first_use_ms = [], [], []
    brands_col, os_col, ks_col = [], [], []
    is_rooted_col, is_emu_col, is_hook_col, is_virt_col, is_vpn_col, is_mock_col = [], [], [], [], [], []

    for i in range(n):
        fl = fraud_latent[i]
        is_risky = fl > 0.65
        anchor_ms = int(pd.Timestamp(spine.loc[i, "anchor_time"]).timestamp() * 1000)

        # App list JSON (loan apps burst for risky users)
        n_loan = int(np.clip(round(2.0 + 2.5 * fl + rng.normal(0, 1.0)), 0, 4))
        pkgs = list(rng.choice(loan_pkgs, size=n_loan, replace=False)) if n_loan > 0 else []
        pkgs.append("com.whatsapp")
        if fl > 1.2:
            pkgs.append("com.bet.sport1")
        if fl > 1.6:
            pkgs.append("com.tool.mockgps")
        if fl < -0.5:
            pkgs.append("com.bank.gtb")

        app_items = []
        for idx_p, pkg in enumerate(pkgs):
            days_ago = int(rng.integers(1, 6)) if (is_risky and pkg in loan_pkgs) else int(rng.integers(15, 360))
            inst_ms = anchor_ms - days_ago * 86400_000
            app_items.append(
                {
                    "name": pkg.split(".")[-1],
                    "packageName": pkg,
                    "firstInstallTime": inst_ms,
                    "lastUpdateTime": inst_ms + 3600_000,
                    "isPreinstalled": False,
                    "installer": "" if (is_risky and idx_p % 2 == 0) else "com.android.vending",
                }
            )
        app_list_jsons.append(json.dumps(app_items))

        # Phone age
        age_days = int(rng.integers(2, 20)) if is_risky else int(rng.integers(90, 800))
        first_use_ms.append(anchor_ms - age_days * 86400_000)

        # Gesture 30-key JSON
        paste_cnt = int(np.clip(round(1.5 + 2.0 * fl), 0, 8))
        typed_cnt = int(rng.integers(12, 35))
        gesture_obj = {
            "downCount": int(rng.integers(15, 60)),
            "xStd": round(float(rng.uniform(20, 120)), 2),
            "yStd": round(float(rng.uniform(30, 180)), 2),
            "pressureAvg": round(float(rng.uniform(0.3, 0.9)), 3),
            "pressureStd": round(float(rng.uniform(0.01, 0.2)), 3),
            "sizeAvg": 0.05,
            "sizeStd": 0.01,
            "touchMajorAvg": 24.0,
            "touchMajorStd": 3.5,
            "tapDurAvg": round(float(rng.uniform(45, 110)), 1),
            "tapDurStd": round(float(rng.uniform(5, 35)), 1),
            "intervalAvg": 420.0,
            "intervalStd": 110.0,
            "swipeCount": int(rng.integers(2, 12)),
            "curvatureAvg": round(float(1.01 if is_risky else rng.uniform(1.05, 1.35)), 3),
            "swipeSpeedAvg": 1.2,
            "typed": typed_cnt,
            "pasteLike": paste_cnt,
            "typingIntervalAvg": 180.0,
            "typingIntervalStd": 45.0,
            "nonFingerTool": 0,
            "virtualDevice": 1 if fl > 1.3 else 0,
            "obscured": 1 if fl > 1.5 else 0,
            "fullObscured": 1 if fl > 1.7 else 0,
            "partialObscured": 0,
            "deviceIdNeg1": 0,
            "deviceIdZero": 0,
            "nonTouchSource": 0,
            "unverifiedTouch": int(max(0, round(fl * 2))) if fl > 0.8 else 0,
            "inputDevices": ["fts_ts"],
        }
        gesture_jsons.append(json.dumps(gesture_obj))

        bssid = cluster_pool_bssid[i % 10] if fl > 1.1 else f"11:22:33:{i // 256:02x}:{i % 256:02x}:01"
        wifi_jsons.append(json.dumps({"ssid": "HomeWiFi", "bssid": bssid, "rssi": -58, "scanList": [{"ssid": "W1", "bssid": bssid, "level": -60}] * int(rng.integers(1, 6))}))

        uniq_ids.append(cluster_pool_uniq[i % 8] if fl > 1.0 else f"uniq_{i}")
        h3_indices.append(shared_h3_pool[i % 5] if loc_latent[i] > 1.0 else f"87754e{(i % 900):03x}ffffff")

        hook_jsons.append(json.dumps(["maps:frida"] if fl > 1.8 else []))
        sensor_jsons.append(json.dumps(["GYROSCOPE"] if fl > 1.4 else []))
        mock_perm_jsons.append(json.dumps([{"packageName": "com.tool.mockgps"}] if fl > 1.5 else []))
        acc_jsons.append(json.dumps(["com.autojs.service"] if fl > 1.6 else []))

        is_rooted_col.append(int(fl > 1.7))
        is_emu_col.append(int(fl > 2.0))
        is_hook_col.append(int(fl > 1.8))
        is_virt_col.append(int(fl > 1.5))
        is_vpn_col.append(int(fl > 1.2))
        is_mock_col.append(int(fl > 1.4))

        brands_col.append("itel" if fl > 0.7 else rng.choice(brands))
        os_col.append("Android 11 (SDK 30)" if fl > 0.8 else rng.choice(oses))
        ks_col.append("SOFTWARE" if fl > 1.0 else rng.choice(keystore_levels[:2]))

    device_df = pd.DataFrame(
        {
            "order_id": spine["order_id"],
            "device_step": "KYC",
            "user_uniq_id": uniq_ids,
            "user_uniq_hardw": uniq_ids,
            "h3_index": h3_indices,
            "brand": brands_col,
            "os": os_col,
            "keystore_security_level": ks_col,
            "first_use_estimate_time": first_use_ms,
            "is_rooted": is_rooted_col,
            "is_emulator": is_emu_col,
            "is_hooked": is_hook_col,
            "is_virtual_app": is_virt_col,
            "is_vpn_active": is_vpn_col,
            "is_mock_settings_on": is_mock_col,
            "is_usb_setting_on": is_mock_col,
            "is_debugger_attached": is_hook_col,
            "is_screen_captured": 0,
            "app_list_json": app_list_jsons,
            "gesture_summary_json": gesture_jsons,
            "wifi_info_json": wifi_jsons,
            "hook_flags_json": hook_jsons,
            "missing_key_sensors_json": sensor_jsons,
            "mock_permission_app_list_json": mock_perm_jsons,
            "enabled_accessibility_services_json": acc_jsons,
            # Pure random noise columns to verify Agent Loop drops useless signals
            "noise_random_col": rng.normal(0.0, 1.0, size=n),
        }
    )
    device_df.to_parquet(output_dir / "domain_device.parquet", index=False)

    # 5. domain_fcr.parquet (matches rcp_fcr_credit_account_summary + rcp_fcr_guarantor_count)
    fcr_hit = rng.random(n) < 0.78
    fcr_total_acc = np.where(fcr_hit, rng.integers(1, 12, size=n), np.nan)
    fcr_arrear_acc = np.where(
        fcr_hit,
        np.clip(np.round(np.maximum(0.0, fcr_latent * 1.2 + 0.5)), 0, np.nan_to_num(fcr_total_acc, nan=1.0)),
        np.nan,
    )
    fcr_debt = np.where(fcr_hit, np.round(rng.lognormal(11.0, 0.8, size=n), 2), np.nan)
    fcr_arrear_amt = np.where(
        fcr_hit & (np.nan_to_num(fcr_arrear_acc, nan=0.0) > 0),
        np.round(np.nan_to_num(fcr_debt, nan=0.0) * np.clip(0.2 + 0.25 * fcr_latent, 0.05, 0.95), 2),
        np.where(fcr_hit, 0.0, np.nan),
    )
    fcr_df = pd.DataFrame(
        {
            "order_id": spine["order_id"],
            "fcr_report_id": np.where(fcr_hit, np.arange(800001, 800001 + n), np.nan),
            "fcr_total_accounts": fcr_total_acc,
            "fcr_total_account_arrear": fcr_arrear_acc,
            "fcr_total_outstanding_debt": fcr_debt,
            "fcr_amount_arrear": fcr_arrear_amt,
            "fcr_total_account_in_bad_condition": np.where(fcr_hit, np.maximum(0, np.nan_to_num(fcr_arrear_acc, nan=0.0) - 1), np.nan),
            "fcr_total_number_of_judgement": np.where(fcr_hit & (fcr_latent > 1.5), 1, np.where(fcr_hit, 0, np.nan)),
            "fcr_total_number_of_dishonoured": np.where(fcr_hit & (fcr_latent > 1.6), 1, np.where(fcr_hit, 0, np.nan)),
            "fcr_guarantors_secured": np.where(fcr_hit, rng.integers(0, 3, size=n), np.nan),
        }
    )
    fcr_df.to_parquet(output_dir / "domain_fcr.parquet", index=False)

    # 6. domain_location.parquet (1-to-N pre-order user_location_record history)
    loc_rows = []
    cities = ["Lagos", "Abuja", "Ibadan", "Kano", "Port Harcourt"]
    for i in range(n):
        oid = int(spine.loc[i, "order_id"])
        anchor_ts = pd.Timestamp(spine.loc[i, "anchor_time"])
        cnt = int(rng.integers(1, 5))
        for j in range(cnt):
            loc_ts = anchor_ts - pd.Timedelta(minutes=int(rng.integers(5, 10000)))
            is_mock = int(loc_latent[i] > 1.2 and j == 0)
            loc_rows.append(
                {
                    "order_id": oid,
                    "loc_create_time": loc_ts,
                    "h3_index": h3_indices[i] if j == 0 else f"87754e{int(rng.integers(100, 999)):03x}ffffff",
                    "locality": cities[j % len(cities)] if loc_latent[i] > 0.9 else "Lagos",
                    "gps_accuracy_meters": int(rng.integers(5, 30)) if loc_latent[i] < 0.8 else int(rng.integers(80, 500)),
                    "mock_location_flag": is_mock,
                    "grid_distance_meters": int(rng.integers(0, 400)) if loc_latent[i] < 0.8 else int(rng.integers(3000, 25000)),
                }
            )
    pd.DataFrame(loc_rows).to_parquet(output_dir / "domain_location.parquet", index=False)

    # 7. domain_slices.parquet (13 business cohort dimensions + post-loan attribution)
    # Assign realistic MOB cohorts where 0d_instant amplifies device/gesture fraud risk
    mob_choices = rng.choice([0, 3, 15, 45, 140], size=n, p=[0.28, 0.20, 0.18, 0.16, 0.18])
    instant_boost = np.where(mob_choices == 0, 1.35 * fraud_latent, 0.0)
    adj_logit = md_logit + instant_boost
    adj_prob = 1.0 / (1.0 + np.exp(-adj_logit))
    adj_label = rng.binomial(1, adj_prob).astype(np.int64)
    spine["label_bad"] = adj_label
    spine.to_parquet(output_dir / "spine.parquet", index=False)

    pre_ratings = np.where(
        crc_signal < -0.5,
        "A",
        np.where(crc_signal < 0.2, "B", np.where(crc_signal < 0.9, "C", "D")),
    )
    in_ratings = rng.choice(["V1", "V2", "V3", "V4"], size=n, p=[0.40, 0.30, 0.20, 0.10])
    post_ratings = np.where(
        adj_label == 1,
        np.where((fraud_latent > 0.4) | (mob_choices == 0), "SEVERE_BAD", "MILD_BAD"),
        np.where(rng.random(n) < 0.75, "GOOD", "COOPERATIVE"),
    )
    slices_df = pd.DataFrame(
        {
            "order_id": spine["order_id"],
            "is_first": 1,
            "product_id": rng.choice([200001, 200002, 200004], size=n, p=[0.50, 0.35, 0.15]),
            "product_period": rng.choice([7, 14, 30], size=n, p=[0.45, 0.40, 0.15]),
            "app_package": rng.choice(
                ["com.e4moni.ng", "com.e4moni.lite", "com.kashplus.ng"],
                size=n,
                p=[0.55, 0.25, 0.20],
            ),
            "repay_count": 0,
            "active_loan_cnt": rng.choice([0, 1, 2, 3], size=n, p=[0.60, 0.22, 0.12, 0.06]),
            "active_loan_amt": rng.choice([0.0, 25000.0, 85000.0, 210000.0], size=n, p=[0.60, 0.20, 0.12, 0.08]),
            "reg_mob_days": mob_choices,
            "admin_area": rng.choice(["Lagos", "Abuja", "Oyo", "Kano", "Rivers"], size=n, p=[0.38, 0.22, 0.16, 0.14, 0.10]),
            "age": np.round(crc_full["days_since_birth"].to_numpy(dtype=np.float64) / 365.25, 1),
            "pre_loan_rating": pre_ratings,
            "in_loan_rating": in_ratings,
            "post_loan_rating": post_ratings,
        }
    )
    slices_df.to_parquet(output_dir / "domain_slices.parquet", index=False)

    manifest = {
        "card_id": "ng_a_card",
        "synthetic_demo": True,
        "domains": {
            "spine": {"rows": len(spine)},
            "crc": {"rows": len(crc_dom)},
            "device": {"rows": len(device_df)},
            "fcr": {"rows": len(fcr_df)},
            "location": {"rows": len(loc_rows)},
            "slices": {"rows": len(slices_df)},
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_dir
