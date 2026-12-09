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


def generate_ng_full_lifecycle_demo(
    output_dir: Path,
    n_rows: int = 1500,
    seed: int = 2026,
) -> Path:
    """Generate synthetic NG Full-Lifecycle multi-domain Parquets (CRC/Device/FCR/Loc + Attribution/KYC/Co-Debt/DevHist/Sparse-Mono)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_ng_a_multidomain_demo(output_dir, n_rows=n_rows, seed=seed)

    rng = np.random.default_rng(seed + 100)
    spine = pd.read_parquet(output_dir / "spine.parquet")
    slices_df = pd.read_parquet(output_dir / "domain_slices.parquet")
    n = len(spine)
    order_ids = spine["order_id"].to_numpy()
    anchor_ts = pd.to_datetime(spine["anchor_time"])
    anchor_sec = anchor_ts.astype("int64").to_numpy() // 1_000_000_000

    # Latent signals for new lifecycle domains
    attr_risk = rng.normal(0.0, 1.0, size=n)
    kyc_risk = rng.normal(0.0, 1.0, size=n)
    codebt_risk = rng.normal(0.0, 1.0, size=n)
    dhist_risk = rng.normal(0.0, 1.0, size=n)
    mono_risk = rng.normal(0.0, 1.0, size=n)

    # 1. domain_attribution.parquet
    is_rush_click = (attr_risk > 1.1).astype(int)
    click_to_inst = np.where(is_rush_click == 1, rng.integers(2, 12, size=n), rng.integers(25, 180, size=n))
    inst_to_apply = np.where(attr_risk > 0.8, rng.integers(60, 400, size=n), rng.integers(900, 86400, size=n))
    install_ts = anchor_sec - inst_to_apply
    click_ts = install_ts - click_to_inst
    attr_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "anchor_time": anchor_ts,
            "gad_source": np.where(attr_risk > 0.7, 3, rng.choice([5, 1, 3], size=n, p=[0.6, 0.25, 0.15])),
            "utm_source": np.where(attr_risk > 0.9, "affiliate_cpm", "google_uac"),
            "click_timestamp": click_ts,
            "install_timestamp": install_ts,
            "install_to_apply_sec": inst_to_apply,
            "decision_seconds": np.where(is_rush_click == 1, 2, rng.integers(8, 60, size=n)),
            "quality_score": np.clip(np.round(145.0 - 38.0 * attr_risk + rng.normal(0, 12, size=n)), 10, 200),
            "is_fraud_suspected": (attr_risk > 1.35).astype(int),
            "has_gclid": np.where(attr_risk > 0.5, 0, 1),
            "has_appsflyer_id": np.where(attr_risk > 0.8, 0, 1),
        }
    )
    attr_df.to_parquet(output_dir / "domain_attribution.parquet", index=False)

    # 2. domain_kyc_verify.parquet
    name_mismatch = kyc_risk > 1.0
    dob_mismatch = kyc_risk > 1.25
    phone_mismatch = kyc_risk > 0.85
    first_names = np.array(["Chinedu", "Amina", "Tunde", "Ngozi", "Babatunde"])
    last_names = np.array(["Okafor", "Bello", "Adeyemi", "Nwosu", "Balogun"])
    picked_first = rng.choice(first_names, size=n)
    picked_last = rng.choice(last_names, size=n)
    base_bday = pd.Series(pd.to_datetime("1992-05-14") + pd.to_timedelta(rng.integers(0, 4000, size=n), unit="D"))
    bvn_dob = np.where(dob_mismatch, (base_bday + pd.Timedelta(days=365)).dt.strftime("%Y-%m-%d"), base_bday.dt.strftime("%Y-%m-%d"))
    kyc_phones = [f"0803{1000000 + int(i % 8999999)}" for i in range(n)]
    bvn_phones = [f"0812{1000000 + int((i + 77) % 8999999)}" if phone_mismatch[i] else kyc_phones[i] for i in range(n)]
    kyc_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "anchor_time": anchor_ts,
            "kyc_first_name": picked_first,
            "kyc_sur_name": picked_last,
            "bvn_first_name": np.where(name_mismatch, "Emeka", picked_first),
            "bvn_last_name": np.where(name_mismatch, "Ibrahim", picked_last),
            "kyc_birthday": base_bday.dt.strftime("%Y-%m-%d"),
            "bvn_dob": bvn_dob,
            "kyc_bvn_phone": kyc_phones,
            "bvn_radar_phone": bvn_phones,
            "bvn_bank_check_status": np.where(kyc_risk > 0.9, 0, 1),
            "bvn_modify_seq": np.where(kyc_risk > 1.0, 2, 0),
            "emergent_contact_cnt": np.where(kyc_risk > 0.6, 1, 2),
            "emergent_distinct_phone_cnt": np.where(kyc_risk > 0.9, 1, 2),
            "selfie_status": 1,
            "pic_status": 1,
        }
    )
    kyc_df.to_parquet(output_dir / "domain_kyc_verify.parquet", index=False)

    # 3. domain_co_debt.parquet (1-to-N strictly before anchor_time across tenants 2, 4, 7)
    cd_rows: list[dict[str, object]] = []
    other_tenants = [2, 4, 7]
    for i in range(n):
        n_hist = int(np.clip(np.round(max(0.0, codebt_risk[i] * 1.8 + 0.9)), 0, 5))
        for j in range(n_hist):
            days_ago = float(rng.uniform(0.5, 45.0)) if codebt_risk[i] > 0.4 else float(rng.uniform(25.0, 120.0))
            h_ts = anchor_ts.iloc[i] - pd.Timedelta(days=days_ago)
            cd_rows.append(
                {
                    "order_id": int(order_ids[i]),
                    "tenant_id": 9,
                    "bvn_number": str(spine["bvn_number"].iloc[i]),
                    "anchor_time": anchor_ts.iloc[i],
                    "hist_order_id": int(order_ids[i] * 10 + j),
                    "hist_tenant_id": int(other_tenants[j % len(other_tenants)]),
                    "hist_loan_amount": float(np.round(rng.uniform(15000, 120000), 2)),
                    "hist_create_time": h_ts,
                    "hist_loan_time": h_ts + pd.Timedelta(minutes=12),
                    "hist_first_must_refund_time": h_ts + pd.Timedelta(days=14),
                }
            )
    pd.DataFrame(cd_rows).to_parquet(output_dir / "domain_co_debt.parquet", index=False)

    # 4. domain_device_history.parquet
    swaps = np.clip(np.round(np.maximum(0.0, dhist_risk * 1.4 + 0.5)), 0, 6).astype(int)
    dh_rows: list[dict[str, object]] = []
    for i in range(n):
        reinstall_cnt = int(swaps[i] + rng.integers(0, 2))
        ne_risk = int(np.clip(np.round(dhist_risk[i] + 1.5), 0, 4))
        ev_ts = anchor_ts.iloc[i] - pd.Timedelta(hours=float(rng.uniform(1.0, 240.0)))
        dh_rows.append(
            {
                "order_id": int(order_ids[i]),
                "anchor_time": anchor_ts.iloc[i],
                "swap_event_time": ev_ts if swaps[i] > 0 else pd.NaT,
                "new_device_id": f"dev_{i}_{int(swaps[i])}" if swaps[i] > 0 else None,
                "device_swap_cnt": int(swaps[i]),
                "app_reinstall_cnt": reinstall_cnt,
                "distinct_swap_device_cnt": max(1, int(swaps[i])),
                "netease_risk_level": ne_risk,
                "netease_boot_count": int(rng.integers(1, 25)),
                "netease_check_adb": 1 if dhist_risk[i] > 1.2 else 0,
                "netease_is_fake_cam": 1 if dhist_risk[i] > 1.6 else 0,
            }
        )
    pd.DataFrame(dh_rows).to_parquet(output_dir / "domain_device_history.parquet", index=False)

    # 5. domain_mono.parquet (sparse ~32% user authorization rate, strong signal on authorized subset)
    mono_auth_flag = rng.random(n) < 0.32
    mono_rows: list[dict[str, object]] = []
    for i in range(n):
        if not mono_auth_flag[i]:
            continue
        auth_ts = anchor_ts.iloc[i] - pd.Timedelta(hours=float(rng.uniform(0.5, 18.0)))
        bal = float(max(200.0, np.exp(9.5 - 1.3 * mono_risk[i])))
        n_tx = int(rng.integers(6, 14))
        for t in range(n_tx):
            tx_ts = auth_ts - pd.Timedelta(days=float(rng.uniform(0.5, 25.0)))
            is_credit = bool(rng.random() < (0.25 if mono_risk[i] > 0.5 else 0.55))
            narr = "SALARY PAYROLL" if (is_credit and mono_risk[i] < -0.2 and t == 0) else (
                "SPORTYBET TRANSFER" if (not is_credit and mono_risk[i] > 0.3 and t < 3) else "POS TRANSFER"
            )
            amt = float(rng.uniform(15000, 95000)) if (is_credit and mono_risk[i] < 0) else float(rng.uniform(3000, 35000))
            mono_rows.append(
                {
                    "order_id": int(order_ids[i]),
                    "anchor_time": anchor_ts.iloc[i],
                    "mono_account_id": f"mono_{order_ids[i]}",
                    "institution_name": "GTBank",
                    "mono_balance_amount": bal,
                    "mono_auth_time": auth_ts,
                    "tx_type": "credit" if is_credit else "debit",
                    "tx_amount": amt,
                    "tx_balance": max(50.0, bal - t * 800.0),
                    "narration": narr,
                    "tx_time": tx_ts,
                    "tx_create_time": tx_ts,
                }
            )
    pd.DataFrame(mono_rows).to_parquet(output_dir / "domain_mono.parquet", index=False)

    # Inject true pre-anchor lifecycle signal into spine label_bad (including strong Mono conditional signal)
    base_y = spine["label_bad"].to_numpy(dtype=np.float64)
    mono_contrib = np.where(mono_auth_flag, 1.35 * mono_risk, 0.0)
    full_logit = (
        -1.15
        + 0.85 * (base_y - 0.30)
        + 0.45 * attr_risk
        + 0.55 * kyc_risk
        + 0.60 * codebt_risk
        + 0.40 * dhist_risk
        + mono_contrib
    )
    full_prob = 1.0 / (1.0 + np.exp(-full_logit))
    new_y = rng.binomial(1, full_prob).astype(np.int64)
    spine["label_bad"] = new_y
    spine.to_parquet(output_dir / "spine.parquet", index=False)

    slices_df["post_loan_rating"] = np.where(
        new_y == 1,
        np.where((codebt_risk > 0.6) | (kyc_risk > 0.8), "SEVERE_BAD", "MILD_BAD"),
        np.where(rng.random(n) < 0.75, "GOOD", "COOPERATIVE"),
    )
    slices_df.to_parquet(output_dir / "domain_slices.parquet", index=False)
    return output_dir


def generate_ug_full_lifecycle_demo(
    output_dir: Path,
    n_rows: int = 1200,
    seed: int = 2027,
) -> Path:
    """Generate synthetic UG Full-Lifecycle multi-domain Parquets (strictly UG tenants, NIN, & MoMo Wallet panel)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    start_ts = pd.Timestamp("2026-02-01 08:00:00")
    offsets_sec = np.sort(rng.integers(0, 260 * 86400, size=n_rows))
    anchor_ts = pd.to_datetime([start_ts + pd.Timedelta(seconds=int(s)) for s in offsets_sec])

    order_ids = np.arange(500001, 500001 + n_rows, dtype=np.int64)
    tenants = rng.choice([85, 89, 90, 91, 92], size=n_rows)
    nins = [f"CM{9000000000 + i}UG" for i in range(n_rows)]

    wallet_risk = rng.normal(0.0, 1.0, size=n_rows)
    kyc_risk = rng.normal(0.0, 1.0, size=n_rows)
    codebt_risk = rng.normal(0.0, 1.0, size=n_rows)
    attr_risk = rng.normal(0.0, 1.0, size=n_rows)
    dhist_risk = rng.normal(0.0, 1.0, size=n_rows)

    logit = (
        -1.10
        + 0.75 * wallet_risk
        + 0.55 * kyc_risk
        + 0.60 * codebt_risk
        + 0.40 * attr_risk
        + 0.35 * dhist_risk
    )
    label_bad = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit))).astype(np.int64)

    spine = pd.DataFrame(
        {
            "order_id": order_ids,
            "tenant_id": tenants,
            "user_id": np.arange(700001, 700001 + n_rows, dtype=np.int64),
            "nin_number": nins,
            "anchor_time": anchor_ts,
            "due_date": anchor_ts + pd.Timedelta(days=14),
            "label_bad": label_bad,
        }
    )
    spine.to_parquet(output_dir / "spine.parquet", index=False)

    # 1. UG Mobile Wallet Panel (radar_dt_phill_customer)
    dep_3m = np.maximum(5000.0, np.exp(12.2 - 0.9 * wallet_risk + rng.normal(0, 0.3, size=n_rows)))
    dep_1m = np.maximum(1000.0, (dep_3m / 3.0) * np.clip(1.0 - 0.35 * wallet_risk, 0.1, 2.5))
    dep_6m = dep_3m * rng.uniform(1.7, 2.4, size=n_rows)
    wdr_3m = dep_3m * np.clip(0.85 + 0.20 * wallet_risk, 0.2, 1.4)
    p2p_recv_3m = dep_3m * 0.40
    p2p_send_3m = p2p_recv_3m * np.clip(0.75 + 0.30 * wallet_risk, 0.1, 2.0)
    bill_3m = wdr_3m * np.clip(0.25 - 0.08 * wallet_risk, 0.02, 0.6)
    active_3m = np.clip(np.round(70.0 - 15.0 * wallet_risk), 3, 90)
    active_1m = np.clip(np.round(active_3m / 3.0 - 3.0 * wallet_risk), 1, 30)
    blocked_3m = np.clip(np.round(np.maximum(0.0, 1.2 + 2.1 * wallet_risk)), 0, 15)

    wallet_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "anchor_time": anchor_ts,
            "wallet_date_key": (anchor_ts - pd.Timedelta(days=2)).normalize(),
            "mom_deposit_amt_1m": np.round(dep_1m, 2),
            "mom_deposit_amt_3m": np.round(dep_3m, 2),
            "mom_deposit_amt_6m": np.round(dep_6m, 2),
            "mom_withdrawal_amt_3m": np.round(wdr_3m, 2),
            "mom_p2p_send_amt_3m": np.round(p2p_send_3m, 2),
            "mom_p2p_received_amt_3m": np.round(p2p_recv_3m, 2),
            "mom_bill_payment_amt_3m": np.round(bill_3m, 2),
            "gsm_nta_amt_3m": np.round(np.maximum(100.0, 25000.0 - 6000.0 * wallet_risk), 2),
            "gsm_active_days_qty_1m": active_1m,
            "gsm_active_days_qty_3m": active_3m,
            "gsm_times_blocked_po_qty_3m": blocked_3m,
        }
    )
    wallet_df.to_parquet(output_dir / "domain_ug_wallet.parquet", index=False)

    # 2. Attribution
    anchor_sec = anchor_ts.astype("int64").to_numpy() // 1_000_000_000
    c2i = np.where(attr_risk > 1.0, rng.integers(2, 12, size=n_rows), rng.integers(20, 150, size=n_rows))
    i2a = rng.integers(300, 36000, size=n_rows)
    inst_s = anchor_sec - i2a
    attr_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "anchor_time": anchor_ts,
            "gad_source": rng.choice([5, 1, 3], size=n_rows, p=[0.65, 0.20, 0.15]),
            "click_timestamp": inst_s - c2i,
            "install_timestamp": inst_s,
            "install_to_apply_sec": i2a,
            "decision_seconds": np.where(attr_risk > 1.0, 2, rng.integers(10, 45, size=n_rows)),
            "quality_score": np.clip(np.round(140.0 - 35.0 * attr_risk), 10, 200),
            "is_fraud_suspected": (attr_risk > 1.3).astype(int),
            "has_gclid": np.where(attr_risk > 0.6, 0, 1),
        }
    )
    attr_df.to_parquet(output_dir / "domain_attribution.parquet", index=False)

    # 3. KYC NIN & MoMo Verify
    ug_first = rng.choice(["Moses", "Grace", "Samuel", "Sarah", "ivan"], size=n_rows)
    ug_last = rng.choice(["Okello", "Namukasa", "Kato", "Nantongo", "Mugisha"], size=n_rows)
    bday = pd.Series(pd.to_datetime("1994-03-10") + pd.to_timedelta(rng.integers(0, 3600, size=n_rows), unit="D"))
    phones = [f"077{1000000 + int(i % 8999999)}" for i in range(n_rows)]
    kyc_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "anchor_time": anchor_ts,
            "kyc_first_name": ug_first,
            "kyc_sur_name": ug_last,
            "nin_given_name": np.where(kyc_risk > 0.9, "Joseph", ug_first),
            "nin_surname": np.where(kyc_risk > 0.9, "Ssemakula", ug_last),
            "momo_first_name": np.where(kyc_risk > 1.1, "Betty", ug_first),
            "momo_last_name": ug_last,
            "kyc_birthday": bday.dt.strftime("%Y-%m-%d"),
            "nin_dob": np.where(kyc_risk > 1.2, (bday + pd.Timedelta(days=180)).dt.strftime("%Y-%m-%d"), bday.dt.strftime("%Y-%m-%d")),
            "kyc_phone": phones,
            "nin_phone": [f"070{1000000 + int((i + 55) % 8999999)}" if kyc_risk[i] > 1.0 else phones[i] for i in range(n_rows)],
            "nin_review_status": np.where(kyc_risk > 1.2, 2, 1),
            "momo_blacklist_status": np.where(kyc_risk > 1.6, 1, 0),
        }
    )
    kyc_df.to_parquet(output_dir / "domain_kyc_verify.parquet", index=False)

    # 4. UG Co-debt
    cd_rows: list[dict[str, object]] = []
    for i in range(n_rows):
        n_hist = int(np.clip(np.round(max(0.0, codebt_risk[i] * 1.5 + 0.6)), 0, 4))
        for j in range(n_hist):
            h_ts = anchor_ts[i] - pd.Timedelta(days=float(rng.uniform(1.0, 60.0)))
            alt_tenant = 89 if int(tenants[i]) != 89 else 90
            cd_rows.append(
                {
                    "order_id": int(order_ids[i]),
                    "tenant_id": int(tenants[i]),
                    "nin_number": nins[i],
                    "anchor_time": anchor_ts[i],
                    "hist_order_id": int(order_ids[i] * 10 + j),
                    "hist_tenant_id": alt_tenant,
                    "hist_loan_amount": float(np.round(rng.uniform(50000, 400000), 2)),
                    "hist_create_time": h_ts,
                    "hist_loan_time": h_ts + pd.Timedelta(minutes=15),
                    "hist_first_must_refund_time": h_ts + pd.Timedelta(days=14),
                }
            )
    pd.DataFrame(cd_rows).to_parquet(output_dir / "domain_co_debt.parquet", index=False)

    # 5. UG Device History
    dh_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "anchor_time": anchor_ts,
            "swap_event_time": np.where(dhist_risk > 0.3, anchor_ts - pd.Timedelta(days=5), pd.NaT),
            "new_device_id": [f"ug_dev_{i}" if dhist_risk[i] > 0.3 else None for i in range(n_rows)],
            "device_swap_cnt": np.clip(np.round(np.maximum(0.0, dhist_risk * 1.2 + 0.4)), 0, 5),
            "app_reinstall_cnt": np.clip(np.round(np.maximum(0.0, dhist_risk * 1.4 + 0.5)), 0, 6),
            "netease_risk_level": np.clip(np.round(dhist_risk + 1.5), 0, 4),
            "netease_boot_count": rng.integers(1, 20, size=n_rows),
            "netease_check_adb": (dhist_risk > 1.3).astype(int),
        }
    )
    dh_df.to_parquet(output_dir / "domain_device_history.parquet", index=False)
    return output_dir


def generate_ng_order_b_demo(
    output_dir: Path,
    n_rows: int = 1000,
    seed: int = 2028,
) -> Path:
    """Generate synthetic NG Reloan Order-Approval B-Card dataset (tenants 8, 9, 200)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    start_ts = pd.Timestamp("2026-03-01 08:00:00")
    offsets_sec = np.sort(rng.integers(0, 240 * 86400, size=n_rows))
    anchor_ts = pd.to_datetime([start_ts + pd.Timedelta(seconds=int(s)) for s in offsets_sec])

    order_ids = np.arange(800001, 800001 + n_rows, dtype=np.int64)
    tenants = rng.choice([8, 9, 200], size=n_rows, p=[0.4, 0.4, 0.2])
    bvns = [f"227{10000000 + i}" for i in range(n_rows)]

    reloan_risk = rng.normal(0.0, 1.0, size=n_rows)
    live_risk = rng.normal(0.0, 1.0, size=n_rows)
    codebt_risk = rng.normal(0.0, 1.0, size=n_rows)
    mono_risk = rng.normal(0.0, 1.0, size=n_rows)
    mono_auth_flag = rng.random(n_rows) < 0.35

    logit = (
        -1.20
        + 0.70 * reloan_risk
        + 0.60 * live_risk
        + 0.55 * codebt_risk
        + np.where(mono_auth_flag, 1.15 * mono_risk, 0.0)
    )
    label_bad = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit))).astype(np.int64)

    spine = pd.DataFrame(
        {
            "order_id": order_ids,
            "tenant_id": tenants,
            "user_id": np.arange(900001, 900001 + n_rows, dtype=np.int64),
            "bvn_number": bvns,
            "settled_qty": rng.integers(1, 6, size=n_rows),
            "anchor_time": anchor_ts,
            "due_date": anchor_ts + pd.Timedelta(days=14),
            "label_bad": label_bad,
        }
    )
    spine.to_parquet(output_dir / "spine.parquet", index=False)

    # 1. reloan_history (strictly < anchor_time)
    rel_rows: list[dict[str, object]] = []
    for i in range(n_rows):
        n_prev = int(np.clip(np.round(2.5 - 0.8 * reloan_risk[i]), 1, 5))
        for j in range(n_prev):
            h_ts = anchor_ts[i] - pd.Timedelta(days=float(rng.uniform(4.0, 80.0)))
            rep_ts = h_ts + pd.Timedelta(days=float(rng.uniform(2.0, 13.0)))
            if rep_ts >= anchor_ts[i]:
                rep_ts = anchor_ts[i] - pd.Timedelta(hours=2.0)
            amt = float(np.round(rng.uniform(20000, 150000), 2))
            rel_rows.append(
                {
                    "order_id": int(order_ids[i]),
                    "anchor_time": anchor_ts[i],
                    "hist_order_id": int(order_ids[i] * 10 + j),
                    "hist_loan_amount": amt,
                    "hist_create_time": h_ts,
                    "hist_repay_amount": float(np.round(amt * (0.6 if reloan_risk[i] > 0.8 else 1.15), 2)),
                    "hist_repay_create_time": rep_ts,
                }
            )
    pd.DataFrame(rel_rows).to_parquet(output_dir / "domain_reloan_history.parquet", index=False)

    # 2. order_liveness (permitted at order_approval anchor)
    live_dur = np.where(live_risk > 1.0, rng.uniform(1.0, 2.8, size=n_rows), rng.uniform(4.0, 16.0, size=n_rows))
    l_end = anchor_ts - pd.to_timedelta(rng.uniform(5.0, 60.0, size=n_rows), unit="s")
    l_start = l_end - pd.to_timedelta(live_dur, unit="s")
    live_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "anchor_time": anchor_ts,
            "liveness_start_time": l_start,
            "liveness_success_time": l_end,
            "order_liveness_score": np.clip(np.round(88.0 - 15.0 * live_risk), 20, 99),
            "face_compare_matched": np.where(live_risk > 1.1, 2, 1),
            "face_compare_score": np.clip(np.round(0.92 - 0.14 * live_risk, 4), 0.25, 0.99),
            "order_dev_is_rooted": (live_risk > 1.5).astype(int),
            "order_dev_is_emulator": (live_risk > 1.8).astype(int),
        }
    )
    live_df.to_parquet(output_dir / "domain_order_liveness.parquet", index=False)

    # 3. co_debt & device_history
    cd_rows: list[dict[str, object]] = []
    dh_rows: list[dict[str, object]] = []
    for i in range(n_rows):
        n_cd = int(np.clip(np.round(max(0.0, codebt_risk[i] * 1.4 + 0.6)), 0, 4))
        for j in range(n_cd):
            h_ts = anchor_ts[i] - pd.Timedelta(days=float(rng.uniform(1.0, 40.0)))
            alt_t = 4 if int(tenants[i]) != 4 else 2
            cd_rows.append(
                {
                    "order_id": int(order_ids[i]),
                    "tenant_id": int(tenants[i]),
                    "bvn_number": bvns[i],
                    "anchor_time": anchor_ts[i],
                    "hist_order_id": int(order_ids[i] * 20 + j),
                    "hist_tenant_id": alt_t,
                    "hist_loan_amount": float(np.round(rng.uniform(15000, 100000), 2)),
                    "hist_create_time": h_ts,
                    "hist_first_must_refund_time": h_ts + pd.Timedelta(days=14),
                }
            )
        dh_rows.append(
            {
                "order_id": int(order_ids[i]),
                "anchor_time": anchor_ts[i],
                "swap_event_time": anchor_ts[i] - pd.Timedelta(days=4) if reloan_risk[i] > 0.3 else pd.NaT,
                "new_device_id": f"ngb_dev_{i}" if reloan_risk[i] > 0.3 else None,
                "device_swap_cnt": int(max(0, round(reloan_risk[i] + 0.5))),
                "app_reinstall_cnt": int(max(0, round(live_risk[i] + 0.4))),
                "distinct_swap_device_cnt": 1,
                "netease_risk_level": int(np.clip(np.round(live_risk[i] + 1.5), 0, 4)),
                "netease_boot_count": int(rng.integers(1, 20)),
                "netease_check_adb": int(live_risk[i] > 1.4),
            }
        )
    pd.DataFrame(cd_rows).to_parquet(output_dir / "domain_co_debt.parquet", index=False)
    pd.DataFrame(dh_rows).to_parquet(output_dir / "domain_device_history.parquet", index=False)

    # 4. sparse Mono transactions
    mono_rows: list[dict[str, object]] = []
    for i in range(n_rows):
        if not mono_auth_flag[i]:
            continue
        auth_ts = anchor_ts[i] - pd.Timedelta(hours=2.0)
        bal = float(max(300.0, np.exp(9.6 - 1.2 * mono_risk[i])))
        for t in range(6):
            tx_ts = auth_ts - pd.Timedelta(days=float(rng.uniform(0.5, 22.0)))
            is_credit = bool(rng.random() < (0.28 if mono_risk[i] > 0.4 else 0.58))
            mono_rows.append(
                {
                    "order_id": int(order_ids[i]),
                    "anchor_time": anchor_ts[i],
                    "mono_account_id": f"mono_ngb_{order_ids[i]}",
                    "mono_balance_amount": bal,
                    "mono_auth_time": auth_ts,
                    "tx_type": "credit" if is_credit else "debit",
                    "tx_amount": float(rng.uniform(5000, 65000)),
                    "tx_balance": max(50.0, bal - t * 600.0),
                    "narration": "SALARY PAYROLL" if (is_credit and mono_risk[i] < 0) else "SPORTYBET",
                    "tx_time": tx_ts,
                    "tx_create_time": tx_ts,
                }
            )
    pd.DataFrame(mono_rows).to_parquet(output_dir / "domain_mono.parquet", index=False)
    return output_dir


def generate_ug_order_b_demo(
    output_dir: Path,
    n_rows: int = 1000,
    seed: int = 2029,
) -> Path:
    """Generate synthetic UG Reloan Order-Approval B-Card dataset (zero Mono/BVN)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_ug_full_lifecycle_demo(output_dir, n_rows=n_rows, seed=seed)

    rng = np.random.default_rng(seed + 50)
    spine = pd.read_parquet(output_dir / "spine.parquet")
    spine["settled_qty"] = rng.integers(1, 6, size=len(spine))
    anchor_ts = pd.to_datetime(spine["anchor_time"])
    order_ids = spine["order_id"].to_numpy()
    n = len(spine)

    reloan_risk = rng.normal(0.0, 1.0, size=n)
    live_risk = rng.normal(0.0, 1.0, size=n)

    rel_rows: list[dict[str, object]] = []
    for i in range(n):
        n_prev = int(np.clip(np.round(2.5 - 0.8 * reloan_risk[i]), 1, 5))
        for j in range(n_prev):
            h_ts = anchor_ts.iloc[i] - pd.Timedelta(days=float(rng.uniform(4.0, 80.0)))
            rep_ts = min(anchor_ts.iloc[i] - pd.Timedelta(hours=2.0), h_ts + pd.Timedelta(days=7.0))
            amt = float(np.round(rng.uniform(50000, 450000), 2))
            rel_rows.append(
                {
                    "order_id": int(order_ids[i]),
                    "anchor_time": anchor_ts.iloc[i],
                    "hist_order_id": int(order_ids[i] * 10 + j),
                    "hist_loan_amount": amt,
                    "hist_create_time": h_ts,
                    "hist_repay_amount": float(np.round(amt * (0.55 if reloan_risk[i] > 0.7 else 1.15), 2)),
                    "hist_repay_create_time": rep_ts,
                }
            )
    pd.DataFrame(rel_rows).to_parquet(output_dir / "domain_reloan_history.parquet", index=False)

    live_dur = np.where(live_risk > 1.0, rng.uniform(1.0, 2.8, size=n), rng.uniform(4.0, 16.0, size=n))
    l_end = anchor_ts - pd.to_timedelta(rng.uniform(5.0, 60.0, size=n), unit="s")
    l_start = l_end - pd.to_timedelta(live_dur, unit="s")
    live_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "anchor_time": anchor_ts,
            "liveness_start_time": l_start,
            "liveness_success_time": l_end,
            "order_liveness_score": np.clip(np.round(88.0 - 15.0 * live_risk), 20, 99),
            "face_compare_matched": np.where(live_risk > 1.1, 2, 1),
            "face_compare_score": np.clip(np.round(0.92 - 0.14 * live_risk, 4), 0.25, 0.99),
            "order_dev_is_rooted": (live_risk > 1.5).astype(int),
            "order_dev_is_emulator": (live_risk > 1.8).astype(int),
        }
    )
    live_df.to_parquet(output_dir / "domain_order_liveness.parquet", index=False)

    base_y = spine["label_bad"].to_numpy(dtype=np.float64)
    new_logit = -0.85 + 1.2 * (base_y - 0.35) + 0.7 * reloan_risk + 0.65 * live_risk
    spine["label_bad"] = rng.binomial(1, 1.0 / (1.0 + np.exp(-new_logit))).astype(np.int64)
    spine.to_parquet(output_dir / "spine.parquet", index=False)
    return output_dir

