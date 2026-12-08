"""Device risk JSON & scalar miner (`device_risk_record`, `device_risk_detail`, `device_app_dict`)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd


def _safe_json_loads(raw: Any) -> Any:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("null", "none", "nan"):
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _build_dict_lookup(app_dict_df: pd.DataFrame | None) -> dict[str, dict[str, Any]]:
    if app_dict_df is None or len(app_dict_df) == 0:
        return {}
    lookup: dict[str, dict[str, Any]] = {}
    for _, row in app_dict_df.iterrows():
        pkg = str(row.get("package_name", "")).strip()
        if pkg:
            lookup[pkg] = {
                "category_l1": str(row.get("category_l1", "")),
                "category_l2": str(row.get("category_l2", "")),
                "risk_polarity": str(row.get("risk_polarity", "")),
            }
    return lookup


def mine_device_json_features(
    device_df: pd.DataFrame,
    anchor_times: pd.Series,
    app_dict_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Parse `app_list_json`, 30-key `gesture_summary_json`, and hardware/env JSON payloads."""
    dict_map = _build_dict_lookup(app_dict_df)
    n = len(device_df)

    loan_cnt = np.full(n, np.nan, dtype=np.float64)
    loan_7d_cnt = np.full(n, np.nan, dtype=np.float64)
    gambling_cnt = np.full(n, np.nan, dtype=np.float64)
    risk_tool_cnt = np.full(n, np.nan, dtype=np.float64)
    sideload_ratio = np.full(n, np.nan, dtype=np.float64)
    phone_age_days = np.full(n, np.nan, dtype=np.float64)

    g_paste_ratio = np.full(n, np.nan, dtype=np.float64)
    g_virt_unverified = np.full(n, np.nan, dtype=np.float64)
    g_tap_dur_cv = np.full(n, np.nan, dtype=np.float64)
    g_obscured = np.full(n, np.nan, dtype=np.float64)
    g_curvature = np.full(n, np.nan, dtype=np.float64)

    wifi_scan_cnt = np.full(n, np.nan, dtype=np.float64)
    wifi_bssid = np.empty(n, dtype=object)
    wifi_bssid[:] = None
    hook_flag_cnt = np.full(n, np.nan, dtype=np.float64)
    missing_sensor_cnt = np.full(n, np.nan, dtype=np.float64)
    accessibility_cnt = np.full(n, np.nan, dtype=np.float64)
    mock_perm_cnt = np.full(n, np.nan, dtype=np.float64)
    env_risk_comp = np.full(n, np.nan, dtype=np.float64)

    anchor_ms_arr = pd.to_datetime(anchor_times, errors="coerce").astype("int64") // 1_000_000
    anchor_ms_np = anchor_ms_arr.to_numpy(dtype=np.int64)

    has_precomputed_loan = "loan_app_cnt" in device_df.columns
    pre_loan = pd.to_numeric(device_df["loan_app_cnt"], errors="coerce").to_numpy(dtype=np.float64) if has_precomputed_loan else None
    pre_loan_7d = pd.to_numeric(device_df.get("loan_app_7d_cnt", pd.Series(np.nan, index=device_df.index)), errors="coerce").to_numpy(dtype=np.float64)
    pre_gambling = pd.to_numeric(device_df.get("gambling_app_cnt", pd.Series(np.nan, index=device_df.index)), errors="coerce").to_numpy(dtype=np.float64)

    first_use_arr = pd.to_numeric(
        device_df.get("first_use_estimate_time", pd.Series(np.nan, index=device_df.index)),
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    risk_flag_cols = [
        "is_rooted",
        "is_emulator",
        "is_hooked",
        "is_virtual_app",
        "is_vpn_active",
        "is_mock_settings_on",
        "is_usb_setting_on",
        "is_debugger_attached",
    ]
    flag_matrix = np.zeros((n, len(risk_flag_cols)), dtype=np.float64)
    has_any_flag_col = False
    for j, fc in enumerate(risk_flag_cols):
        if fc in device_df.columns:
            has_any_flag_col = True
            flag_matrix[:, j] = pd.to_numeric(device_df[fc], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    for i, (_, row) in enumerate(device_df.iterrows()):
        # Phone age
        fu = first_use_arr[i]
        if np.isfinite(fu) and fu > 0 and anchor_ms_np[i] > fu:
            phone_age_days[i] = (anchor_ms_np[i] - fu) / 86400_000.0

        # App list JSON x device_app_dict
        apps = _safe_json_loads(row.get("app_list_json"))
        if isinstance(apps, list) and len(apps) > 0:
            l_cnt, l7_cnt, g_cnt, rt_cnt, side_cnt = 0, 0, 0, 0, 0
            user_apps = 0
            for item in apps:
                if not isinstance(item, dict):
                    continue
                is_pre = bool(item.get("isPreinstalled", False))
                if not is_pre:
                    user_apps += 1
                    installer = str(item.get("installer", "")).strip()
                    if installer == "":
                        side_cnt += 1
                pkg = str(item.get("packageName", "")).strip()
                meta = dict_map.get(pkg)
                if meta is None:
                    # Heuristic fallback when dict row unavailable
                    if "loan" in pkg or "cash" in pkg:
                        meta = {"category_l1": "FINANCE", "category_l2": "CASH_LOAN", "risk_polarity": "MEDIUM_RISK"}
                    elif "bet" in pkg or "casino" in pkg:
                        meta = {"category_l1": "GAMBLING", "category_l2": "SPORTS_BET", "risk_polarity": "HIGH_RISK"}
                    elif "mock" in pkg or "clone" in pkg:
                        meta = {"category_l1": "RISK_TOOL", "category_l2": "MOCK_GPS", "risk_polarity": "HIGH_RISK"}
                    else:
                        meta = {"category_l1": "OTHER", "category_l2": "OTHER", "risk_polarity": "NEUTRAL"}
                cat1, cat2 = meta["category_l1"], meta["category_l2"]
                if cat2 == "CASH_LOAN":
                    l_cnt += 1
                    inst_t = item.get("firstInstallTime", -1)
                    try:
                        inst_ms = float(inst_t)
                        if inst_ms > 0 and 0 <= (anchor_ms_np[i] - inst_ms) <= 7 * 86400_000:
                            l7_cnt += 1
                    except (TypeError, ValueError):
                        pass
                if cat1 == "GAMBLING":
                    g_cnt += 1
                if cat1 == "RISK_TOOL":
                    rt_cnt += 1
            loan_cnt[i] = float(l_cnt)
            loan_7d_cnt[i] = float(l7_cnt)
            gambling_cnt[i] = float(g_cnt)
            risk_tool_cnt[i] = float(rt_cnt)
            sideload_ratio[i] = float(side_cnt / max(user_apps, 1)) if user_apps > 0 else np.nan
        elif pre_loan is not None and np.isfinite(pre_loan[i]):
            loan_cnt[i] = pre_loan[i]
            loan_7d_cnt[i] = pre_loan_7d[i]
            gambling_cnt[i] = pre_gambling[i]

        # Gesture 30-key JSON
        gest = _safe_json_loads(row.get("gesture_summary_json"))
        if isinstance(gest, dict) and gest:
            typed = float(gest.get("typed", 0) or 0)
            paste = float(gest.get("pasteLike", 0) or 0)
            g_paste_ratio[i] = paste / (typed + paste + 1.0)
            virt = float(gest.get("virtualDevice", 0) or 0)
            unver = float(gest.get("unverifiedTouch", 0) or 0)
            g_virt_unverified[i] = virt + unver
            tap_avg = float(gest.get("tapDurAvg", 0) or 0)
            tap_std = float(gest.get("tapDurStd", 0) or 0)
            g_tap_dur_cv[i] = tap_std / (abs(tap_avg) + 1.0)
            g_obscured[i] = float(
                1.0
                if (float(gest.get("obscured", 0) or 0) > 0 or float(gest.get("fullObscured", 0) or 0) > 0)
                else 0.0
            )
            curv = gest.get("curvatureAvg")
            if curv is not None:
                try:
                    g_curvature[i] = float(curv)
                except (TypeError, ValueError):
                    pass

        # Wi-Fi JSON
        wifi = _safe_json_loads(row.get("wifi_info_json"))
        if isinstance(wifi, dict):
            scans = wifi.get("scanList")
            if isinstance(scans, list):
                wifi_scan_cnt[i] = float(len(scans))
            bssid = str(wifi.get("bssid", "")).strip()
            if bssid:
                wifi_bssid[i] = bssid

        # List-type security JSONs
        hooks = _safe_json_loads(row.get("hook_flags_json"))
        if isinstance(hooks, list):
            hook_flag_cnt[i] = float(len(hooks))
        sensors = _safe_json_loads(row.get("missing_key_sensors_json"))
        if isinstance(sensors, list):
            missing_sensor_cnt[i] = float(len(sensors))
        acc = _safe_json_loads(row.get("enabled_accessibility_services_json"))
        if isinstance(acc, list):
            accessibility_cnt[i] = float(len(acc))
        mocks = _safe_json_loads(row.get("mock_permission_app_list_json"))
        if isinstance(mocks, list):
            mock_perm_cnt[i] = float(len(mocks))

        if has_any_flag_col:
            env_risk_comp[i] = float(np.sum(flag_matrix[i]))

    return pd.DataFrame(
        {
            "dev_loan_app_cnt": loan_cnt,
            "dev_loan_app_7d_cnt": loan_7d_cnt,
            "dev_gambling_app_cnt": gambling_cnt,
            "dev_risk_tool_app_cnt": risk_tool_cnt,
            "dev_sideload_ratio": sideload_ratio,
            "dev_phone_age_days": phone_age_days,
            "dev_gesture_paste_ratio": g_paste_ratio,
            "dev_gesture_virtual_or_unverified_cnt": g_virt_unverified,
            "dev_gesture_tap_dur_cv": g_tap_dur_cv,
            "dev_gesture_obscured_flag": g_obscured,
            "dev_gesture_curvature_avg": g_curvature,
            "dev_wifi_scan_cnt": wifi_scan_cnt,
            "dev_wifi_bssid": wifi_bssid,
            "dev_hook_flag_cnt": hook_flag_cnt,
            "dev_missing_sensor_cnt": missing_sensor_cnt,
            "dev_accessibility_cnt": accessibility_cnt,
            "dev_mock_perm_app_cnt": mock_perm_cnt,
            "dev_env_risk_composite_cnt": env_risk_comp,
        },
        index=device_df.index,
    )
