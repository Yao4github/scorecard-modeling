"""Strict Point-in-Time (PIT) multi-user graph clustering miner.

Guaranteed zero leakage:
- For any target row at timestamp `t`, only strictly earlier rows (`t_hist < t` within `window_days`)
  are eligible to contribute to cluster user counts.
- Evaluating validation rows NEVER mutates or looks ahead from training rows, so Gate 2
  fit/transform perturbation sentinels pass with exact 0.0 difference.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd


def _to_epoch_sec_int64(series: pd.Series) -> np.ndarray:
    """将时间序列向量化转为 int64 秒级 Unix 时间戳（兼容 datetime64[s/ms/us/ns] 与带时区时间）。"""
    if len(series) == 0:
        return np.empty(0, dtype=np.int64)
    ts = pd.to_datetime(series, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    sec = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds()
    # 缺失时间沿用原 int64 // 1e9 对 NaT 的最小哨兵值，避免抛出 IntCastingNaNError
    return np.where(sec.notna(), sec.fillna(0.0), -9_223_372_036.0).astype(np.int64)


def _compute_pit_distinct_users_for_key(
    times_sec: np.ndarray,
    users: np.ndarray,
    keys: np.ndarray,
    is_target: np.ndarray,
    window_sec: int,
) -> np.ndarray:
    """Sweep in monotonic time order and return prior distinct user count per row."""
    order = np.argsort(times_sec, kind="mergesort")
    out = np.full(len(times_sec), np.nan, dtype=np.float64)

    # key -> deque of (time_sec, user_id)
    windows: dict[str, deque[tuple[int, str]]] = defaultdict(deque)
    # key -> {user_id: count_in_window}
    user_counts: dict[str, dict[str, int]] = defaultdict(dict)

    # Group indices by exact timestamp to ensure rows at the same timestamp don't see each other
    idx_ptr = 0
    n = len(order)
    while idx_ptr < n:
        curr_t = int(times_sec[order[idx_ptr]])
        batch_indices: list[int] = []
        while idx_ptr < n and int(times_sec[order[idx_ptr]]) == curr_t:
            batch_indices.append(int(order[idx_ptr]))
            idx_ptr += 1

        # Step 1: Evict expired records and query strictly-before-curr_t state
        cutoff = curr_t - window_sec
        for row_idx in batch_indices:
            if not is_target[row_idx]:
                continue
            k_val = keys[row_idx]
            if k_val is None or (isinstance(k_val, float) and np.isnan(k_val)):
                out[row_idx] = np.nan
                continue
            k_str = str(k_val).strip()
            if not k_str:
                out[row_idx] = np.nan
                continue

            dq = windows[k_str]
            uc = user_counts[k_str]
            while dq and dq[0][0] < cutoff:
                _, old_u = dq.popleft()
                uc[old_u] -= 1
                if uc[old_u] <= 0:
                    del uc[old_u]
            curr_u = str(users[row_idx])
            distinct_others = len(uc) - (1 if curr_u in uc else 0)
            out[row_idx] = float(max(0, distinct_others))

        # Step 2: After querying all rows at curr_t, insert them into history
        for row_idx in batch_indices:
            k_val = keys[row_idx]
            if k_val is None or (isinstance(k_val, float) and np.isnan(k_val)):
                continue
            k_str = str(k_val).strip()
            if not k_str:
                continue
            u_str = str(users[row_idx])
            windows[k_str].append((curr_t, u_str))
            uc = user_counts[k_str]
            uc[u_str] = uc.get(u_str, 0) + 1

    return out


def mine_pit_graph_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    window_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Compute PIT multi-user clustering counts on `user_uniq_id`, `dev_wifi_bssid`, and `h3_index`.

    `train_df` is processed exclusively against itself (completely isolated from `val_df`).
    If `val_df` is given, `val_df` queries the combined strictly-prior history `(train_df + val_df)`.
    """
    window_sec = int(window_days * 86400)
    key_specs = [
        ("user_uniq_id", f"dev_same_uniq_id_user_cnt_{window_days}d"),
        ("dev_wifi_bssid", f"dev_same_wifi_bssid_user_cnt_{window_days}d"),
        ("h3_index", f"loc_same_h3_user_cnt_{window_days}d"),
    ]

    tr_times = _to_epoch_sec_int64(train_df["anchor_time"])
    tr_users = train_df["user_id"].astype(str).to_numpy()
    tr_target_all = np.ones(len(train_df), dtype=bool)

    tr_out = pd.DataFrame(index=train_df.index)
    for src_col, feat_name in key_specs:
        if src_col in train_df.columns:
            tr_keys = train_df[src_col].to_numpy(dtype=object)
            tr_out[feat_name] = _compute_pit_distinct_users_for_key(
                tr_times, tr_users, tr_keys, tr_target_all, window_sec
            )
        else:
            tr_out[feat_name] = np.nan

    if val_df is None:
        return tr_out, None

    # For validation rows, history = train + val, target mask = only val rows
    va_times = _to_epoch_sec_int64(val_df["anchor_time"])
    va_users = val_df["user_id"].astype(str).to_numpy()
    comb_times = np.concatenate([tr_times, va_times])
    comb_users = np.concatenate([tr_users, va_users])
    comb_target = np.concatenate([np.zeros(len(train_df), dtype=bool), np.ones(len(val_df), dtype=bool)])

    va_out = pd.DataFrame(index=val_df.index)
    for src_col, feat_name in key_specs:
        if src_col in train_df.columns and src_col in val_df.columns:
            comb_keys = np.concatenate(
                [train_df[src_col].to_numpy(dtype=object), val_df[src_col].to_numpy(dtype=object)]
            )
            res_all = _compute_pit_distinct_users_for_key(
                comb_times, comb_users, comb_keys, comb_target, window_sec
            )
            va_out[feat_name] = res_all[len(train_df) :]
        else:
            va_out[feat_name] = np.nan

    return tr_out, va_out
