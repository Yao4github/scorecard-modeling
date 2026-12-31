"""成熟放款样本表现评估与 Shadow -> Canary 20% 晋级裁判模块（Monitoring Vintage）。

职责边界：
1. 严格按 `DATE_ADD(order_apply.first_must_refund_time, INTERVAL h DAY) < as_of_date` 过滤成熟放款样本，
   杜绝把在途未到期订单误算作好客；
2. 在同一批成熟放款样本上对比主冠军（`primary_prob`）与影子挑战者（`shadow_prob`）的
   KS、AUC、5 分箱单调性、校准偏差与 Swap-In/Swap-Out 坏账率（两者均为 $P_{\text{bad}}$，严禁极性二次翻转）；
3. 联合近 7 日 `monitor-daily` 巡检健康度给出确定性放量裁判（`HOLD_*` / `PROMOTE_TO_CANARY_20*` /
   `REJECT_PROMOTE` / `BLOCK_BY_DAILY_RED`），仅输出建议补丁，严禁自动修改线上路由配置；
4. 落盘脱敏切片样本 `vintage_samples.parquet`（不含明文 `bvn_no`）供 `monitor-diagnose` 使用。
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sc_modeling.config import CardProfile
from sc_modeling.critic.plot_diagnostics import compute_ordered_bin_rates
from sc_modeling.gates.keep_drop_oracle import compute_metrics
from sc_modeling.monitor.baseline import load_monitor_baseline
from sc_modeling.monitor.daily_monitor import STATUS_TO_EXIT_CODE
from sc_modeling.monitor.data_loader import (
    fetch_shadow_vintage_bundle,
    mask_bvn,
    today_in_country_tz,
)
from sc_modeling.monitor.ledger import append_monitor_ledger, load_monitor_ledger


def _compute_swap_set_at_quantile(
    y: np.ndarray,
    p_champ: np.ndarray,
    p_chall: np.ndarray,
    reject_quantile: float,
) -> dict[str, Any]:
    """在指定拒单分位口径下计算 Swap-In（影过主拒）与 Swap-Out（影拒主过）坏账表现。"""
    if len(y) < 10:
        return {
            "reject_quantile": reject_quantile,
            "swap_in_count": 0,
            "swap_in_bad_rate": None,
            "swap_out_count": 0,
            "swap_out_bad_rate": None,
        }
    thr_c = float(np.quantile(p_champ, reject_quantile))
    thr_s = float(np.quantile(p_chall, reject_quantile))
    champ_rej = p_champ >= thr_c
    chall_rej = p_chall >= thr_s
    swap_in = (~chall_rej) & champ_rej
    swap_out = chall_rej & (~champ_rej)
    return {
        "reject_quantile": reject_quantile,
        "champ_cutoff": round(thr_c, 6),
        "challenger_cutoff": round(thr_s, 6),
        "swap_in_count": int(swap_in.sum()),
        "swap_in_bad_rate": round(float(y[swap_in].mean()), 4) if swap_in.any() else None,
        "swap_out_count": int(swap_out.sum()),
        "swap_out_bad_rate": round(float(y[swap_out].mean()), 4) if swap_out.any() else None,
    }


def _check_bin_monotonicity(prob: pd.Series, y: np.ndarray, q: int = 5) -> dict[str, Any]:
    """检查 5 分箱坏账率是否严重反转（最高预测风险箱坏账率明显低于最低风险箱）。"""
    bins = compute_ordered_bin_rates(prob, y, q=q)
    if len(bins) < 2:
        return {"bins": bins, "inverted": False, "top_minus_bottom": None}
    bottom_rate = float(bins[0]["bad_rate"])
    top_rate = float(bins[-1]["bad_rate"])
    diff = round(top_rate - bottom_rate, 5)
    # 若最高风险箱坏账率比最低风险箱低超过 2 个百分点，判为严重单调性反转
    inverted = bool(top_rate < bottom_rate - 0.02)
    return {
        "bins": bins,
        "inverted": inverted,
        "top_minus_bottom": diff,
    }


def _format_horizon_name(horizon: int, is_collect: bool) -> str:
    """按业务锚点生成标准窗口名称：贷后催收 C 卡返回 `unpaid_{h}d`，贷前卡返回 `fpd{h}`。"""
    return f"unpaid_{int(horizon)}d" if is_collect else f"fpd{int(horizon)}"


def _compute_collect_horizon_labels(
    df: pd.DataFrame,
    horizon: int,
) -> np.ndarray:
    """计算贷后催收 C 卡在 `T_dpd1 + horizon` 观察窗结束时是否仍未结清（1=未结清坏样本，0=已结清）。

    优先级：
    1. 若输入数据帧已预置 `label_unpaid_{horizon}d`，直接使用；
    2. 若包含 `settled_time`（生产真实路径，由 `order_repay` 同源计算），按 `settled_time < DATE(first_must_refund_time) + 1 + horizon` 判定；
    3. 兜底：仅有 `overdue_days` 时取 `overdue_days >= 1 + horizon`。
    """
    h = int(horizon)
    precomputed_col = f"label_unpaid_{h}d"
    if precomputed_col in df.columns:
        return pd.to_numeric(df[precomputed_col], errors="coerce").fillna(1).astype(np.int64).to_numpy()
    if "settled_time" in df.columns:
        # 与 spine.sql 中 TIMESTAMP(DATE_ADD(DATE(first_must_refund_time), INTERVAL 1 + h DAY)) 数学等价
        t_end = pd.to_datetime(df["first_must_refund_time"], errors="coerce").dt.normalize() + pd.Timedelta(days=1 + h)
        settled_ts = pd.to_datetime(df["settled_time"], errors="coerce")
        settled_in_window = settled_ts.notna() & t_end.notna() & (settled_ts < t_end)
        return (~settled_in_window).astype(np.int64).to_numpy()
    overdue = pd.to_numeric(df["overdue_days"], errors="coerce").fillna(0.0)
    return (overdue >= (1 + h)).astype(np.int64).to_numpy()


def _evaluate_single_horizon(
    df: pd.DataFrame,
    horizon: int,
    as_of_date: date,
    swap_quantile: float,
    has_primary_model: bool = True,
    is_collect: bool = False,
) -> dict[str, Any]:
    """针对单个逾期/回款观察窗口（贷前 FPD1/7/15 或贷后 unpaid_3d/7d/14d）执行严格成熟过滤与指标评估。

    处理策略：
    - `is_collect=True`（贷后催收 C 卡）：成熟条件为 `DATE(first_must_refund_time) + 1 + horizon < as_of_date`
      （即 `T_dpd1 + horizon < as_of_date`），标签优先基于 `order_repay` 同源 `settled_time`；
    - `has_primary_model=True`（有现役主模型）：同步要求 `primary_prob` 与 `shadow_prob` 非空，
      在同一批成熟订单上公平对比主/影 KS、AUC、5 分箱单调性与 Swap-Set；
    - `has_primary_model=False`（`online_primary_model: none` 独立全量锚点）：
      仅要求 `shadow_prob` 非空，完整保留 `primary_prob IS NULL` 的新锚点成熟订单。
    """
    h = int(horizon)
    h_name = _format_horizon_name(h, is_collect)
    due_dates = pd.to_datetime(df["first_must_refund_time"], errors="coerce").dt.date
    # C 卡观察起点为 T_dpd1 = due_date + 1 天，因此须再加 horizon 天才满观察窗
    mature_offset = (1 + h) if is_collect else h
    mature_mask = due_dates.notna() & ((due_dates + timedelta(days=mature_offset)) < as_of_date)
    sub = df[mature_mask].copy()

    # Step 1: 按是否存在现役主模型分流缺失过滤口径
    sub["p_sha"] = pd.to_numeric(sub["shadow_prob"], errors="coerce")
    if has_primary_model:
        sub["p_pri"] = pd.to_numeric(sub["primary_prob"], errors="coerce")
        sub = sub.dropna(subset=["p_pri", "p_sha"]).copy()
    else:
        # 独立挑战者模式：保留所有 shadow_prob 有效的成熟订单（含 primary_prob 为 NULL 的全量客群）
        sub = sub.dropna(subset=["p_sha"]).copy()
    # 重置为连续位置索引，确保后续 sub["p_sha"] / sub["p_pri"] 与位置型 ndarray 标签 y 严格对齐
    sub = sub.reset_index(drop=True)

    if len(sub) == 0:
        return {
            "horizon": h,
            "horizon_name": h_name,
            "mature_count": 0,
            "metrics_challenger": None,
            "metrics_champion": None,
            "ks_lift_vs_champion": None,
            "auc_lift_vs_champion": None,
            "calibration_gap_challenger": None,
            "monotonicity_challenger": {"bins": [], "inverted": False, "top_minus_bottom": None},
            "monotonicity_champion": {"bins": [], "inverted": False, "top_minus_bottom": None},
            "swap_set_primary": None,
            "swap_set_top30": None,
        }

    # Step 2: 始终计算挑战者自身区分度、校准偏差与 5 分箱单调性（bad_is_1：1=坏/未结清）
    if is_collect:
        y = _compute_collect_horizon_labels(sub, h)
    else:
        overdue = pd.to_numeric(sub["overdue_days"], errors="coerce").fillna(0.0)
        y = (overdue >= h).astype(np.int64).to_numpy()
    p_sha = sub["p_sha"].to_numpy(dtype=np.float64)

    m_chall = compute_metrics(y, p_sha)
    mean_pred_sha = float(np.mean(p_sha))
    calib_gap = abs(mean_pred_sha - float(m_chall["bad_rate"]))
    mono_chall = _check_bin_monotonicity(sub["p_sha"], y, q=5)

    # Step 3: 仅在存在现役主模型时计算主模型指标、Lift 与 Swap-Set 对照
    if has_primary_model:
        p_pri = sub["p_pri"].to_numpy(dtype=np.float64)
        m_champ = compute_metrics(y, p_pri)
        mono_champ = _check_bin_monotonicity(sub["p_pri"], y, q=5)
        swap_primary = _compute_swap_set_at_quantile(y, p_pri, p_sha, reject_quantile=swap_quantile)
        swap_top30 = _compute_swap_set_at_quantile(y, p_pri, p_sha, reject_quantile=0.70)
        champ_payload: dict[str, Any] | None = {
            **m_champ,
            "mean_pred_prob": round(float(np.mean(p_pri)), 5),
        }
        ks_lift: float | None = round(m_chall["ks"] - m_champ["ks"], 5)
        auc_lift: float | None = round(m_chall["auc"] - m_champ["auc"], 5)
    else:
        # 显式置空对照字段，杜绝把迁移前残留旧主分样本混算成全量主模型对照
        champ_payload = None
        ks_lift = None
        auc_lift = None
        mono_champ = {"bins": [], "inverted": False, "top_minus_bottom": None}
        swap_primary = None
        swap_top30 = None

    return {
        "horizon": h,
        "horizon_name": h_name,
        "mature_count": int(len(sub)),
        "metrics_challenger": {
            **m_chall,
            "mean_pred_prob": round(mean_pred_sha, 5),
        },
        "metrics_champion": champ_payload,
        "ks_lift_vs_champion": ks_lift,
        "auc_lift_vs_champion": auc_lift,
        "calibration_gap_challenger": round(calib_gap, 5),
        "monotonicity_challenger": mono_chall,
        "monotonicity_champion": mono_champ,
        "swap_set_primary": swap_primary,
        "swap_set_top30": swap_top30,
    }


def evaluate_vintage_monitor_frame(
    profile: CardProfile,
    version: str,
    baseline: dict[str, Any],
    joined_df: pd.DataFrame,
    recent_daily_records: list[dict[str, Any]] | None = None,
    horizons: tuple[int, ...] | list[int] = (1, 7, 15),
    as_of_date: date | None = None,
    run_id: str | None = None,
    write_artifacts: bool = True,
    write_ledger: bool = True,
) -> dict[str, Any]:
    """纯内存评估成熟放款 Vintage 表现与 Shadow -> Canary 20% 晋级裁判。

    裁判规则：
    1. 近 7 日存在任一 `monitor-daily` RED 记录 -> `BLOCK_BY_DAILY_RED`（`RED`, 退出码 2）；
    2. `fpd7` 与 `fpd15` 成熟样本均 `< min_mature_samples` -> `HOLD_INSUFFICIENT_SAMPLE`（`GREEN`, 退出码 0, `ready_to_promote=False`）；
    3. 达标主窗口满足：`ks_lift >= min_ks_lift` 且 `swap_out_bad_rate > swap_in_bad_rate` 且无反转且 `calib_gap <= max_calibration_gap`
       -> `PROMOTE_TO_CANARY_20`（`fpd15` 与 `fpd7` 均达标通过）或 `PROMOTE_TO_CANARY_20_PROVISIONAL`（仅 `fpd7` 达标通过）；
    4. 达标主窗口显著恶化（`ks_lift <= max_ks_drop` 或 `swap_out_bad_rate < swap_in_bad_rate - 0.02`）-> `REJECT_PROMOTE`（`RED`, 退出码 2）；
    5. 其余观察期表现 -> `HOLD_OBSERVE`（`YELLOW`, 退出码 1）。
    """
    resolved_run_id = run_id or f"vintage_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    # 默认取目标国业务时区当日日期（NG=UTC+1, UG=UTC+3），严禁取宿主机 Asia/Shanghai 日期导致跨非洲午夜提前判成熟
    ref_date = as_of_date or today_in_country_tz(profile.country)
    mon_cfg = profile.monitor_config
    vth = dict(mon_cfg.get("vintage_thresholds", {}))

    # 提前解析现役主模型口径：与 daily_monitor / data_loader 保持一致，兼容无主模型独立锚点场景
    champion_version = str(
        mon_cfg.get("online_primary_model")
        or profile.raw.get("champion", {}).get("version", "")
    ).strip()
    has_primary_model = bool(champion_version and champion_version.lower() != "none")

    min_samples = int(vth.get("min_mature_samples", 300))
    min_ks_lift = float(vth.get("min_ks_lift_vs_champion", 0.01))
    max_ks_drop = float(vth.get("max_ks_drop_vs_champion", -0.01))
    swap_quantile = float(vth.get("swap_cutoff_quantile", 0.80))
    max_calib_gap = float(vth.get("max_calibration_gap", 0.08))
    canary_pct = int(vth.get("canary_target_pct", 20))
    # 独立挑战者模式（online_primary_model == "none"）可选门禁参数，向后兼容旧 YAML 配置
    min_standalone_ks = float(vth.get("min_standalone_ks", 0.10))
    min_standalone_auc = float(vth.get("min_standalone_auc", 0.58))
    reject_standalone_ks = float(vth.get("reject_standalone_ks", 0.05))
    reject_standalone_auc = float(vth.get("reject_standalone_auc", 0.53))

    # Step 1: 逐个窗口执行严格成熟过滤与指标评估（无主模型时仅过滤 shadow_prob 非空）
    is_collect = str(profile.anchor_type).strip().lower() == "post_loan_collect"
    horizon_results: dict[str, dict[str, Any]] = {}
    if joined_df.empty:
        for h in horizons:
            h_name = _format_horizon_name(int(h), is_collect)
            horizon_results[h_name] = {
                "horizon": int(h),
                "horizon_name": h_name,
                "mature_count": 0,
                "metrics_challenger": None,
                "metrics_champion": None,
                "ks_lift_vs_champion": None,
                "auc_lift_vs_champion": None,
                "calibration_gap_challenger": None,
                "monotonicity_challenger": {"bins": [], "inverted": False, "top_minus_bottom": None},
                "monotonicity_champion": {"bins": [], "inverted": False, "top_minus_bottom": None},
                "swap_set_primary": None,
                "swap_set_top30": None,
            }
    else:
        for h in horizons:
            res_h = _evaluate_single_horizon(
                joined_df,
                horizon=int(h),
                as_of_date=ref_date,
                swap_quantile=swap_quantile,
                has_primary_model=has_primary_model,
                is_collect=is_collect,
            )
            horizon_results[res_h["horizon_name"]] = res_h

    # Step 2: 检查近 7 天 daily 账本是否存在未解除的 RED 工程/漂移告警
    daily_red_runs: list[str] = []
    if recent_daily_records:
        cutoff_dt = datetime.now(UTC) - timedelta(days=7)
        for rec in recent_daily_records:
            if rec.get("command") != "monitor-daily":
                continue
            ts_raw = rec.get("timestamp")
            include = True
            if isinstance(ts_raw, str) and ts_raw:
                try:
                    ts_dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                    if ts_dt.tzinfo is None:
                        ts_dt = ts_dt.replace(tzinfo=UTC)
                    include = ts_dt >= cutoff_dt
                except ValueError:
                    include = True
            if include and rec.get("status") == "RED":
                daily_red_runs.append(str(rec.get("run_id", "unknown")))

    # Step 3: 确定性晋级裁判（FPD15 正式考核 + FPD7 快速参考双轨）
    def _judge_horizon(h_res: dict[str, Any]) -> tuple[str, list[str]]:
        reasons: list[str] = []
        calib = h_res.get("calibration_gap_challenger")
        mono_inv = bool((h_res.get("monotonicity_challenger") or {}).get("inverted", False))

        # 分支 A：无现役主模型（独立挑战者模式），直接依据挑战者自身区分度、单调性与校准偏差裁判
        if not has_primary_model:
            m_chall = h_res.get("metrics_challenger") or {}
            chall_ks = m_chall.get("ks")
            chall_auc = m_chall.get("auc")

            if mono_inv:
                reasons.append("独立挑战者 5 分箱坏账率存在严重倒挂，拒绝放量")
                return "REJECT", reasons
            if chall_ks is not None and chall_ks < reject_standalone_ks:
                reasons.append(f"独立挑战者 KS={chall_ks:.4f} < 退化红线 {reject_standalone_ks:.4f}")
                return "REJECT", reasons
            if chall_auc is not None and chall_auc < reject_standalone_auc:
                reasons.append(f"独立挑战者 AUC={chall_auc:.4f} < 退化红线 {reject_standalone_auc:.4f}")
                return "REJECT", reasons

            pass_flags = True
            if chall_ks is None or chall_ks < min_standalone_ks:
                pass_flags = False
                reasons.append(f"独立挑战者 KS={chall_ks} 未达晋级线 {min_standalone_ks:.4f}")
            if chall_auc is None or chall_auc < min_standalone_auc:
                pass_flags = False
                reasons.append(f"独立挑战者 AUC={chall_auc} 未达晋级线 {min_standalone_auc:.4f}")
            if calib is not None and calib > max_calib_gap:
                pass_flags = False
                reasons.append(f"校准偏差 {calib:.4f} > {max_calib_gap:.4f}")
            return ("PASS" if pass_flags else "OBSERVE"), reasons

        # 分支 B：存在现役主模型，保持原有同源主/影 Lift 与 Swap-Set 裁判逻辑
        ks_lift = h_res.get("ks_lift_vs_champion")
        swap = h_res.get("swap_set_primary") or {}
        in_br = swap.get("swap_in_bad_rate")
        out_br = swap.get("swap_out_bad_rate")

        if ks_lift is not None and ks_lift <= max_ks_drop:
            reasons.append(f"KS 劣化 {ks_lift:+.4f} <= {max_ks_drop:+.4f}")
            return "REJECT", reasons
        if in_br is not None and out_br is not None and out_br < (in_br - 0.02):
            reasons.append(f"Swap-Out 坏账率 ({out_br:.2%}) 显著低于 Swap-In ({in_br:.2%})")
            return "REJECT", reasons

        pass_flags = True
        if ks_lift is None or ks_lift < min_ks_lift:
            pass_flags = False
            reasons.append(f"KS Lift={ks_lift} 未达 {min_ks_lift:+.4f}")
        if in_br is not None and out_br is not None and out_br <= in_br:
            pass_flags = False
            reasons.append(f"Swap-Out ({out_br:.2%}) 未高于 Swap-In ({in_br:.2%})")
        if mono_inv:
            pass_flags = False
            reasons.append("挑战者 5 分箱坏账率存在严重反转")
        if calib is not None and calib > max_calib_gap:
            pass_flags = False
            reasons.append(f"校准偏差 {calib:.4f} > {max_calib_gap:.4f}")
        return ("PASS" if pass_flags else "OBSERVE"), reasons

    # 解析主考核晋级窗口：贷后催收 C 卡默认单窗口 [7]（unpaid_7d），贷前卡默认双窗口 [7, 15]（fpd7/fpd15）
    raw_promo_horizons = vth.get("primary_promotion_horizons")
    if isinstance(raw_promo_horizons, (list, tuple)) and raw_promo_horizons:
        promo_horizons = sorted({int(x) for x in raw_promo_horizons})
    else:
        promo_horizons = [7] if is_collect else [7, 15]

    decision = "HOLD_INSUFFICIENT_SAMPLE"
    overall_status = "GREEN"
    ready_to_promote = False
    decision_reasons: list[str] = []
    canary_action_patch: dict[str, Any] | None = None

    if daily_red_runs:
        decision = "BLOCK_BY_DAILY_RED"
        overall_status = "RED"
        decision_reasons.append(f"近 7 天存在 monitor-daily RED 告警（{', '.join(daily_red_runs)}），禁止放量")
    elif len(promo_horizons) == 1:
        # 单主窗口晋级路径（如 C 卡 unpaid_7d）
        h_main_key = _format_horizon_name(promo_horizons[0], is_collect)
        h_main = horizon_results.get(h_main_key, {"mature_count": 0})
        h_main_n = int(h_main.get("mature_count", 0))
        if h_main_n < min_samples:
            decision = "HOLD_INSUFFICIENT_SAMPLE"
            overall_status = "GREEN"
            decision_reasons.append(
                f"成熟样本未满门槛（{h_main_key.upper()}={h_main_n} < {min_samples}），继续累积"
            )
        else:
            verdict_main, reasons_main = _judge_horizon(h_main)
            if verdict_main == "REJECT":
                decision = "REJECT_PROMOTE"
                overall_status = "RED"
                decision_reasons.extend(reasons_main)
            elif verdict_main == "PASS":
                decision = f"PROMOTE_TO_CANARY_{canary_pct}"
                overall_status = "GREEN"
                ready_to_promote = True
                if has_primary_model:
                    decision_reasons.append(
                        f"{h_main_key.upper()} 满足 KS Lift、Swap-Set、单调性与校准门禁"
                    )
                else:
                    decision_reasons.append(
                        f"{h_main_key.upper()} 满足独立挑战者 KS、AUC、单调性与校准门禁（无现役主模型）"
                    )
            else:
                decision = "HOLD_OBSERVE"
                overall_status = "YELLOW"
                decision_reasons.extend(reasons_main)
    else:
        # 双主窗口晋级路径（贷前卡保持既有 fpd7 / fpd15 逻辑 100% 不变）
        fpd7 = horizon_results.get("fpd7", {"mature_count": 0})
        fpd15 = horizon_results.get("fpd15", {"mature_count": 0})
        fpd7_ready = int(fpd7.get("mature_count", 0)) >= min_samples
        fpd15_ready = int(fpd15.get("mature_count", 0)) >= min_samples

        if not fpd7_ready and not fpd15_ready:
            decision = "HOLD_INSUFFICIENT_SAMPLE"
            overall_status = "GREEN"
            decision_reasons.append(
                f"成熟样本未满门槛（FPD7={fpd7.get('mature_count', 0)}, FPD15={fpd15.get('mature_count', 0)} < {min_samples}），继续累积"
            )
        else:
            verdict_15, reasons_15 = _judge_horizon(fpd15) if fpd15_ready else ("NA", [])
            verdict_7, reasons_7 = _judge_horizon(fpd7) if fpd7_ready else ("NA", [])

            if verdict_15 == "REJECT" or verdict_7 == "REJECT":
                decision = "REJECT_PROMOTE"
                overall_status = "RED"
                decision_reasons.extend(reasons_15 + reasons_7)
            elif fpd15_ready and verdict_15 == "PASS" and (not fpd7_ready or verdict_7 == "PASS"):
                decision = f"PROMOTE_TO_CANARY_{canary_pct}"
                overall_status = "GREEN"
                ready_to_promote = True
                if has_primary_model:
                    decision_reasons.append("FPD15（及 FPD7）全部满足 KS Lift、Swap-Set、单调性与校准门禁")
                else:
                    decision_reasons.append("FPD15（及 FPD7）全部满足独立挑战者 KS、AUC、单调性与校准门禁（无现役主模型）")
            elif not fpd15_ready and fpd7_ready and verdict_7 == "PASS":
                decision = f"PROMOTE_TO_CANARY_{canary_pct}_PROVISIONAL"
                overall_status = "GREEN"
                ready_to_promote = True
                if has_primary_model:
                    decision_reasons.append(f"FPD7 成熟样本={fpd7.get('mature_count')} 已通过全部放量门禁（FPD15 尚在累积中，可先开临时灰度）")
                else:
                    decision_reasons.append(
                        f"FPD7 成熟样本={fpd7.get('mature_count')} 已通过独立挑战者 KS、AUC、单调性与校准门禁（无现役主模型，FPD15 尚在累积中，可先开临时灰度）"
                    )
            else:
                decision = "HOLD_OBSERVE"
                overall_status = "YELLOW"
                decision_reasons.extend(reasons_15 + reasons_7)

    if ready_to_promote:
        rollout_prefix = str(mon_cfg.get("rollout_env_prefix", "NG_A_CARD")).strip() or "NG_A_CARD"
        rollout_salt = str(mon_cfg.get("rollout_salt", "ng_a_credit_salt_2026")).strip() or "ng_a_credit_salt_2026"
        canary_action_patch = {
            "approval_required": True,
            "note": "仅建议配置，需人工确认后在 scorecard-ng 运行环境生效，严禁自动切流",
            "env_patch": {
                f"{rollout_prefix}_ROLLOUT_MODE": "canary",
                f"{rollout_prefix}_CANARY_PCT": canary_pct,
                f"{rollout_prefix}_SALT": rollout_salt,
            },
        }

    exit_code = STATUS_TO_EXIT_CODE[overall_status]
    report: dict[str, Any] = {
        "passed": overall_status == "GREEN",
        "status": overall_status,
        "exit_code": exit_code,
        "run_id": resolved_run_id,
        "card_id": profile.card_id,
        "version": version,
        "champion_version": champion_version,
        "as_of_date": ref_date.isoformat(),
        "total_joined_loans": int(len(joined_df)),
        "oot_reference_metrics": baseline.get("oot_reference_metrics", {}),
        "horizons": horizon_results,
        "daily_red_blockers": daily_red_runs,
        "rollout_decision": decision,
        "ready_to_promote": ready_to_promote,
        "decision_reasons": decision_reasons,
        "canary_action_patch": canary_action_patch,
    }

    if write_artifacts:
        out_dir = profile.tmp_root / "monitor" / profile.scoped_dir_name(version) / resolved_run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "vintage_report.json"
        report["report_path"] = str(report_path)

        # 落盘脱敏样本切片（剔除明文 bvn_no 与 nin）供 monitor-diagnose 进行渠道切片与单调曲线绘制
        if not joined_df.empty:
            snap = joined_df.copy()
            if "bvn_no" in snap.columns:
                snap["bvn_masked"] = snap["bvn_no"].map(mask_bvn)
                snap = snap.drop(columns=["bvn_no"])
            if "nin" in snap.columns:
                snap = snap.drop(columns=["nin"])
            due_dates = pd.to_datetime(snap["first_must_refund_time"], errors="coerce").dt.date
            overdue = pd.to_numeric(snap["overdue_days"], errors="coerce").fillna(0.0)
            for h in horizons:
                hi = int(h)
                h_name = _format_horizon_name(hi, is_collect)
                mature_offset = (1 + hi) if is_collect else hi
                snap[f"mature_{h_name}"] = (due_dates.notna() & ((due_dates + timedelta(days=mature_offset)) < ref_date)).astype(int)
                if is_collect:
                    snap[f"label_{h_name}"] = _compute_collect_horizon_labels(snap, hi)
                else:
                    snap[f"label_{h_name}"] = (overdue >= hi).astype(int)
            samples_path = out_dir / "vintage_samples.parquet"
            snap.to_parquet(samples_path, index=False)
            report["samples_path"] = str(samples_path)

        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if write_ledger:
        summary_payload: dict[str, Any] = {
            "rollout_decision": decision,
            "ready_to_promote": ready_to_promote,
        }
        if is_collect:
            for h in horizons:
                h_name = _format_horizon_name(int(h), True)
                h_res = horizon_results.get(h_name, {})
                h_metrics = h_res.get("metrics_challenger") or {}
                summary_payload[f"{h_name}_n"] = h_res.get("mature_count", 0)
                summary_payload[f"{h_name}_ks"] = h_metrics.get("ks")
                summary_payload[f"{h_name}_auc"] = h_metrics.get("auc")
        else:
            fpd7_s = horizon_results.get("fpd7", {"mature_count": 0})
            fpd15_s = horizon_results.get("fpd15", {"mature_count": 0})
            summary_payload.update(
                {
                    "fpd7_n": fpd7_s.get("mature_count", 0),
                    "fpd7_ks": (fpd7_s.get("metrics_challenger") or {}).get("ks"),
                    "fpd7_ks_lift": fpd7_s.get("ks_lift_vs_champion"),
                    "fpd15_n": fpd15_s.get("mature_count", 0),
                    "fpd15_ks": (fpd15_s.get("metrics_challenger") or {}).get("ks"),
                    "fpd15_ks_lift": fpd15_s.get("ks_lift_vs_champion"),
                }
            )
        ledger_path = append_monitor_ledger(
            profile,
            {
                "run_id": resolved_run_id,
                "command": "monitor-vintage",
                "version": version,
                "status": overall_status,
                "exit_code": exit_code,
                "summary": summary_payload,
            },
        )
        report["ledger_path"] = str(ledger_path)

    return report


def run_vintage_monitor(
    profile: CardProfile,
    version: str,
    env: str,
    since: str | None = None,
    until: str | None = None,
    horizons: tuple[int, ...] | list[int] = (1, 7, 15),
    baseline_path: Path | None = None,
    run_id: str | None = None,
    as_of_date: date | None = None,
    conn: Any | None = None,
) -> dict[str, Any]:
    """端到端执行成熟放款表现评估与 Shadow -> Canary 放量裁判。"""
    baseline = load_monitor_baseline(profile, version, baseline_path=baseline_path)
    joined_df = fetch_shadow_vintage_bundle(
        profile=profile,
        version=version,
        env=env,
        since=since,
        until=until,
        conn=conn,
    )
    recent_daily = load_monitor_ledger(profile, version=version, command="monitor-daily", limit=30)
    report = evaluate_vintage_monitor_frame(
        profile=profile,
        version=version,
        baseline=baseline,
        joined_df=joined_df,
        recent_daily_records=recent_daily,
        horizons=horizons,
        as_of_date=as_of_date,
        run_id=run_id,
    )
    report["env"] = env
    return report
