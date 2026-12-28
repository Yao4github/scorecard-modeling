"""T+1 无标签线上影子巡检模块（Monitoring Daily）。

职责边界：
1. 核查 `rcp_risk_score_shadow_log` 相对于 `rcp_risk_score` 的写入覆盖率、推理延迟（P50/P95/P99）及空值/常数输出；
2. 基于冻结基线 `monitor_baseline.json` 计算 Score PSI 与 10 维中文特征分贡献（`shadow_feature_scores`）漂移；
3. 对抽样影子流量回查 CRC 底表并经 `PurePythonTreePredictor` 执行 Online Parity 重放与原始特征 CSI 检测；
4. 计算主/影两版违约概率（均为 $P_{\text{bad}}$，严禁再次翻转极性）的秩相关与高危分歧画像；
5. 返回确定性退出码：`0=GREEN`、`1=YELLOW`、`2=RED`，并追加账本 `runs/<scoped_card_id>_monitor_ledger.jsonl`。
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sc_modeling.config import CardProfile
from sc_modeling.gates.parity_gate import load_online_predictor_module, score_with_online_engine
from sc_modeling.monitor.baseline import compute_psi_from_baseline, load_monitor_baseline
from sc_modeling.monitor.data_loader import (
    NG_A_TRACK_A_V1_FEATURES,
    fetch_shadow_daily_bundle,
    mask_bvn,
)
from sc_modeling.monitor.ledger import append_monitor_ledger

STATUS_TO_EXIT_CODE: dict[str, int] = {
    "GREEN": 0,
    "YELLOW": 1,
    "RED": 2,
}


def _worst_status(*statuses: str) -> str:
    """在多个告警状态中取最严重级别（RED > YELLOW > GREEN）。"""
    order = {"GREEN": 0, "YELLOW": 1, "RED": 2}
    best = "GREEN"
    for st in statuses:
        if order.get(st, 0) > order.get(best, 0):
            best = st
    return best


def _parse_feature_score_json(raw_val: Any) -> dict[str, float]:
    """安全解析 `rcp_risk_score_shadow_log.shadow_feature_scores`（兼容 dict 与 JSON 字符串）。"""
    if isinstance(raw_val, dict):
        out: dict[str, float] = {}
        for k, v in raw_val.items():
            try:
                out[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
        return out
    if isinstance(raw_val, str) and raw_val.strip():
        try:
            loaded = json.loads(raw_val)
            if isinstance(loaded, dict):
                return _parse_feature_score_json(loaded)
        except json.JSONDecodeError:
            return {}
    return {}


def _norm_id_str(val: Any) -> str:
    """规范化用户或租户 ID 为干净字符串（去除浮点尾缀 `.0` 与空白）。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "nan"):
        return ""
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def _extract_entity_keys(df: pd.DataFrame, entity_key: str) -> set[str]:
    """按 `entity_key`（`order_id`、`user_id` 复合 `(tenant_id, user_id)` 或 `bvn_no`）提取去重实体集合。"""
    if df.empty:
        return set()
    if entity_key == "order_id":
        if "order_id" not in df.columns:
            return set()
        return {k for v in df["order_id"].tolist() if (k := _norm_id_str(v))}
    if entity_key == "user_id":
        if "user_id" not in df.columns:
            return set()
        has_tid = "tenant_id" in df.columns
        keys: set[str] = set()
        for idx, uid_raw in df["user_id"].items():
            uid_s = _norm_id_str(uid_raw)
            if not uid_s:
                continue
            if has_tid:
                tid_s = _norm_id_str(df.at[idx, "tenant_id"])
                keys.add(f"{tid_s}:{uid_s}" if tid_s else uid_s)
            else:
                keys.add(uid_s)
        return keys
    if "bvn_no" not in df.columns:
        return set()
    vals = set(df["bvn_no"].dropna().astype(str).str.strip())
    vals.discard("")
    return vals


def evaluate_daily_monitor_frames(
    profile: CardProfile,
    version: str,
    baseline: dict[str, Any],
    meta: dict[str, Any],
    shadow_df: pd.DataFrame,
    primary_score_df: pd.DataFrame,
    credit_df: pd.DataFrame | None = None,
    replay_features_df: pd.DataFrame | None = None,
    run_id: str | None = None,
    write_artifacts: bool = True,
    write_ledger: bool = True,
) -> dict[str, Any]:
    """纯内存评估 T+1 无标签影子日志数据帧并产出结构化巡检报告。

    说明：
    - 严禁对 `shadow_df.primary_prob` 与 `shadow_df.shadow_prob` 执行 `1 - p` 极性翻转，
      `scorecard-ng` 写入两者的值均已统一为违约概率 $P_{\text{bad}}$。
    - 产物与日志均严禁落盘明文 `bvn_no`。
    """
    resolved_run_id = run_id or f"daily_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    mon_cfg = profile.monitor_config
    th = dict(mon_cfg.get("daily_thresholds", {}))

    min_cov_green = float(th.get("min_shadow_coverage_green", 0.98))
    min_cov_yellow = float(th.get("min_shadow_coverage_yellow", 0.95))
    max_p99_green = float(th.get("max_latency_p99_ms_green", 300.0))
    max_p99_yellow = float(th.get("max_latency_p99_ms_yellow", 500.0))
    max_null_green = float(th.get("max_null_or_const_rate_green", 0.005))
    max_null_red = float(th.get("max_null_or_const_rate_red", 0.02))
    max_psi_green = float(th.get("max_score_psi_green", 0.10))
    max_psi_red = float(th.get("max_score_psi_red", 0.25))
    max_csi_yellow = float(th.get("max_feature_csi_yellow", 0.15))
    max_csi_red = float(th.get("max_feature_csi_red", 0.25))
    max_missing_delta_yellow = float(th.get("max_missing_delta_yellow", 0.10))
    max_parity_diff = float(th.get("max_parity_prob_diff", 1e-4))

    alerts: list[dict[str, Any]] = []
    overall_status = "GREEN"

    # 提前解析现役主模型口径：无现役主模型（如 none）时跳过主路 rcp_risk_score 覆盖率对比，避免误报 NO_TRAFFIC
    champion_version = str(
        mon_cfg.get("online_primary_model")
        or profile.raw.get("champion", {}).get("version", "")
    ).strip()
    has_primary_model = bool(champion_version and champion_version.lower() != "none")

    # Step 1: 计算 Shadow 写入覆盖率（按 entity_key 去重：C 卡用 order_id，UG/B 卡用 tenant_id:user_id，NG A 卡用 bvn_no）
    explicit_entity_key = mon_cfg.get("entity_key")
    if explicit_entity_key in ("order_id", "user_id", "bvn_no"):
        entity_key = str(explicit_entity_key)
    elif str(profile.anchor_type).strip().lower() == "post_loan_collect":
        entity_key = "order_id"
    elif profile.country.upper() == "UG" or int(profile.is_new) in (0, 2):
        entity_key = "user_id"
    else:
        entity_key = "bvn_no"

    primary_entities = _extract_entity_keys(primary_score_df, entity_key)
    shadow_entities = _extract_entity_keys(shadow_df, entity_key)

    primary_unique = len(primary_entities)
    shadow_unique = len(shadow_entities)
    shadow_rows_n = int(len(shadow_df))

    if not has_primary_model:
        # 无现役主模型场景（online_primary_model: none）无法与主路分数表对齐计算覆盖率；
        # 仅当影子表本身在窗口内无任何流水时才触发 NO_TRAFFIC 告警
        coverage_ratio = None
        if shadow_rows_n == 0:
            cov_status = "YELLOW"
            alerts.append(
                {
                    "code": "NO_TRAFFIC",
                    "severity": "YELLOW",
                    "detail": "无现役主模型场景下 Shadow 旁路在统计窗口内无流量",
                }
            )
        else:
            cov_status = "GREEN"
    elif primary_unique == 0:
        coverage_ratio = None
        cov_status = "YELLOW"
        alerts.append({"code": "NO_TRAFFIC", "severity": "YELLOW", "detail": "主路 rcp_risk_score 在统计窗口内无流量"})
    else:
        matched = len(shadow_entities & primary_entities) if primary_entities else shadow_unique
        coverage_ratio = round(float(matched / primary_unique), 6)
        if coverage_ratio < min_cov_yellow:
            cov_status = "RED"
            alerts.append(
                {
                    "code": "LOW_SHADOW_COVERAGE",
                    "severity": "RED",
                    "detail": f"Shadow 覆盖率 {coverage_ratio:.2%} < 红线 {min_cov_yellow:.2%}，疑似旁路静默异常",
                }
            )
        elif coverage_ratio < min_cov_green:
            cov_status = "YELLOW"
            alerts.append(
                {
                    "code": "LOW_SHADOW_COVERAGE",
                    "severity": "YELLOW",
                    "detail": f"Shadow 覆盖率 {coverage_ratio:.2%} < 目标 {min_cov_green:.2%}",
                }
            )
        else:
            cov_status = "GREEN"
    overall_status = _worst_status(overall_status, cov_status)

    # Step 2: 延迟与空值/常数输出健康度检查
    shadow_probs = (
        pd.to_numeric(shadow_df["shadow_prob"], errors="coerce")
        if not shadow_df.empty and "shadow_prob" in shadow_df.columns
        else pd.Series(dtype=float)
    )
    shadow_scores = (
        pd.to_numeric(shadow_df["shadow_score"], errors="coerce")
        if not shadow_df.empty and "shadow_score" in shadow_df.columns
        else pd.Series(dtype=float)
    )
    lat_series = (
        pd.to_numeric(shadow_df["latency_ms"], errors="coerce").dropna()
        if not shadow_df.empty and "latency_ms" in shadow_df.columns
        else pd.Series(dtype=float)
    )

    null_mask = shadow_probs.isna() | shadow_scores.isna() if shadow_rows_n > 0 else pd.Series(dtype=bool)
    null_rate = round(float(null_mask.mean()), 6) if shadow_rows_n > 0 else 0.0
    valid_probs = shadow_probs.dropna()
    is_constant_output = bool(len(valid_probs) >= 20 and valid_probs.nunique() <= 1)

    lat_p50 = round(float(np.quantile(lat_series, 0.50)), 2) if len(lat_series) > 0 else None
    lat_p95 = round(float(np.quantile(lat_series, 0.95)), 2) if len(lat_series) > 0 else None
    lat_p99 = round(float(np.quantile(lat_series, 0.99)), 2) if len(lat_series) > 0 else None

    health_status = "GREEN"
    if is_constant_output:
        health_status = _worst_status(health_status, "RED")
        alerts.append(
            {
                "code": "CONSTANT_OUTPUT",
                "severity": "RED",
                "detail": f"影子概率输出呈常数（nunique={valid_probs.nunique()}, n={len(valid_probs)}），疑似全 NaN 静默兜底",
            }
        )
    if shadow_rows_n > 0 and null_rate >= max_null_red:
        health_status = _worst_status(health_status, "RED")
        alerts.append({"code": "HIGH_NULL_RATE", "severity": "RED", "detail": f"空值率 {null_rate:.2%} >= {max_null_red:.2%}"})
    elif shadow_rows_n > 0 and null_rate > max_null_green:
        health_status = _worst_status(health_status, "YELLOW")
        alerts.append({"code": "ELEVATED_NULL_RATE", "severity": "YELLOW", "detail": f"空值率 {null_rate:.2%} > {max_null_green:.2%}"})

    if lat_p99 is not None:
        if lat_p99 > max_p99_yellow:
            health_status = _worst_status(health_status, "RED")
            alerts.append({"code": "HIGH_LATENCY", "severity": "RED", "detail": f"延迟 P99={lat_p99}ms > {max_p99_yellow}ms"})
        elif lat_p99 > max_p99_green:
            health_status = _worst_status(health_status, "YELLOW")
            alerts.append({"code": "ELEVATED_LATENCY", "severity": "YELLOW", "detail": f"延迟 P99={lat_p99}ms > {max_p99_green}ms"})
    overall_status = _worst_status(overall_status, health_status)

    # Step 3: Score PSI（相对于 monitor_baseline.json 冻结分箱）
    prob_psi_res = compute_psi_from_baseline(shadow_probs, baseline.get("prob_bins", {}), min_samples=10)
    score_psi = prob_psi_res.get("psi")
    psi_status = "GREEN"
    if score_psi is not None:
        if score_psi >= max_psi_red:
            psi_status = "RED"
            alerts.append({"code": "SCORE_PSI_RED", "severity": "RED", "detail": f"Score PSI={score_psi:.4f} >= {max_psi_red}"})
        elif score_psi >= max_psi_green:
            psi_status = "YELLOW"
            alerts.append({"code": "SCORE_PSI_YELLOW", "severity": "YELLOW", "detail": f"Score PSI={score_psi:.4f} >= {max_psi_green}"})
    overall_status = _worst_status(overall_status, psi_status)

    # Step 4: 解析 rcp_risk_score_shadow_log.shadow_feature_scores 监测特征分贡献漂移
    features: list[str] = list(baseline.get("features") or meta.get("features") or NG_A_TRACK_A_V1_FEATURES)
    feature_name_map: dict[str, str] = dict(baseline.get("feature_name_map") or {})
    parsed_scores: list[dict[str, float]] = []
    if not shadow_df.empty and "shadow_feature_scores" in shadow_df.columns:
        parsed_scores = [_parse_feature_score_json(v) for v in shadow_df["shadow_feature_scores"].tolist()]

    feature_score_drift: list[dict[str, Any]] = []
    shap_bins_map: dict[str, Any] = dict(baseline.get("feature_score_bins") or {})
    for feat in features:
        cn_name = feature_name_map.get(feat, feat)
        vals = [
            row.get(cn_name, row.get(feat, np.nan))
            for row in parsed_scores
        ]
        s_contrib = pd.Series(vals, dtype=float)
        psi_res = compute_psi_from_baseline(s_contrib, shap_bins_map.get(feat, {}), min_samples=10)
        psi_val = psi_res.get("psi")
        zero_delta = None
        if psi_res.get("actual_zero_rate") is not None and psi_res.get("baseline_zero_rate") is not None:
            zero_delta = round(float(psi_res["actual_zero_rate"]) - float(psi_res["baseline_zero_rate"]), 6)
        feature_score_drift.append(
            {
                "feature": feat,
                "name_cn": cn_name,
                "shap_psi": psi_val,
                "actual_zero_rate": psi_res.get("actual_zero_rate"),
                "baseline_zero_rate": psi_res.get("baseline_zero_rate"),
                "zero_rate_delta": zero_delta,
            }
        )
    feature_score_drift.sort(key=lambda r: float(r["shap_psi"] or 0.0), reverse=True)

    # Step 5: 抽样 Online Parity 重放与原始特征 CSI / 缺失率增量
    replay_result: dict[str, Any] = {
        "checked": False,
        "sample_count": 0,
        "max_abs_prob_diff": None,
        "mean_abs_prob_diff": None,
        "mismatch_rate": None,
        "passed": True,
    }
    feature_csi_rows: list[dict[str, Any]] = []
    feat_bins_map: dict[str, Any] = dict(baseline.get("feature_bins") or {})

    if replay_features_df is not None and not replay_features_df.empty:
        online_mod = load_online_predictor_module(profile.predictor_path)
        pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])
        scaling = dict(meta.get("score_scaling", profile.score_scaling))
        base_score = float(scaling.get("base_score", 600.0))
        pdo = float(scaling.get("pdo", 50.0))
        target_polarity = str(meta.get("target_polarity", profile.candidate_target_polarity))
        feature_meta = dict(meta.get("feature_meta", {}))

        # 5.1 Online Parity 重算对比
        valid_replay = replay_features_df.dropna(subset=["shadow_prob"]).copy()
        if not valid_replay.empty and all(f in valid_replay.columns for f in features):
            x_mat = valid_replay[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            online_logged = pd.to_numeric(valid_replay["shadow_prob"], errors="coerce").to_numpy(dtype=np.float64)
            replayed = np.zeros(len(valid_replay), dtype=np.float64)
            for idx in range(len(valid_replay)):
                out = score_with_online_engine(
                    pure_tree=pure_tree,
                    feat_arr=x_mat[idx],
                    feature_names=features,
                    feature_meta=feature_meta,
                    target_polarity=target_polarity,
                    base_score=base_score,
                    pdo=pdo,
                )
                replayed[idx] = float(out["risk_prob"])

            diffs = np.abs(replayed - online_logged)
            max_diff = float(np.max(diffs))
            mean_diff = float(np.mean(diffs))
            mismatch_rate = float(np.mean(diffs > max_parity_diff))
            parity_ok = max_diff <= max_parity_diff
            replay_result = {
                "checked": True,
                "sample_count": int(len(valid_replay)),
                "max_abs_prob_diff": round(max_diff, 8),
                "mean_abs_prob_diff": round(mean_diff, 8),
                "mismatch_rate": round(mismatch_rate, 6),
                "passed": parity_ok,
            }
            if not parity_ok:
                overall_status = _worst_status(overall_status, "RED")
                alerts.append(
                    {
                        "code": "PARITY_DRIFT",
                        "severity": "RED",
                        "detail": f"抽样 Online Parity 偏差 max={max_diff:.2e} > {max_parity_diff:.2e}，疑似线上特征抽取或模型加载不一致",
                    }
                )

        # 5.2 10 维原始特征 CSI 与缺失率增量
        for feat in features:
            if feat not in replay_features_df.columns:
                continue
            csi_res = compute_psi_from_baseline(replay_features_df[feat], feat_bins_map.get(feat, {}), min_samples=10)
            csi_val = csi_res.get("psi")
            miss_delta = float(csi_res.get("missing_rate_delta") or 0.0)
            feat_status = "GREEN"
            if csi_val is not None:
                if csi_val >= max_csi_red:
                    feat_status = "RED"
                elif csi_val >= max_csi_yellow:
                    feat_status = "YELLOW"
            if abs(miss_delta) > max_missing_delta_yellow:
                feat_status = _worst_status(feat_status, "YELLOW")
            if feat_status != "GREEN":
                overall_status = _worst_status(overall_status, feat_status)
                alerts.append(
                    {
                        "code": f"FEATURE_DRIFT_{feat.upper()}",
                        "severity": feat_status,
                        "detail": f"特征 {feat} CSI={csi_val}, missing_delta={miss_delta:+.2%}",
                    }
                )
            feature_csi_rows.append(
                {
                    "feature": feat,
                    "name_cn": feature_name_map.get(feat, feat),
                    "csi": csi_val,
                    "actual_missing_rate": csi_res.get("actual_missing_rate"),
                    "baseline_missing_rate": csi_res.get("baseline_missing_rate"),
                    "missing_rate_delta": csi_res.get("missing_rate_delta"),
                    "status": feat_status,
                }
            )
        feature_csi_rows.sort(key=lambda r: float(r["csi"] or 0.0), reverse=True)

    # Step 6: 主/影分歧画像（双方均为 P_bad，严禁二次翻转）与授信通过漏斗交叉核对
    divergence: dict[str, Any] = {
        "valid_pair_count": 0,
        "spearman_corr": None,
        "top20_overlap_rate": None,
        "shadow_only_high_risk_rate": None,
        "primary_only_high_risk_rate": None,
        "approved_but_shadow_top20_rate": None,
    }
    if not shadow_df.empty and {"primary_prob", "shadow_prob"}.issubset(shadow_df.columns):
        pair = pd.DataFrame(
            {
                "p_pri": pd.to_numeric(shadow_df["primary_prob"], errors="coerce"),
                "p_sha": pd.to_numeric(shadow_df["shadow_prob"], errors="coerce"),
            }
        ).dropna()
        if len(pair) >= 10:
            if pair["p_pri"].nunique() <= 1 or pair["p_sha"].nunique() <= 1:
                corr_val = float("nan")
            else:
                corr_val = spearmanr(pair["p_pri"], pair["p_sha"]).statistic
            thr_pri = float(np.quantile(pair["p_pri"], 0.80))
            thr_sha = float(np.quantile(pair["p_sha"], 0.80))
            pri_hi = pair["p_pri"] >= thr_pri
            sha_hi = pair["p_sha"] >= thr_sha
            union_hi = pri_hi | sha_hi
            overlap = float((pri_hi & sha_hi).sum() / max(int(union_hi.sum()), 1))
            divergence.update(
                {
                    "valid_pair_count": int(len(pair)),
                    "spearman_corr": round(float(corr_val), 4) if not np.isnan(corr_val) else None,
                    "top20_overlap_rate": round(overlap, 4),
                    "shadow_only_high_risk_rate": round(float((sha_hi & (~pri_hi)).mean()), 4),
                    "primary_only_high_risk_rate": round(float((pri_hi & (~sha_hi)).mean()), 4),
                }
            )

            # 统计主模型授信通过后（credit_amount > 0）落入影子 Top-20% 高危的占比
            if (
                credit_df is not None
                and not credit_df.empty
                and "user_id" in shadow_df.columns
                and "user_id" in credit_df.columns
            ):
                credit_valid = credit_df.copy()
                if "credit_amount" in credit_valid.columns:
                    credit_valid = credit_valid[pd.to_numeric(credit_valid["credit_amount"], errors="coerce").fillna(0) > 0]
                approved_uids = set(credit_valid["user_id"].dropna().astype(str))
                if approved_uids:
                    sub_app = shadow_df[shadow_df["user_id"].astype(str).isin(approved_uids)].copy()
                    sub_probs = pd.to_numeric(sub_app["shadow_prob"], errors="coerce").dropna()
                    if len(sub_probs) > 0:
                        divergence["approved_but_shadow_top20_rate"] = round(
                            float((sub_probs >= thr_sha).mean()), 4
                        )

    exit_code = STATUS_TO_EXIT_CODE[overall_status]
    report: dict[str, Any] = {
        "passed": overall_status == "GREEN",
        "status": overall_status,
        "exit_code": exit_code,
        "run_id": resolved_run_id,
        "card_id": profile.card_id,
        "version": version,
        "champion_version": champion_version,
        "generated_at": datetime.now(UTC).isoformat(),
        "traffic": {
            "entity_key": entity_key,
            "primary_unique_bvns": primary_unique,
            "shadow_unique_bvns": shadow_unique,
            "primary_unique_entities": primary_unique,
            "shadow_unique_entities": shadow_unique,
            "shadow_rows": shadow_rows_n,
            "shadow_coverage_ratio": coverage_ratio,
        },
        "health": {
            "null_or_invalid_rate": null_rate,
            "constant_output": is_constant_output,
            "latency_p50_ms": lat_p50,
            "latency_p95_ms": lat_p95,
            "latency_p99_ms": lat_p99,
        },
        "score_drift": {
            "score_psi": score_psi,
            "psi_status": psi_status,
            "prob_mean": round(float(valid_probs.mean()), 6) if len(valid_probs) > 0 else None,
            "score_mean": round(float(shadow_scores.dropna().mean()), 2) if len(shadow_scores.dropna()) > 0 else None,
        },
        "online_parity": replay_result,
        "feature_csi": feature_csi_rows,
        "feature_score_drift": feature_score_drift,
        "primary_vs_shadow_divergence": divergence,
        "alerts": alerts,
    }

    if write_artifacts:
        out_dir = profile.tmp_root / "monitor" / profile.scoped_dir_name(version) / resolved_run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "daily_report.json"
        report["report_path"] = str(report_path)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        # 落盘脱敏后的快照样本（严禁保留明文 bvn_no 与 nin）供后续 monitor-diagnose 使用
        if not shadow_df.empty:
            snap_cols = [c for c in shadow_df.columns if c not in ("bvn_no", "nin")]
            snap = shadow_df[snap_cols].copy()
            if "bvn_no" in shadow_df.columns:
                snap["bvn_masked"] = shadow_df["bvn_no"].map(mask_bvn)
            snap.to_parquet(out_dir / "daily_snapshot.parquet", index=False)

    if write_ledger:
        ledger_path = append_monitor_ledger(
            profile,
            {
                "run_id": resolved_run_id,
                "command": "monitor-daily",
                "version": version,
                "status": overall_status,
                "exit_code": exit_code,
                "summary": {
                    "shadow_rows": shadow_rows_n,
                    "coverage_ratio": coverage_ratio,
                    "latency_p99_ms": lat_p99,
                    "score_psi": score_psi,
                    "parity_passed": replay_result.get("passed"),
                    "alert_codes": [a["code"] for a in alerts],
                },
            },
        )
        report["ledger_path"] = str(ledger_path)

    return report


def run_daily_monitor(
    profile: CardProfile,
    version: str,
    env: str,
    since: str | None = None,
    until: str | None = None,
    window_days: int = 7,
    parity_samples: int = 300,
    baseline_path: Path | None = None,
    run_id: str | None = None,
    conn: Any | None = None,
) -> dict[str, Any]:
    """端到端执行 T+1 无标签线上影子巡检（从只读从库抽数 -> 评估 -> 落盘记账）。"""
    baseline = load_monitor_baseline(profile, version, baseline_path=baseline_path)
    meta_path = profile.tmp_root / "release" / profile.scoped_dir_name(version) / "model_meta.json"
    if not meta_path.exists():
        meta_path = (
            profile.project_root
            / "../scorecard-ng/app/algorithm"
            / version
            / "model_meta.json"
        ).resolve()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    bundle = fetch_shadow_daily_bundle(
        profile=profile,
        version=version,
        env=env,
        since=since,
        until=until,
        window_days=window_days,
        parity_samples=parity_samples,
        conn=conn,
    )
    report = evaluate_daily_monitor_frames(
        profile=profile,
        version=version,
        baseline=baseline,
        meta=meta,
        shadow_df=bundle["shadow_df"],
        primary_score_df=bundle["primary_df"],
        credit_df=bundle["credit_df"],
        replay_features_df=bundle["replay_features_df"],
        run_id=run_id,
    )
    report["env"] = env
    return report
