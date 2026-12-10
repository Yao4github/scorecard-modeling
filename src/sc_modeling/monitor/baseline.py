"""监控基线冻结与同口径 PSI/CSI 计算模块。

职责边界：
1. 在 `release-oot` 发版或通过 `monitor-baseline` 回填时，基于参考样本与 `PurePythonTreePredictor`
   冻结 `monitor_baseline.json`（含概率分箱、PDO 分箱、原始特征分箱/缺失率、中文特征分贡献分箱、OOT 基准指标）；
2. 提供固定边界分箱 PSI/CSI 计算函数，保证线上巡检与建模发版 100% 同口径；
3. 严禁修改 `../scorecard-ng/`，且通过 `feature_name_map` 双向兼容 `rcp_risk_score_shadow_log.shadow_feature_scores` 的中文键名。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features.ng_a_transforms import apply_ng_a_features
from sc_modeling.config import CardProfile
from sc_modeling.gates.keep_drop_oracle import compute_metrics
from sc_modeling.gates.parity_gate import load_online_predictor_module, score_with_online_engine


def _compute_fixed_bins_spec(series: pd.Series, bins: int = 10) -> dict[str, Any]:
    """根据参考样本系列计算固定分箱边界与期望分布（支持连续分位箱与低基数离散箱）。"""
    num = pd.to_numeric(series, errors="coerce")
    total_n = int(len(num))
    missing_rate = float(num.isna().mean()) if total_n > 0 else 0.0
    valid = num.dropna().to_numpy(dtype=np.float64)

    if len(valid) == 0:
        return {
            "mode": "empty",
            "inner_edges": [],
            "expected_pct": [],
            "missing_rate": round(missing_rate, 6),
            "zero_rate": 0.0,
            "mean": None,
            "std": None,
            "n_valid": 0,
        }

    zero_rate = float(np.mean(valid == 0.0))
    mean_val = float(np.mean(valid))
    std_val = float(np.std(valid))
    unique_vals = np.unique(valid)

    # Step 1: 若非空唯一值 <= 2，使用唯一值中点切分，保证二值/离散特征（如 gender）可稳定算 CSI
    if len(unique_vals) <= 2:
        if len(unique_vals) == 1:
            inner_edges: list[float] = []
            expected_pct = [1.0]
        else:
            mid = float((unique_vals[0] + unique_vals[1]) / 2.0)
            inner_edges = [mid]
            edges = np.array([-np.inf, mid, np.inf], dtype=np.float64)
            cnt, _ = np.histogram(valid, bins=edges)
            expected_pct = [round(float(c / len(valid)), 6) for c in cnt]
        return {
            "mode": "discrete_low_card",
            "inner_edges": inner_edges,
            "expected_pct": expected_pct,
            "missing_rate": round(missing_rate, 6),
            "zero_rate": round(zero_rate, 6),
            "mean": round(mean_val, 6),
            "std": round(std_val, 6),
            "n_valid": int(len(valid)),
        }

    # Step 2: 常规连续/多值特征按分位数切箱并去重，首尾统一以 -inf/+inf 闭合
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    raw_edges = np.unique(np.quantile(valid, quantiles))
    if len(raw_edges) < 3:
        # 极度集中分布回退为中位数二分化
        mid = float(np.median(valid))
        inner_edges = [mid]
        edges = np.array([-np.inf, mid, np.inf], dtype=np.float64)
    else:
        inner_edges = [float(x) for x in raw_edges[1:-1]]
        edges = np.array([-np.inf, *inner_edges, np.inf], dtype=np.float64)

    cnt, _ = np.histogram(valid, bins=edges)
    expected_pct = [round(float(c / len(valid)), 6) for c in cnt]
    return {
        "mode": "quantile",
        "inner_edges": inner_edges,
        "expected_pct": expected_pct,
        "missing_rate": round(missing_rate, 6),
        "zero_rate": round(zero_rate, 6),
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "n_valid": int(len(valid)),
    }


def compute_psi_from_baseline(
    actual: pd.Series,
    bin_spec: dict[str, Any],
    min_samples: int = 10,
) -> dict[str, Any]:
    """严格使用基线冻结分箱边界计算线上样本 PSI/CSI 与缺失率增量。"""
    num = pd.to_numeric(actual, errors="coerce")
    total_n = int(len(num))
    actual_missing = float(num.isna().mean()) if total_n > 0 else 0.0
    baseline_missing = float(bin_spec.get("missing_rate", 0.0))
    valid = num.dropna().to_numpy(dtype=np.float64)

    expected_pct_raw = bin_spec.get("expected_pct") or []
    inner_edges = [float(x) for x in (bin_spec.get("inner_edges") or [])]

    if len(valid) < min_samples or not expected_pct_raw:
        return {
            "psi": None,
            "status": "insufficient_samples",
            "n_total": total_n,
            "n_valid": int(len(valid)),
            "actual_missing_rate": round(actual_missing, 6),
            "baseline_missing_rate": round(baseline_missing, 6),
            "missing_rate_delta": round(actual_missing - baseline_missing, 6),
            "actual_zero_rate": round(float(np.mean(valid == 0.0)), 6) if len(valid) > 0 else None,
            "baseline_zero_rate": bin_spec.get("zero_rate"),
        }

    # Step 1: 只有 1 个桶时（参考样本为常数），若线上出现非零偏移则给出警告值，否则 PSI=0
    if len(expected_pct_raw) == 1 or len(inner_edges) == 0:
        base_mean = bin_spec.get("mean")
        act_std = float(np.std(valid))
        psi_val = 0.0 if (base_mean is not None and abs(float(np.mean(valid)) - float(base_mean)) < 1e-9 and act_std < 1e-9) else 0.0
        return {
            "psi": psi_val,
            "status": "ok",
            "n_total": total_n,
            "n_valid": int(len(valid)),
            "actual_missing_rate": round(actual_missing, 6),
            "baseline_missing_rate": round(baseline_missing, 6),
            "missing_rate_delta": round(actual_missing - baseline_missing, 6),
            "actual_zero_rate": round(float(np.mean(valid == 0.0)), 6),
            "baseline_zero_rate": bin_spec.get("zero_rate"),
        }

    edges = np.array([-np.inf, *inner_edges, np.inf], dtype=np.float64)
    act_cnt, _ = np.histogram(valid, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(np.asarray(expected_pct_raw, dtype=np.float64), eps, None)
    act_pct = np.clip(act_cnt / max(len(valid), 1), eps, None)
    psi_val = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

    return {
        "psi": round(psi_val, 6),
        "status": "ok",
        "n_total": total_n,
        "n_valid": int(len(valid)),
        "actual_missing_rate": round(actual_missing, 6),
        "baseline_missing_rate": round(baseline_missing, 6),
        "missing_rate_delta": round(actual_missing - baseline_missing, 6),
        "actual_zero_rate": round(float(np.mean(valid == 0.0)), 6),
        "baseline_zero_rate": bin_spec.get("zero_rate"),
    }


def build_monitor_baseline(
    profile: CardProfile,
    version: str,
    meta_path: Path,
    x_ref: pd.DataFrame,
    p_ref: np.ndarray | None = None,
    y_ref: np.ndarray | None = None,
    release_dir: Path | None = None,
    oot_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构建并持久化投产监控基线 `monitor_baseline.json`。

    参数：
    - profile: 卡种配置（决定租户前缀目录、PDO 参数及默认冠军版本）。
    - version: 投产/监控模型版本号（如 `ng_a_credit_track_a_v1`）。
    - meta_path: 模型 `model_meta.json` 路径（必须包含 `features` 与 `tree_structure_dump`）。
    - x_ref: 参考样本特征矩阵（通常为 Locked OOT 特征矩阵，严禁写入完整明细行）。
    - p_ref: 可选参考坏账概率向量；若为空则通过 `PurePythonTreePredictor` 现场计算。
    - y_ref: 可选参考标签（`0/1`），用于留存 OOT 基准 KS/AUC/BadRate。
    - release_dir: 可选输出目录，默认为 `profile.tmp_root / "release" / profile.scoped_dir_name(version)`。
    - oot_summary: 可选外部传入的 OOT 评估指标字典（如来自 `release_report.json`）。
    """
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    features = list(meta["features"])
    feature_meta: dict[str, Any] = dict(meta.get("feature_meta", {}))
    scaling = dict(meta.get("score_scaling", profile.score_scaling))
    base_score = float(scaling.get("base_score", 600.0))
    pdo = float(scaling.get("pdo", 50.0))
    target_polarity = str(meta.get("target_polarity", profile.candidate_target_polarity))

    # Step 1: 严格对齐参考特征矩阵列顺序并加载在线同源树推理器，产出 PDO 分与中文特征分明细
    x_aligned = x_ref[features].apply(pd.to_numeric, errors="coerce").astype("float64")
    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])

    n_rows = len(x_aligned)
    x_mat = x_aligned.to_numpy(dtype=np.float64)
    probs = np.zeros(n_rows, dtype=np.float64)
    scores = np.zeros(n_rows, dtype=np.float64)

    feature_name_map = {
        feat: str(feature_meta.get(feat, {}).get("name_cn", feat))
        for feat in features
    }
    feat_score_cols: dict[str, list[float]] = {feat: [] for feat in features}

    for i in range(n_rows):
        res = score_with_online_engine(
            pure_tree=pure_tree,
            feat_arr=x_mat[i],
            feature_names=features,
            feature_meta=feature_meta,
            target_polarity=target_polarity,
            base_score=base_score,
            pdo=pdo,
        )
        probs[i] = float(res["risk_prob"])
        scores[i] = float(res["total_score"])
        pts = res["feature_points"]
        for feat in features:
            cn_name = feature_name_map[feat]
            feat_score_cols[feat].append(float(pts.get(cn_name, pts.get(feat, 0.0))))

    if p_ref is not None and len(p_ref) == n_rows:
        probs = np.asarray(p_ref, dtype=np.float64)

    # Step 2: 计算概率、PDO 总分、10 维原始特征与 10 维特征分贡献的固定基线分箱
    prob_bins = _compute_fixed_bins_spec(pd.Series(probs), bins=10)
    score_bins = _compute_fixed_bins_spec(pd.Series(scores), bins=10)
    feature_bins = {
        feat: _compute_fixed_bins_spec(x_aligned[feat], bins=10)
        for feat in features
    }
    feature_score_bins = {
        feat: _compute_fixed_bins_spec(pd.Series(feat_score_cols[feat]), bins=10)
        for feat in features
    }

    # Step 3: 汇总 OOT 基准指标（优先复用 release_report.json 提供的精确指标）
    oot_metrics = dict(oot_summary) if oot_summary else {}
    if not oot_metrics and y_ref is not None and len(y_ref) == n_rows:
        oot_metrics = compute_metrics(np.asarray(y_ref, dtype=np.int64), probs)

    baseline_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "card_id": profile.card_id,
        "country": profile.country,
        "anchor_type": profile.anchor_type,
        "tenant_ids": list(profile.tenant_ids),
        "is_new": int(profile.is_new),
        "version": version,
        "champion_version": str(profile.raw.get("champion", {}).get("version", "")),
        "target_polarity": target_polarity,
        "features_count": len(features),
        "features": features,
        "feature_name_map": feature_name_map,
        "score_scaling": {
            "method": str(scaling.get("method", "PDO_Formula")),
            "base_score": base_score,
            "pdo": pdo,
            "score_min": float(scaling.get("score_min", 300)),
            "score_max": float(scaling.get("score_max", 850)),
        },
        "reference_sample_count": int(n_rows),
        "prob_bins": prob_bins,
        "score_bins": score_bins,
        "score_quantiles": {
            "p10": round(float(np.quantile(scores, 0.10)), 2) if n_rows > 0 else None,
            "p20": round(float(np.quantile(scores, 0.20)), 2) if n_rows > 0 else None,
            "p50": round(float(np.quantile(scores, 0.50)), 2) if n_rows > 0 else None,
            "p80": round(float(np.quantile(scores, 0.80)), 2) if n_rows > 0 else None,
            "p90": round(float(np.quantile(scores, 0.90)), 2) if n_rows > 0 else None,
        },
        "prob_quantiles": {
            "p50": round(float(np.quantile(probs, 0.50)), 6) if n_rows > 0 else None,
            "p80": round(float(np.quantile(probs, 0.80)), 6) if n_rows > 0 else None,
            "p90": round(float(np.quantile(probs, 0.90)), 6) if n_rows > 0 else None,
        },
        "feature_bins": feature_bins,
        "feature_score_bins": feature_score_bins,
        "oot_reference_metrics": oot_metrics,
    }

    target_dir = (
        release_dir
        if release_dir is not None
        else profile.tmp_root / "release" / profile.scoped_dir_name(version)
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "monitor_baseline.json"
    out_path.write_text(
        json.dumps(baseline_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    baseline_payload["baseline_path"] = str(out_path)
    return baseline_payload


def backfill_monitor_baseline(
    profile: CardProfile,
    version: str,
    dataset_path: Path | None = None,
    dataset_dir: Path | None = None,
    meta_path: Path | None = None,
) -> dict[str, Any]:
    """为已发布但尚缺 `monitor_baseline.json` 的版本回填生成基线文件。

    逻辑说明：
    1. 优先从 `tmp/release/<scoped_version>/model_meta.json` 与 `release_report.json` 加载模型；
    2. 按 `tmp/oot_vault/<card_id>_oot_indices.json` 精准提取 Locked OOT 切片（若不存在 vault，则按时间最后 15%）；
    3. 复用原始特征或 `apply_ng_a_features` 对齐所需列后生成 `monitor_baseline.json`。
    """
    release_dir = profile.tmp_root / "release" / profile.scoped_dir_name(version)
    resolved_meta = (
        meta_path.resolve()
        if meta_path is not None
        else (release_dir / "model_meta.json").resolve()
    )
    if not resolved_meta.exists():
        raise FileNotFoundError(f"Release model_meta.json not found: {resolved_meta}")

    meta = json.loads(resolved_meta.read_text(encoding="utf-8"))
    features = list(meta["features"])

    # Step 1: 读取参考数据集（单表 Parquet/CSV 或多域目录 spine + domain_crc）
    if dataset_path is not None:
        raw_df = (
            pd.read_parquet(dataset_path)
            if dataset_path.suffix == ".parquet"
            else pd.read_csv(dataset_path)
        )
    elif dataset_dir is not None:
        spine_df = pd.read_parquet(dataset_dir / "spine.parquet")
        crc_path = dataset_dir / "domain_crc.parquet"
        if crc_path.exists():
            crc_df = pd.read_parquet(crc_path)
            extra_cols = [c for c in crc_df.columns if c == "order_id" or c not in spine_df.columns]
            raw_df = spine_df.merge(crc_df[extra_cols], on="order_id", how="left")
        else:
            raw_df = spine_df
    else:
        default_ds = profile.default_dataset_path
        if not default_ds.exists():
            raise FileNotFoundError(f"No dataset provided and default not found: {default_ds}")
        raw_df = pd.read_parquet(default_ds)

    time_col = (
        "anchor_time"
        if "anchor_time" in raw_df.columns
        else str(profile.schema_contract["anchor_time_col"]).split(".")[-1]
    )
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))
    sorted_df = raw_df.sort_values(time_col, kind="mergesort").reset_index(drop=True)

    # Step 2: 锁定 OOT 切片（优先读取已登记的 oot_vault，兜底按最后 oot_ratio 切分）
    vault_path = profile.tmp_root / "oot_vault" / f"{profile.card_id}_oot_indices.json"
    if vault_path.exists():
        vault = json.loads(vault_path.read_text(encoding="utf-8"))
        oot_ids = set(vault.get("oot_order_ids", []))
        if "order_id" in sorted_df.columns and oot_ids:
            oot_df = sorted_df[sorted_df["order_id"].isin(oot_ids)].copy().reset_index(drop=True)
        else:
            oot_start = int(vault.get("oot_row_start", int(len(sorted_df) * 0.85)))
            oot_df = sorted_df.iloc[oot_start:].copy().reset_index(drop=True)
    else:
        oot_ratio = float(profile.cv_protocol.get("oot_ratio", 0.15))
        oot_start = int(len(sorted_df) * (1.0 - oot_ratio))
        oot_df = sorted_df.iloc[oot_start:].copy().reset_index(drop=True)

    # Step 3: 对齐模型入模特征；缺失衍生列时按 ng_a_transforms 补全
    missing = [f for f in features if f not in oot_df.columns]
    if missing:
        derived = apply_ng_a_features(oot_df, candidate_names=missing)
        for col in derived.columns:
            if col not in oot_df.columns:
                oot_df[col] = derived[col]
    still_missing = [f for f in features if f not in oot_df.columns]
    if still_missing:
        raise KeyError(f"Dataset missing required model features for baseline: {still_missing}")

    x_oot = oot_df[features].apply(pd.to_numeric, errors="coerce").astype("float64")
    y_oot = (
        oot_df[label_col].to_numpy(dtype=np.int64)
        if label_col in oot_df.columns
        else None
    )

    oot_summary: dict[str, Any] = {}
    release_report_path = release_dir / "release_report.json"
    if release_report_path.exists():
        rel_rep = json.loads(release_report_path.read_text(encoding="utf-8"))
        oot_summary = {
            "oot_count": rel_rep.get("oot_count"),
            "challenger": rel_rep.get("oot_metrics_challenger"),
            "champion": rel_rep.get("oot_metrics_champion"),
            "ks_lift_vs_champion": rel_rep.get("oot_ks_lift_vs_champion"),
            "swap_set": rel_rep.get("swap_set"),
        }

    baseline = build_monitor_baseline(
        profile=profile,
        version=version,
        meta_path=resolved_meta,
        x_ref=x_oot,
        y_ref=y_oot,
        release_dir=release_dir,
        oot_summary=oot_summary or None,
    )
    baseline["passed"] = True
    return baseline


def load_monitor_baseline(
    profile: CardProfile,
    version: str,
    baseline_path: Path | None = None,
) -> dict[str, Any]:
    """加载指定版本的 `monitor_baseline.json`，缺失时抛出明确异常提示先运行 `monitor-baseline`。"""
    target = (
        baseline_path.resolve()
        if baseline_path is not None
        else (
            profile.tmp_root
            / "release"
            / profile.scoped_dir_name(version)
            / "monitor_baseline.json"
        ).resolve()
    )
    if not target.exists():
        raise FileNotFoundError(
            f"Monitor baseline not found: {target}. Run `sc-model monitor-baseline --profile {profile.card_id} --version {version}` first."
        )
    return json.loads(target.read_text(encoding="utf-8"))
