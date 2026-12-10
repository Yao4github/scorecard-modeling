"""Layer 3 Independent Critic Gate: deterministic red-flag audit + visual review packet."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from sc_modeling.config import CardProfile
from sc_modeling.critic.plot_diagnostics import _resolve_diagnostic_inputs, generate_diagnostics
from sc_modeling.gates.parity_gate import verify_model_parity

DEFAULT_CRITIC_THRESHOLDS: dict[str, float] = {
    "max_single_feature_share_warn": 0.40,
    "max_single_feature_share_block": 0.45,
    "max_ece_warn": 0.05,
    "max_ece_block": 0.08,
    "max_psi_warn": 0.15,
    "max_psi_block": 0.25,
    "min_top5_lift_block": 1.0,
    "min_top10_lift_block": 1.0,
    "min_monthly_ks_warn": 0.03,
    "min_monthly_ks_n": 100,
}


def run_critic_check(
    profile: CardProfile,
    meta_path: Path,
    run_id: str,
    dataset_path: Path | None = None,
    dataset_dir: Path | None = None,
    recipe_path: Path | None = None,
    report_path: Path | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run deterministic Critic audit over model diagnostics, Gate 2/5 status, and export packet."""
    thr = {**DEFAULT_CRITIC_THRESHOLDS, **dict(thresholds or {})}
    resolved_meta = Path(meta_path).resolve()
    meta = json.loads(resolved_meta.read_text(encoding="utf-8"))
    features = list(meta["features"])
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))

    raw_df: pd.DataFrame | None = None
    if dataset_dir is None:
        ds_p = Path(dataset_path).resolve() if dataset_path is not None else profile.default_dataset_path
        if not ds_p.exists():
            raise FileNotFoundError(f"Dataset not found: {ds_p}")
        raw_df = pd.read_parquet(ds_p) if ds_p.suffix == ".parquet" else pd.read_csv(ds_p)

    eval_resolved, feat_resolved, _ = _resolve_diagnostic_inputs(
        df=raw_df,
        profile=profile,
        meta=meta,
        dataset_dir=dataset_dir,
        recipe_path=recipe_path,
        eval_df=None,
        feat_df=None,
    )

    diag = generate_diagnostics(
        df=raw_df,
        profile=profile,
        meta_path=resolved_meta,
        run_id=run_id,
        dataset_dir=dataset_dir,
        recipe_path=recipe_path,
        eval_df=eval_resolved,
        feat_df=feat_resolved,
    )

    golden_path = resolved_meta.parent / "parity_golden.parquet"
    if golden_path.exists():
        gdf = pd.read_parquet(golden_path)
        off_probs = gdf["__offline_p_bad__"].to_numpy() if "__offline_p_bad__" in gdf.columns else None
        g_labels = gdf["__label_bad__"].to_numpy() if "__label_bad__" in gdf.columns else None
        g_samples = gdf.drop(columns=[c for c in ("__offline_p_bad__", "__label_bad__") if c in gdf.columns])
    else:
        g_samples = feat_resolved[features].iloc[:500].copy()
        g_labels = eval_resolved[label_col].to_numpy()[:500]
        off_probs = None

    parity_res = verify_model_parity(
        meta_path=resolved_meta,
        samples_df=g_samples,
        profile=profile,
        offline_probs=off_probs,
        true_labels=g_labels,
        max_samples=min(500, len(g_samples)),
    )

    upstream_gate2_ok: bool | None = None
    if report_path is not None and Path(report_path).exists():
        rep_data = json.loads(Path(report_path).resolve().read_text(encoding="utf-8"))
        if "gate2_sentinel" in rep_data:
            upstream_gate2_ok = bool(rep_data["gate2_sentinel"].get("passed", False))

    checks: list[dict[str, Any]] = []
    blocking_flags: list[str] = []
    warning_flags: list[str] = []

    def _add_check(name: str, status: str, detail: str, metric: Any) -> None:
        checks.append({"check": name, "status": status, "detail": detail, "metric": metric})
        if status == "BLOCK":
            blocking_flags.append(f"{name}: {detail}")
        elif status == "WARN":
            warning_flags.append(f"{name}: {detail}")

    # 1. Single feature dominance (leakage proxy; scale tolerance cleanly for <4-feature compact models)
    custom_thr = dict(thresholds or {})
    share_block = float(thr["max_single_feature_share_block"])
    share_warn = float(thr["max_single_feature_share_warn"])
    if len(features) < 4:
        unif = 1.0 / max(len(features), 1)
        if "max_single_feature_share_block" not in custom_thr:
            share_block = max(share_block, round(min(0.95, unif + 0.20), 4))
        if "max_single_feature_share_warn" not in custom_thr:
            share_warn = max(share_warn, round(min(0.90, unif + 0.15), 4))

    max_share = float(diag["max_single_feature_contrib_share"])
    if max_share > share_block:
        _add_check("single_feature_dominance", "BLOCK", f"share={max_share:.4f} > {share_block}", max_share)
    elif max_share > share_warn:
        _add_check("single_feature_dominance", "WARN", f"share={max_share:.4f} > {share_warn}", max_share)
    else:
        _add_check("single_feature_dominance", "PASS", f"share={max_share:.4f}", max_share)

    # 2. Gate 5 Parity
    if not parity_res.passed:
        _add_check("parity_gate_ok", "BLOCK", f"violations={parity_res.violations}", parity_res.max_prob_diff)
    else:
        _add_check("parity_gate_ok", "PASS", f"max_prob_diff={parity_res.max_prob_diff:.2e}", parity_res.max_prob_diff)

    # 3. Calibration ECE
    ece_val = float(diag["ece"])
    if ece_val > thr["max_ece_block"]:
        _add_check("calibration_ece", "BLOCK", f"ece={ece_val:.5f} > {thr['max_ece_block']}", ece_val)
    elif ece_val > thr["max_ece_warn"]:
        _add_check("calibration_ece", "WARN", f"ece={ece_val:.5f} > {thr['max_ece_warn']}", ece_val)
    else:
        _add_check("calibration_ece", "PASS", f"ece={ece_val:.5f}", ece_val)

    # 4. Score stability PSI (early vs recent)
    psi_val = float(diag["score_psi_early_recent"])
    if psi_val > thr["max_psi_block"]:
        _add_check("score_stability_psi", "BLOCK", f"psi={psi_val:.4f} > {thr['max_psi_block']}", psi_val)
    elif psi_val > thr["max_psi_warn"]:
        _add_check("score_stability_psi", "WARN", f"psi={psi_val:.4f} > {thr['max_psi_warn']}", psi_val)
    else:
        _add_check("score_stability_psi", "PASS", f"psi={psi_val:.4f}", psi_val)

    # 5. Top-tail lift
    top5 = float(diag["top5_lift"])
    top10 = float(diag["top10_lift"])
    if top5 < thr["min_top5_lift_block"] or top10 < thr["min_top10_lift_block"]:
        _add_check(
            "top_tail_lift",
            "BLOCK",
            f"top5={top5:.3f} (<{thr['min_top5_lift_block']}) or top10={top10:.3f} (<{thr['min_top10_lift_block']})",
            {"top5_lift": top5, "top10_lift": top10},
        )
    else:
        _add_check("top_tail_lift", "PASS", f"top5={top5:.3f}, top10={top10:.3f}", {"top5_lift": top5, "top10_lift": top10})

    # 6. Monthly KS collapse (non-blocking warning on adequately sized months)
    monthly_ks: dict[str, float] = diag.get("monthly_ks", {})
    monthly_counts: dict[str, int] = diag.get("monthly_counts", {})
    collapsed_months = [
        f"{m}({monthly_ks[m]:.3f},n={monthly_counts.get(m, 0)})"
        for m in monthly_ks
        if monthly_counts.get(m, 0) >= int(thr["min_monthly_ks_n"]) and monthly_ks[m] < thr["min_monthly_ks_warn"]
    ]
    if collapsed_months:
        _add_check("monthly_ks_collapse", "WARN", f"collapsed={collapsed_months}", collapsed_months)
    else:
        _add_check("monthly_ks_collapse", "PASS", "all qualifying months above threshold", monthly_ks)

    # 7. Upstream Gate 2 sentinel check (if report provided)
    if upstream_gate2_ok is False:
        _add_check("upstream_gate2_ok", "BLOCK", "upstream model_loop Gate 2 sentinel failed", False)
    elif upstream_gate2_ok is True:
        _add_check("upstream_gate2_ok", "PASS", "upstream Gate 2 passed", True)
    else:
        _add_check("upstream_gate2_ok", "PASS", "not_provided", None)

    passed = len(blocking_flags) == 0
    verdict = "APPROVE_PENDING_VISUAL" if passed else "REJECT"
    plots = list(diag["plots"])

    visual_checklist = [
        {"plot": plots[0], "inspect": "分月 KS/AUC 是否稳定无断崖塌方，坏账率与区分度波动是否合理"},
        {"plot": plots[1], "inspect": "头部特征 TreeSHAP 贡献占比是否过度集中在单一可疑字段（警戒 > 40%）"},
        {"plot": plots[2], "inspect": "Top-6 特征分箱违约率曲线是否符合金融单调直觉，无严重 U 型或倒挂"},
        {"plot": plots[3], "inspect": "PDO 评分分布好坏客是否可分且校准曲线贴近对角线无系统偏差"},
        {"plot": plots[4], "inspect": "对比 Swap-Set 或 10 分位 Lift/Cutoff ROI 曲线：头部拒绝组坏账显著高于基准"},
    ]

    packet = {
        "passed": passed,
        "verdict": verdict,
        "run_id": run_id,
        "card_id": profile.card_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "meta_path": str(resolved_meta),
        "blocking_flags": blocking_flags,
        "warning_flags": warning_flags,
        "checks": checks,
        "plots": plots,
        "diagnostics_summary_path": diag["summary_path"],
        "metrics_snapshot": {
            "eval_metrics_challenger": diag["eval_metrics_challenger"],
            "ece": ece_val,
            "top5_lift": top5,
            "top10_lift": top10,
            "decile_spearman": diag["decile_spearman"],
            "score_psi_early_recent": psi_val,
            "max_single_feature_contrib_share": max_share,
            "champion_compared": diag["champion_compared"],
        },
        "parity": parity_res.to_dict(),
        "visual_review_checklist": visual_checklist,
    }
    packet_path = Path(diag["output_dir"]) / "critic_packet.json"
    packet_path.write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
    packet["packet_path"] = str(packet_path)
    return packet
