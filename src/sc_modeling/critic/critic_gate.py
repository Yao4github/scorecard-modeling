"""Layer 3 Independent Critic Gate: out-of-sample red-flag audit + visual review packet."""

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
    "max_top2_share_warn": 0.55,
    "max_ece_warn": 0.05,
    "max_ece_block": 0.08,
    "max_psi_warn": 0.15,
    "max_psi_block": 0.25,
    "min_top5_lift_block": 1.0,
    "min_top10_lift_block": 1.0,
    "min_monthly_ks_warn": 0.03,
    "min_monthly_ks_n": 100,
    "max_monthly_ks_decay_warn": 0.45,
}


def run_critic_check(
    profile: CardProfile,
    meta_path: Path,
    run_id: str,
    dataset_path: Path | None = None,
    dataset_dir: Path | None = None,
    recipe_path: Path | None = None,
    report_path: Path | None = None,
    oos_eval_path: Path | None = None,
    allow_in_sample: bool = False,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run deterministic Critic audit over OOS diagnostics, Gate 2/5 status, and export packet."""
    thr = {**DEFAULT_CRITIC_THRESHOLDS, **dict(thresholds or {})}
    resolved_meta = Path(meta_path).resolve()
    meta = json.loads(resolved_meta.read_text(encoding="utf-8"))
    features = list(meta["features"])
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))

    resolved_oos = (
        Path(oos_eval_path).resolve()
        if oos_eval_path is not None
        else (resolved_meta.parent / "oos_eval_preds.parquet")
    )

    raw_df: pd.DataFrame | None = None
    eval_resolved: pd.DataFrame | None = None
    feat_resolved: pd.DataFrame | None = None

    if not resolved_oos.exists():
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
        oos_eval_path=resolved_oos if resolved_oos.exists() else None,
    )

    golden_path = resolved_meta.parent / "parity_golden.parquet"
    if golden_path.exists():
        gdf = pd.read_parquet(golden_path)
        off_probs = gdf["__offline_p_bad__"].to_numpy() if "__offline_p_bad__" in gdf.columns else None
        g_labels = gdf["__label_bad__"].to_numpy() if "__label_bad__" in gdf.columns else None
        g_samples = gdf.drop(columns=[c for c in ("__offline_p_bad__", "__label_bad__") if c in gdf.columns])
    elif resolved_oos.exists():
        oos_df = pd.read_parquet(resolved_oos)
        g_samples = oos_df[features].iloc[:500].copy()
        g_labels = oos_df["label_bad"].to_numpy()[:500]
        off_probs = None
    else:
        if feat_resolved is None or eval_resolved is None:
            raise RuntimeError("Missing diagnostic features/evaluation frames when oos_eval_preds is absent")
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

    # 0. Strict out-of-sample evaluation mode enforcement
    eval_mode = str(diag.get("evaluation_mode", "in_sample_warning"))
    if (not allow_in_sample) and eval_mode != "out_of_sample_oof_mv":
        _add_check(
            "oos_evaluation_mode",
            "BLOCK",
            f"evaluation_mode={eval_mode} (oos_eval_preds.parquet missing; in-sample diagnostic blocked)",
            eval_mode,
        )
    else:
        _add_check("oos_evaluation_mode", "PASS", f"mode={eval_mode}", eval_mode)

    # 1. Single feature dominance (scale threshold gracefully for <4-feature compact models)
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

    # 2. Top-2 cumulative concentration (warn when >=6 features concentrate > 55% in Top-2)
    top2_share = float(diag.get("top2_feature_contrib_share", max_share))
    if len(features) >= 6 and top2_share > thr["max_top2_share_warn"]:
        _add_check("top2_feature_concentration", "WARN", f"top2_share={top2_share:.4f} > {thr['max_top2_share_warn']}", top2_share)
    else:
        _add_check("top2_feature_concentration", "PASS", f"top2_share={top2_share:.4f}", top2_share)

    # 3. Gate 5 Parity
    if not parity_res.passed:
        _add_check("parity_gate_ok", "BLOCK", f"violations={parity_res.violations}", parity_res.max_prob_diff)
    else:
        _add_check("parity_gate_ok", "PASS", f"max_prob_diff={parity_res.max_prob_diff:.2e}", parity_res.max_prob_diff)

    # 4. Calibration Adaptive ECE
    ece_val = float(diag["ece"])
    if ece_val > thr["max_ece_block"]:
        _add_check("calibration_ece", "BLOCK", f"ece={ece_val:.5f} > {thr['max_ece_block']}", ece_val)
    elif ece_val > thr["max_ece_warn"]:
        _add_check("calibration_ece", "WARN", f"ece={ece_val:.5f} > {thr['max_ece_warn']}", ece_val)
    else:
        _add_check("calibration_ece", "PASS", f"ece={ece_val:.5f}", ece_val)

    # 5. Score stability PSI (early vs recent)
    psi_val = float(diag["score_psi_early_recent"])
    if psi_val > thr["max_psi_block"]:
        _add_check("score_stability_psi", "BLOCK", f"psi={psi_val:.4f} > {thr['max_psi_block']}", psi_val)
    elif psi_val > thr["max_psi_warn"]:
        _add_check("score_stability_psi", "WARN", f"psi={psi_val:.4f} > {thr['max_psi_warn']}", psi_val)
    else:
        _add_check("score_stability_psi", "PASS", f"psi={psi_val:.4f}", psi_val)

    # 6. Top-tail lift & Meta-Val head inversion warning
    top5 = float(diag["top5_lift"])
    top10 = float(diag["top10_lift"])
    mv_metrics = diag.get("meta_val_metrics")
    if top5 < thr["min_top5_lift_block"] or top10 < thr["min_top10_lift_block"]:
        _add_check(
            "top_tail_lift",
            "BLOCK",
            f"top5={top5:.3f} (<{thr['min_top5_lift_block']}) or top10={top10:.3f} (<{thr['min_top10_lift_block']})",
            {"top5_lift": top5, "top10_lift": top10},
        )
    elif mv_metrics and float(mv_metrics["top5_lift"]) < float(mv_metrics["top10_lift"]) - 0.05:
        _add_check(
            "top_tail_lift",
            "WARN",
            f"meta_val head inverted: mv_top5={mv_metrics['top5_lift']:.3f} < mv_top10={mv_metrics['top10_lift']:.3f}",
            {"top5_lift": top5, "top10_lift": top10, "mv_top5_lift": mv_metrics["top5_lift"], "mv_top10_lift": mv_metrics["top10_lift"]},
        )
    else:
        _add_check("top_tail_lift", "PASS", f"top5={top5:.3f}, top10={top10:.3f}", {"top5_lift": top5, "top10_lift": top10})

    # 7. Brier score vs naive baseline
    brier_val = float(diag.get("brier", 0.0))
    naive_brier = float(diag.get("naive_brier", 1.0))
    mv_brier_bad = bool(mv_metrics and float(mv_metrics["brier"]) >= float(mv_metrics["naive_brier"]))
    if (naive_brier > 0 and brier_val >= naive_brier) or mv_brier_bad:
        _add_check(
            "brier_vs_naive",
            "WARN",
            f"brier={brier_val:.5f} vs naive={naive_brier:.5f}; mv={mv_metrics.get('brier') if mv_metrics else None}",
            {"brier": brier_val, "naive_brier": naive_brier, "mv_metrics": mv_metrics},
        )
    else:
        _add_check("brier_vs_naive", "PASS", f"brier={brier_val:.5f} < naive={naive_brier:.5f}", brier_val)

    # 8. Monthly KS collapse & steep decay warning on adequately sized months
    monthly_ks: dict[str, float] = diag.get("monthly_ks", {})
    monthly_counts: dict[str, int] = diag.get("monthly_counts", {})
    qual_months = [m for m in sorted(monthly_ks.keys()) if monthly_counts.get(m, 0) >= int(thr["min_monthly_ks_n"])]
    collapsed_months = [
        f"{m}({monthly_ks[m]:.3f},n={monthly_counts.get(m, 0)})"
        for m in qual_months
        if monthly_ks[m] < thr["min_monthly_ks_warn"]
    ]
    if collapsed_months:
        _add_check("monthly_ks_collapse", "WARN", f"collapsed={collapsed_months}", collapsed_months)
    else:
        _add_check("monthly_ks_collapse", "PASS", "all qualifying months above threshold", monthly_ks)

    if len(qual_months) >= 2:
        peak_ks = max(monthly_ks[m] for m in qual_months)
        last_ks = monthly_ks[qual_months[-1]]
        decay = (peak_ks - last_ks) / peak_ks if peak_ks > 0 else 0.0
        if decay > thr["max_monthly_ks_decay_warn"]:
            _add_check(
                "monthly_ks_decay",
                "WARN",
                f"peak_to_last_decay={decay:.1%} > {thr['max_monthly_ks_decay_warn']:.0%} ({peak_ks:.4f}->{last_ks:.4f})",
                round(decay, 4),
            )
        else:
            _add_check("monthly_ks_decay", "PASS", f"peak_to_last_decay={decay:.1%}", round(decay, 4))

    # 9. Upstream Gate 2 sentinel check (if report provided)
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
        {"plot": plots[0], "inspect": "OOS 分月 KS/AUC 是否稳定无断崖塌方，坏账率与区分度波动是否合理"},
        {"plot": plots[1], "inspect": "头部特征 TreeSHAP 贡献占比是否过度集中（Top1 > 40% / Top2 > 55%）"},
        {"plot": plots[2], "inspect": "Top-6 特征按真实数值升序分箱违约率曲线是否与 [mono=+1/-1/0] 一致"},
        {"plot": plots[3], "inspect": "PDO 评分分布好坏客是否可分且校准曲线贴近对角线无系统偏差"},
        {"plot": plots[4], "inspect": "对比 Swap-Set 或 10 分位 Lift/Cutoff ROI 曲线：头部拒绝组坏账是否显著高于基准"},
    ]

    packet = {
        "passed": passed,
        "verdict": verdict,
        "evaluation_mode": eval_mode,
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
            "meta_val_metrics": mv_metrics,
            "ece": ece_val,
            "brier": round(brier_val, 5),
            "naive_brier": round(naive_brier, 5),
            "top5_lift": top5,
            "top10_lift": top10,
            "decile_spearman": diag["decile_spearman"],
            "score_psi_early_recent": psi_val,
            "max_single_feature_contrib_share": max_share,
            "top2_feature_contrib_share": top2_share,
            "champion_compared": diag["champion_compared"],
        },
        "parity": parity_res.to_dict(),
        "visual_review_checklist": visual_checklist,
    }
    packet_path = Path(diag["output_dir"]) / "critic_packet.json"
    packet_path.write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
    packet["packet_path"] = str(packet_path)
    return packet
