"""Layer 3: Generate 5 multimodal diagnostic plots and JSON summary for independent Critic review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features.ng_a_transforms import NG_A_BASELINE_20_FEATURES, apply_ng_a_features
from sc_modeling.config import CardProfile
from sc_modeling.gates.keep_drop_oracle import (
    build_time_splits,
    compute_metrics,
    score_champion_model,
)
from sc_modeling.gates.parity_gate import load_online_predictor_module, score_with_online_engine


def generate_diagnostics(
    df: pd.DataFrame,
    profile: CardProfile,
    meta_path: Path,
    run_id: str,
) -> dict[str, Any]:
    """Generate 5 PNG diagnostic figures in `./tmp/diagnostics/<run_id>/` and summary JSON."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    features: list[str] = list(meta["features"])
    feature_meta: dict[str, Any] = meta.get("feature_meta", {})
    target_polarity = str(meta.get("target_polarity", profile.candidate_target_polarity))
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))
    time_col = "anchor_time" if "anchor_time" in df.columns else str(profile.schema_contract["anchor_time_col"]).split(".")[-1]

    splits = build_time_splits(df, profile)
    eval_df = pd.concat([splits.dev_df.iloc[int(len(splits.dev_df) * 0.4):], splits.meta_val_df], ignore_index=True)
    cand_names = [f for f in features if f not in NG_A_BASELINE_20_FEATURES]
    feat_df = apply_ng_a_features(eval_df, candidate_names=cand_names)

    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])

    x_mat = feat_df[features].to_numpy(dtype=np.float64)
    y_true = eval_df[label_col].to_numpy(dtype=np.int64)
    p_bad = np.zeros(len(x_mat), dtype=np.float64)
    scores = np.zeros(len(x_mat), dtype=np.float64)
    abs_contribs = np.zeros(len(features), dtype=np.float64)

    for i in range(len(x_mat)):
        _, contribs, _ = pure_tree.predict_proba(x_mat[i])
        abs_contribs += np.abs(contribs)
        res = score_with_online_engine(
            pure_tree=pure_tree,
            feat_arr=x_mat[i],
            feature_names=features,
            feature_meta=feature_meta,
            target_polarity=target_polarity,
        )
        p_bad[i] = res["risk_prob"]
        scores[i] = res["total_score"]

    p_champ = score_champion_model(apply_ng_a_features(eval_df), profile)

    out_dir = profile.project_root / "tmp" / "diagnostics" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Monthly KS / AUC / Bad Rate
    monthly_df = pd.DataFrame(
        {
            "month": pd.to_datetime(eval_df[time_col]).dt.to_period("M").astype(str),
            "y": y_true,
            "p_cand": p_bad,
            "p_champ": p_champ,
        }
    )
    months = sorted(monthly_df["month"].unique())
    cand_ks, champ_ks, bad_rates = [], [], []
    for m in months:
        sub = monthly_df[monthly_df["month"] == m]
        cand_ks.append(compute_metrics(sub["y"].to_numpy(), sub["p_cand"].to_numpy())["ks"])
        champ_ks.append(compute_metrics(sub["y"].to_numpy(), sub["p_champ"].to_numpy())["ks"])
        bad_rates.append(float(sub["y"].mean()))

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(months, cand_ks, marker="o", label="Challenger KS")
    ax1.plot(months, champ_ks, marker="s", linestyle="--", label="Champion KS")
    ax1.set_ylabel("KS")
    ax1.set_title("Monthly KS Stability & Bad Rate")
    ax1.tick_params(axis="x", rotation=30)
    ax2 = ax1.twinx()
    ax2.bar(months, bad_rates, alpha=0.2, color="gray", label="Bad Rate")
    ax2.set_ylabel("Bad Rate")
    ax1.legend(loc="upper left")
    fig.tight_layout()
    p1 = out_dir / "01_monthly_ks_auc.png"
    fig.savefig(p1, dpi=120)
    plt.close(fig)

    # 2. Top-20 Mean |Contribution| Share
    total_abs = float(np.sum(abs_contribs)) or 1.0
    contrib_shares = abs_contribs / total_abs
    order_idx = np.argsort(contrib_shares)[::-1][:20]
    top_names = [features[idx] for idx in order_idx][::-1]
    top_vals = [float(contrib_shares[idx]) for idx in order_idx][::-1]
    max_share = float(np.max(contrib_shares)) if len(contrib_shares) else 0.0

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top_names, top_vals)
    ax.set_xlabel("Share of Mean |TreeSHAP Contribution|")
    ax.set_title(f"Top Feature Contribution Share (Max={max_share:.1%})")
    fig.tight_layout()
    p2 = out_dir / "02_feature_contrib_top20.png"
    fig.savefig(p2, dpi=120)
    plt.close(fig)

    # 3. Top-6 Feature Bin Bad Rate Monotonicity
    top6_idx = np.argsort(contrib_shares)[::-1][:6]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, idx in zip(axes.flat, top6_idx, strict=False):
        fname = features[idx]
        s = feat_df[fname]
        tmp = pd.DataFrame({"x": s, "y": y_true}).dropna()
        if tmp["x"].nunique() > 5:
            tmp["bin"] = pd.qcut(tmp["x"], q=5, duplicates="drop").astype(str)
            grp = tmp.groupby("bin", observed=False)["y"].mean()
        else:
            grp = tmp.groupby("x", observed=False)["y"].mean()
        ax.plot(range(len(grp)), grp.values, marker="o")
        ax.set_title(fname, fontsize=9)
        ax.set_ylabel("Bad Rate")
    fig.suptitle("Top-6 Feature Bin Bad Rate Trend")
    fig.tight_layout()
    p3 = out_dir / "03_bin_monotonicity.png"
    fig.savefig(p3, dpi=120)
    plt.close(fig)

    # 4. PDO Score Distribution & Calibration
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10, 4))
    ax_l.hist(scores[y_true == 0], bins=25, alpha=0.6, label="Good (y=0)", density=True)
    ax_l.hist(scores[y_true == 1], bins=25, alpha=0.6, label="Bad (y=1)", density=True)
    ax_l.set_title("PDO Score Distribution (600/50)")
    ax_l.set_xlabel("Score")
    ax_l.legend()

    cal_df = pd.DataFrame({"p": p_bad, "y": y_true})
    cal_df["bin"] = pd.qcut(cal_df["p"], q=10, duplicates="drop")
    cal_grp = cal_df.groupby("bin", observed=False).agg(pred=("p", "mean"), actual=("y", "mean"))
    ax_r.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax_r.plot(cal_grp["pred"], cal_grp["actual"], marker="o")
    ax_r.set_title("Reliability Calibration Curve")
    ax_r.set_xlabel("Predicted P(bad)")
    ax_r.set_ylabel("Observed Bad Rate")
    fig.tight_layout()
    p4 = out_dir / "04_pdo_calibration.png"
    fig.savefig(p4, dpi=120)
    plt.close(fig)

    # 5. Swap-Set Matrix (Champion vs Challenger Risk Quintiles)
    swap_df = pd.DataFrame(
        {
            "champ_q": pd.qcut(p_champ, q=4, labels=["Low", "MidLow", "MidHigh", "High"], duplicates="drop"),
            "cand_q": pd.qcut(p_bad, q=4, labels=["Low", "MidLow", "MidHigh", "High"], duplicates="drop"),
            "y": y_true,
        }
    )
    pivot = swap_df.pivot_table(index="champ_q", columns="cand_q", values="y", aggfunc="mean", observed=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(pivot.fillna(0.0).to_numpy(), cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Challenger Risk Band")
    ax.set_ylabel("Champion Risk Band")
    ax.set_title("Swap-Set Observed Bad Rate Matrix")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    p5 = out_dir / "05_swap_set_matrix.png"
    fig.savefig(p5, dpi=120)
    plt.close(fig)

    summary = {
        "run_id": run_id,
        "output_dir": str(out_dir),
        "plots": [str(p1), str(p2), str(p3), str(p4), str(p5)],
        "max_single_feature_contrib_share": round(max_share, 4),
        "leakage_alert": max_share > 0.40,
        "monthly_ks": {m: round(k, 4) for m, k in zip(months, cand_ks, strict=True)},
        "eval_metrics_challenger": compute_metrics(y_true, p_bad),
        "eval_metrics_champion": compute_metrics(y_true, p_champ),
    }
    summary_path = out_dir / "diagnostics_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary
