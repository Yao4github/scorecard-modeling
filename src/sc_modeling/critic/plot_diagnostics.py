"""Layer 3: Generic multimodal diagnostic plots & JSON summary for independent Critic review."""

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
from sc_modeling.gates.feature_quality import compute_psi
from sc_modeling.gates.keep_drop_oracle import (
    compute_metrics,
    score_champion_model,
)
from sc_modeling.gates.parity_gate import load_online_predictor_module, score_with_online_engine
from sc_modeling.loop.model_loop import (
    LoopFoldWoEEncoder,
    _compute_ece,
    _decile_spearman,
    _load_loop_frame,
    _parse_recipe,
    _prepare_non_oot_splits,
    _top_quantile_lift,
)


def _apply_frozen_woe_maps(
    df: pd.DataFrame,
    missing_features: list[str],
    woe_maps: dict[str, dict[str, float]],
    recipe_path: Path | None,
) -> pd.DataFrame:
    """Populate `woe_*` feature columns from frozen `model_meta.json['woe_maps']`."""
    out = pd.DataFrame(index=df.index)
    if not woe_maps or not missing_features:
        return out

    raw_lookup: dict[str, str] = {}
    if recipe_path is not None and recipe_path.exists():
        rec_info = _parse_recipe(recipe_path, None, list(df.columns), df)
        raw_lookup.update(rec_info.get("raw_cat_map", {}))

    for feat in missing_features:
        raw_col = raw_lookup.get(feat)
        if not raw_col:
            cand_raw = feat[4:] if feat.startswith("woe_") else feat
            if cand_raw in woe_maps:
                raw_col = cand_raw
        if not raw_col or raw_col not in woe_maps or raw_col not in df.columns:
            continue
        mapping = woe_maps[raw_col]
        rare_fallback = float(mapping.get("__RARE__", 0.0))
        miss_fallback = float(mapping.get("__MISSING__", 0.0))
        vals = LoopFoldWoEEncoder._norm_series(df[raw_col])
        out[feat] = vals.map(
            lambda k: miss_fallback if k == "__MISSING__" else mapping.get(k, rare_fallback)
        ).astype("float64")
    return out


def _resolve_diagnostic_inputs(
    df: pd.DataFrame | None,
    profile: CardProfile,
    meta: dict[str, Any],
    dataset_dir: Path | None,
    recipe_path: Path | None,
    eval_df: pd.DataFrame | None,
    feat_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]:
    features: list[str] = list(meta["features"])
    rec_path = recipe_path or profile.default_recipe_path

    if eval_df is None:
        if dataset_dir is not None:
            df_all, _ = _load_loop_frame(profile, dataset_dir=dataset_dir)
        else:
            if df is None:
                raise ValueError("Either `df`, `dataset_dir`, or `eval_df` must be provided")
            df_all = df
        splits, _, _ = _prepare_non_oot_splits(df_all, profile)
        eval_df = pd.concat(
            [splits.dev_df.iloc[int(len(splits.dev_df) * 0.4) :], splits.meta_val_df],
            ignore_index=True,
        )

    if feat_df is None:
        work_df = eval_df.copy()
        missing = [f for f in features if f not in work_df.columns]
        if missing and meta.get("woe_maps"):
            woe_df = _apply_frozen_woe_maps(work_df, missing, meta["woe_maps"], rec_path)
            for col in woe_df.columns:
                work_df[col] = woe_df[col]
            missing = [f for f in features if f not in work_df.columns]

        if missing:
            cand_names = [f for f in features if f not in NG_A_BASELINE_20_FEATURES]
            nga_df = apply_ng_a_features(eval_df, candidate_names=cand_names)
            for col in nga_df.columns:
                if col not in work_df.columns:
                    work_df[col] = nga_df[col]
        feat_df = work_df[features].copy()

    # Optional Champion comparison (never crash when profile/card has no matching Champion)
    p_champ: np.ndarray | None = None
    if profile.champion_meta_path.exists():
        champ_meta = json.loads(profile.champion_meta_path.read_text(encoding="utf-8"))
        champ_feats = list(champ_meta.get("features", []))
        if champ_feats:
            if all(f in eval_df.columns for f in champ_feats):
                p_champ = score_champion_model(eval_df, profile)
            elif profile.card_id in ("ng_a_card", "ng_a_credit"):
                try:
                    nga_champ_df = apply_ng_a_features(eval_df)
                    if all(f in nga_champ_df.columns for f in champ_feats):
                        non_null_cnt = int((nga_champ_df[champ_feats].notna().mean() > 0.0).sum())
                        if non_null_cnt > 0:
                            p_champ = score_champion_model(nga_champ_df, profile)
                except (KeyError, ValueError):
                    p_champ = None

    return eval_df, feat_df, p_champ


def generate_diagnostics(
    df: pd.DataFrame | None,
    profile: CardProfile,
    meta_path: Path,
    run_id: str,
    dataset_dir: Path | None = None,
    recipe_path: Path | None = None,
    eval_df: pd.DataFrame | None = None,
    feat_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Generate 5 PNG diagnostic figures in `./tmp/diagnostics/<run_id>/` and summary JSON."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    features: list[str] = list(meta["features"])
    feature_meta: dict[str, Any] = meta.get("feature_meta", {})
    target_polarity = str(meta.get("target_polarity", profile.candidate_target_polarity))
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))
    scaling = meta.get("score_scaling", profile.score_scaling)
    base_score = float(scaling.get("base_score", 600.0))
    pdo = float(scaling.get("pdo", 50.0))

    eval_resolved, feat_resolved, p_champ = _resolve_diagnostic_inputs(
        df=df,
        profile=profile,
        meta=meta,
        dataset_dir=dataset_dir,
        recipe_path=recipe_path,
        eval_df=eval_df,
        feat_df=feat_df,
    )
    time_col = (
        "anchor_time"
        if "anchor_time" in eval_resolved.columns
        else str(profile.schema_contract["anchor_time_col"]).split(".")[-1]
    )

    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])

    x_mat = feat_resolved[features].to_numpy(dtype=np.float64)
    y_true = eval_resolved[label_col].to_numpy(dtype=np.int64)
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
            base_score=base_score,
            pdo=pdo,
        )
        p_bad[i] = res["risk_prob"]
        scores[i] = res["total_score"]

    out_dir = profile.project_root / "tmp" / "diagnostics" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    champion_compared = p_champ is not None

    # 1. Monthly KS / AUC / Bad Rate
    monthly_df = pd.DataFrame(
        {
            "month": pd.to_datetime(eval_resolved[time_col]).dt.to_period("M").astype(str),
            "y": y_true,
            "p_cand": p_bad,
        }
    )
    if p_champ is not None:
        monthly_df["p_champ"] = p_champ

    months = sorted(monthly_df["month"].unique())
    cand_ks, cand_auc, champ_ks, bad_rates, m_counts = [], [], [], [], []
    for m in months:
        sub = monthly_df[monthly_df["month"] == m]
        m_res = compute_metrics(sub["y"].to_numpy(), sub["p_cand"].to_numpy())
        cand_ks.append(m_res["ks"])
        cand_auc.append(m_res["auc"])
        bad_rates.append(float(sub["y"].mean()))
        m_counts.append(int(len(sub)))
        if p_champ is not None:
            champ_ks.append(compute_metrics(sub["y"].to_numpy(), sub["p_champ"].to_numpy())["ks"])

    fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
    ax1.plot(months, cand_ks, marker="o", label="Challenger KS")
    ax1.plot(months, cand_auc, marker="^", linestyle=":", label="Challenger AUC")
    if p_champ is not None:
        ax1.plot(months, champ_ks, marker="s", linestyle="--", label="Champion KS")
    ax1.set_ylabel("KS / AUC")
    ax1.set_title("Monthly KS & AUC Stability vs Bad Rate")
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
        tmp = pd.DataFrame({"x": feat_resolved[fname], "y": y_true}).dropna()
        if len(tmp) == 0:
            ax.set_title(f"{fname} (empty)", fontsize=9)
            continue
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
    ax_l.set_title(f"PDO Score Distribution ({int(base_score)}/{int(pdo)})")
    ax_l.set_xlabel("Score")
    ax_l.legend()

    cal_df = pd.DataFrame({"p": p_bad, "y": y_true})
    q_cal = min(10, max(1, len(cal_df)))
    cal_df["bin"] = pd.qcut(cal_df["p"].rank(method="first"), q=q_cal, duplicates="drop")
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

    # 5. Swap-Set Matrix (if Champion exists) OR Decile Lift & Cutoff ROI
    if p_champ is not None and pd.Series(p_champ).nunique() >= 4:
        swap_df = pd.DataFrame(
            {
                "champ_q": pd.qcut(pd.Series(p_champ).rank(method="first"), q=4, labels=["Low", "MidLow", "MidHigh", "High"], duplicates="drop"),
                "cand_q": pd.qcut(pd.Series(p_bad).rank(method="first"), q=4, labels=["Low", "MidLow", "MidHigh", "High"], duplicates="drop"),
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
    else:
        ranks = pd.Series(p_bad).rank(method="first")
        q_dec = min(10, max(1, len(p_bad)))
        dec_bins = pd.qcut(ranks, q=q_dec, labels=False, duplicates="drop")
        dec_df = pd.DataFrame({"d": dec_bins, "y": y_true})
        base_rate = float(np.mean(y_true)) or 1e-6
        dec_lift = (dec_df.groupby("d", observed=False)["y"].mean() / base_rate).sort_index()

        cut_pcts = [5, 10, 15, 20, 30, 50]
        rej_rates, pass_rates = [], []
        for pct in cut_pcts:
            thr = float(np.percentile(p_bad, 100 - pct))
            rej_mask = p_bad >= thr
            rej_rates.append(float(np.mean(y_true[rej_mask])) * 100.0 if rej_mask.any() else base_rate * 100.0)
            pass_rates.append(float(np.mean(y_true[~rej_mask])) * 100.0 if (~rej_mask).any() else base_rate * 100.0)

        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        ax_l.bar([f"D{int(d) + 1}" for d in dec_lift.index], dec_lift.values)
        ax_l.axhline(1.0, linestyle="--", color="gray")
        ax_l.set_title("Risk Decile Lift vs Base Rate")
        ax_l.set_ylabel("Lift (x)")

        ax_r.plot(cut_pcts, rej_rates, marker="o", label="Rejected Bad Rate (%)")
        ax_r.plot(cut_pcts, pass_rates, marker="s", label="Remaining Safe Bad Rate (%)")
        ax_r.axhline(base_rate * 100.0, linestyle="--", color="gray", label="Base Bad Rate (%)")
        ax_r.set_xlabel("Top-K% High-Risk Cutoff (%)")
        ax_r.set_ylabel("Bad Rate (%)")
        ax_r.set_title("Cutoff Reject vs Safe Portfolio Bad Rate")
        ax_r.legend(fontsize=8)
        fig.tight_layout()
        p5 = out_dir / "05_decile_lift_roi.png"
        fig.savefig(p5, dpi=120)
        plt.close(fig)

    half = len(scores) // 2
    score_psi = float(compute_psi(pd.Series(scores[:half]), pd.Series(scores[half:]))) if half >= 10 else 0.0
    ece_val = _compute_ece(y_true, p_bad)
    top5_lift = _top_quantile_lift(y_true, p_bad, 5.0)
    top10_lift = _top_quantile_lift(y_true, p_bad, 10.0)
    spearman_val = _decile_spearman(y_true, p_bad)

    summary = {
        "run_id": run_id,
        "card_id": profile.card_id,
        "output_dir": str(out_dir),
        "plots": [str(p1), str(p2), str(p3), str(p4), str(p5)],
        "champion_compared": champion_compared,
        "max_single_feature_contrib_share": round(max_share, 4),
        "leakage_alert": max_share > 0.40,
        "ece": ece_val,
        "top5_lift": top5_lift,
        "top10_lift": top10_lift,
        "decile_spearman": spearman_val,
        "score_psi_early_recent": round(score_psi, 4),
        "monthly_ks": {m: round(k, 4) for m, k in zip(months, cand_ks, strict=True)},
        "monthly_auc": {m: round(a, 4) for m, a in zip(months, cand_auc, strict=True)},
        "monthly_counts": {m: int(c) for m, c in zip(months, m_counts, strict=True)},
        "eval_metrics_challenger": compute_metrics(y_true, p_bad),
        "eval_metrics_champion": compute_metrics(y_true, p_champ) if p_champ is not None else None,
    }
    summary_path = out_dir / "diagnostics_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary
