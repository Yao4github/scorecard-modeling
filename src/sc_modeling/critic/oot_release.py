"""Stage 5: Locked OOT one-shot evaluation and Release Bundle exporter."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features.ng_a_transforms import NG_A_BASELINE_20_FEATURES, apply_ng_a_features
from sc_modeling.config import CardProfile
from sc_modeling.gates.feature_quality import compute_psi
from sc_modeling.gates.keep_drop_oracle import compute_metrics, score_champion_model
from sc_modeling.gates.parity_gate import load_online_predictor_module, verify_model_parity


def release_on_locked_oot(
    df: pd.DataFrame,
    profile: CardProfile,
    meta_path: Path,
    version: str,
    publish_dir: Path | None = None,
) -> dict[str, Any]:
    """Unlock Locked OOT once, evaluate Challenger vs Champion, verify parity, and export bundle."""
    vault_path = profile.project_root / "tmp" / "oot_vault" / f"{profile.card_id}_oot_indices.json"
    if not vault_path.exists():
        raise FileNotFoundError(f"OOT vault not found ({vault_path}). Run evaluate first.")

    vault = json.loads(vault_path.read_text(encoding="utf-8"))
    time_col = "anchor_time" if "anchor_time" in df.columns else str(profile.schema_contract["anchor_time_col"]).split(".")[-1]
    label_col = str(profile.schema_contract.get("label_col", "label_bad"))

    sorted_df = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    oot_start = int(vault["oot_row_start"])
    dev_df = sorted_df.iloc[:oot_start].copy()
    oot_df = sorted_df.iloc[oot_start:].copy()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    features = list(meta["features"])
    extra_cands = [f for f in features if f not in NG_A_BASELINE_20_FEATURES]

    x_dev = apply_ng_a_features(dev_df, candidate_names=extra_cands)[features]
    x_oot = apply_ng_a_features(oot_df, candidate_names=extra_cands)[features]
    y_oot = oot_df[label_col].to_numpy(dtype=np.int64)

    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(meta["tree_structure_dump"])
    x_mat = x_oot.to_numpy(dtype=np.float64)
    p_oot = np.array([pure_tree.predict_proba(x_mat[i])[0] for i in range(len(x_mat))], dtype=np.float64)
    if meta.get("target_polarity") == "good_is_1":
        p_oot = 1.0 - p_oot

    p_dev = np.array(
        [pure_tree.predict_proba(x_dev.to_numpy(dtype=np.float64)[i])[0] for i in range(min(500, len(x_dev)))],
        dtype=np.float64,
    )
    if meta.get("target_polarity") == "good_is_1":
        p_dev = 1.0 - p_dev

    p_champ_oot = score_champion_model(apply_ng_a_features(oot_df), profile)
    oot_metrics_cand = compute_metrics(y_oot, p_oot)
    oot_metrics_champ = compute_metrics(y_oot, p_champ_oot)
    score_psi = compute_psi(pd.Series(p_dev), pd.Series(p_oot))

    # Gate 5 parity verification on OOT slice
    parity = verify_model_parity(
        meta_path=meta_path,
        samples_df=x_oot,
        profile=profile,
        offline_probs=p_oot,
        true_labels=y_oot,
    )

    # Swap-Set summary at top-30% high-risk cutoff
    thr_champ = float(np.quantile(p_champ_oot, 0.70))
    thr_cand = float(np.quantile(p_oot, 0.70))
    champ_reject = p_champ_oot >= thr_champ
    cand_reject = p_oot >= thr_cand
    swap_in = (~cand_reject) & champ_reject
    swap_out = cand_reject & (~champ_reject)

    release_dir = profile.project_root / "tmp" / "release" / version
    release_dir.mkdir(parents=True, exist_ok=True)
    out_meta = dict(meta)
    out_meta["model_version"] = version
    (release_dir / "model_meta.json").write_text(
        json.dumps(out_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    golden_records = x_oot.iloc[: min(100, len(x_oot))].to_dict(orient="records")
    for idx, rec in enumerate(golden_records):
        rec["__expected_p_bad__"] = float(p_oot[idx])
    (release_dir / "parity_golden.json").write_text(
        json.dumps(golden_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "version": version,
        "card_id": profile.card_id,
        "oot_count": len(oot_df),
        "oot_metrics_challenger": oot_metrics_cand,
        "oot_metrics_champion": oot_metrics_champ,
        "oot_ks_lift_vs_champion": round(oot_metrics_cand["ks"] - oot_metrics_champ["ks"], 5),
        "oot_prob_psi": round(score_psi, 5),
        "swap_set": {
            "swap_in_count": int(swap_in.sum()),
            "swap_in_bad_rate": round(float(y_oot[swap_in].mean()), 4) if swap_in.any() else None,
            "swap_out_count": int(swap_out.sum()),
            "swap_out_bad_rate": round(float(y_oot[swap_out].mean()), 4) if swap_out.any() else None,
        },
        "parity_passed": parity.passed,
        "parity_details": parity.to_dict(),
        "release_dir": str(release_dir),
    }
    (release_dir / "release_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if publish_dir is not None:
        publish_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("model_meta.json", "parity_golden.json", "release_report.json"):
            shutil.copy2(release_dir / fname, publish_dir / fname)

    return report
