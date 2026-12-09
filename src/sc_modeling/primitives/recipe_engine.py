"""YAML recipe execution engine with Anchor Gate, Country Gate, and provenance tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from sc_modeling.config import CardProfile
from sc_modeling.primitives.co_debt_graph import compute_co_debt_features
from sc_modeling.primitives.cross_verify import compute_cross_verify_features
from sc_modeling.primitives.event_window import compute_event_window_features
from sc_modeling.primitives.funnel_transition import compute_funnel_transition_features
from sc_modeling.primitives.mono_tx_miner import compute_mono_tx_features
from sc_modeling.primitives.ug_wallet_panel import compute_ug_wallet_features
from sc_modeling.slicing.cohort_slicer import assert_no_slice_only_leakage


def load_recipe(recipe_path: Path) -> dict[str, Any]:
    """Load and validate a YAML feature recipe."""
    with recipe_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict) or "steps" not in raw:
        raise ValueError(f"Invalid feature recipe YAML: {recipe_path}")
    return raw


def execute_recipe(
    recipe: dict[str, Any] | Path,
    domain_frames: dict[str, pd.DataFrame],
    profile: CardProfile,
    *,
    strict_anchor: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute declarative feature primitives over a domain bundle respecting Country & Anchor gates."""
    spec = load_recipe(recipe) if isinstance(recipe, Path) else dict(recipe)
    recipe_country = str(spec.get("country", profile.country)).upper()
    if recipe_country != profile.country:
        raise PermissionError(
            f"COUNTRY_ISOLATION_VIOLATION: Recipe country `{recipe_country}` != profile country `{profile.country}`."
        )

    spine_df = domain_frames["spine"].copy()
    id_col = "order_id"
    out_df = pd.DataFrame({id_col: spine_df[id_col].to_numpy()})

    feature_domain: dict[str, str] = {}
    step_reports: list[dict[str, Any]] = []
    skipped_steps: list[dict[str, str]] = []

    for step in spec.get("steps", []):
        step_name = str(step["name"])
        domain_name = str(step.get("domain", step_name))
        primitive_name = str(step["primitive"])
        allowed_anchors = [str(a) for a in step.get("allowed_anchors", ["credit_granting", "order_approval"])]
        params = dict(step.get("params", {}))

        if profile.anchor_type not in allowed_anchors:
            msg = (
                f"ANCHOR_FUTURE_VIOLATION: Step `{step_name}` ({domain_name}) allowed anchors "
                f"{allowed_anchors} exclude `{profile.anchor_type}`."
            )
            if strict_anchor:
                raise PermissionError(msg)
            skipped_steps.append({"step": step_name, "domain": domain_name, "reason": msg})
            continue

        dom_df = domain_frames.get(domain_name)
        if primitive_name == "event_window":
            feat_part = compute_event_window_features(spine_df, dom_df, params)
        elif primitive_name == "funnel_transition":
            feat_part = compute_funnel_transition_features(spine_df, dom_df, params)
        elif primitive_name == "co_debt_graph":
            feat_part = compute_co_debt_features(spine_df, dom_df, params)
        elif primitive_name == "cross_verify":
            feat_part = compute_cross_verify_features(spine_df, dom_df, params)
        elif primitive_name == "mono_tx_miner":
            feat_part = compute_mono_tx_features(spine_df, dom_df, country=profile.country, params=params)
        elif primitive_name == "ug_wallet_panel":
            feat_part = compute_ug_wallet_features(spine_df, dom_df, country=profile.country, params=params)
        else:
            raise ValueError(f"Unknown feature primitive: `{primitive_name}`")

        new_cols = [c for c in feat_part.columns if c != id_col]
        if new_cols:
            feat_part = feat_part.drop_duplicates(subset=[id_col])
            # Avoid duplicate column collisions across steps
            keep_cols = [id_col] + [c for c in new_cols if c not in out_df.columns]
            if len(keep_cols) > 1:
                out_df = out_df.merge(feat_part[keep_cols], on=id_col, how="left")
                for c in keep_cols[1:]:
                    feature_domain[c] = domain_name
            step_reports.append(
                {
                    "step": step_name,
                    "domain": domain_name,
                    "primitive": primitive_name,
                    "features_generated": [c for c in keep_cols[1:]],
                }
            )

    feature_cols = [c for c in out_df.columns if c != id_col]
    assert_no_slice_only_leakage(feature_cols, profile)

    meta = {
        "recipe_id": str(spec.get("recipe_id", "unknown")),
        "country": profile.country,
        "anchor_type": profile.anchor_type,
        "feature_count": len(feature_cols),
        "feature_domain": feature_domain,
        "steps_executed": step_reports,
        "steps_skipped_by_anchor": skipped_steps,
    }
    return out_df, meta
