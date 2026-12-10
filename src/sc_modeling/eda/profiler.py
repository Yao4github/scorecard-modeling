"""Multi-domain EDA profiler: coverage timeline, IV/KS/PSI ranking, JSON key audit, hypotheses."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sc_modeling.config import CardProfile
from sc_modeling.gates.feature_quality import compute_iv, compute_psi
from sc_modeling.gates.keep_drop_oracle import compute_ks
from sc_modeling.miners.multidomain_assembler import load_multidomain_bundle
from sc_modeling.slicing.cohort_slicer import (
    ALL_13_SLICE_DIMS,
    build_slice_frame,
    plot_sliced_iv_heatmap,
    run_sliced_eda,
)


def _audit_json_columns(df: pd.DataFrame, json_cols: list[str], gesture_expected: list[str]) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    for col in json_cols:
        if col not in df.columns:
            continue
        series = df[col].dropna().astype(str)
        non_empty = series[series.str.strip() != ""]
        parse_ok = 0
        key_hits: set[str] = set()
        sample_checked = non_empty.iloc[:200]
        for raw in sample_checked:
            try:
                parsed = json.loads(raw)
                parse_ok += 1
                if isinstance(parsed, dict):
                    key_hits.update(parsed.keys())
            except Exception:
                continue
        entry: dict[str, Any] = {
            "column": col,
            "non_empty_rate": round(float(len(non_empty) / max(len(df), 1)), 4),
            "json_parse_rate": round(float(parse_ok / max(len(sample_checked), 1)), 4),
            "discovered_keys": sorted(key_hits)[:35],
        }
        if col == "gesture_summary_json" and gesture_expected:
            missing_keys = [k for k in gesture_expected if k not in key_hits]
            entry["expected_gesture_keys"] = len(gesture_expected)
            entry["missing_gesture_keys"] = missing_keys
        audits.append(entry)
    return audits


def run_multidomain_eda(
    dataset_dir: Path,
    profile: CardProfile,
    run_id: str | None = None,
    slice_by: list[str] | None = None,
) -> dict[str, Any]:
    """Profile spine + all present domain Parquet files and produce EDA report + mining hypotheses."""
    run_id = run_id or f"eda_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    spine = pd.read_parquet(dataset_dir / "spine.parquet")
    spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
    spine["month"] = spine["anchor_time"].dt.to_period("M").astype(str)
    y = spine["label_bad"].to_numpy(dtype=np.int64)

    # Load gesture expected keys from enriched catalog if available
    gesture_expected: list[str] = []
    if profile.enriched_catalog_path.exists():
        cat = json.loads(profile.enriched_catalog_path.read_text(encoding="utf-8"))
        gesture_expected = cat.get("android_gesture_summary", {}).get("gesture_keys", [])

    domain_files = {
        "crc": dataset_dir / "domain_crc.parquet",
        "device": dataset_dir / "domain_device.parquet",
        "fcr": dataset_dir / "domain_fcr.parquet",
        "location": dataset_dir / "domain_location.parquet",
    }

    domain_coverage: dict[str, Any] = {}
    univariate_signals: list[dict[str, Any]] = []
    json_audits: list[dict[str, Any]] = []

    mid_idx = len(spine) // 2
    spine_ids = set(spine["order_id"].tolist())

    for dname, fpath in domain_files.items():
        if not fpath.exists():
            continue
        ddf = pd.read_parquet(fpath)
        matched_ids = set(ddf["order_id"].dropna().tolist()) & spine_ids
        cov_overall = round(float(len(matched_ids) / max(len(spine), 1)), 4)

        # Monthly coverage
        monthly_cov: dict[str, float] = {}
        for m, grp in spine.groupby("month", sort=True):
            m_ids = set(grp["order_id"].tolist())
            monthly_cov[str(m)] = round(float(len(m_ids & matched_ids) / max(len(m_ids), 1)), 4)

        domain_coverage[dname] = {
            "rows": len(ddf),
            "cols": len(ddf.columns),
            "overall_coverage": cov_overall,
            "monthly_coverage": monthly_cov,
            "tier": profile.domains.get(dname, {}).get("tier", "Tier-2"),
        }

        # For 1-to-1 domains, evaluate numeric univariate IV / KS / PSI
        if profile.domains.get(dname, {}).get("granularity", "one_to_one") == "one_to_one":
            merged = spine[["order_id", "label_bad"]].merge(ddf, on="order_id", how="left")
            for col in ddf.columns:
                if col in ("order_id", "user_id", "bvn_number", "device_record_id", "fcr_report_id"):
                    continue
                if col.endswith("_json"):
                    continue
                s = pd.to_numeric(merged[col], errors="coerce")
                if s.notna().sum() < 50 or s.std() == 0 or pd.isna(s.std()):
                    continue
                iv_val = compute_iv(s, pd.Series(y))
                valid_mask = s.notna().to_numpy()
                ks_val = compute_ks(y[valid_mask], s.to_numpy()[valid_mask]) if valid_mask.sum() >= 50 else 0.0
                psi_val = compute_psi(s.iloc[:mid_idx], s.iloc[mid_idx:])
                univariate_signals.append(
                    {
                        "domain": dname,
                        "column": col,
                        "missing_rate": round(float(s.isna().mean()), 4),
                        "iv": round(iv_val, 4),
                        "ks": round(ks_val, 4),
                        "half_split_psi": round(psi_val, 4),
                    }
                )

            if dname == "device":
                json_cols = [c for c in ddf.columns if c.endswith("_json")]
                json_audits = _audit_json_columns(ddf, json_cols, gesture_expected)

    univariate_signals.sort(key=lambda r: r["iv"], reverse=True)

    # Recommended mining families ordered by domain availability
    hypotheses: list[dict[str, Any]] = []
    if "crc" in domain_coverage:
        hypotheses.append(
            {
                "family": "crc_ext",
                "domain": "crc",
                "tier": "Tier-1",
                "rationale": "CRC inquiry velocity & overdue amount pressure on existing rcp_crc_risk_control_features",
            }
        )
    if "device" in domain_coverage:
        hypotheses.extend(
            [
                {
                    "family": "device_app",
                    "domain": "device",
                    "tier": "Tier-2",
                    "rationale": "Installed cash-loan/gambling/risk-tool counts via device_risk_detail.app_list_json x device_app_dict",
                },
                {
                    "family": "device_gesture",
                    "domain": "device",
                    "tier": "Tier-2",
                    "rationale": "Paste/virtual/unverified touch behavior from 30-key device_risk_detail.gesture_summary_json",
                },
                {
                    "family": "device_env",
                    "domain": "device",
                    "tier": "Tier-2",
                    "rationale": "Hardware integrity, hook/sensor anomalies, and Wi-Fi scan density from device_risk_record/detail",
                },
                {
                    "family": "device_graph",
                    "domain": "device",
                    "tier": "Tier-2",
                    "rationale": "Strict PIT 30d multi-user clustering on user_uniq_id, wifi BSSID, and h3_index",
                },
                {
                    "family": "device_cat_woe",
                    "domain": "device",
                    "tier": "Tier-2",
                    "rationale": "Fold-safe WoE encoding for brand, os, and keystore_security_level",
                },
            ]
        )
    if "fcr" in domain_coverage:
        hypotheses.append(
            {
                "family": "fcr",
                "domain": "fcr",
                "tier": "Tier-2",
                "rationale": "FirstCentral cross-bureau arrear ratios, judgement/dishonoured flags, and guarantor coverage",
            }
        )
    if "location" in domain_coverage:
        hypotheses.append(
            {
                "family": "location",
                "domain": "location",
                "tier": "Tier-2",
                "rationale": "Pre-order 30d GPS trajectory dispersion, mock location ratio, and H3 grid distance",
            }
        )

    # EDA 报告目录统一携带租户 ID 前缀
    out_dir = profile.tmp_root / "eda" / profile.scoped_dir_name(run_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cohort slicing & post-loan attribution (if domain_slices.parquet exists)
    cohort_slicing: dict[str, Any] | None = None
    heatmap_path: Path | None = None
    slices_file = dataset_dir / "domain_slices.parquet"
    if slices_file.exists():
        slice_raw = pd.read_parquet(slices_file)
        bundle_for_slice = load_multidomain_bundle(dataset_dir)
        slice_frame = build_slice_frame(bundle_for_slice.spine_df, slice_raw)
        target_dims = slice_by if slice_by else ALL_13_SLICE_DIMS
        cohort_slicing = run_sliced_eda(
            slice_df=slice_frame,
            feat_df=bundle_for_slice.stateless_features_df,
            y=bundle_for_slice.spine_df["label_bad"].to_numpy(),
            slice_dims=target_dims,
        )
        heatmap_path = plot_sliced_iv_heatmap(
            cohort_slicing.get("feature_heterogeneity", []),
            out_dir / "sliced_iv_heatmap.png",
        )

    report = {
        "passed": True,
        "run_id": run_id,
        "dataset_dir": str(dataset_dir),
        "spine_rows": len(spine),
        "bad_rate": round(float(np.mean(y)), 5),
        "domain_coverage": domain_coverage,
        "json_audits": json_audits,
        "top_univariate_signals": univariate_signals[:30],
        "mining_hypotheses": hypotheses,
        "cohort_slicing": cohort_slicing,
        "sliced_iv_heatmap_path": str(heatmap_path) if heatmap_path else None,
    }
    report_path = out_dir / "eda_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# Multi-Domain EDA Summary (`{run_id}`)",
        "",
        f"- Spine rows: `{len(spine)}`, Bad rate: `{report['bad_rate']:.4f}`",
        "",
        "## Domain Coverage",
        "",
        "| Domain | Rows | Cols | Coverage | Tier |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for dname, dc in domain_coverage.items():
        md_lines.append(f"| `{dname}` | {dc['rows']} | {dc['cols']} | {dc['overall_coverage']:.2%} | {dc['tier']} |")

    md_lines.extend(["", "## Top 10 Univariate Signals (by IV)", ""])
    for sig in univariate_signals[:10]:
        md_lines.append(f"- `{sig['domain']}.{sig['column']}`: IV={sig['iv']}, KS={sig['ks']}, miss={sig['missing_rate']}")

    md_path = out_dir / "eda_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    report["summary_md_path"] = str(md_path)
    return report
