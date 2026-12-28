"""Monitoring Critic 多模态诊断绘图与根因分流模块。

职责边界：
1. 在 `monitor-daily` / `monitor-vintage` 触发 `YELLOW` 或 `RED` 后，生成 4 张非交互诊断图：
   - `01_score_psi_trend.png`（历史 Score PSI 与 Shadow 覆盖率趋势）
   - `02_feature_drift_csi_shap.png`（10 维特征 CSI 与特征分贡献漂移）
   - `03_vintage_monotonicity_swap.png`（主 vs 影 5 分箱坏账率单调曲线与 Swap-Set）
   - `04_channel_slice_heterogeneity.png`（按 `user_install_attribution.gad_source` 切片的渠道风险异质性）
2. 确定性输出根因三分类初判（`ENGINEERING_INCIDENT` / `TRAFFIC_MIX_SHIFT` / `MODEL_DECAY`）：
   - 工程故障与渠道突变明确标 `allow_retrain = False`，防止用重训掩盖工程 Bug；
   - 仅当判定 `MODEL_DECAY` 时设 `allow_retrain = True` 并自动生成 `retrain_brief.json` 供人工审批后启动重训；
3. 输出 `monitor_critic_packet.json` 供独立只读子代理依据 `scorecard-monitor-critic` 技能审图。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sc_modeling.config import CardProfile
from sc_modeling.monitor.ledger import append_monitor_ledger, load_monitor_ledger

# 工程故障类告警集合：包含空流量 NO_TRAFFIC，防止冷启动或无主路流时误判 MODEL_DECAY
_ENGINEERING_ALERT_CODES: set[str] = {
    "NO_TRAFFIC",
    "PARITY_DRIFT",
    "LOW_SHADOW_COVERAGE",
    "CONSTANT_OUTPUT",
    "HIGH_NULL_RATE",
    "HIGH_LATENCY",
    "ELEVATED_NULL_RATE",
}


def _plot_score_psi_trend(ledger_rows: list[dict[str, Any]], out_path: Path) -> Path:
    """图 1：历史账本 Score PSI 与 Shadow 覆盖率走势图。"""
    daily_rows = [r for r in ledger_rows if r.get("command") == "monitor-daily"]
    fig, ax1 = plt.subplots(figsize=(8.5, 4.2), dpi=140)

    if not daily_rows:
        ax1.text(0.5, 0.5, "No historical monitor-daily ledger records", ha="center", va="center")
        ax1.set_title("01 Score PSI & Shadow Coverage Trend")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    x = np.arange(len(daily_rows))
    labels = [str(r.get("run_id", i))[-10:] for i, r in enumerate(daily_rows)]
    psis = [
        float(s["score_psi"]) if (s := r.get("summary", {})).get("score_psi") is not None else np.nan
        for r in daily_rows
    ]
    covs = [
        float(s["coverage_ratio"]) * 100.0 if (s := r.get("summary", {})).get("coverage_ratio") is not None else np.nan
        for r in daily_rows
    ]

    ax1.plot(x, psis, marker="o", color="#1D4ED8", linewidth=2, label="Score PSI")
    ax1.axhline(0.10, color="#D97706", linestyle="--", linewidth=1, label="Warn 0.10")
    ax1.axhline(0.25, color="#DC2626", linestyle="--", linewidth=1, label="Red 0.25")
    ax1.set_ylabel("Score PSI", color="#1D4ED8")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(x, covs, marker="s", color="#059669", linewidth=1.6, linestyle=":", label="Coverage %")
    ax2.set_ylabel("Shadow Coverage (%)", color="#059669")
    ax2.set_ylim(0, 105)

    ax1.set_title("01 Score PSI & Shadow Coverage Trend")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_feature_drift(daily_report: dict[str, Any] | None, out_path: Path) -> Path:
    """图 2：10 维原始特征 CSI 与特征分贡献（SHAP PSI）横向对比图。"""
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=140)
    csi_rows = (daily_report or {}).get("feature_csi") or []
    shap_rows = (daily_report or {}).get("feature_score_drift") or []

    # 优先用原始特征 CSI 排序；若未抽样重放则退回特征分 PSI 排序
    shap_map = {r["feature"]: float(r.get("shap_psi") or 0.0) for r in shap_rows}
    if csi_rows:
        items = csi_rows[:10]
        feats = [r["feature"] for r in items][::-1]
        csi_vals = [float(r.get("csi") or 0.0) for r in items][::-1]
        shap_vals = [shap_map.get(f, 0.0) for f in feats]
    elif shap_rows:
        items = shap_rows[:10]
        feats = [r["feature"] for r in items][::-1]
        csi_vals = [0.0 for _ in feats]
        shap_vals = [float(r.get("shap_psi") or 0.0) for r in items][::-1]
    else:
        ax.text(0.5, 0.5, "No feature drift metrics available", ha="center", va="center")
        ax.set_title("02 Feature CSI vs Feature-Score PSI")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    y_pos = np.arange(len(feats))
    h = 0.36
    ax.barh(y_pos + h / 2, csi_vals, height=h, color="#2563EB", label="Raw Feature CSI")
    ax.barh(y_pos - h / 2, shap_vals, height=h, color="#F59E0B", label="Feature-Score PSI")
    ax.axvline(0.15, color="#D97706", linestyle="--", linewidth=1)
    ax.axvline(0.25, color="#DC2626", linestyle="--", linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feats, fontsize=8)
    ax.set_xlabel("Drift Index (PSI / CSI)")
    ax.set_title("02 Feature CSI vs Feature-Score PSI")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_vintage_monotonicity_and_swap(vintage_report: dict[str, Any] | None, out_path: Path) -> Path:
    """图 3：主模型 vs 影子模型 5 分箱实盘坏账率曲线与 Swap-In/Swap-Out 对比。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=140)
    horizons = (vintage_report or {}).get("horizons") or {}
    target_h = None
    for key in ("fpd15", "fpd7", "fpd1", "unpaid_7d", "unpaid_14d", "unpaid_3d"):
        if key in horizons and int((horizons[key] or {}).get("mature_count", 0)) > 0:
            target_h = horizons[key]
            break

    if target_h is None:
        ax1.text(0.5, 0.5, "No mature vintage samples yet", ha="center", va="center")
        ax2.text(0.5, 0.5, "No Swap-Set yet", ha="center", va="center")
        ax1.set_title("03a Quintile Bad Rate")
        ax2.set_title("03b Swap-In vs Swap-Out")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    chall_bins = (target_h.get("monotonicity_challenger") or {}).get("bins") or []
    champ_bins = (target_h.get("monotonicity_champion") or {}).get("bins") or []
    if chall_bins:
        ax1.plot(
            np.arange(1, len(chall_bins) + 1),
            [b["bad_rate"] * 100.0 for b in chall_bins],
            marker="o",
            color="#059669",
            linewidth=2,
            label="Shadow Challenger",
        )
    if champ_bins:
        ax1.plot(
            np.arange(1, len(champ_bins) + 1),
            [b["bad_rate"] * 100.0 for b in champ_bins],
            marker="s",
            color="#64748B",
            linewidth=1.8,
            linestyle="--",
            label="Champion",
        )
    ax1.set_xlabel("Predicted Risk Quintile (1=Lowest, 5=Highest)")
    ax1.set_ylabel("Observed Bad Rate (%)")
    ax1.set_title(f"03a {target_h['horizon_name'].upper()} Quintile Monotonicity (n={target_h['mature_count']})")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    # 独立挑战者模式（无现役主模型）跳过空 Swap-Set 柱状图，避免误画 0% 对比
    swap = target_h.get("swap_set_primary")
    if swap is None:
        ax2.text(0.5, 0.5, "Standalone Challenger\n(No Primary Model / Swap-Set N/A)", ha="center", va="center")
        ax2.set_title("03b Swap-In vs Swap-Out (N/A - Standalone)")
        ax2.set_xticks([])
        ax2.set_yticks([])
    else:
        in_br = float(swap.get("swap_in_bad_rate") or 0.0) * 100.0
        out_br = float(swap.get("swap_out_bad_rate") or 0.0) * 100.0
        in_n = int(swap.get("swap_in_count") or 0)
        out_n = int(swap.get("swap_out_count") or 0)
        ax2.bar([f"Swap-In\n(n={in_n})", f"Swap-Out\n(n={out_n})"], [in_br, out_br], color=["#10B981", "#EF4444"], width=0.5)
        ax2.set_ylabel("Bad Rate (%)")
        ax2.set_title("03b Swap-In (Shadow Pass) vs Swap-Out (Shadow Reject)")
        ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _resolve_paired_daily_report(
    version_dir: Path,
    ledger_rows: list[dict[str, Any]],
    max_age_days: int = 7,
) -> tuple[dict[str, Any] | None, str | None]:
    """在 `vintage_*` 独立诊断时，从同版本目录配对最近 `max_age_days` 天内的 `daily_report.json`。

    查找顺序：
    1. 优先倒序遍历 `ledger_rows` 中 `command == "monitor-daily"` 的记录，定位 `version_dir / run_id / "daily_report.json"`；
    2. 若账本未命中，回退倒序扫描 `version_dir.glob("daily_*/daily_report.json")`；
    3. 若报告含 `generated_at` 且超过 `max_age_days` 天则跳过（合成单测未填 `generated_at` 时直接放行）。
    """
    candidates: list[Path] = []
    seen: set[Path] = set()

    # Step 1: 优先从监控账本倒序提取最新 monitor-daily 运行目录
    for rec in reversed(ledger_rows):
        if rec.get("command") != "monitor-daily":
            continue
        rid = str(rec.get("run_id") or "").strip()
        if not rid:
            continue
        cand = version_dir / rid / "daily_report.json"
        if cand not in seen and cand.exists():
            candidates.append(cand)
            seen.add(cand)

    # Step 2: 账本未命中时扫描同版本兄弟 daily_* 目录（按目录名时间戳倒序）
    if version_dir.exists():
        for cand in sorted(version_dir.glob("daily_*/daily_report.json"), reverse=True):
            if cand not in seen and cand.exists():
                candidates.append(cand)
                seen.add(cand)

    cutoff = datetime.now(UTC) - timedelta(days=max_age_days)
    for cand in candidates:
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        gen_raw = data.get("generated_at")
        if isinstance(gen_raw, str) and gen_raw.strip():
            try:
                gen_dt = datetime.fromisoformat(gen_raw.replace("Z", "+00:00"))
                if gen_dt.tzinfo is None:
                    gen_dt = gen_dt.replace(tzinfo=UTC)
                if gen_dt < cutoff:
                    continue
            except ValueError:
                pass
        return data, cand.parent.name

    return None, None


def _analyze_channel_slices(samples_df: pd.DataFrame | None) -> list[dict[str, Any]]:
    """按 `user_install_attribution.gad_source` 统计渠道切片样本量、影子均值与成熟坏账率。

    窗口回退策略：
    1. 按 `fpd15 -> fpd7 -> fpd1 -> unpaid_7d -> unpaid_14d -> unpaid_3d` 顺序，
       优先选用首个存在成熟样本（`mature_* == 1` 至少 1 条）的窗口列；
    2. 若全部窗口均尚无成熟样本，回退至首个存在的标签列（兼容冷启动全 0 场景）。
    """
    if samples_df is None or samples_df.empty or "gad_source" not in samples_df.columns:
        return []
    work = samples_df.copy()
    work["channel"] = work["gad_source"].fillna("UNKNOWN").astype(str).replace({"": "UNKNOWN"})
    candidate_cols = (
        "label_fpd15",
        "label_fpd7",
        "label_fpd1",
        "label_unpaid_7d",
        "label_unpaid_14d",
        "label_unpaid_3d",
    )

    # Step 1: 优先选择首个确有成熟样本的标签窗口，避免 FPD15=0 时遮蔽已成熟的 FPD7/FPD1
    label_col: str | None = None
    for col in candidate_cols:
        if col not in work.columns:
            continue
        mc = col.replace("label_", "mature_", 1)
        if mc in work.columns and (pd.to_numeric(work[mc], errors="coerce") == 1).any():
            label_col = col
            break

    # Step 2: 若所有候选窗口均无成熟样本，回退至首个存在的标签列
    if label_col is None:
        label_col = next((c for c in candidate_cols if c in work.columns), None)

    # 使用 replace 而非 split("_")[1]，避免截断 label_unpaid_7d 等多段窗口列名
    mature_col = label_col.replace("label_", "mature_", 1) if label_col else None
    horizon_name = label_col.replace("label_", "", 1) if label_col else None

    rows: list[dict[str, Any]] = []
    for ch, grp in work.groupby("channel", observed=False):
        n_total = int(len(grp))
        p_sha = pd.to_numeric(grp.get("shadow_prob"), errors="coerce").dropna()
        bad_rate = None
        mature_n = 0
        if label_col and mature_col and mature_col in grp.columns:
            m_grp = grp[grp[mature_col] == 1]
            mature_n = int(len(m_grp))
            if mature_n > 0:
                bad_rate = round(float(pd.to_numeric(m_grp[label_col], errors="coerce").mean()), 4)
        rows.append(
            {
                "channel": str(ch),
                "horizon": horizon_name,
                "total_count": n_total,
                "mature_count": mature_n,
                "mean_shadow_prob": round(float(p_sha.mean()), 4) if len(p_sha) > 0 else None,
                "bad_rate": bad_rate,
            }
        )
    rows.sort(key=lambda r: r["total_count"], reverse=True)
    return rows


def _plot_channel_slice(channel_rows: list[dict[str, Any]], out_path: Path) -> Path:
    """图 4：渠道切片（`user_install_attribution.gad_source`）风险异质性柱状图。"""
    fig, ax = plt.subplots(figsize=(8.8, 4.3), dpi=140)
    if not channel_rows:
        ax.text(0.5, 0.5, "No channel slice data available", ha="center", va="center")
        ax.set_title("04 Channel Slice Heterogeneity (gad_source)")
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return out_path

    top = channel_rows[:8]
    labels = [f"{r['channel']}\n(n={r['total_count']})" for r in top]
    vals = [
        (float(r["bad_rate"]) * 100.0) if r.get("bad_rate") is not None else (float(r.get("mean_shadow_prob") or 0.0) * 100.0)
        for r in top
    ]
    has_bad_rate = any(r.get("bad_rate") is not None for r in top)
    metric_name = "Bad Rate (%)" if has_bad_rate else "Mean Shadow Prob (%)"
    horizon_tag = next((str(r["horizon"]).upper() for r in top if r.get("horizon")), None)
    title = (
        f"04 Channel Slice Heterogeneity ({horizon_tag}, user_install_attribution.gad_source)"
        if has_bad_rate and horizon_tag
        else "04 Channel Slice Heterogeneity (user_install_attribution.gad_source)"
    )
    ax.bar(labels, vals, color="#6366F1", width=0.55)
    ax.set_ylabel(metric_name)
    ax.set_title(title)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def run_monitor_diagnose(
    profile: CardProfile,
    version: str,
    run_id: str,
    daily_report_path: Path | None = None,
    vintage_report_path: Path | None = None,
) -> dict[str, Any]:
    """生成 4 张监控诊断图、执行根因三分类判定并导出 `monitor_critic_packet.json`。

    根因分流逻辑：
    1. 若存在 `PARITY_DRIFT` / `LOW_SHADOW_COVERAGE` / `CONSTANT_OUTPUT` / `HIGH_NULL_RATE` / `HIGH_LATENCY`
       或 `BLOCK_BY_DAILY_RED` 中含工程告警 -> `ENGINEERING_INCIDENT`（`allow_retrain=False`）；
    2. 否则若单一 `gad_source` 渠道坏账率显著高于大盘均值的 1.5 倍且样本 >= 30 -> `TRAFFIC_MIX_SHIFT`（`allow_retrain=False`）；
    3. 否则（如全盘 `SCORE_PSI_RED` 或 `REJECT_PROMOTE` 衰减）-> `MODEL_DECAY`（`allow_retrain=True` 并导出 `retrain_brief.json`）。
    """
    run_dir = profile.tmp_root / "monitor" / profile.scoped_dir_name(version) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    d_path = daily_report_path or (run_dir / "daily_report.json")
    v_path = vintage_report_path or (run_dir / "vintage_report.json")

    ledger_rows = load_monitor_ledger(profile, version=version, limit=30)
    daily_rep = json.loads(d_path.read_text(encoding="utf-8")) if d_path.exists() else None
    vintage_rep = json.loads(v_path.read_text(encoding="utf-8")) if v_path.exists() else None
    paired_daily_run_id: str | None = None
    # 当对独立 vintage_* 目录诊断且未显式指定 daily_report_path 时，自动配对同版本近 7 日最新 daily_report.json
    if daily_rep is None and daily_report_path is None and vintage_rep is not None:
        daily_rep, paired_daily_run_id = _resolve_paired_daily_report(run_dir.parent, ledger_rows)

    samples_df: pd.DataFrame | None = None
    samples_path = (vintage_rep or {}).get("samples_path")
    if samples_path and Path(samples_path).exists():
        samples_df = pd.read_parquet(samples_path)
    elif (run_dir / "vintage_samples.parquet").exists():
        samples_df = pd.read_parquet(run_dir / "vintage_samples.parquet")

    channel_rows = _analyze_channel_slices(samples_df)

    # Step 1: 渲染 4 张诊断图
    p1 = _plot_score_psi_trend(ledger_rows, run_dir / "01_score_psi_trend.png")
    p2 = _plot_feature_drift(daily_rep, run_dir / "02_feature_drift_csi_shap.png")
    p3 = _plot_vintage_monotonicity_and_swap(vintage_rep, run_dir / "03_vintage_monotonicity_swap.png")
    p4 = _plot_channel_slice(channel_rows, run_dir / "04_channel_slice_heterogeneity.png")

    # Step 2: 确定性根因分流初判
    daily_alerts = (daily_rep or {}).get("alerts") or []
    alert_codes = {str(a.get("code", "")) for a in daily_alerts}
    parity_failed = bool(daily_rep and (daily_rep.get("online_parity") or {}).get("passed") is False)
    eng_hits = sorted((alert_codes & _ENGINEERING_ALERT_CODES) | ({"PARITY_DRIFT"} if parity_failed else set()))

    valid_ch = [r for r in channel_rows if r.get("bad_rate") is not None and int(r.get("mature_count", 0)) >= 30]
    channel_spike = False
    spike_channels: list[str] = []
    if len(valid_ch) >= 2:
        overall_br = float(np.mean([r["bad_rate"] for r in valid_ch]))
        for ch in valid_ch:
            if overall_br > 0 and float(ch["bad_rate"]) >= overall_br * 1.5 and float(ch["bad_rate"]) - overall_br >= 0.08:
                channel_spike = True
                spike_channels.append(ch["channel"])

    if eng_hits:
        root_cause = "ENGINEERING_INCIDENT"
        allow_retrain = False
        action_summary = f"检测到工程异常信号 {eng_hits}，请优先排查线上 ETL/特征抽取或 Shadow 旁路写库，禁止盲目重训。"
    elif channel_spike:
        root_cause = "TRAFFIC_MIX_SHIFT"
        allow_retrain = False
        action_summary = f"检测到单渠道风险异常飙升（{', '.join(spike_channels)}），建议先排查广告投放渠道或前端拦截规则。"
    else:
        root_cause = "MODEL_DECAY"
        allow_retrain = True
        action_summary = "未见工程故障或单渠道偏态突刺，属于全盘分布漂移或模型区分度老化，可经人工审批后触发下一轮重训。"

    # Step 3: 若允许重训，生成结构化 retrain_brief.json 衔接下一轮 auto-fe / model-loop
    retrain_brief_path: str | None = None
    if allow_retrain:
        drifted_features = [
            r["feature"]
            for r in ((daily_rep or {}).get("feature_csi") or [])
            if r.get("status") in ("YELLOW", "RED")
        ]
        brief = {
            "card_id": profile.card_id,
            "previous_version": version,
            "generated_at": datetime.now(UTC).isoformat(),
            "trigger_run_id": run_id,
            "root_cause": root_cause,
            "drifted_features_watchlist": drifted_features,
            "observed_score_psi": ((daily_rep or {}).get("score_drift") or {}).get("score_psi"),
            "recommended_next_commands": [
                f"uv run sc-model extract --profile {profile.card_id} --env prod --domains all",
                f"uv run sc-model auto-fe --profile {profile.card_id} --dataset-dir tmp/datasets/prod/{profile.card_id}",
                f"uv run sc-model model-loop --profile {profile.card_id} --dataset-dir tmp/datasets/prod/{profile.card_id}",
            ],
        }
        brief_file = run_dir / "retrain_brief.json"
        brief_file.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
        retrain_brief_path = str(brief_file)

    packet: dict[str, Any] = {
        "passed": True,
        "run_id": run_id,
        "card_id": profile.card_id,
        "version": version,
        "generated_at": datetime.now(UTC).isoformat(),
        "root_cause_classification": root_cause,
        "allow_retrain": allow_retrain,
        "engineering_hits": eng_hits,
        "spike_channels": spike_channels,
        "action_summary": action_summary,
        "retrain_brief_path": retrain_brief_path,
        "visual_review_checklist": [
            {"plot": "01_score_psi_trend", "path": str(p1)},
            {"plot": "02_feature_drift_csi_shap", "path": str(p2)},
            {"plot": "03_vintage_monotonicity_swap", "path": str(p3)},
            {"plot": "04_channel_slice_heterogeneity", "path": str(p4)},
        ],
        "channel_slices": channel_rows,
        "daily_summary": {
            "source_run_id": paired_daily_run_id or (daily_rep or {}).get("run_id"),
            "status": (daily_rep or {}).get("status"),
            "score_psi": ((daily_rep or {}).get("score_drift") or {}).get("score_psi"),
            "coverage_ratio": ((daily_rep or {}).get("traffic") or {}).get("shadow_coverage_ratio"),
            "parity_passed": ((daily_rep or {}).get("online_parity") or {}).get("passed"),
        }
        if daily_rep
        else None,
        "vintage_summary": {
            "status": (vintage_rep or {}).get("status"),
            "rollout_decision": (vintage_rep or {}).get("rollout_decision"),
        }
        if vintage_rep
        else None,
    }
    packet_path = run_dir / "monitor_critic_packet.json"
    packet["packet_path"] = str(packet_path)
    packet_path.write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")

    append_monitor_ledger(
        profile,
        {
            "run_id": run_id,
            "command": "monitor-diagnose",
            "version": version,
            "status": "GREEN",
            "exit_code": 0,
            "summary": {
                "root_cause": root_cause,
                "allow_retrain": allow_retrain,
                "packet_path": str(packet_path),
            },
        },
    )
    return packet
