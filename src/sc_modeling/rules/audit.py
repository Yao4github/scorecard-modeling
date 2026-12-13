"""声明式规则集独立审计与覆盖率断崖门禁模块（`sc_modeling.rules.audit`）。

职责边界与四大防线：
1. **黑名单与泄漏防线 (`leakage_check`)**：
   - 核查规则 `source_columns`（`<表名>.<字段名>`）及 `depends_on_features` 是否触碰
     `profile.forbidden_tables`、`profile.anchor_forbidden_tables`、`profile.forbidden_feature_columns`、
     `pit_rules.anchor_forbidden_columns`、`slice_only_forbidden_in_features`、贷后标签或 `upd_*` 禁列。
2. **月度覆盖率断崖门禁 (`coverage_cliff_check` — Coverage Cliff Gate)**：
   - 针对上游渠道切换（如 YOU_VERIFY 停写 `radar_bvn_info_v2.phone_number`）导致的特征断崖，
     按自然月统计每条规则依赖特征的非空覆盖率；相邻月份最大覆盖率跌幅超过
     `rule_mining_config["max_monthly_coverage_drop"]`（默认 `0.30`）时触发 `BLOCK`。
3. **Fail-Closed 缺失安全自检 (`fail_closed_check`)**：
   - 委托 `run_fail_closed_missing_test()` 执行逐列全 `NaN` 缺失注入测试，违规即触发 `BLOCK`。
4. **拒/捞冲突与联合漏斗核验 (`conflict_check` + `funnel_check`)**：
   - 统计硬拒与捞回的冲突率，并在传入 `y` 与 `scores` 时校验联合漏斗是否保持非负收益。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sc_modeling.config import CardProfile
from sc_modeling.rules.evaluator import evaluate_rulebook, run_fail_closed_missing_test
from sc_modeling.rules.funnel import evaluate_joint_funnel
from sc_modeling.rules.schema import RuleBook

# 评估标签与贷后禁词集合（严禁作为规则条件列；含 fpd30/y_fpd30/due_date/loan_time）
_POST_LOAN_LABEL_COLS: frozenset[str] = frozenset(
    {
        "label_bad",
        "spine_label_bad",
        "fpd1",
        "fpd7",
        "fpd15",
        "fpd30",
        "y_fpd1",
        "y_fpd7",
        "y_fpd15",
        "y_fpd30",
        "overdue_days",
        "overdue_interest",
        "refund_amount",
        "last_refund_time",
        "first_must_refund_time",
        "due_date",
        "loan_time",
    }
)

# 视为空覆盖的字符串占位符（用于覆盖率断崖统计）
_EMPTY_STR_MARKERS: frozenset[str] = frozenset({"", "nan", "none", "null", "__missing__"})


def _non_null_coverage(series: pd.Series) -> float:
    """计算特征列的有效非空覆盖率（同时将字符串空占位符视为缺失）。"""
    if len(series) == 0:
        return 0.0
    valid = series.notna()
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        norm = series.astype(str).str.strip().str.lower()
        valid = valid & (~norm.isin(_EMPTY_STR_MARKERS))
    return float(valid.mean())


def _resolve_time_month_series(
    df: pd.DataFrame,
    profile: CardProfile,
    time_col: str | None,
) -> pd.Series | None:
    """解析用于月度覆盖率统计的 `YYYY-MM` 字符串序列；无法解析时返回 `None`。"""
    candidates: list[str] = []
    if time_col:
        candidates.append(time_col)
    candidates.extend(
        [
            "anchor_time",
            "anchor_month",
            str(profile.schema_contract.get("anchor_time_col", "")).split(".")[-1],
        ]
    )
    chosen: str | None = None
    for c in candidates:
        if c and c in df.columns:
            chosen = c
            break
    if chosen is None:
        return None

    raw = df[chosen]
    # 若已经是 YYYY-MM 格式字符串则直接使用
    sample_non_na = raw.dropna().astype(str).head(5).tolist()
    if sample_non_na and all(len(x) == 7 and x[4] == "-" for x in sample_non_na):
        return raw.astype(str)

    dt = pd.to_datetime(raw, errors="coerce")
    if dt.notna().sum() == 0:
        return None
    return dt.dt.strftime("%Y-%m")


def _run_leakage_check(rulebook: RuleBook, profile: CardProfile) -> dict[str, Any]:
    """执行表/字段级防泄漏黑名单静态审计。"""
    forbidden_tables = {t.strip() for t in (profile.forbidden_tables | profile.anchor_forbidden_tables)}
    allowed_tables = {t.strip() for t in profile.allowed_tables}
    forbidden_cols_raw = (
        profile.forbidden_feature_columns
        | set(profile.pit_rules.get("anchor_forbidden_columns", []))
        | profile.slice_only_forbidden_in_features
    )
    forbidden_full = {str(c).strip() for c in forbidden_cols_raw}
    forbidden_short = {c.split(".")[-1] for c in forbidden_full} | set(_POST_LOAN_LABEL_COLS)

    blocking: list[str] = []
    warnings: list[str] = []

    for rule in rulebook.rules:
        rid = rule.rule_id
        # Step 1: 检查 source_columns (<表名>.<字段名>)
        for tc in rule.source_columns:
            tbl, col = tc.split(".", 1)
            if tbl in forbidden_tables:
                blocking.append(f"LEAKAGE_FORBIDDEN_TABLE: 规则 {rid} 引用禁表 {tbl} ({tc})")
            elif tc in forbidden_full or col in _POST_LOAN_LABEL_COLS:
                blocking.append(f"LEAKAGE_FORBIDDEN_COLUMN: 规则 {rid} 引用禁字段 {tc}")
            elif allowed_tables and tbl not in allowed_tables:
                warnings.append(f"UNLISTED_TABLE_WARN: 规则 {rid} 引用未在 allowed_tables 登记的表 {tbl} ({tc})")

        # Step 2: 检查规则条件特征名本身是否命中禁字段/贷后标签/原地覆盖列前缀
        for feat in rule.depends_on_features:
            if feat in forbidden_full or feat in forbidden_short or feat.startswith("upd_"):
                blocking.append(f"LEAKAGE_FORBIDDEN_FEATURE: 规则 {rid} 条件特征 {feat} 命中防泄漏黑名单")

    return {
        "passed": len(blocking) == 0,
        "blocking_flags": blocking,
        "warning_flags": warnings,
    }


def _run_coverage_cliff_check(
    df: pd.DataFrame,
    rulebook: RuleBook,
    profile: CardProfile,
    time_col: str | None,
) -> dict[str, Any]:
    """执行月度覆盖率断崖门禁（Coverage Cliff Gate）。"""
    max_drop_thr = float(profile.rule_mining_config.get("max_monthly_coverage_drop", 0.30))
    warn_drop_thr = max_drop_thr * 0.67

    ym_series = _resolve_time_month_series(df, profile, time_col)
    if ym_series is None or len(df) == 0:
        return {
            "passed": True,
            "checked": False,
            "max_monthly_coverage_drop_threshold": max_drop_thr,
            "blocking_flags": [],
            "warning_flags": [],
            "per_feature": {},
        }

    valid_ym = ym_series.dropna()
    ym_counts = valid_ym.value_counts().sort_index()
    # 过滤单月不足 3 笔的极端碎片月；若全部月份均少于 3 笔则保留原样
    months = [str(m) for m, cnt in ym_counts.items() if int(cnt) >= 3]
    if len(months) < 2:
        months = [str(m) for m in ym_counts.index.tolist()]
    if len(months) < 2:
        return {
            "passed": True,
            "checked": False,
            "max_monthly_coverage_drop_threshold": max_drop_thr,
            "blocking_flags": [],
            "warning_flags": [],
            "per_feature": {},
        }

    # 收集所有规则依赖的特征与反查所属规则
    feat_to_rules: dict[str, list[str]] = {}
    for rule in rulebook.rules:
        for feat in rule.depends_on_features:
            feat_to_rules.setdefault(feat, []).append(rule.rule_id)

    blocking: list[str] = []
    warnings: list[str] = []
    per_feature: dict[str, dict[str, Any]] = {}

    for feat, rids in feat_to_rules.items():
        if feat not in df.columns:
            warnings.append(f"MISSING_COLUMN_IN_AUDIT_FRAME: 特征 {feat} (规则 {rids}) 未出现在审计数据帧中")
            continue

        monthly_cov: dict[str, float] = {}
        for m in months:
            sub = df.loc[ym_series == m, feat]
            monthly_cov[m] = round(_non_null_coverage(sub), 5)

        cov_vals = [monthly_cov[m] for m in months]
        max_drop = 0.0
        worst_pair: tuple[str, str] | None = None
        for idx in range(1, len(months)):
            drop = cov_vals[idx - 1] - cov_vals[idx]
            if drop > max_drop:
                max_drop = drop
                worst_pair = (months[idx - 1], months[idx])

        status = "PASS"
        if max_drop > max_drop_thr:
            status = "BLOCK"
            blocking.append(
                f"COVERAGE_CLIFF_BLOCK: 特征 {feat}（规则 {','.join(rids)}）覆盖率在 "
                f"{worst_pair[0]}->{worst_pair[1]} 骤降 {max_drop * 100:.1f}pp (> {max_drop_thr * 100:.1f}pp)"
                if worst_pair
                else f"COVERAGE_CLIFF_BLOCK: 特征 {feat} 覆盖率断崖下跌 {max_drop * 100:.1f}pp"
            )
        elif max_drop > warn_drop_thr:
            status = "WARN"
            warnings.append(
                f"COVERAGE_CLIFF_WARN: 特征 {feat}（规则 {','.join(rids)}）覆盖率在 "
                f"{worst_pair[0]}->{worst_pair[1]} 下跌 {max_drop * 100:.1f}pp"
                if worst_pair
                else f"COVERAGE_CLIFF_WARN: 特征 {feat} 覆盖率下跌 {max_drop * 100:.1f}pp"
            )

        per_feature[feat] = {
            "rules": rids,
            "monthly_coverage": monthly_cov,
            "max_adjacent_drop": round(float(max_drop), 5),
            "worst_transition": list(worst_pair) if worst_pair else None,
            "status": status,
        }

    return {
        "passed": len(blocking) == 0,
        "checked": True,
        "months": months,
        "max_monthly_coverage_drop_threshold": max_drop_thr,
        "blocking_flags": blocking,
        "warning_flags": warnings,
        "per_feature": per_feature,
    }


def audit_rulebook(
    df: pd.DataFrame,
    rulebook: RuleBook,
    profile: CardProfile,
    *,
    time_col: str | None = None,
    y: np.ndarray | None = None,
    scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """对声明式 `RuleBook` 执行完整 4 维确定性审计并返回结构化门禁结果。"""
    # Step 1: 黑名单泄漏检查
    leakage_check = _run_leakage_check(rulebook, profile)

    # Step 2: 月度覆盖率断崖检查（Coverage Cliff Gate）
    coverage_cliff_check = _run_coverage_cliff_check(df, rulebook, profile, time_col=time_col)

    # Step 3: Fail-Closed 逐列缺失注入安全测试
    fail_closed_check = run_fail_closed_missing_test(df, rulebook)

    # Step 4: 拒/捞冲突率与联合漏斗净收益检查
    eval_res = evaluate_rulebook(df, rulebook)
    raw_rescue_n = int(np.sum(eval_res["raw_rescue_mask"]))
    conflict_n = int(eval_res["conflict_count"])
    conflict_rate = round(conflict_n / float(raw_rescue_n), 5) if raw_rescue_n > 0 else 0.0
    conflict_warnings: list[str] = []
    if conflict_n > 0 and conflict_rate > 0.25:
        conflict_warnings.append(
            f"HIGH_CONFLICT_WARN: 硬拒与捞回冲突 {conflict_n}/{raw_rescue_n} 笔（冲突率 {conflict_rate * 100:.1f}% > 25%）"
        )
    conflict_check: dict[str, Any] = {
        "passed": True,
        "hard_reject_count": int(np.sum(eval_res["hard_reject_mask"])),
        "raw_rescue_count": raw_rescue_n,
        "effective_rescue_count": int(np.sum(eval_res["effective_rescue_mask"])),
        "conflict_count": conflict_n,
        "conflict_rate": conflict_rate,
        "warning_flags": conflict_warnings,
    }

    funnel_check: dict[str, Any] = {"checked": False, "passed": True, "blocking_flags": []}
    if y is not None and scores is not None and len(df) > 0:
        funnel_res = evaluate_joint_funnel(y, scores, eval_res)
        f_blocking: list[str] = []
        if not funnel_res["non_negative_gain"]:
            f_blocking.append(
                f"NEGATIVE_FUNNEL_GAIN: 规则集叠加后联合漏斗相对纯评分卡未产生非负收益 "
                f"(delta_ks={funnel_res['full_funnel']['delta_ks']}, delta_auc={funnel_res['full_funnel']['delta_auc']})"
            )
        funnel_check = {
            "checked": True,
            "passed": len(f_blocking) == 0,
            "blocking_flags": f_blocking,
            "funnel": funnel_res,
        }

    # Step 5: 汇总全量阻塞与警告标志
    blocking_flags: list[str] = (
        list(leakage_check["blocking_flags"])
        + list(coverage_cliff_check["blocking_flags"])
        + list(fail_closed_check["violations"])
        + list(funnel_check.get("blocking_flags", []))
    )
    warning_flags: list[str] = (
        list(leakage_check["warning_flags"])
        + list(coverage_cliff_check["warning_flags"])
        + list(fail_closed_check["warnings"])
        + list(conflict_check["warning_flags"])
    )

    return {
        "passed": len(blocking_flags) == 0,
        "blocking_flags": blocking_flags,
        "warning_flags": warning_flags,
        "leakage_check": leakage_check,
        "coverage_cliff_check": coverage_cliff_check,
        "fail_closed_check": fail_closed_check,
        "conflict_check": conflict_check,
        "funnel_check": funnel_check,
    }
