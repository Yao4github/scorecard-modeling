"""声明式规则集求值引擎、Fail-Closed 缺失自检与 Parity 金标准导出（`sc_modeling.rules.evaluator`）。

职责边界与安全设计：
1. `evaluate_rule_mask`：对单条 `RuleSpec` 在 DataFrame 上执行严格 **Fail-Closed** 向量化求值：
   - 特征列缺失时一律返回全 `False`（杜绝因 ETL 漏列误触发硬拒或误放行）；
   - 特征值为 `NaN / None` 时，除显式 `is_null` 谓词外一律判 `False`（含 `ne` 与 `not_in`）；
   - 自动区分数值与字符串安全比较，避免类型混用抛出异常。
2. `evaluate_rulebook`：对整个 `RuleBook` 强制执行 **Hard-Reject-First（硬拒优先不可绕过）**：
   - `effective_rescue_mask = raw_rescue_mask & ~hard_reject_mask`；
   - `white_fast_pass_mask = raw_white_mask & ~hard_reject_mask`；
   - 如实记录 `conflict_mask`（`hard_reject_mask & raw_rescue_mask`）与 `conflict_count`，便于监控拒/捞冲突率。
3. `run_fail_closed_missing_test`：逐规则、逐依赖列注入全 `NaN` 扰动，验证所有非 `is_null` 规则在缺失时命中数恒为 0。
4. `build_rule_parity_golden`：构建确定性 `rule_parity_golden.json` 样本集（优先覆盖全部有命中规则的样本与未命中样本），
   供在线 `scorecard-ng` 做 100% 离线/线上 Parity 回归验证。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from sc_modeling.rules.schema import ConditionClause, RuleBook, RuleSpec


def _is_numeric_scalar(val: Any) -> bool:
    """判断标量是否为数值类型（显式排除 bool，防止 True/False 被误当 1/0 比较）。"""
    return isinstance(val, int | float | np.number) and not isinstance(val, bool)


def _eval_clause(df: pd.DataFrame, clause: ConditionClause) -> np.ndarray:
    """对单条 `ConditionClause` 执行严格 Fail-Closed 向量化求值。"""
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if clause.feature not in df.columns:
        # 特征列在输入帧中完全不存在时，所有谓词一律 Fail-Closed 返回 False
        return np.zeros(n, dtype=bool)

    s = df[clause.feature]
    is_na = s.isna().to_numpy(dtype=bool)
    op = clause.op

    # Step 1: 显式缺失/非缺失谓词
    if op == "is_null":
        return is_na
    if op == "not_null":
        return ~is_na

    # Step 2: 数值大小与区间谓词（无法转为有限浮点数的一律 Fail-Closed 为 False）
    if op in ("lt", "le", "gt", "ge", "between"):
        num = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(num)
        out = np.zeros(n, dtype=bool)
        if not valid.any():
            return out
        if op == "lt":
            out[valid] = num[valid] < float(clause.value)
        elif op == "le":
            out[valid] = num[valid] <= float(clause.value)
        elif op == "gt":
            out[valid] = num[valid] > float(clause.value)
        elif op == "ge":
            out[valid] = num[valid] >= float(clause.value)
        else:
            low, high = float(clause.value[0]), float(clause.value[1])
            out[valid] = (num[valid] >= low) & (num[valid] <= high)
        return out

    # Step 3: 等值与集合谓词（缺失值恒为 False，支持数值与字符串安全匹配）
    valid_mask = ~is_na
    out = np.zeros(n, dtype=bool)
    if not valid_mask.any():
        return out

    if op in ("eq", "ne"):
        target = clause.value
        if _is_numeric_scalar(target) and (
            pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
        ):
            num = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
            v_num = np.isfinite(num)
            matched = np.zeros(n, dtype=bool)
            matched[v_num] = num[v_num] == float(target)
            out[v_num] = matched[v_num] if op == "eq" else (~matched[v_num])
            return out

        if isinstance(target, bool):
            # 兼容 0/1 与 True/False 布尔比较
            num = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
            v_num = np.isfinite(num)
            if v_num.any():
                tgt_num = 1.0 if target else 0.0
                out[v_num] = (num[v_num] == tgt_num) if op == "eq" else (num[v_num] != tgt_num)
                return out

        # 通用安全字符串比较（严格在非缺失位置执行）
        s_str = s.astype(str).str.strip().to_numpy()
        tgt_str = str(target).strip()
        if op == "eq":
            out[valid_mask] = s_str[valid_mask] == tgt_str
        else:
            out[valid_mask] = s_str[valid_mask] != tgt_str
        return out

    # op in ("in", "not_in")
    vals = tuple(clause.value)
    all_num_targets = all(_is_numeric_scalar(v) for v in vals)
    if all_num_targets and (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)):
        num = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
        v_num = np.isfinite(num)
        target_arr = np.array([float(v) for v in vals], dtype=np.float64)
        in_set = np.isin(num[v_num], target_arr)
        out[v_num] = in_set if op == "in" else (~in_set)
        return out

    s_str = s.astype(str).str.strip().to_numpy()
    target_set = {str(v).strip() for v in vals}
    in_set_str = np.array([val in target_set for val in s_str[valid_mask]], dtype=bool)
    out[valid_mask] = in_set_str if op == "in" else (~in_set_str)
    return out


def evaluate_rule_mask(df: pd.DataFrame, rule: RuleSpec) -> np.ndarray:
    """对单条 `RuleSpec` 执行多条件 AND 向量化求值，返回 `bool` 数组（严格 Fail-Closed）。"""
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=bool)
    mask = np.ones(n, dtype=bool)
    for clause in rule.conditions:
        mask &= _eval_clause(df, clause)
        if not mask.any():
            break
    return mask


def evaluate_rulebook(
    df: pd.DataFrame,
    rulebook: RuleBook,
    *,
    include_statuses: set[str] | None = None,
) -> dict[str, Any]:
    """评估整本 `RuleBook`，强制执行 Hard-Reject-First 优先级并返回掩码与冲突统计。

    参数：
        df: 待评估特征 DataFrame。
        rulebook: 声明式规则簿对象。
        include_statuses: 可选状态过滤集合（例如 `{"PASS"}`）；为 `None` 时评估全部规则。

    返回：
        包含每条规则掩码、硬拒掩码、原始/生效捞回掩码、白名单快通掩码、冲突掩码与逐行建议动作的字典。
    """
    n = len(df)
    rule_masks: dict[str, np.ndarray] = {}
    per_rule_hits: dict[str, int] = {}

    hard_reject_mask = np.zeros(n, dtype=bool)
    raw_rescue_mask = np.zeros(n, dtype=bool)
    raw_white_mask = np.zeros(n, dtype=bool)

    for rule in rulebook.rules:
        if include_statuses is not None and rule.status not in include_statuses:
            continue
        m = evaluate_rule_mask(df, rule)
        rule_masks[rule.rule_id] = m
        per_rule_hits[rule.rule_id] = int(np.sum(m))
        if rule.rule_type == "HARD_REJECT":
            hard_reject_mask |= m
        elif rule.rule_type == "GRAY_RESCUE":
            raw_rescue_mask |= m
        elif rule.rule_type == "WHITE_FAST_PASS":
            raw_white_mask |= m

    # 强制 Hard-Reject-First：任何被硬拒命中的样本绝不可被捞回或白名单快通绕过
    effective_rescue_mask = raw_rescue_mask & (~hard_reject_mask)
    white_fast_pass_mask = raw_white_mask & (~hard_reject_mask)
    conflict_mask = hard_reject_mask & raw_rescue_mask

    # 逐行建议动作优先级：HARD_REJECT > WHITE_FAST_PASS > GRAY_RESCUE > PASS_TO_SCORECARD
    suggested_actions: list[str] = []
    for i in range(n):
        if hard_reject_mask[i]:
            suggested_actions.append("HARD_REJECT")
        elif white_fast_pass_mask[i]:
            suggested_actions.append("WHITE_FAST_PASS")
        elif effective_rescue_mask[i]:
            suggested_actions.append("GRAY_RESCUE")
        else:
            suggested_actions.append("PASS_TO_SCORECARD")

    return {
        "rule_masks": rule_masks,
        "hard_reject_mask": hard_reject_mask,
        "raw_rescue_mask": raw_rescue_mask,
        "effective_rescue_mask": effective_rescue_mask,
        "white_fast_pass_mask": white_fast_pass_mask,
        "conflict_mask": conflict_mask,
        "suggested_actions": suggested_actions,
        "per_rule_hits": per_rule_hits,
        "conflict_count": int(np.sum(conflict_mask)),
    }


def run_fail_closed_missing_test(
    df: pd.DataFrame,
    rulebook: RuleBook,
) -> dict[str, Any]:
    """逐规则、逐依赖列注入全 `NaN` 缺失扰动，检验规则集是否严格满足 Fail-Closed 安全原则。

    判定准则：
    - 对每条规则的每个依赖特征列 `feat`，将该列整列替换为 `np.nan` 并重新求值；
    - 若规则本身包含针对 `feat` 的 `is_null` 谓词，允许命中但记入 `warnings`（提醒线上监控 ETL 断流）；
    - 若规则不包含针对 `feat` 的 `is_null` 谓词，则缺失注入后命中数必须严格为 `0`，否则记入 `violations` 并判失败。
    """
    violations: list[str] = []
    warnings: list[str] = []
    per_rule: dict[str, dict[str, Any]] = {}

    if len(df) == 0:
        return {
            "passed": True,
            "violations": [],
            "warnings": ["输入测试帧为空，跳过 Fail-Closed 缺失注入检查"],
            "per_rule": {},
        }

    for rule in rulebook.rules:
        is_null_feats = {c.feature for c in rule.conditions if c.op == "is_null"}
        dep_feats = list(rule.depends_on_features)
        avail_cols = [c for c in dep_feats if c in df.columns]
        base_sub = df[avail_cols].copy()

        col_results: dict[str, dict[str, Any]] = {}
        rule_ok = True

        for feat in dep_feats:
            perturbed = base_sub.copy()
            perturbed[feat] = np.nan
            hits = int(np.sum(evaluate_rule_mask(perturbed, rule)))
            uses_is_null = feat in is_null_feats
            if uses_is_null:
                warnings.append(
                    f"规则 {rule.rule_id} 对特征 {feat} 显式使用 is_null（全缺失注入命中 {hits} 笔），线上须监控上游采集断流"
                )
                col_results[feat] = {
                    "hits_when_all_null": hits,
                    "uses_is_null": True,
                    "passed": True,
                }
            else:
                passed_col = hits == 0
                if not passed_col:
                    rule_ok = False
                    violations.append(
                        f"FAIL_CLOSED_VIOLATION: 规则 {rule.rule_id} 在特征 {feat} 全置 NaN 时仍误命中 {hits} 笔"
                    )
                col_results[feat] = {
                    "hits_when_all_null": hits,
                    "uses_is_null": False,
                    "passed": passed_col,
                }

        per_rule[rule.rule_id] = {
            "passed": rule_ok,
            "tested_features": col_results,
        }

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "warnings": warnings,
        "per_rule": per_rule,
    }


def _to_golden_scalar(val: Any) -> Any:
    """将 DataFrame 单元格值转为确定性 JSON 标量（NaN/NaT 统一转 None）。"""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, float | np.floating):
        fv = float(val)
        return None if (math.isnan(fv) or math.isinf(fv)) else round(fv, 8)
    if isinstance(val, int | np.integer):
        return int(val)
    if pd.isna(val):
        return None
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    return str(val)


def build_rule_parity_golden(
    df: pd.DataFrame,
    rulebook: RuleBook,
    *,
    max_samples: int = 100,
) -> list[dict[str, Any]]:
    """构建离线/线上 100% Parity 校验金标准样本（优先覆盖命中样本与边界未命中样本）。"""
    n = len(df)
    if n == 0 or max_samples <= 0:
        return []

    eval_res = evaluate_rulebook(df, rulebook)
    rule_masks: dict[str, np.ndarray] = eval_res["rule_masks"]
    actions: list[str] = eval_res["suggested_actions"]

    # 收集所有规则依赖的有序特征列
    used_feats: list[str] = []
    for r in rulebook.rules:
        for feat in r.depends_on_features:
            if feat in df.columns and feat not in used_feats:
                used_feats.append(feat)

    # Step 1: 确定性优先抽样——先为每条有命中的规则抽取代表样本，再补齐其余命中/未命中样本
    target_n = min(int(max_samples), n)
    selected_idx: list[int] = []
    selected_set: set[int] = set()

    def _add_idx(idx: int) -> None:
        if idx not in selected_set and len(selected_idx) < target_n:
            selected_set.add(idx)
            selected_idx.append(idx)

    # 每条规则先均分抓取命中样本，确保覆盖所有规则分支
    n_rules = max(1, len(rulebook.rules))
    per_rule_quota = max(2, (target_n // 2) // n_rules)
    for r in rulebook.rules:
        m = rule_masks.get(r.rule_id)
        if m is None:
            continue
        hit_positions = np.flatnonzero(m)
        if len(hit_positions) == 0:
            continue
        step = max(1, len(hit_positions) // per_rule_quota)
        for pos in hit_positions[::step][:per_rule_quota]:
            _add_idx(int(pos))

    # 补充任意命中样本（含冲突样本优先）
    conflict_positions = np.flatnonzero(eval_res["conflict_mask"])
    for pos in conflict_positions:
        _add_idx(int(pos))

    any_hit_mask = (
        eval_res["hard_reject_mask"]
        | eval_res["raw_rescue_mask"]
        | eval_res["white_fast_pass_mask"]
    )
    any_hit_pos = np.flatnonzero(any_hit_mask)
    if len(any_hit_pos) > 0 and len(selected_idx) < target_n // 2:
        need = (target_n // 2) - len(selected_idx)
        step = max(1, len(any_hit_pos) // max(1, need))
        for pos in any_hit_pos[::step]:
            _add_idx(int(pos))
            if len(selected_idx) >= target_n // 2:
                break

    # 补齐未命中样本（等步长覆盖整张表）
    miss_pos = np.flatnonzero(~any_hit_mask)
    if len(miss_pos) > 0 and len(selected_idx) < target_n:
        need = target_n - len(selected_idx)
        step = max(1, len(miss_pos) // max(1, need))
        for pos in miss_pos[::step]:
            _add_idx(int(pos))
            if len(selected_idx) >= target_n:
                break

    # 若仍未凑满（例如全部样本均命中），按顺序补齐剩余下标
    if len(selected_idx) < target_n:
        for pos in range(n):
            _add_idx(pos)
            if len(selected_idx) >= target_n:
                break

    selected_idx.sort()

    # Step 2: 组装金标准记录
    golden: list[dict[str, Any]] = []
    sorted_rule_ids = sorted(rule_masks.keys())
    for pos in selected_idx:
        row_dict: dict[str, Any] = {}
        for feat in used_feats:
            row_dict[feat] = _to_golden_scalar(df[feat].iloc[pos])
        row_dict["__expected_hits__"] = [
            rid for rid in sorted_rule_ids if bool(rule_masks[rid][pos])
        ]
        row_dict["__expected_action__"] = actions[pos]
        golden.append(row_dict)

    return golden
