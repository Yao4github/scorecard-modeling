"""`sc_modeling.rules` 声明式风控规则挖掘、审计与联合漏斗验收公开入口。

职责边界：
- 统一导出规则 Schema（`ConditionClause`、`RuleSpec`、`RuleBook`）、
  Fail-Closed 求值与 Parity 金标准生成（`evaluate_rule_mask`、`evaluate_rulebook`、
  `run_fail_closed_missing_test`、`build_rule_parity_golden`）、
  联合漏斗评估（`evaluate_joint_funnel`）、
  4 维规则审计与覆盖率断崖门禁（`audit_rulebook`）、
  以及 Dev-Only 三轨规则挖掘与 Locked OOT 一次性验收（`run_rule_mining`、`evaluate_rulebook_on_oot`）。
- 零 LLM SDK 依赖，供 CLI（`sc-model rule-mine`）、Critic Gate 与 Locked OOT Release 复用。
"""

from __future__ import annotations

from sc_modeling.rules.audit import audit_rulebook
from sc_modeling.rules.evaluator import (
    build_rule_parity_golden,
    evaluate_rule_mask,
    evaluate_rulebook,
    run_fail_closed_missing_test,
)
from sc_modeling.rules.funnel import evaluate_joint_funnel
from sc_modeling.rules.miner import evaluate_rulebook_on_oot, run_rule_mining
from sc_modeling.rules.schema import (
    VALID_CONDITION_OPS,
    VALID_RULE_TYPES,
    VALID_TIERS,
    ConditionClause,
    RuleBook,
    RuleSpec,
)

__all__ = [
    "VALID_CONDITION_OPS",
    "VALID_RULE_TYPES",
    "VALID_TIERS",
    "ConditionClause",
    "RuleSpec",
    "RuleBook",
    "evaluate_rule_mask",
    "evaluate_rulebook",
    "run_fail_closed_missing_test",
    "build_rule_parity_golden",
    "evaluate_joint_funnel",
    "audit_rulebook",
    "run_rule_mining",
    "evaluate_rulebook_on_oot",
]
